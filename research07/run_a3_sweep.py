"""Run paired exploratory nested LOSO, with one independent worker per GPU."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from research07.a3_candidates import CANDIDATES, CandidateA3, CandidateDataset, input_channels
from research07.features import load_inputs, sha256
from research07.models import SkeletonModel, make_loader
from research07.training import VARIANTS, default_config, fit_model, metrics, predict, write_json


def factories(name):
    if name == "stgcn":
        return VARIANTS["A0_pose_average"], SkeletonModel, make_loader
    variant = {**VARIANTS["A3_motion_attention"], "channels": input_channels(name)}
    return variant, partial(CandidateA3, name), partial(make_loader, dataset_factory=partial(CandidateDataset, name))


def train_fold(data, config, name, seed, subject, device, path, *, save_model=None):
    start = time.monotonic()
    groups = set(map(int, np.unique(data["subjects"])))
    variant, model_factory, loader = factories(name)
    train = np.flatnonzero(data["subjects"] != subject)
    test = np.flatnonzero(data["subjects"] == subject)
    audit = []
    for inner in sorted(groups - {subject}):
        fit = np.flatnonzero(~np.isin(data["subjects"], [subject, inner]))
        val = np.flatnonzero(data["subjects"] == inner)
        if (len(fit) + len(val) != len(train) or np.intersect1d(fit, val).size
                or np.intersect1d(np.union1d(fit, val), test).size):
            raise ValueError("Invalid nested LOSO split")
        model, epoch, history = fit_model(
            data, fit, val, variant, config, seed + 1000 * subject + 10 * inner, device,
            model_factory=model_factory, loader_factory=loader)
        del model
        audit.append(dict(inner=int(inner), epoch=epoch, history=history))

    epoch = int(np.median([result["epoch"] for result in audit]))
    if not 1 <= epoch <= config["max_epochs"]:
        raise ValueError(f"Invalid selected epoch: {epoch}")
    model, _, history = fit_model(
        data, train, None, variant, config, seed + 1000 * subject + 999, device, epoch,
        model_factory=model_factory, loader_factory=loader)
    labels, scores, _ = predict(model, loader(data, test, variant, config, False, seed), device)
    if not np.array_equal(labels, data["labels"][test]) or not np.isfinite(scores).all():
        raise ValueError("Prediction alignment or finite check failed")
    predictions = [
        dict(model=name, seed=seed, subject=subject, video_id=str(data["video_ids"][idx]),
             label=int(label), score=float(score), prediction=int(score >= 0.5))
        for idx, label, score in zip(test, labels, scores, strict=True)
    ]
    seconds = time.monotonic() - start
    record = dict(parameters=sum(p.numel() for p in model.parameters()),
                  refit_epochs=epoch, inner=audit, refit_history=history,
                  predictions=predictions, seconds=seconds)
    if save_model is not None:
        record["checkpoint_sha256"] = save_model(model, variant, config, train, test, epoch)
    write_json(path, record)
    print(f"DONE {name} seed={seed} subject={subject} epochs={epoch} seconds={seconds:.1f}", flush=True)


def validate(data, device, names):
    data_small = np.arange(3)
    for name in names:
        variant, model_factory, loader = factories(name)
        x, labels = next(iter(loader(data, data_small, variant, {"batch_size": 3}, True, 42)))
        model = model_factory(variant["channels"], True, 0.3).to(device)
        out, weight = model(x.to(device))
        if out.shape != (3, 2) or weight.shape != (3, 16):
            raise ValueError(f"Bad output contract: {name}, {out.shape}, {weight.shape}")
        torch.testing.assert_close(weight.sum(1), torch.ones(3, device=device))
        torch.nn.functional.cross_entropy(out, labels.to(device)).backward()
        if not all(p.grad is not None and p.grad.isfinite().all().item() for p in model.parameters()):
            raise ValueError(f"Nonfinite or missing gradient: {name}")
        print(f"PREFLIGHT {name} {sum(p.numel() for p in model.parameters())} parameters", flush=True)

    reference_rng = np.random.default_rng(31)
    actual_rng = np.random.default_rng(31)
    from research07.models import PoseDataset
    for _ in range(4):
        expected = PoseDataset(data, data_small, 8, True, int(reference_rng.integers(10000)))
        actual = CandidateDataset("a3", data, data_small, 8, True, int(actual_rng.integers(10000)))
        for index in range(3):
            torch.testing.assert_close(actual[index][0], expected[index][0], rtol=0, atol=0)


def summarize(output, jobs, expected_clips):
    all_predictions, by_fold, pooled = [], [], []
    for name, seed, subject in jobs:
        data = json.loads(fold_file(output, name, seed, subject).read_text(encoding="utf-8"))
        rows = data["predictions"]
        all_predictions.extend(rows)
        by_fold.append(dict(model=name, seed=seed, subject=subject, parameters=data["parameters"],
                            seconds=data["seconds"], epochs=data["refit_epochs"],
                            **metrics([r["label"] for r in rows], [r["prediction"] for r in rows])))
    predictions = pd.DataFrame(all_predictions)
    for (name, seed), group in predictions.groupby(["model", "seed"], sort=False):
        if len(group) != group.video_id.nunique() or set(group.video_id) != expected_clips:
            raise ValueError(f"Incomplete prediction set for {name}, {seed}")
        pooled.append(dict(model=name, seed=int(seed), **metrics(group.label, group.prediction)))
    frame = pd.DataFrame(pooled)
    key = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "fn", "fp"]
    ranks = frame.groupby("model", sort=False)[key].mean().sort_values(
        ["balanced_accuracy", "sensitivity"], ascending=False)
    if "a3" in ranks.index:
        ranks["delta_balanced_accuracy"] = ranks.balanced_accuracy - ranks.loc["a3", "balanced_accuracy"]
    predictions.to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(by_fold).to_csv(output / "by_fold.csv", index=False)
    frame.to_csv(output / "pooled_by_seed.csv", index=False)
    ranks.to_csv(output / "exploratory_ranking.csv")
    write_json(output / "completion.json", dict(status="COMPLETE", folds=len(jobs), clips=len(predictions)))
    print(ranks.round(4).to_string(), flush=True)


def fold_file(output, name, seed, subject):
    return output / "folds" / f"{name}-{seed}-S{subject}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", default=15, type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 142, 242])
    parser.add_argument("--models", nargs="+", choices=CANDIDATES, default=list(CANDIDATES))
    parser.add_argument("--subjects", nargs="+", choices=[1, 2, 3, 4], type=int, default=[1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=2, help="Maximum independent CUDA worker processes")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--allow-cpu", action="store_true", help="Fallback for local tests only")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--worker-index", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.workers, args.threads, args.epochs) < 1 or any(
        len(set(values)) != len(values) for values in (args.models, args.seeds, args.subjects)
    ):
        parser.error("Expected positive epoch/worker counts and unique model, seed and subject values")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    gpu_count = torch.cuda.device_count()
    if not gpu_count and not args.allow_cpu:
        raise RuntimeError("Enable a Kaggle GPU accelerator before running")
    device = torch.device("cuda:0" if gpu_count else "cpu")
    data = load_inputs(args.inputs)
    if np.bincount(data["labels"], minlength=2).tolist() != [81, 79]:
        raise ValueError("Unexpected analysis dataset")
    if args.preflight:
        validate(data, device, args.models)
        return
    jobs = [(name, seed, subject) for seed in args.seeds for subject in args.subjects for name in args.models]
    config = default_config("full")
    config.update(max_epochs=args.epochs)
    worker_count = min(args.workers, gpu_count or args.workers, len(jobs))
    if args.worker_index is not None:
        for name, seed, subject in jobs[args.worker_index::args.workers]:
            path = fold_file(args.output, name, seed, subject)
            if not path.exists():
                train_fold(data, config, name, seed, subject, device, path)
        return
    (args.output / "folds").mkdir(parents=True, exist_ok=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(gpu_count)))).split(",")
    protocol = dict(config=config, candidates={name: CANDIDATES[name] for name in args.models},
                    seeds=args.seeds, subjects=args.subjects, threshold=0.5, fall_multiplier=1,
                    workers=worker_count, torch=str(torch.__version__), threads=args.threads,
                    devices=[torch.cuda.get_device_name(i) for i in range(worker_count)] if gpu_count else ["cpu"],
                    code={name: sha256(Path(__file__).with_name(name)) for name in
                          ("run_a3_sweep.py", "a3_candidates.py", "features.py", "models.py", "training.py")},
                    inputs={k: v["sha256"] for k, v in data["provenance"].items()})
    lock = args.output / "protocol.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Run configuration changed; use another output folder")
    write_json(lock, protocol)
    print(f"LAUNCH jobs={len(jobs)} workers={worker_count} devices={protocol['devices']}", flush=True)
    children = []
    try:
        for worker in range(worker_count):
            env = os.environ.copy()
            if gpu_count:
                env["CUDA_VISIBLE_DEVICES"] = visible[worker]
            cmd = [sys.executable, "-u", "-B", "-m", "research07.run_a3_sweep", *sys.argv[1:],
                   "--workers", str(worker_count), "--worker-index", str(worker)]
            children.append(subprocess.Popen(cmd, env=env))
        while any(child.poll() is None for child in children):
            if any(child.poll() not in (None, 0) for child in children):
                raise RuntimeError("At least one sweep worker failed; completed folds were retained")
            time.sleep(1)
        if any(child.returncode for child in children):
            raise RuntimeError("At least one sweep worker failed; completed folds were retained")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            child.wait()
    expected = set(data["video_ids"][np.isin(data["subjects"], args.subjects)])
    summarize(args.output, jobs, expected)


if __name__ == "__main__":
    main()
