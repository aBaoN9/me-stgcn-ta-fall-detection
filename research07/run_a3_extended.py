"""Paired, resumable A3 sweep with held-out predictions and validated checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from research07.a3_extended_candidates import CANDIDATES, OVERRIDES, factories
from research07.export_a3_no_crop import INPUT_HASHES
from research07.features import FEATURE_VERSION, load_inputs, sha256
from research07.models import set_seed
from research07.run_primary_comparison import SEEDS, SUBJECTS
from research07.training import default_config, fit_model, metrics, predict, write_json


DATA = ROOT = SETTINGS = DEVICE = None
CONTROL = ("a3", "no_crop", "crop_matched_off", "crop_matched_on")
KEYS = ("balanced_accuracy", "accuracy", "sensitivity", "specificity", "f1", "fn", "fp")


def load_verified(inputs):
    data = load_inputs(inputs)
    if {k: v["sha256"] for k, v in data["provenance"].items()} != INPUT_HASHES:
        raise ValueError("Expected four pinned GMDCSA-24 inputs")
    if np.bincount(data["labels"]).tolist() != [81, 79] or tuple(np.unique(data["subjects"])) != SUBJECTS:
        raise ValueError("Unexpected GMDCSA-24 subjects or class counts")
    return data


def initialize(inputs, output, settings, threads, cuda):
    global DATA, ROOT, SETTINGS, DEVICE
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    DEVICE = torch.device("cpu")
    if cuda:
        identity = mp.current_process()._identity or (1,)
        index = (identity[0] - 1) % torch.cuda.device_count()
        DEVICE = torch.device("cuda", index)
        torch.cuda.set_device(DEVICE)
    DATA, ROOT, SETTINGS = load_verified(inputs), output, settings


def paths(job):
    name, seed, outer = job
    stem = ROOT / "folds" / f"{name}-{seed}-S{outer}"
    return stem.with_suffix(".json"), stem.with_suffix(".pt")


def case(name):
    return {**SETTINGS, **OVERRIDES.get(name, {})}, factories(name)


def record_is_valid(record, checkpoint, job):
    name, seed, outer = job
    test = np.flatnonzero(DATA["subjects"] == outer)
    expected = [(name, seed, outer, str(DATA["video_ids"][i]), int(DATA["labels"][i])) for i in test]
    rows = record["predictions"]
    actual = [tuple(row[key] for key in ("model", "seed", "subject", "video_id", "label")) for row in rows]
    if (actual != expected or not all(0 <= r["score"] <= 1 and r["prediction"] == int(r["score"] >= 0.5)
                                     for r in rows)
            or not checkpoint.is_file() or sha256(checkpoint) != record["checkpoint_sha256"]):
        raise ValueError(f"Invalid completed fold: {job}")


def save_checked(path, model, config, name, spec, sample, **metadata):
    recipe, build, loader = spec
    pending = path.with_suffix(".pending")
    model.cpu().eval()
    torch.save(dict(model_state_dict=model.state_dict(), variant=recipe, candidate=name,
                    feature_version=FEATURE_VERSION, config=config, threshold=0.5,
                    input_shape=[recipe["channels"], 32, 33], class_order=["ADL", "Fall"], **metadata), pending)
    restored = build(recipe["channels"], recipe["attention"], config["dropout"]).eval()
    restored.load_state_dict(torch.load(pending, weights_only=True, map_location="cpu")["model_state_dict"])
    x, _ = next(iter(loader(DATA, sample, recipe, config, False, 0)))
    with torch.inference_mode():
        expected = model(x)[0]
        if not torch.isfinite(expected).all():
            raise ValueError(f"Non-finite CPU checkpoint logits: {path}")
        torch.testing.assert_close(restored(x)[0], expected, atol=0, rtol=0)
    pending.replace(path)
    return sha256(path)


def fold(job):
    name, seed, outer = job
    report, checkpoint = paths(job)
    start = time.monotonic()
    config, spec = case(name)
    recipe, build, loader = spec
    train = np.flatnonzero(DATA["subjects"] != outer)
    test = np.flatnonzero(DATA["subjects"] == outer)
    inner_rows = []
    for inner in sorted(set(SUBJECTS) - {outer}):
        fit = np.flatnonzero(~np.isin(DATA["subjects"], [outer, inner]))
        val = np.flatnonzero(DATA["subjects"] == inner)
        if not np.array_equal(np.sort(np.r_[fit, val]), train):
            raise ValueError("Invalid inner LOSO partition")
        model, epoch, history = fit_model(DATA, fit, val, recipe, config, seed + 1000 * outer + 10 * inner,
                                          DEVICE, model_factory=build, loader_factory=loader)
        del model
        inner_rows.append(dict(subject=inner, epoch=epoch, validation_clips=len(val),
                               loss=history[epoch - 1]["validation_unweighted_loss"], history=history))
    epochs = int(np.median([row["epoch"] for row in inner_rows]))
    refit_seed = seed + 1000 * outer + 999
    model, _, history = fit_model(DATA, train, None, recipe, config, refit_seed, DEVICE, epochs,
                                   model_factory=build, loader_factory=loader)
    labels, scores, _ = predict(model, loader(DATA, test, recipe, config, False, seed), DEVICE)
    if not np.array_equal(labels, DATA["labels"][test]) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid held-out predictions: {job}")
    predictions = [dict(model=name, seed=seed, subject=outer, video_id=str(DATA["video_ids"][i]),
                        label=int(label), score=float(score), prediction=int(score >= 0.5))
                   for i, label, score in zip(test, labels, scores, strict=True)]
    digest = save_checked(checkpoint, model, config, name, spec, test[:2], seed=seed,
                          refit_seed=refit_seed, subject=outer, epochs=epochs,
                          purpose="outer_fold", train_indices=train.tolist(), test_indices=test.tolist())
    record = dict(predictions=predictions, inner=inner_rows, refit_epochs=epochs, refit_history=history,
                  inner_loss=float(np.average([r["loss"] for r in inner_rows],
                                              weights=[r["validation_clips"] for r in inner_rows])),
                  checkpoint_sha256=digest, seconds=round(time.monotonic() - start, 2))
    record_is_valid(record, checkpoint, job)
    write_json(report, record)
    print(f"DONE {name} seed={seed} subject={outer} epochs={epochs} seconds={record['seconds']}", flush=True)
    return job, record


def preflight():
    for name in CANDIDATES:
        config, (recipe, build, loader) = case(name)
        indices = np.arange(4)
        set_seed(42)
        model = build(recipe["channels"], recipe["attention"], config["dropout"]).to(DEVICE)
        for augment in (False, True):
            x, y = next(iter(loader(DATA, indices, recipe, config, augment, 42)))
            logits, weights = model(x.to(DEVICE))
            assert logits.shape == (4, 2) and weights.shape == (4, 16)
            torch.testing.assert_close(weights.sum(1), torch.ones(4, device=DEVICE))
            torch.nn.functional.cross_entropy(logits, y.to(DEVICE)).backward()
        if not all(p.grad is not None and p.grad.isfinite().all().item() for p in model.parameters()):
            raise ValueError(f"Invalid gradient: {name}")
        print(f"PASS {name}", flush=True)

    a3, _, load_a3 = factories("a3")
    for name in CANDIDATES:
        if factories(name)[0]["channels"] != 8 or name in {
            "torso_norm_hip", "velocity_central", "velocity_robust"
        }:
            continue
        spec, _, loader = factories(name)
        expected, _ = next(iter(load_a3(DATA, indices, a3, SETTINGS, False, 42)))
        actual, _ = next(iter(loader(DATA, indices, spec, SETTINGS, False, 42)))
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)


def write_csv(name, rows):
    path = ROOT / (name + ".csv")
    pending = path.with_suffix(".pending")
    pd.DataFrame(rows).to_csv(pending, index=False)
    pending.replace(path)


def model_scores(rows):
    expected = set(map(str, DATA["video_ids"]))
    if len(rows) != len(expected) or {row["video_id"] for row in rows} != expected:
        raise ValueError("Predictions must cover each held-out clip exactly once")
    return metrics([r["label"] for r in rows], [r["prediction"] for r in rows])


def summarize(names, seeds, by_job, *, final=False):
    by_seed, ranking = [], []
    for name in names:
        completed = []
        for seed in seeds:
            keys = list(product((name,), (seed,), SUBJECTS))
            if all(key in by_job for key in keys):
                rows = [r for key in keys for r in by_job[key]["predictions"]]
                completed.append(dict(model=name, seed=seed, **model_scores(rows)))
        by_seed.extend(completed)
        if len(completed) == len(seeds):
            stats = pd.DataFrame(completed)
            ranking.append(dict(model=name, seeds=len(seeds), **{
                col + suffix: value for col in KEYS for suffix, value in (
                    ("_mean", stats[col].mean()), ("_std", stats[col].std(ddof=1))) }))
    ranking.sort(key=lambda x: (-x["balanced_accuracy_mean"], -x["sensitivity_mean"],
                                x["balanced_accuracy_std"], x["model"]))
    if by_seed:
        write_csv("pooled_by_seed", by_seed)
    if ranking:
        ref = next((r for r in ranking if r["model"] == "a3"), None)
        if ref is not None:
            base = {r["seed"]: r["balanced_accuracy"] for r in by_seed if r["model"] == "a3"}
            for row in ranking:
                scores = [r["balanced_accuracy"] - base[r["seed"]] for r in by_seed if r["model"] == row["model"]]
                row["ba_delta_vs_a3_pp"] = 100 * float(np.mean(scores))
                row["wins_vs_a3"] = int(np.count_nonzero(np.asarray(scores) > 1e-12))
        write_csv("ranking" if final else "ranking_partial", ranking)
    return ranking


def nested_selection(names, seeds, by_job):
    selected, scores = [], []
    for seed in seeds:
        rows = []
        for outer in SUBJECTS:
            name = min(names, key=lambda n: (by_job[(n, seed, outer)]["inner_loss"], n))
            result = by_job[(name, seed, outer)]
            selected.append(dict(seed=seed, subject=outer, selected=name, inner_loss=result["inner_loss"]))
            rows.extend(result["predictions"])
        scores.append(dict(seed=seed, **model_scores(rows)))
    write_csv("inner_selected_recipes", selected)
    write_csv("inner_selected_by_seed", scores)


def refit_demo(name, seeds, by_job):
    folder = ROOT / "demo"
    folder.mkdir(exist_ok=True)
    model_path = folder / f"{name}.pt"
    epochs = int(np.floor(np.median([by_job[name, seed, outer]["refit_epochs"]
                                     for seed in seeds for outer in SUBJECTS]) + 0.5))
    seed = 42
    train = np.arange(len(DATA["labels"]))
    config, spec = case(name)
    recipe, build, loader = spec
    model, _, history = fit_model(DATA, train, None, recipe, config, seed, DEVICE, epochs,
                                   model_factory=build, loader_factory=loader)
    digest = save_checked(model_path, model, config, name, spec, train[:2], seed=seed, epochs=epochs,
                          purpose="demo_all_subjects", train_indices=train.tolist(), test_indices=[])
    result = dict(model=name, file=model_path.name, checkpoint_sha256=digest, training_clips=len(train),
                  epochs=epochs, reload="PASS", history=history)
    write_json(model_path.with_suffix(".json"), result)
    return model_path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.cuda and (not torch.cuda.is_available() or args.workers > torch.cuda.device_count()):
        parser.error("--cuda requires one available GPU per worker")
    if args.workers < 1 or args.threads < 1:
        parser.error("Worker and thread counts must be positive")
    names = tuple(CANDIDATES) if not args.smoke else (*CONTROL, "global_vertical", "late_temporal_dilation")
    seeds = (42,) if args.smoke else SEEDS
    config = default_config("smoke" if args.smoke else "full")
    config.update(variants=list(names), seeds=list(seeds), max_epochs=1 if args.smoke else 50)
    args.output = args.output.resolve()
    args.inputs = args.inputs.resolve()
    initialize(args.inputs, args.output, config, args.threads, args.cuda)
    if args.preflight_only:
        preflight()
        return
    signature_files = ("a3_extended_candidates.py", "run_a3_extended.py", "features.py", "models.py",
                       "training.py", "a3_candidates.py", "run_a3_sweep.py", "run_primary_comparison.py",
                       "export_a3_no_crop.py")
    lock = dict(config=config, candidates={n: CANDIDATES[n] for n in names}, overrides=OVERRIDES,
                data_sha256=INPUT_HASHES, torch=str(torch.__version__), numpy=np.__version__,
                device=str(DEVICE.type), gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if args.cuda else [], threads=args.threads, subjects=list(SUBJECTS), threshold=0.5,
                selection="exploratory by held-out BA; separate inner-only selector by pooled validation NLL",
                code_sha256={n: sha256(Path(__file__).with_name(n)) for n in signature_files})
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = ROOT / "protocol.json"
    if args.resume:
        if json.loads(protocol.read_text(encoding="utf-8")) != lock:
            raise ValueError("Resume requires identical code, data, protocol and runtime")
    else:
        if protocol.exists():
            raise FileExistsError(f"Output has a protocol lock; use --resume: {protocol}")
        write_json(protocol, lock)
    (ROOT / "folds").mkdir(exist_ok=True)
    jobs = list(product(names, seeds, SUBJECTS))
    existing = {}
    for job in jobs:
        report, checkpoint = paths(job)
        if report.is_file():
            row = json.loads(report.read_text(encoding="utf-8"))
            record_is_valid(row, checkpoint, job)
            existing[job] = row
    completion = ROOT / "completion.json"
    if args.resume and completion.is_file():
        done = json.loads(completion.read_text(encoding="utf-8"))
        if len(existing) != len(jobs) or done["folds"] != len(jobs):
            raise ValueError("Completion and fold inventory disagree")
        print(done, flush=True)
        return
    write_json(ROOT / "progress.json", dict(status="RUNNING", folds=len(existing), total=len(jobs)))
    todo = [job for job in jobs if job not in existing]
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=initialize,
                                 initargs=(args.inputs, ROOT, config, args.threads, args.cuda)) as pool:
            for future in as_completed([pool.submit(fold, job) for job in todo]):
                job, result = future.result()
                existing[job] = result
                if len(existing) % len(SUBJECTS) == 0:
                    summarize(names, seeds, existing)
                write_json(ROOT / "progress.json",
                           dict(status="RUNNING", folds=len(existing), total=len(jobs), last=list(job)))
    ranking = summarize(names, seeds, existing, final=True)
    nested_selection(names, seeds, existing)
    write_csv("heldout_predictions", [r for job in jobs for r in existing[job]["predictions"]])
    demos = list(dict.fromkeys(["a3", "no_crop", *(r["model"] for r in ranking[:3])]))
    demos = [] if args.smoke else [refit_demo(name, seeds, existing) for name in demos]
    done = dict(status="COMPLETE", smoke=args.smoke, configurations=len(names), seeds=list(seeds),
                folds=len(existing), total=len(jobs), heldout_predictions=len(DATA["labels"]) * len(names) * len(seeds),
                fold_checkpoints=len(existing), demo_checkpoints=demos)
    write_json(completion, done)
    write_json(ROOT / "progress.json", done)
    print(done, flush=True)


if __name__ == "__main__":
    main()
