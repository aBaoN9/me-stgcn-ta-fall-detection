"""Compare the four primary recipes and export fold and demo models."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch

from research07.export_a3_no_crop import INPUT_HASHES
from research07.features import FEATURE_VERSION, load_inputs, sha256, svm_features
from research07.run_a3_sweep import factories, train_fold
from research07.training import default_config, fit_model, metrics, write_json


MODELS = ("motion_svm", "stgcn", "a3", "no_crop")
SEEDS = (42, 142, 242, 342, 442)
SUBJECTS = (1, 2, 3, 4)
SVM_GRID = [(c, gamma) for c in (0.1, 1, 10) for gamma in ("scale", 0.01)]
DATA = SETTINGS = ROOT = DEVICE = VALUES = None


def init_worker(inputs, output, settings, threads, use_cuda):
    global DATA, SETTINGS, ROOT, DEVICE, VALUES
    DATA = load_inputs(inputs)
    SETTINGS, ROOT = settings, output
    actual = {key: meta["sha256"] for key, meta in DATA["provenance"].items()}
    if actual != INPUT_HASHES or np.bincount(DATA["labels"]).tolist() != [81, 79]:
        raise ValueError("Unexpected GMDCSA-24 inputs")
    torch.set_num_threads(threads)
    if use_cuda:
        from multiprocessing import current_process
        device_index = (current_process()._identity[-1] - 1) % torch.cuda.device_count()
        torch.cuda.set_device(device_index)
        DEVICE = torch.device("cuda", device_index)
    else:
        DEVICE = torch.device("cpu")
    VALUES = np.stack([svm_features(*row) for row in zip(DATA["poses"], DATA["masks"], DATA["durations"])])


def select_svm(train, seed):
    groups = DATA["subjects"][train]
    candidates = []
    for c, gamma in SVM_GRID:
        labels, predictions = [], []
        for inner in np.unique(groups):
            fit, val = train[groups != inner], train[groups == inner]
            estimator = make_pipeline(StandardScaler(), SVC(
                C=c, gamma=gamma, class_weight="balanced", random_state=seed))
            estimator.fit(VALUES[fit], DATA["labels"][fit])
            labels.extend(DATA["labels"][val])
            predictions.extend(estimator.decision_function(VALUES[val]) >= 0)
        score = metrics(labels, predictions)["balanced_accuracy"]
        candidates.append({"C": c, "gamma": gamma, "balanced_accuracy": score})
    choice = max(candidates, key=lambda row: row["balanced_accuracy"])
    estimator = make_pipeline(StandardScaler(), SVC(
        C=choice["C"], gamma=choice["gamma"], class_weight="balanced", random_state=seed))
    estimator.fit(VALUES[train], DATA["labels"][train])
    return estimator, candidates, choice


def save_svm(path, estimator, sample, metadata):
    pending = path.with_suffix(".pending")
    joblib.dump({"estimator": estimator, **metadata}, pending, compress=3)
    restored = joblib.load(pending)["estimator"]
    np.testing.assert_array_equal(restored.decision_function(sample), estimator.decision_function(sample))
    pending.replace(path)
    return sha256(path)


def save_neural(path, name, seed, model, variant, config, train, test, epoch):
    pending = path.with_suffix(".pending")
    state = {key: item.detach().cpu() for key, item in model.state_dict().items()}
    checkpoint = dict(model_state_dict=state, variant=variant, config=config, epochs=epoch,
                      feature_version=FEATURE_VERSION, train_indices=train.tolist(),
                      test_indices=test.tolist(), candidate=name, seed=seed,
                      class_names=["ADL", "Fall"], threshold=0.5,
                      input_shape=[variant["channels"], 32, 33],
                      purpose="outer_fold" if len(test) else "demo_all_subjects")
    torch.save(checkpoint, pending)
    _, constructor, loader = factories(name)
    sample, _ = next(iter(loader(DATA, test[:2] if len(test) else train[:2], variant, config, False, seed)))
    restored = constructor(variant["channels"], variant["attention"], config["dropout"]).eval()
    restored.load_state_dict(torch.load(pending, weights_only=True, map_location="cpu")["model_state_dict"])
    model.cpu().eval()
    with torch.inference_mode():
        logits = restored(sample)[0]
        torch.testing.assert_close(logits, model(sample)[0], atol=0, rtol=0)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite output during CPU checkpoint reload")
    pending.replace(path)
    return sha256(path)


def fold_paths(root, name, seed, subject):
    stem = root / "folds" / f"{name}-{seed}-S{subject}"
    return stem.with_suffix(".json"), stem.with_suffix(".joblib" if name == "motion_svm" else ".pt")


def run_fold(task):
    name, seed, subject = task
    report, model_path = fold_paths(ROOT, *task)
    if report.exists():
        if sha256(model_path) != json.loads(report.read_text(encoding="utf-8"))["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint mismatch: {model_path}")
        return
    if name != "motion_svm":
        train_fold(DATA, SETTINGS, name, seed, subject, DEVICE, report,
                   save_model=partial(save_neural, model_path, name, seed))
        return

    start = time.monotonic()
    train = np.flatnonzero(DATA["subjects"] != subject)
    test = np.flatnonzero(DATA["subjects"] == subject)
    estimator, search, choice = select_svm(train, seed)
    scores = estimator.decision_function(VALUES[test])
    digest = save_svm(model_path, estimator, VALUES[test], dict(
        candidate=name, seed=seed, train_indices=train.tolist(), test_indices=test.tolist(),
        threshold=0.0, score_type="margin", feature_version=FEATURE_VERSION, purpose="outer_fold"))
    predictions = [dict(model=name, seed=seed, subject=subject, video_id=str(DATA["video_ids"][i]),
                        label=int(DATA["labels"][i]), score=float(score), prediction=int(score >= 0))
                   for i, score in zip(test, scores, strict=True)]
    write_json(report, dict(predictions=predictions, search=search, selection=choice,
                            checkpoint_sha256=digest, seconds=time.monotonic() - start))
    print(f"DONE {name} seed={seed} subject={subject} (deterministic SVC)", flush=True)


def run_demo(name):
    seed = SEEDS[0]
    folder = ROOT / "demo"
    path = folder / (f"{name}.joblib" if name == "motion_svm" else f"{name}.pt")
    report = folder / f"{name}.json"
    if report.exists():
        if sha256(path) != json.loads(report.read_text(encoding="utf-8"))["checkpoint_sha256"]:
            raise ValueError(f"Demo checkpoint mismatch: {path}")
        return
    train = np.arange(len(DATA["labels"]))
    test = np.array([], dtype=int)
    metadata = dict(candidate=name, seed=seed, purpose="demo_all_subjects", training_clips=len(train))
    if name == "motion_svm":
        estimator, search, choice = select_svm(train, seed)
        metadata.update(search=search, selection=choice, threshold=0.0, score_type="margin",
                        train_indices=train.tolist(), test_indices=[], feature_version=FEATURE_VERSION)
        digest = save_svm(path, estimator, VALUES[:4], metadata)
    else:
        counts = [json.loads(fold_paths(ROOT, name, s, p)[0].read_text(encoding="utf-8"))["refit_epochs"]
                  for s in SEEDS for p in SUBJECTS]
        epochs = int(np.floor(np.median(counts) + 0.5))
        variant, constructor, loader = factories(name)
        model, _, history = fit_model(DATA, train, None, variant, SETTINGS, seed, DEVICE, epochs,
                                     model_factory=constructor, loader_factory=loader)
        digest = save_neural(path, name, seed, model, variant, SETTINGS, train, test, epochs)
        metadata.update(epochs=epochs, fold_refit_epochs=counts, training_history=history, threshold=0.5)
    write_json(report, dict(metadata, checkpoint_sha256=digest, reload="PASS"))
    print(f"DEMO {name} saved, reload PASS", flush=True)


def summarize(output, tasks):
    fold_rows, prediction_rows = [], []
    expected = {str(key): (int(label), int(subject)) for key, label, subject in
                zip(DATA["video_ids"], DATA["labels"], DATA["subjects"], strict=True)}
    for name, seed, subject in tasks:
        report, checkpoint = fold_paths(output, name, seed, subject)
        record = json.loads(report.read_text(encoding="utf-8"))
        if sha256(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError(f"Failed checkpoint audit: {checkpoint}")
        rows = record["predictions"]
        actual = {r["video_id"]: (r["label"], r["subject"]) for r in rows}
        wanted = {key: value for key, value in expected.items() if value[1] == subject}
        if len(rows) != len(wanted) or actual != wanted or any(
            r["model"] != name or r["seed"] != seed for r in rows
        ):
            raise ValueError(f"Fold prediction coverage failed: {report}")
        prediction_rows.extend(rows)
        fold_rows.append(dict(model=name, seed=seed, subject=subject, epochs=record.get("refit_epochs"),
                              **metrics([r["label"] for r in rows], [r["prediction"] for r in rows])))
    predictions = pd.DataFrame(prediction_rows)
    pooled = pd.DataFrame([dict(model=name, seed=seed, **metrics(group.label, group.prediction))
                           for (name, seed), group in predictions.groupby(["model", "seed"], sort=False)])
    columns = ["accuracy", "balanced_accuracy", "precision", "sensitivity", "specificity",
               "f1", "fn", "fp"]
    summary = pooled.groupby("model")[columns].agg(["mean", "std"]).reindex(MODELS)
    summary.columns = ["_".join(col) for col in summary.columns]
    paired = (pooled[pooled.model == "no_crop"].set_index("seed")[columns]
              - pooled[pooled.model == "a3"].set_index("seed")[columns])
    predictions.to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output / "by_fold.csv", index=False)
    pooled.to_csv(output / "pooled_by_seed.csv", index=False)
    summary.dropna(how="all").to_csv(output / "mean_std.csv")
    if not paired.dropna().empty:
        paired.to_csv(output / "paired_no_crop_minus_a3.csv")
    return len(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.threads) < 1 or (args.cuda and args.workers > torch.cuda.device_count()):
        parser.error("Require positive workers/threads and no more than one worker per GPU")
    seeds, subjects = ((42,), (1,)) if args.smoke else (SEEDS, SUBJECTS)
    config = default_config("full")
    config.update(max_epochs=1 if args.smoke else 50, seeds=list(seeds), variants=list(MODELS))
    code = {name: sha256(Path(__file__).with_name(name)) for name in (
        "run_primary_comparison.py", "run_a3_sweep.py", "a3_candidates.py", "models.py",
        "features.py", "training.py", "export_a3_no_crop.py")}
    protocol = dict(config=config, subjects=list(subjects), data_sha256=INPUT_HASHES, code_sha256=code,
                    torch=str(torch.__version__), numpy=np.__version__, sklearn=sklearn.__version__,
                    device="cuda" if args.cuda else "cpu", threads=args.threads, smoke=args.smoke,
                    thresholds=dict(motion_svm_margin=0.0, neural_probability=0.5),
                    svm_grid=[list(item) for item in SVM_GRID])
    for folder in ("folds", "demo"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    lock = args.output / "protocol.json"
    if lock.exists() and json.loads(lock.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Run protocol changed; use a new output directory")
    write_json(lock, protocol)
    tasks = [(name, seed, subject) for seed in seeds for subject in subjects for name in MODELS]
    print(f"LAUNCH {len(tasks)} folds, {args.workers} workers, device={protocol['device']}", flush=True)
    worker_args = (args.inputs, args.output, config, args.threads, args.cuda)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=worker_args) as pool:
        for future in as_completed([pool.submit(run_fold, task) for task in tasks]):
            future.result()
        if not args.smoke:
            for future in as_completed([pool.submit(run_demo, name) for name in MODELS]):
                future.result()
    init_worker(args.inputs, args.output, config, args.threads, False)
    count = summarize(args.output, tasks)
    write_json(args.output / "completion.json", dict(status="SMOKE_PASS" if args.smoke else "COMPLETE",
                                                    folds=len(tasks), predictions=count,
                                                    demo_models=0 if args.smoke else len(MODELS)))
    print(f"FINISHED: {len(tasks)} checkpoints, {count} held-out predictions", flush=True)


if __name__ == "__main__":
    main()
