import csv
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re
from statistics import mean, stdev

from sklearn.metrics import roc_auc_score

from training_inputs import prepare_inputs


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/final"
MODELS = ("motion_svm", "stgcn", "no_crop", "a3", "velocity_central")
SEEDS = {42, 142, 242, 342, 442}
EXPECTED_AUC = (93.82, 90.27, 96.66, 96.56, 97.51)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check():
    prepare_inputs(ROOT / "data/gmdcsa24")
    for name in MODELS:
        prefix = ROOT / "models/full_clip" / name
        metadata = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        ckpt = prefix.with_suffix(".joblib" if name == "motion_svm" else ".pt")
        assert sha(ckpt) == metadata["checkpoint_sha256"], ckpt
    protocol = json.loads((RESULTS / "extended_protocol.json").read_text(encoding="utf-8"))
    for name, digest in protocol["code_sha256"].items():
        assert sha(ROOT / "research07" / name) == digest, name
    rows = read_csv(RESULTS / "primary_predictions.csv") + read_csv(RESULTS / "velocity_predictions.csv")
    manifest = {
        row["video_id"]: (int(row["label_id"]), int(row["subject"]))
        for row in read_csv(ROOT / "data/gmdcsa24/gmdcsa24_pose_manifest.csv")
    }
    grouped = defaultdict(list)
    for row in rows:
        model = row["model"]
        label, group = int(row["label"]), int(row["subject"])
        score, pred = float(row["score"]), int(row["prediction"])
        video = row["video_id"]
        assert (label, group) == manifest[video], row
        assert pred == (score >= (0 if model == "motion_svm" else 0.5)), row
        grouped[(model, int(row["seed"]))].append((video, label, group, score, pred))
    assert set(grouped) == {(model, seed) for model in MODELS for seed in SEEDS}
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for model, expected_auc in zip(MODELS, EXPECTED_AUC, strict=True):
        values = []
        for seed in sorted(SEEDS):
            items = grouped[(model, seed)]
            assert len(items) == len(manifest) == 160 and {r[0] for r in items} == manifest.keys()
            tp = sum(y == 1 and pred == 1 for _, y, _, _, pred in items)
            tn = sum(y == 0 and pred == 0 for _, y, _, _, pred in items)
            recall, specificity = tp / 79, tn / 81
            aucs = []
            for group in (1, 2, 3, 4):
                score_labels = [(y, score) for _, y, g, score, _ in items if g == group]
                ys, scores = zip(*score_labels)
                aucs.append(roc_auc_score(ys, scores))
            values.append(((tp + tn) / 160, (recall + specificity) / 2, recall,
                           2 * tp / (2 * tp + 160 - tp - tn), mean(aucs)))
        stats = [(mean(v) * 100, stdev(v) * 100) for v in zip(*values)]
        marker = {"motion_svm": "Motion-SVM", "stgcn": "Vanilla ST-GCN"}.get(model, f"`{model}`")
        line, = (line for line in readme.splitlines() if line.startswith("| ") and marker in line)
        reported = [float(n.replace(",", ".")) for n in re.findall(r"\d+,\d{2}", line)]
        computed = [number for pair in stats[:4] for number in pair]
        assert len(reported) == len(computed) and all(
            abs(a - b) <= 0.00500001 for a, b in zip(reported, computed)
        ), (model, reported, computed)
        assert round(stats[-1][0], 2) == expected_auc, (model, stats[-1])
        print(f"{model}: BA={stats[1][0]:.2f}, ROC-AUC={stats[-1][0]:.2f}")
    for folder in (ROOT, *(ROOT / part for part in ("data", "docs", "models", "notebooks",
                                                    "research07", "results", "scripts", "training"))):
        files = folder.glob("*.md") if folder == ROOT else folder.rglob("*.md")
        for path in files:
            for link in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
                if not link.startswith(("https:", "http:", "#")):
                    assert (path.parent / link.partition("#")[0]).exists(), (path, link)
    print("PASS: data, checkpoints, source hashes, 4000 held-out predictions and document links")


if __name__ == "__main__":
    check()
