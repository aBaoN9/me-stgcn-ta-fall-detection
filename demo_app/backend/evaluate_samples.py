"""Evaluate every external sample with the frozen demo pipeline."""

from hashlib import file_digest
import json

import torch

from .catalog import ROOT, SAMPLES, catalog
from .pipeline import MODEL_ROOT, MODELS, analyze, checkpoint, pose_asset


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    torch.set_num_threads(2)
    for name in MODELS:
        checkpoint(name)
    clips = []
    for item in catalog(available_only=False):
        if not item.get("external"):
            continue
        path = SAMPLES / item["file"]
        report = analyze(path, "all")
        results = {row["model"]: row for row in report["results"]}
        clips.append({
            **{k: item[k] for k in ("id", "label", "kind", "dataset", "group")},
            "sha256": digest(path),
            "quality": report["quality"],
            "status": report["status"],
            "results": results,
        })
        print(item["id"], report["quality"]["sampled_frames_with_direct_pose"],
              "/".join(results.get(name, {}).get("label", "insufficient_pose") for name in MODELS), flush=True)
    output = ROOT / "experiments" / "external_evaluation.json"
    output.write_text(json.dumps({
        "models": list(MODELS), "clips": clips, "pose_sha256": digest(pose_asset()),
        "checkpoint_sha256": {
            name: digest(MODEL_ROOT / "models/full_clip" / f"{name}.{'joblib' if name == 'motion_svm' else 'pt'}")
            for name in MODELS
        },
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
