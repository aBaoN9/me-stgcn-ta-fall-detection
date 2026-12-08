"""Load the five published full-clip checkpoints and their matched features."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from training.component_ablation.features import make_features_v2, svm_features
from training.component_ablation.models import SkeletonModel


HERE = Path(__file__).resolve().parent
NEURAL = {"stgcn": (3, False), "no_crop": (8, True), "a3": (8, True), "velocity_central": (8, True)}
MODELS = ("motion_svm", *NEURAL)


@dataclass(frozen=True)
class FullClipModel:
    name: str
    estimator: Any


def load_model(name):
    if name not in MODELS:
        raise ValueError(f"Unknown checkpoint: {name}")
    svm = name == "motion_svm"
    path = HERE / (name + (".joblib" if svm else ".pt"))
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if sha256(path.read_bytes()).hexdigest() != metadata["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {name}")
    if svm:
        estimator = joblib.load(path)["estimator"]
    else:
        channels, attention = NEURAL[name]
        estimator = SkeletonModel(channels, attention, 0.3).eval()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        estimator.load_state_dict(checkpoint["model_state_dict"])
    return FullClipModel(name, estimator)


def classify(model, pose, detected, duration_seconds):
    if model.name == "motion_svm":
        vector = svm_features(pose, detected, duration_seconds)
        score = float(model.estimator.decision_function(vector[None])[0])
        threshold, score_type = 0.0, "margin"
    else:
        features = make_features_v2(pose, detected, duration_seconds)
        if model.name == "velocity_central":
            dt = max(float(duration_seconds) / 31, 1e-6)
            features[3:5] = np.gradient(features[:2], dt, axis=1)
        channels, _ = NEURAL[model.name]
        with torch.inference_mode():
            logits, _ = model.estimator(torch.from_numpy(features[None, :channels]))
            score = float(logits.softmax(dim=1)[0, 1])
        threshold, score_type = 0.5, "softmax"
    if not np.isfinite(score):
        raise ValueError("Nonfinite score")
    return {"label": "Fall" if score >= threshold else "ADL", "score": score,
            "score_type": score_type, "threshold": threshold}


if __name__ == "__main__":
    from training.component_ablation.features import load_inputs

    torch.set_num_threads(1)
    data = load_inputs(HERE.parents[1] / "data/gmdcsa24")
    args = data["poses"][0], data["masks"][0], data["durations"][0]
    for name in MODELS:
        print(name, classify(load_model(name), *args))
