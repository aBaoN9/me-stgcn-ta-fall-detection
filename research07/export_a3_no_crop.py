"""Refit the selected A3 recipe on all clips for demo use only."""

import argparse
import csv
import math
from pathlib import Path
from statistics import median

import numpy as np
import torch

from research07.features import CHANNELS, FEATURE_VERSION, load_inputs, sha256
from research07.run_a3_sweep import factories
from research07.training import default_config, fit_model, write_json


INPUT_HASHES = {
    "pose": "598638f33066c4b6487dbaa1ccbfcc98a96143f8deae94354278f635324633b4",
    "features": "4a255c925adbcfb8364eb413dd492c72d2a0cfcdd5074082f470b0aa836e2848",
    "manifest": "5c41ac710d580a648d6768c5d7ceb2a5b95767f23069519ed5b98737e59417f2",
    "folds": "774f0ac28b8342e9c8080af075fcda8227ac6a036124514f6c09f0a375b4fbba",
}
SEEDS = (42, 142, 242)
SUBJECTS = (1, 2, 3, 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--epoch-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()

    with args.epoch_log.open(newline="", encoding="utf-8") as stream:
        epoch_rows = list(csv.DictReader(stream))
    pairs = {(int(row["seed"]), int(row["subject"])) for row in epoch_rows}
    epochs = [int(row["epochs"]) for row in epoch_rows]
    if len(epochs) != 12 or pairs != {(s, p) for s in SEEDS for p in SUBJECTS} or not all(
        1 <= count <= 15 for count in epochs
    ):
        raise ValueError("Expected twelve valid no_crop fold epoch records")
    fixed_epochs = math.floor(median(epochs) + 0.5)
    seed = SEEDS[0]
    threshold = 0.5
    config = default_config("full")
    config.update(max_epochs=15, mode="demo_refit", seeds=[seed], variants=["no_crop"],
                  epoch_selection="rounded median of 12 no_crop sweep refit epochs",
                  protocol="demo-only fixed-epoch refit on all 160 clips")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    data = load_inputs(args.inputs)
    hashes = {key: info["sha256"] for key, info in data["provenance"].items()}
    if hashes != INPUT_HASHES or np.bincount(data["labels"], minlength=2).tolist() != [81, 79]:
        raise ValueError("Input bytes or label counts differ from the Kaggle sweep")

    checkpoint = args.output / "a3_no_crop_demo.pt"
    report = args.output / "demo_refit.json"
    if checkpoint.exists() or report.exists():
        raise FileExistsError("Use a fresh output directory for another refit")
    variant, make_model, make_loader = factories("no_crop")
    indices = np.arange(len(data["labels"]))
    print(f"Training no_crop on {len(indices)} clips for {fixed_epochs} epochs ({device})", flush=True)
    model, _, history = fit_model(data, indices, None, variant, config, seed, device, fixed_epochs,
                                 model_factory=make_model, loader_factory=make_loader)
    if len(history) != fixed_epochs or any(not math.isfinite(row["train_weighted_loss"]) for row in history):
        raise ValueError("Incomplete or nonfinite training history")
    model.cpu().eval()
    metadata = dict(
        purpose="demo_only_all_subject_refit", candidate="no_crop", model_class="SkeletonModel",
        variant=variant, feature_version=FEATURE_VERSION, input_shape=[8, 32, 33],
        input_channels=CHANNELS, class_names=["ADL", "Fall"], threshold=threshold,
        seed=seed, epochs=fixed_epochs, config=config, train_indices=indices.tolist(), test_indices=[],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".pending")
    torch.save({**metadata, "model_state_dict": model.state_dict()}, temporary)
    saved = torch.load(temporary, map_location="cpu", weights_only=True)
    restored = make_model(variant["channels"], variant["attention"], config["dropout"]).eval()
    restored.load_state_dict(saved["model_state_dict"], strict=True)
    batch, _ = next(iter(make_loader(data, indices, variant, config, False, seed)))
    with torch.inference_mode():
        logits, attention = restored(batch)
        expected_logits, expected_attention = model(batch)
        torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
        torch.testing.assert_close(attention, expected_attention, rtol=0, atol=0)
        if logits.shape != (len(batch), 2) or not torch.isfinite(logits).all():
            raise ValueError("Invalid predictions after checkpoint reload")
    temporary.replace(checkpoint)
    write_json(report, {
        **metadata, "training_clips": len(indices), "subjects": list(SUBJECTS),
        "device": str(device), "torch": str(torch.__version__), "verified_input_sha256": hashes,
        "epoch_log_sha256": sha256(args.epoch_log), "epoch_log_median": median(epochs),
        "checkpoint_sha256": sha256(checkpoint), "training_history": history,
        "cpu_reload_smoke": {"clips": len(batch), "logits_shape": list(logits.shape), "status": "PASS"},
    })
    print(f"PASS: {checkpoint} ({len(batch)} clips verified after CPU reload)", flush=True)


if __name__ == "__main__":
    main()
