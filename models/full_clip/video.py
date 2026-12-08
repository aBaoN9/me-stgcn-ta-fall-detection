"""Extract one pose track and classify the whole clip (no UI or server)."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from models.full_clip.inference import MODELS, classify, load_model


POSE_SHA256 = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"


def sample_track(raw, fps):
    detected = np.isfinite(raw).all(axis=(1, 2))
    frame_count = len(raw)
    indices = np.rint(np.linspace(0, frame_count - 1, 32)).astype(int)
    direct = detected[indices]
    quality = {"frames": frame_count, "pose_coverage": float(detected.mean()),
               "sampled_frames_with_direct_pose": int(direct.sum())}
    if detected.mean() < 0.5 or direct.sum() < 16:
        return quality, None
    pos = np.arange(frame_count)
    valid = pos[detected]
    columns = raw.reshape(frame_count, -1)
    filled = np.stack([np.interp(pos, valid, col[detected]) for col in columns.T], axis=1)
    pose = filled.reshape(raw.shape)[indices].astype(np.float32)
    return quality, (pose, direct, frame_count / fps)


def extract(video, task_path, urfd_rgb=False):
    import cv2
    import mediapipe as mp

    with task_path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != POSE_SHA256:
            raise ValueError("Unexpected MediaPipe task SHA-256; use the documented Full v1 asset")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(task_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.35, min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot decode video or read nominal FPS: {video}")
        poses, previous = [], -1
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if urfd_rgb:
                    height, width = frame.shape[:2]
                    if width < 2 * height or width % 2:
                        raise ValueError("Expected side-by-side URFD depth and RGB video")
                    frame = frame[:, width // 2:]
                timestamp = max(previous + 1, round(len(poses) * 1000 / fps))
                previous = timestamp
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = detector.detect_for_video(image, timestamp)
                pose = np.full((33, 4), np.nan, dtype=np.float32)
                if result.pose_landmarks:
                    values = np.array([(p.x, p.y, p.z, p.visibility)
                                       for p in result.pose_landmarks[0]], dtype=np.float32)
                    if values.shape == (33, 4) and np.isfinite(values).all():
                        pose = values
                poses.append(pose)
    finally:
        capture.release()
    if len(poses) < 2:
        raise ValueError("Need at least two decoded frames")
    return sample_track(np.stack(poses), fps)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--pose-model", required=True, type=Path)
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--urfd-rgb", action="store_true", help="Use only the right RGB half of URFD montage")
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = perf_counter()
    quality, model_input = extract(args.video, args.pose_model, args.urfd_rgb)
    names = MODELS if args.model == "all" else (args.model,)
    result = {
        **quality,
        "status": "ok" if model_input is not None else "insufficient_pose",
        "results": {name: classify(load_model(name), *model_input) for name in names}
        if model_input is not None else {},
        "elapsed_seconds": perf_counter() - start,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
