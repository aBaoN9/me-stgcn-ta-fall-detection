from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
import sys
from time import perf_counter

import cv2
import mediapipe as mp
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "model_release" if (ROOT / "model_release/models/full_clip").is_dir() else ROOT.parent
sys.path.insert(0, str(MODEL_ROOT))

from models.full_clip.inference import MODELS, classify, load_model
from models.full_clip.video import POSE_SHA256, sample_track
from training.component_ablation.features import make_features_v2
from training.component_ablation.models import EDGES

MAX_SECONDS = 60
MAX_FRAMES = 3600


class VideoError(ValueError):
    pass


@lru_cache(maxsize=1)
def pose_asset():
    path = ROOT / "model_release" / "pose_landmarker_full.task"
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != POSE_SHA256:
            raise RuntimeError("MediaPipe asset checksum mismatch")
    return path


@lru_cache(maxsize=len(MODELS))
def checkpoint(name):
    return load_model(name)


def decode_track(path):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(pose_asset())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=.35, min_pose_presence_confidence=.35,
        min_tracking_confidence=.35,
    )
    capture = cv2.VideoCapture(str(path))
    track, times, previous = [], [], -1
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or not 1 <= fps <= 60.01 or min(width, height) <= 0:
            raise VideoError("Không đọc được video. Hãy thử MP4 (H.264) với 1–60 FPS.")
        if expected / fps > MAX_SECONDS + 1 / fps or width * height > 1920 * 1080:
            raise VideoError("Video vượt giới hạn 60 giây hoặc độ phân giải Full HD.")
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if len(track) >= MAX_FRAMES or (len(track) + 1) / fps > MAX_SECONDS + 1e-6:
                    raise VideoError("Video vượt giới hạn 60 giây.")
                nominal = len(track) / fps
                pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if np.isfinite(pts) and (not times or pts > times[-1]):
                    if abs(pts - nominal) > 1.5 / fps:
                        raise VideoError("Dòng thời gian không đều. Hãy dùng MP4 với FPS cố định.")
                else:
                    pts = nominal
                times.append(pts)
                previous = max(previous + 1, round(nominal * 1000))
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = detector.detect_for_video(image, previous)
                pose = np.full((33, 4), np.nan, dtype=np.float32)
                if result.pose_landmarks:
                    values = np.asarray([(p.x, p.y, p.z, p.visibility)
                                         for p in result.pose_landmarks[0]], dtype=np.float32)
                    if values.shape == pose.shape and np.isfinite(values).all():
                        pose[:] = values
                track.append(pose)
    finally:
        capture.release()
    if len(track) < 2 or (expected > 0 and abs(expected - len(track)) > 2):
        raise VideoError("Video không đủ khung hình hoặc chưa được tải đầy đủ.")
    return np.stack(track), np.asarray(times), fps


def overlay_frames(raw, times):
    detected = np.isfinite(raw).all(axis=(1, 2))
    found = np.flatnonzero(detected)
    frames = []
    for i, timestamp in enumerate(times):
        points, kind = None, "missing"
        if detected[i]:
            points, kind = raw[i], "direct"
        elif len(found) and found[0] < i < found[-1]:
            right = np.searchsorted(found, i)
            a, b = found[right - 1], found[right]
            weight = (i - a) / (b - a)
            points, kind = (1 - weight) * raw[a] + weight * raw[b], "interpolated"
        frames.append({"t": round(float(timestamp), 5), "kind": kind,
                       "points": points[:, :2].round(5).tolist() if points is not None else None})
    return frames


def model_trace(model_input, frames):
    pose, mask, duration = model_input
    features = make_features_v2(pose, mask, duration)
    shoulder = pose[:, [11, 12], :2].mean(axis=1)
    hip = pose[:, [23, 24], :2].mean(axis=1)
    lengths = np.linalg.norm(shoulder - hip, axis=1)
    usable = lengths[lengths > 1e-3]
    scale = max(float(np.median(usable)) if len(usable) else 1.0, 1e-3)
    dt = max(float(duration) / 31, 1e-6)
    relative = features[:2].transpose(1, 2, 0)
    central = np.gradient(relative, dt, axis=0)
    backward = features[3:5].transpose(1, 2, 0)
    indices = np.rint(np.linspace(0, len(frames) - 1, 32)).astype(int)
    samples = []
    for i, frame_i in enumerate(indices):
        frame = frames[frame_i]
        samples.append({
            "index": i, "frame": int(frame_i), "t": frame["t"],
            "kind": "edge" if frame["kind"] == "missing" else frame["kind"],
            "angle": float(features[5, i, 0]), "hipDelta": features[6:8, i, 0].tolist(),
            "shoulder": shoulder[i].tolist(), "hip": hip[i].tolist(),
            "landmarks": pose[i, :, :2].tolist(), "relative": relative[i].tolist(),
            "backward": backward[i].tolist(), "central": central[i].tolist(),
        })
    return {"samples": samples, "scale": scale, "dt": dt}


def analyze(path, selection):
    start = perf_counter()
    raw, times, fps = decode_track(path)
    quality, inputs = sample_track(raw, fps)
    frames = overlay_frames(raw, times)
    names = MODELS if selection == "all" else (selection,)
    results = ([{"model": name, **classify(checkpoint(name), *inputs)} for name in names]
               if inputs is not None else [])
    return {"status": "ok" if inputs is not None else "insufficient_pose",
            "selection": selection, "quality": quality, "duration": len(raw) / fps,
            "elapsed": perf_counter() - start, "frames": frames, "edges": EDGES,
            "trace": model_trace(inputs, frames) if inputs is not None else None,
            "results": results}
