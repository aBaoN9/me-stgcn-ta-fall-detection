"""Controlled candidates for the extended A3 experiment."""

from functools import partial

import numpy as np
import torch
from torch import nn

from research07.a3_candidates import describe_pose
from research07.features import augment_pose
from research07.models import PoseDataset, SkeletonModel, make_loader
from research07.run_a3_sweep import factories as reference_factories
from research07.training import VARIANTS


CANDIDATES = {
    "a3": "Reference: original A3 with temporal crop.",
    "no_crop": "Reference: original A3 without temporal crop.",
    "crop_matched_off": "Matched control: independent augmentation streams, no crop.",
    "crop_matched_on": "Matched crop: original random 26-32 frame crop, probability 0.5.",
    "crop_mild": "Restrict crop to 29-32 frames.",
    "crop_rare": "Reduce random crop probability to 0.25.",
    "crop_center": "Use centered rather than randomly positioned crops.",
    "crop_motion": "Constrain the crop to retain the strongest reliable motion segment.",
    "time_warp": "Warp sampling density while preserving both endpoints and physical clip length.",
    "rate_jitter": "Jitter clip duration by 0.85-1.15x to vary implied motion rate.",
    "no_flip": "Disable horizontal flip.",
    "no_pose_noise": "Disable coordinate noise.",
    "no_joint_dropout": "Disable joint dropout.",
    "frame_dropout": "Simulate short pose gaps while interpolating their coordinates.",
    "camera_rotation": "Rotate the image-plane pose by up to six degrees.",
    "torso_norm_hip": "Normalize hip displacement by clip torso length.",
    "velocity_central": "Use central differences instead of first-order backward differences.",
    "velocity_robust": "Suppress joint-velocity spikes beyond the per-clip robust bound.",
    "velocity_acceleration": "Add confidence-gated, bounded joint acceleration.",
    "body_extent": "Add body height and width, normalized by torso length.",
    "global_vertical": "Add torso-normalized hip vertical speed and downward acceleration.",
    "blend_mean_attention": "Blend learned attention with uniform temporal pooling.",
    "motion_joint_pool": "Blend joint mean with joint max before temporal attention.",
    "late_temporal_dilation": "Dilate the last two temporal blocks without changing parameter count.",
    "dropout_low": "Reduce model dropout from 0.30 to 0.15.",
    "dropout_high": "Increase model dropout from 0.30 to 0.45.",
    "weight_decay_high": "Increase AdamW weight decay from 1e-4 to 1e-3.",
}

CROP = {"crop_matched_off", "crop_matched_on", "crop_mild", "crop_rare", "crop_center", "crop_motion"}
FEATURE = {"torso_norm_hip", "velocity_central", "velocity_robust",
           "velocity_acceleration", "body_extent", "global_vertical"}
EXTRA_CHANNELS = {"velocity_acceleration", "body_extent", "global_vertical"}
ARCH = {"blend_mean_attention", "motion_joint_pool", "late_temporal_dilation"}
OVERRIDES = {"dropout_low": {"dropout": 0.15}, "dropout_high": {"dropout": 0.45},
             "weight_decay_high": {"weight_decay": 1e-3}}


def resample(pose, mask, positions):
    lower, upper = np.floor(positions).astype(int), np.ceil(positions).astype(int)
    fraction = (positions - lower).astype(np.float32)[:, None, None]
    return pose[lower] * (1 - fraction) + pose[upper] * fraction, mask[lower] & mask[upper]


def motion_anchor(pose, mask):
    reliable = mask[:-1] & mask[1:]
    hips = pose[:, [23, 24], :2].mean(1)
    shoulders = pose[:, [11, 12], :2].mean(1)
    torso = shoulders - hips
    length = max(float(np.median(np.linalg.norm(torso, axis=1))), 0.02)
    signal = (np.linalg.norm(np.diff(hips, axis=0), axis=-1)
              + 0.5 * np.linalg.norm(np.diff(torso, axis=0), axis=-1)) / length
    if not reliable.any() or np.max(signal[reliable]) <= 1e-6:
        return 16
    signal = np.convolve(signal * reliable, np.ones(5), mode="same")
    return int(np.argmax(signal)) + 1


def matched_crop(name, pose, mask, duration, rng):
    prob = 0.25 if name == "crop_rare" else 0.5
    if name == "crop_matched_off" or rng.random() >= prob:
        return pose, mask, duration
    length = int(rng.integers(29 if name == "crop_mild" else 26, 33))
    if name == "crop_center":
        start = (32 - length) // 2
    elif name == "crop_motion":
        anchor = motion_anchor(pose, mask)
        starts = [i for i in range(33 - length) if anchor >= i + 4 and anchor <= i + length - 5]
        start = int(rng.choice(starts)) if starts else int(np.clip(anchor - length // 2, 0, 32 - length))
    else:
        start = int(rng.integers(0, 33 - length))
    pose, mask = resample(pose, mask, np.linspace(start, start + length - 1, 32))
    return pose, mask, duration * (length - 1) / 31


def augment_extra(name, pose, mask, duration, rng):
    if name == "time_warp" and rng.random() < 0.5:
        phase = np.linspace(0, 1, 32)
        positions = np.clip((phase + rng.uniform(-0.18, 0.18) * np.sin(phase * np.pi)) * 31, 0, 31)
        pose, mask = resample(pose, mask, positions)
    elif name == "rate_jitter" and rng.random() < 0.5:
        duration *= float(rng.uniform(0.85, 1.15))
    elif name == "frame_dropout" and rng.random() < 0.25:
        start, width = int(rng.integers(1, 29)), int(rng.integers(1, 4))
        end = start + width
        fraction = (np.arange(1, width + 1, dtype=np.float32) / (width + 1))[:, None, None]
        pose[start:end] = pose[start - 1] * (1 - fraction) + pose[end] * fraction
        mask[start:end] = False
    elif name == "camera_rotation" and rng.random() < 0.35:
        angle = np.deg2rad(rng.uniform(-6, 6))
        c, s = np.cos(angle), np.sin(angle)
        root = pose[:, [23, 24], :2].mean(1)
        pivot = root[mask].mean(0) if np.any(mask) else root.mean(0)
        pose[..., :2] = (pose[..., :2] - pivot) @ np.asarray([[c, s], [-s, c]]) + pivot
    return pose, mask, duration


def extra_features(name, pose, mask, duration, dropped):
    x = describe_pose("a3", pose, mask, duration, dropped)
    dt = max(float(duration) / 31, 1e-6)
    torso = pose[:, [11, 12], :2].mean(1) - pose[:, [23, 24], :2].mean(1)
    length = np.linalg.norm(torso, axis=-1)
    valid = length > 1e-3
    scale = float(np.median(length[valid])) if np.any(valid) else 1.0
    if name == "torso_norm_hip":
        x[6:8] /= scale
    elif name == "velocity_central":
        x[3:5] = np.gradient(x[:2], dt, axis=1)
    elif name == "velocity_robust":
        speed = np.linalg.norm(x[3:5], axis=0)
        good = x[2, 1:] * x[2, :-1] > 0.25
        if np.any(good):
            limit = max(float(np.quantile(speed[1:][good], 0.95)), 1e-6)
            x[3:5] *= np.minimum(1, limit / np.maximum(speed, 1e-6))
    elif name == "velocity_acceleration":
        accel = np.zeros_like(x[3:5])
        trust = np.minimum(np.minimum(x[2, 2:], x[2, 1:-1]), x[2, :-2])
        accel[:, 2:] = np.clip(np.diff(x[3:5], axis=1)[:, 1:] / dt, -50, 50) * trust
        x = np.concatenate((x, accel), axis=0)
    elif name == "body_extent":
        extent = np.empty((2, 32), dtype=np.float32)
        for t, row in enumerate(pose):
            trustworthy = (row[:, 3] > 0.5) & (~np.isin(np.arange(33), dropped))
            visible = row[trustworthy, :2]
            extent[:, t] = np.clip(np.ptp(visible, axis=0)[::-1] / scale, 0, 8) if len(visible) > 1 and mask[t] else 0
        x = np.concatenate((x, np.repeat(extent[..., None], 33, axis=2)), axis=0)
    elif name == "global_vertical":
        speed = np.diff(x[7, :, 0], prepend=x[7, 0, 0]) / (dt * scale)
        accel = np.r_[0, 0, np.diff(speed)[1:] / dt]
        speed *= np.r_[False, mask[:-1] & mask[1:]]
        accel *= np.r_[False, False, mask[:-2] & mask[1:-1] & mask[2:]]
        vertical = np.stack([np.clip(speed, -20, 20), np.clip(accel, -50, 50)])
        x = np.concatenate((x, np.repeat(vertical[..., None], 33, axis=2)), axis=0)
    return np.ascontiguousarray(x, dtype=np.float32)


class ExtendedDataset(PoseDataset):
    def __init__(self, name, data, indices, channels, augment, seed):
        super().__init__(data, indices, channels, augment, seed)
        self.name = name
        self.extra_rng = np.random.default_rng(np.random.SeedSequence([seed, 7163]))

    def __getitem__(self, offset):
        index = self.indices[offset]
        name = self.name
        pose, mask, duration = (self.data[key][index] for key in ("poses", "masks", "durations"))
        dropped = []
        if self.augment:
            if name in CROP:
                pose, mask, duration = matched_crop(name, pose, mask, duration, self.extra_rng)
            pose, mask, duration, dropped = augment_pose(
                pose, mask, duration, self.rng, crop=name not in CROP,
                flip=name != "no_flip", noise=name != "no_pose_noise",
                dropout=name != "no_joint_dropout")
            pose, mask, duration = augment_extra(name, pose, mask, duration, self.extra_rng)
        x = extra_features(name, pose, mask, duration, dropped)
        if x.shape != (self.channels, 32, 33) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {name} features")
        return torch.from_numpy(x), torch.tensor(int(self.data["labels"][index]), dtype=torch.long)


class ExtendedModel(SkeletonModel):
    def __init__(self, name, channels, attention, dropout):
        super().__init__(channels, attention, dropout)
        self.name = name
        if name == "late_temporal_dilation":
            for block in self.blocks[2:]:
                block.temporal_conv[2].dilation = (2, 1)
                block.temporal_conv[2].padding = (8, 0)

    def forward(self, values):
        if self.name == "late_temporal_dilation":
            return super().forward(values)
        batch, channels, frames, nodes = values.shape
        values = values.permute(0, 3, 1, 2).contiguous().view(batch, nodes * channels, frames)
        values = self.data_bn(values).view(batch, nodes, channels, frames).permute(0, 2, 3, 1)
        hidden = self.blocks(values)
        temporal = hidden.mean(dim=3)
        if self.name == "motion_joint_pool":
            temporal = (temporal + hidden.amax(dim=3)) / 2
        weights = torch.softmax(self.temporal_attention(temporal), dim=2)
        if self.name == "blend_mean_attention":
            weights = weights * 0.75 + 0.25 / temporal.shape[2]
        return self.classifier((temporal * weights).sum(dim=2)), weights.squeeze(1)


def factories(name):
    if name in {"a3", "no_crop"}:
        return reference_factories(name)
    if name not in CANDIDATES:
        raise KeyError(name)
    variant = {**VARIANTS["A3_motion_attention"], "channels": 10 if name in EXTRA_CHANNELS else 8}
    return (variant, partial(ExtendedModel, name) if name in ARCH else SkeletonModel,
            partial(make_loader, dataset_factory=partial(ExtendedDataset, name)))
