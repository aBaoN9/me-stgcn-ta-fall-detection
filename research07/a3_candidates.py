"""One-change candidates against the A3 component-ablation reference."""

import numpy as np
import torch
from torch import nn

from research07.features import augment_pose, make_features_v2
from research07.models import PoseDataset, SkeletonModel


CANDIDATES = {
    "a3": "Original A3: 8 features, original ST-GCN and temporal attention.",
    "ms_5_13": "Prior pilot: parallel dense kernels 5/13 in block 1.",
    "smooth_pose": "Three-point smoothing only where neighboring landmarks are visible.",
    "gate_velocity": "Reliability-gated articulated velocity at both endpoints.",
    "circular_torso": "Sine and cosine of torso angle in place of its wrapped scalar.",
    "bone_vectors": "Local limb vectors added to the original joint features.",
    "hip_torso_speed": "Clip-normalized hip speed and circular torso turn rate.",
    "dilated_temporal": "Parallel kernel 3 with dilation 1/2/4/8 in block 1.",
    "compact_temporal": "Replace temporal kernel 9 with kernel 5 in all four blocks.",
    "two_hop_graph": "Add normalized two-hop skeletal edges in block 1.",
    "adaptive_graph": "Clip-dependent dense residual adjacency in block 1.",
    "multihead_pool": "Four learned attention heads over different feature groups.",
    "phase_pool": "Attention pooling separately over early, middle and late motion.",
    "separable_tcn": "Depthwise temporal + pointwise convolutions in all four blocks.",
    "no_crop": "Keep the full clip during training; retain other augmentations.",
}

BONE_PARENT = (0, 0, 1, 2, 0, 4, 5, 3, 6, 0, 0, 23, 24, 11, 12,
               13, 14, 15, 16, 15, 16, 15, 16, 23, 24, 23, 24, 25, 26, 27, 28, 27, 28)


def describe_pose(name, pose, mask, duration, dropped):
    if name == "smooth_pose":
        pose = pose.copy()
        trust = np.clip(pose[..., 3], 0, 1) * mask[:, None]
        strength = np.minimum(np.minimum(trust[:-2], trust[1:-1]), trust[2:])[..., None]
        pose[1:-1, :, :2] += strength * (
            (pose[:-2, :, :2] + pose[2:, :, :2]) * 0.5 - pose[1:-1, :, :2]
        ) * 0.5
    x = make_features_v2(pose, mask, duration)
    if name == "gate_velocity":
        x[3:5, 1:] *= np.minimum(x[2, 1:], x[2, :-1])
    elif name == "circular_torso":
        angle = x[5:6] * np.pi
        x = np.concatenate((x[:5], np.sin(angle), np.cos(angle), x[6:]), axis=0)
    elif name == "bone_vectors":
        bones = x[:2] - x[:2][:, :, BONE_PARENT]
        bones *= np.minimum(x[2], x[2][:, BONE_PARENT])
        bones[:, :, dropped] = 0
        bones[:, :, np.isin(BONE_PARENT, dropped)] = 0
        x = np.concatenate((x, bones), axis=0)
    elif name == "hip_torso_speed":
        # Per-clip scaling avoids fitting camera-dependent statistics on held-out data.
        torso = pose[:, [11, 12], :2].mean(1) - pose[:, [23, 24], :2].mean(1)
        scale = max(float(np.median(np.linalg.norm(torso, axis=1))), 0.02)
        dt = max(float(duration) / 31, 1e-3)
        hip_speed = np.diff(x[6:8], axis=1, prepend=x[6:8, :1]) / (scale * dt)
        angle = x[5:6] * np.pi
        turn = np.diff(angle, axis=1, prepend=angle[:, :1])
        turn = np.arctan2(np.sin(turn), np.cos(turn)) / dt
        trusted = np.r_[False, mask[:-1] & mask[1:]][None, :, None]
        x = np.concatenate((x, np.clip(hip_speed, -20, 20) * trusted,
                            np.clip(turn, -20, 20) * trusted), axis=0)
    x[:5, :, dropped] = 0
    return np.ascontiguousarray(x, dtype=np.float32)


class CandidateDataset(PoseDataset):
    def __init__(self, name, *args):
        super().__init__(*args)
        self.name = name

    def __getitem__(self, offset):
        index = self.indices[offset]
        pose, mask, duration = (self.data[key][index] for key in ("poses", "masks", "durations"))
        dropped = []
        if self.augment:
            pose, mask, duration, dropped = augment_pose(
                pose, mask, duration, self.rng, crop=self.name != "no_crop")
        x = describe_pose(self.name, pose, mask, duration, dropped)
        if x.shape != (self.channels, 32, 33) or not np.isfinite(x).all():
            raise ValueError(f"Invalid {self.name} features")
        return torch.from_numpy(x), torch.tensor(int(self.data["labels"][index]), dtype=torch.long)


def input_channels(name):
    return {"circular_torso": 9, "bone_vectors": 10, "hip_torso_speed": 11}.get(name, 8)


class ParallelTemporal(nn.Module):
    def __init__(self, kernels, dilations):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Conv2d(64, 64 // len(kernels), (k, 1), dilation=(d, 1), padding=(d * (k // 2), 0))
            for k, d in zip(kernels, dilations, strict=True))

    def forward(self, x):
        return torch.cat([branch(x) for branch in self.branches], dim=1)


class AdaptiveGraph(nn.Module):
    def __init__(self, original, channels):
        super().__init__()
        self.original = original
        self.query = nn.Conv1d(channels, 8, 1, bias=False)
        self.key = nn.Conv1d(channels, 8, 1, bias=False)
        self.gain = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        context = x.mean(dim=2)
        score = torch.bmm(self.query(context).transpose(1, 2), self.key(context)) / (8 ** 0.5)
        dense = score.softmax(dim=1)
        mixed = torch.einsum("nctv,nvw->nctw", self.original.projection(x), dense)
        return self.original(x) + self.gain.tanh() * mixed


class CandidateA3(SkeletonModel):
    def __init__(self, name, channels, attention, dropout):
        super().__init__(channels, attention, dropout)
        self.name = name
        first = self.blocks[0]
        if name == "ms_5_13":
            first.temporal_conv[2] = ParallelTemporal((5, 13), (1, 1))
        elif name == "dilated_temporal":
            first.temporal_conv[2] = ParallelTemporal((3,) * 4, (1, 2, 4, 8))
        elif name == "compact_temporal":
            for block in self.blocks:
                conv = block.temporal_conv[2]
                block.temporal_conv[2] = nn.Conv2d(
                    conv.in_channels, conv.out_channels, (5, 1), stride=conv.stride, padding=(2, 0))
        elif name == "two_hop_graph":
            with torch.no_grad():
                a = first.graph_conv.adjacency
                hops = (a > 0).to(a.dtype)
                hops = (hops @ hops > 0).to(a.dtype)
                inv = hops.sum(1).rsqrt()
                a.copy_(inv[:, None] * hops * inv[None, :])
        elif name == "adaptive_graph":
            first.graph_conv = AdaptiveGraph(first.graph_conv, channels)
        elif name == "multihead_pool":
            self.temporal_attention[2] = nn.Conv1d(64, 4, 1)
        elif name == "phase_pool":
            self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(384, 2))
        elif name == "separable_tcn":
            for block in self.blocks:
                conv = block.temporal_conv[2]
                c = conv.in_channels
                block.temporal_conv[2] = nn.Sequential(
                    nn.Conv2d(c, c, conv.kernel_size, stride=conv.stride,
                              padding=conv.padding, groups=c, bias=False),
                    nn.Conv2d(c, c, 1))

    def forward(self, x):
        if self.name not in {"multihead_pool", "phase_pool"}:
            return super().forward(x)
        b, c, t, v = x.shape
        x = self.data_bn(x.permute(0, 3, 1, 2).reshape(b, v * c, t))
        temporal = self.blocks(x.reshape(b, v, c, t).permute(0, 2, 3, 1)).mean(dim=3)
        logits = self.temporal_attention(temporal)
        if self.name == "multihead_pool":
            weights = logits.softmax(dim=2)
            groups = temporal.reshape(b, 4, 32, -1)
            pooled = (groups * weights[:, :, None]).sum(dim=-1).flatten(1)
            return self.classifier(pooled), weights.mean(dim=1)
        weights = [part.softmax(dim=2) for part in logits.tensor_split(3, dim=2)]
        pooled = [(part * w).sum(dim=2) for part, w in zip(temporal.tensor_split(3, dim=2), weights, strict=True)]
        return self.classifier(torch.cat(pooled, dim=1)), torch.cat(weights, dim=2).squeeze(1) / 3
