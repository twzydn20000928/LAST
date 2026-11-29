"""Deterministic frame edits and optical-flow segmentation for blind reading."""
import hashlib

import numpy as np


def attack_map(video_id, attack, seed=0, frames=65, count=30):
    identifier = f"LAST-v1\0{video_id}\0{attack}\0{seed}".encode()
    key = int.from_bytes(hashlib.sha256(identifier).digest(), "big")
    rng = np.random.Generator(np.random.PCG64(key))
    if attack == "drop":
        removed = set(rng.choice(frames, count, replace=False).tolist())
        return [i for i in range(frames) if i not in removed]
    if attack == "clip":
        start = int(rng.integers(frames - count + 1))
        return list(range(start)) + list(range(start + count, frames))
    if attack == "insert":
        slots = set(rng.choice(frames + count, count, replace=False).tolist())
        source = iter(range(frames))
        return [-1 if i in slots else next(source) for i in range(frames + count)]
    raise ValueError(attack)


def segments(frames):
    import cv2

    if not frames:
        return []
    size = (128, 128)
    gray = [cv2.cvtColor(cv2.resize(np.asarray(frame), size), cv2.COLOR_RGB2GRAY) for frame in frames]
    energy = []
    for previous, current in zip(gray, gray[1:]):
        flow = cv2.calcOpticalFlowFarneback(previous, current, None, .5, 3, 15, 3, 5, 1.2, 0)
        energy.append(float(np.median(np.linalg.norm(flow, axis=-1))) / np.hypot(*size))
    median = np.median(energy) if energy else 0
    mad = np.median(np.abs(np.asarray(energy) - median)) if energy else 0
    cuts = [0]
    cuts.extend(i + 1 for i, value in enumerate(energy) if value > .01 and value > median + 4 * mad)
    cuts.append(len(frames))
    return [(start, stop - 1) for start, stop in zip(cuts, cuts[1:])]


def windows(segment_list, scan=True, group_frames=4):
    """Yield candidates inside each inclusive segment, padding short segments at the end."""
    if group_frames < 1:
        raise ValueError("Positive window length required")
    stride = 1 if scan else group_frames
    for segment, (lo, hi) in enumerate(segment_list):
        last_start = max(lo, hi - group_frames + 1)
        for start in range(lo, last_start + 1, stride):
            end = min(start + group_frames - 1, hi)
            indices = list(range(start, end + 1))
            padding = group_frames - len(indices)
            yield {"start": start, "end": end, "segment": segment,
                   "indices": indices + [end] * padding, "padded": padding > 0}
