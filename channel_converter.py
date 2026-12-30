from collections.abc import Sequence

import numpy as np

from ai_server.frame_queue import NUM_JOINTS, WINDOW_FRAMES, QueuedFrame


NUM_CHANNELS = 11
CONFIDENCE_THRESHOLD = np.float32(0.3)
MIN_TORSO = np.float32(1e-6)
SHOULDERS = [5, 6]
HIPS = [11, 12]


def _forward_fill(xy: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """Replace low-confidence joints with their last valid position (0 if none)."""
    steps = np.arange(WINDOW_FRAMES)[:, None]
    source = np.where(confidence >= CONFIDENCE_THRESHOLD, steps, -1)
    source = np.maximum.accumulate(source, axis=0)
    filled = xy[np.maximum(source, 0), np.arange(NUM_JOINTS)]
    filled[source < 0] = 0.0
    return filled


def _diff(values: np.ndarray) -> np.ndarray:
    out = np.zeros_like(values)
    out[1:] = values[1:] - values[:-1]
    return out


def to_model_input(window: Sequence[QueuedFrame]) -> np.ndarray:
    """Convert 60 frames into the CTR-GCN input of shape (1, 11, 60, 17, 1)."""
    if len(window) != WINDOW_FRAMES:
        raise ValueError(f"window must have {WINDOW_FRAMES} frames")

    pose = np.array([frame.keypoints for frame in window], dtype=np.float32)
    confidence = pose[:, :, 2]
    xy = _forward_fill(pose[:, :, :2], confidence)

    hip = xy[:, HIPS].mean(axis=1)
    torso = np.linalg.norm(xy[:, SHOULDERS].mean(axis=1) - hip, axis=1)
    torso = np.where(torso < MIN_TORSO, np.float32(1.0), torso)[:, None]

    position = (xy - hip[:, None]) / torso[:, None]
    velocity = _diff(position)
    acceleration = _diff(velocity)
    hip_velocity = _diff(hip) / torso
    hip_acceleration = _diff(hip_velocity)

    out = np.empty((NUM_CHANNELS, WINDOW_FRAMES, NUM_JOINTS), dtype=np.float32)
    out[0:2] = position.transpose(2, 0, 1)
    out[2:4] = velocity.transpose(2, 0, 1)
    out[4:6] = acceleration.transpose(2, 0, 1)
    out[6:8] = hip_velocity.T[:, :, None]
    out[8:10] = hip_acceleration.T[:, :, None]
    out[10] = confidence
    return out.reshape(1, NUM_CHANNELS, WINDOW_FRAMES, NUM_JOINTS, 1)
