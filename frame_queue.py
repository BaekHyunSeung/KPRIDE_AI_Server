import logging
from collections import deque
from itertools import islice
from typing import NamedTuple

from ai_server.proto import fall_inference_pb2 as pb


NUM_JOINTS = 17
WINDOW_FRAMES = 60  # two seconds at 30 fps
STRIDE_FRAMES = 15
MISSING_JOINT = (0.0, 0.0, 0.0)

logger = logging.getLogger("uvicorn.error")


class QueuedFrame(NamedTuple):
    capture_ts_ns: int
    # (x, y, confidence) in target pixels, indexed by joint_id. Empty when no person.
    keypoints: tuple[tuple[float, float, float], ...]


def _restore(frame: pb.SkeletonFrame, width: int, height: int) -> QueuedFrame:
    if not frame.keypoints:
        return QueuedFrame(frame.capture_ts_ns, ())
    joints = [MISSING_JOINT] * NUM_JOINTS
    for point in frame.keypoints:
        joints[point.joint_id] = (point.x * width, point.y * height, point.confidence)
    return QueuedFrame(frame.capture_ts_ns, tuple(joints))


def _interpolate(before: QueuedFrame, after: QueuedFrame, count: int) -> list[QueuedFrame]:
    steps = count + 1
    pairs = [(a, b) if a[2] > 0 and b[2] > 0 else None
             for a, b in zip(before.keypoints, after.keypoints)]
    filled = []
    for step in range(1, steps):
        ratio = step / steps
        keypoints = tuple(
            tuple(start + (end - start) * ratio for start, end in zip(*pair))
            if pair else MISSING_JOINT
            for pair in pairs
        ) if any(pairs) else ()
        elapsed = (after.capture_ts_ns - before.capture_ts_ns) * step // steps
        filled.append(QueuedFrame(before.capture_ts_ns + elapsed, keypoints))
    return filled


class _DeviceFrames:
    def __init__(self, session_id: str, max_frames: int) -> None:
        self.session_id = session_id
        self.last_batch_seq = 0
        self.last_frame_seq = 0
        self.frames: deque[QueuedFrame] = deque(maxlen=max_frames)


class FrameQueue:
    """Contiguous frames per device, restored to pixels and gap-filled on arrival."""

    def __init__(self, max_frames: int, max_gap: int) -> None:
        if max_frames < WINDOW_FRAMES:
            raise ValueError(f"frame queue size must be at least {WINDOW_FRAMES}")
        self.max_frames = max_frames
        self.max_gap = max_gap
        self._devices: dict[str, _DeviceFrames] = {}

    def append(self, batch: pb.SkeletonBatch) -> None:
        """Store one validated batch."""
        device = self._devices.get(batch.device_id)
        if device is None or device.session_id != batch.session_id:
            device = self._devices[batch.device_id] = _DeviceFrames(
                batch.session_id, self.max_frames
            )
        elif batch.batch_seq <= device.last_batch_seq:
            logger.warning(
                "ignored batch from %s: batch_seq %d does not follow %d",
                batch.device_id, batch.batch_seq, device.last_batch_seq,
            )
            return
        elif batch.batch_seq > device.last_batch_seq + 1:
            self._reset(batch.device_id, device,
                        f"missing batch between {device.last_batch_seq} and {batch.batch_seq}")
        elif batch.frames[0].frame_seq <= device.last_frame_seq:
            self._reset(batch.device_id, device, "frame_seq went backwards")
        device.last_batch_seq = batch.batch_seq

        width = batch.coord_transform.target_width
        height = batch.coord_transform.target_height
        for source in batch.frames:
            frame = _restore(source, width, height)
            if device.frames:
                gap = source.frame_seq - device.last_frame_seq - 1
                if gap > self.max_gap:
                    self._reset(batch.device_id, device, f"{gap} consecutive frames missing")
                elif gap:
                    device.frames.extend(_interpolate(device.frames[-1], frame, gap))
            device.frames.append(frame)
            device.last_frame_seq = source.frame_seq

    @staticmethod
    def _reset(device_id: str, device: _DeviceFrames, reason: str) -> None:
        logger.warning("frame queue reset for %s: %s", device_id, reason)
        device.frames.clear()

    def next_window(self, device_id: str) -> tuple[QueuedFrame, ...] | None:
        """Return the oldest 60-frame window and advance by one stride."""
        device = self._devices.get(device_id)
        if device is None or len(device.frames) < WINDOW_FRAMES:
            return None
        window = tuple(islice(device.frames, WINDOW_FRAMES))
        for _ in range(STRIDE_FRAMES):
            device.frames.popleft()
        return window
