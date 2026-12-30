import asyncio
import logging
import time
from collections import deque
from itertools import islice
from typing import NamedTuple

from ai_server.proto import fall_inference_pb2 as pb


NUM_JOINTS = 17
WINDOW_FRAMES = 60  # two seconds at 30 fps
STRIDE_FRAMES = 15
MAX_ABSENT_FRAMES = 15  # consecutive frames without a person that clear the queue
MISSING_JOINT = (0.0, 0.0, 0.0)

logger = logging.getLogger("uvicorn.error")


class QueuedFrame(NamedTuple):
    capture_ts_ns: int
    received_at_ns: int  # monotonic clock when the batch arrived
    # (x, y, confidence) in target pixels, indexed by joint_id.
    keypoints: tuple[tuple[float, float, float], ...]


def _restore(frame: pb.SkeletonFrame, width: int, height: int, received_at_ns: int) -> QueuedFrame:
    if not frame.keypoints:
        return QueuedFrame(frame.capture_ts_ns, received_at_ns, ())
    joints = [MISSING_JOINT] * NUM_JOINTS
    for point in frame.keypoints:
        joints[point.joint_id] = (point.x * width, point.y * height, point.confidence)
    return QueuedFrame(frame.capture_ts_ns, received_at_ns, tuple(joints))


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
        filled.append(QueuedFrame(before.capture_ts_ns + elapsed, after.received_at_ns, keypoints))
    return filled


class _DeviceFrames:
    def __init__(self, session_id: str, max_frames: int) -> None:
        self.session_id = session_id
        self.last_batch_seq = 0
        self.last_frame_seq: int | None = None  # None when continuity is broken
        self.absent = 0
        self.frames: deque[QueuedFrame] = deque(maxlen=max_frames)

    def store(self, frame: QueuedFrame) -> None:
        if frame.keypoints:
            self.frames.append(frame)
            self.absent = 0
            return
        self.absent += 1
        if self.absent >= MAX_ABSENT_FRAMES:
            self.frames.clear()


class FrameQueue:
    """Frames with a person per device, restored to pixels and gap-filled on arrival."""

    def __init__(self, max_frames: int, max_gap: int) -> None:
        if max_frames < WINDOW_FRAMES:
            raise ValueError(f"frame queue size must be at least {WINDOW_FRAMES}")
        self.max_frames = max_frames
        self.max_gap = max_gap
        self._devices: dict[str, _DeviceFrames] = {}
        self._ready: dict[str, None] = {}  # insertion-ordered devices with a full window
        self._available = asyncio.Event()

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

        received_at_ns = time.monotonic_ns()
        width = batch.coord_transform.target_width
        height = batch.coord_transform.target_height
        for source in batch.frames:
            frame = _restore(source, width, height, received_at_ns)
            if device.last_frame_seq is not None:
                gap = source.frame_seq - device.last_frame_seq - 1
                if gap > self.max_gap:
                    self._reset(batch.device_id, device, f"{gap} consecutive frames missing")
                elif gap:
                    before = QueuedFrame(0, 0, ()) if device.absent else device.frames[-1]
                    for filled in _interpolate(before, frame, gap):
                        device.store(filled)
            device.store(frame)
            device.last_frame_seq = source.frame_seq
        if len(device.frames) >= WINDOW_FRAMES:
            self._ready[batch.device_id] = None
            self._available.set()
        else:
            self._ready.pop(batch.device_id, None)

    @staticmethod
    def _reset(device_id: str, device: _DeviceFrames, reason: str) -> None:
        logger.warning("frame queue reset for %s: %s", device_id, reason)
        device.frames.clear()
        device.last_frame_seq = None
        device.absent = 0

    async def next_window(self) -> tuple[str, tuple[QueuedFrame, ...]]:
        """Wait for a 60-frame window, serving devices in turn, and advance by one stride."""
        while not self._ready:
            self._available.clear()
            await self._available.wait()
        device_id = next(iter(self._ready))
        del self._ready[device_id]
        frames = self._devices[device_id].frames
        window = tuple(islice(frames, WINDOW_FRAMES))
        for _ in range(STRIDE_FRAMES):
            frames.popleft()
        if len(frames) >= WINDOW_FRAMES:
            self._ready[device_id] = None
        return device_id, window
