import asyncio
import ctypes
import ctypes.util
import logging
import math
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tensorrt as trt

from ai_server.channel_converter import NUM_CHANNELS, to_model_input
from ai_server.frame_queue import NUM_JOINTS, STRIDE_FRAMES, WINDOW_FRAMES, FrameQueue, QueuedFrame


INPUT_NAME = "input"
OUTPUT_NAME = "logits"
INPUT_SHAPE = (1, NUM_CHANNELS, WINDOW_FRAMES, NUM_JOINTS, 1)
OUTPUT_SHAPE = (1, 2)
FALL_THRESHOLD = 0.60
FALL_CONFIRM_COUNT = 3

_HOST_TO_DEVICE = 1
_DEVICE_TO_HOST = 2

logger = logging.getLogger("uvicorn.error")


def _load_cudart() -> ctypes.CDLL:
    path = ctypes.util.find_library("cudart") or "/usr/local/cuda/lib64/libcudart.so"
    cuda = ctypes.CDLL(path)
    ptr, out_ptr, size = ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t
    cuda.cudaMalloc.argtypes = [out_ptr, size]
    cuda.cudaFree.argtypes = [ptr]
    cuda.cudaMemcpyAsync.argtypes = [ptr, ptr, size, ctypes.c_int, ptr]
    cuda.cudaStreamCreate.argtypes = [out_ptr]
    cuda.cudaStreamSynchronize.argtypes = [ptr]
    cuda.cudaStreamDestroy.argtypes = [ptr]
    return cuda


def _check(status: int, call: str) -> None:
    if status != 0:
        raise RuntimeError(f"{call} failed with CUDA error {status}")


class FallModel:
    """CTR-GCN TensorRT engine. Use from a single thread."""

    def __init__(self, engine_path: Path) -> None:
        blob = engine_path.read_bytes()
        self._cuda = _load_cudart()
        self._trt_logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._trt_logger)
        self._engine = self._runtime.deserialize_cuda_engine(blob)
        if self._engine is None:
            raise RuntimeError(f"cannot load {engine_path}; rebuild the engine on this device")

        for name, shape in ((INPUT_NAME, INPUT_SHAPE), (OUTPUT_NAME, OUTPUT_SHAPE)):
            actual = tuple(self._engine.get_tensor_shape(name))
            if actual != shape or self._engine.get_tensor_dtype(name) != trt.float32:
                raise RuntimeError(f"engine tensor '{name}' must be float32 {shape}, got {actual}")

        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("cannot create TensorRT execution context")

        self._logits = np.empty(OUTPUT_SHAPE, dtype=np.float32)
        self._stream = ctypes.c_void_p()
        _check(self._cuda.cudaStreamCreate(ctypes.byref(self._stream)), "cudaStreamCreate")
        self._device_input = self._bind(INPUT_NAME, math.prod(INPUT_SHAPE) * 4)
        self._device_output = self._bind(OUTPUT_NAME, self._logits.nbytes)

    def _bind(self, name: str, size: int) -> ctypes.c_void_p:
        pointer = ctypes.c_void_p()
        _check(self._cuda.cudaMalloc(ctypes.byref(pointer), size), "cudaMalloc")
        self._context.set_tensor_address(name, pointer.value)
        return pointer

    def predict(self, window: Sequence[QueuedFrame]) -> float:
        """Return the fall probability of one window."""
        model_input = np.ascontiguousarray(to_model_input(window), dtype=np.float32)
        _check(self._cuda.cudaMemcpyAsync(
            self._device_input, model_input.ctypes.data, model_input.nbytes,
            _HOST_TO_DEVICE, self._stream,
        ), "cudaMemcpyAsync")
        if not self._context.execute_async_v3(self._stream.value):
            raise RuntimeError("TensorRT inference failed")
        _check(self._cuda.cudaMemcpyAsync(
            self._logits.ctypes.data, self._device_output, self._logits.nbytes,
            _DEVICE_TO_HOST, self._stream,
        ), "cudaMemcpyAsync")
        _check(self._cuda.cudaStreamSynchronize(self._stream), "cudaStreamSynchronize")

        normal, fall = (float(value) for value in self._logits[0])
        if not (math.isfinite(normal) and math.isfinite(fall)):
            raise RuntimeError("model returned a non-finite output")
        top = max(normal, fall)
        return math.exp(fall - top) / (math.exp(normal - top) + math.exp(fall - top))

    def close(self) -> None:
        self._context = self._engine = self._runtime = None
        self._cuda.cudaFree(self._device_input)
        self._cuda.cudaFree(self._device_output)
        self._cuda.cudaStreamDestroy(self._stream)


async def run_inference(frames: FrameQueue, model: FallModel, worker: ThreadPoolExecutor) -> None:
    loop = asyncio.get_running_loop()
    streaks: dict[str, tuple[QueuedFrame, int]] = {}
    while True:
        device_id, window = await frames.next_window()
        expected, streak = streaks.pop(device_id, (None, 0))
        if window[0] is not expected:  # the queue was reset or fell behind
            streak = 0
        try:
            probability = await loop.run_in_executor(worker, model.predict, window)
        except Exception:
            logger.exception("inference failed for %s", device_id)
            continue

        streak = streak + 1 if probability >= FALL_THRESHOLD else 0
        captured = window[-1].capture_ts_ns
        latency_ms = (time.monotonic_ns() - window[-1].received_at_ns) / 1_000_000
        logger.info("device=%s ts=%d p_fall=%.3f streak=%d/%d latency_ms=%.2f",
                    device_id, captured, probability, streak, FALL_CONFIRM_COUNT, latency_ms)
        if streak >= FALL_CONFIRM_COUNT:
            logger.warning("fall detected: device=%s ts=%d p_fall=%.3f latency_ms=%.2f",
                           device_id, captured, probability, latency_ms)
            streak = 0
        streaks[device_id] = (window[STRIDE_FRAMES], streak)
