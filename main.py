import asyncio
import logging
import os
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI

from ai_server.db import DB_ERRORS, SessionStore
from ai_server.frame_queue import WINDOW_FRAMES, FrameQueue
from ai_server.grpc_server import SkeletonTelemetry, create_grpc_server
from ai_server.inference import FallModel, run_inference


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)
logger = logging.getLogger("uvicorn.error")


def _read_int(name: str, default: int, maximum: int, minimum: int = 1) -> int:
    value = os.getenv(name, str(default))
    if not (value.isascii() and value.isdigit()) or not minimum <= int(value) <= maximum:
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")
    return int(value)


APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = _read_int("APP_PORT", 8000, 65535)
GRPC_HOST = os.getenv("GRPC_HOST", "127.0.0.1")
GRPC_PORT = _read_int("GRPC_PORT", 50051, 65535)
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
SESSION_IDLE_TIMEOUT_SEC = _read_int("SESSION_IDLE_TIMEOUT_SEC", 300, 86_400)
FRAME_QUEUE_SIZE = _read_int("FRAME_QUEUE_SIZE", 120, 100_000, WINDOW_FRAMES)
MAX_INTERPOLATED_FRAMES = _read_int("MAX_INTERPOLATED_FRAMES", 5, 60)
MODEL_ENGINE_PATH = BASE_DIR / os.getenv("MODEL_ENGINE_PATH", "models/ctr_gcn_binary_fp16.engine")


async def _sweep_idle_sessions(store: SessionStore) -> None:
    interval = min(SESSION_IDLE_TIMEOUT_SEC, 10)
    while True:
        await asyncio.sleep(interval)
        try:
            await store.close_idle_sessions()
        except DB_ERRORS:
            logger.exception("could not close idle sessions")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set")
    host = f"[{GRPC_HOST}]" if ":" in GRPC_HOST and not GRPC_HOST.startswith("[") else GRPC_HOST
    address = f"{host}:{GRPC_PORT}"
    # The DB container may still be starting when the server starts.
    for attempt in range(30):
        try:
            store = await SessionStore.connect(DATABASE_URL, SESSION_IDLE_TIMEOUT_SEC)
            break
        except DB_ERRORS:
            if attempt == 29:
                raise
            await asyncio.sleep(2)
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
    try:
        # Bind first so a second instance cannot close the running server's sessions.
        frames = FrameQueue(FRAME_QUEUE_SIZE, MAX_INTERPOLATED_FRAMES)
        grpc_server, _ = create_grpc_server(address, SkeletonTelemetry(store, frames))
        loop = asyncio.get_running_loop()
        model = await loop.run_in_executor(worker, FallModel, MODEL_ENGINE_PATH)
        try:
            await store.close_all_sessions()
            device_count = await store.active_device_count()
            tasks = [
                asyncio.create_task(_sweep_idle_sessions(store)),
                asyncio.create_task(run_inference(frames, model, worker)),
            ]
            try:
                await grpc_server.start()
                logger.info("AI server started (gRPC %s, %d registered devices)",
                            address, device_count)
                yield
            finally:
                for task in tasks:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                await grpc_server.stop(grace=3)
                await store.close_all_sessions()
                logger.info("AI server stopped")
        finally:
            await loop.run_in_executor(worker, model.close)
    finally:
        worker.shutdown()
        await store.close()


app = FastAPI(title="Fall Detection AI Server", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host=APP_HOST, port=APP_PORT)
