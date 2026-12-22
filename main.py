import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


BASE_DIR = Path(__file__).resolve().parent
if not __package__:  # Also support `python ai_server/main.py`.
    sys.path.insert(0, str(BASE_DIR.parent))

from ai_server.grpc_server import SkeletonTelemetry, create_grpc_server, load_device_keys


load_dotenv(BASE_DIR / ".env", override=False)
logger = logging.getLogger("uvicorn.error")


def _read_port(name: str, default: int) -> int:
    value = os.getenv(name, str(default))
    try:
        port = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer from 1 to 65535") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"{name} must be an integer from 1 to 65535")
    return port


APP_HOST = os.getenv("APP_HOST", "127.0.0.1")
APP_PORT = _read_port("APP_PORT", 8000)
GRPC_HOST = os.getenv("GRPC_HOST", "127.0.0.1")
GRPC_PORT = _read_port("GRPC_PORT", 50051)
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    keys_path = os.getenv("GRPC_DEVICE_KEYS_FILE", "").strip()
    keys = load_device_keys(BASE_DIR / keys_path if keys_path else None)
    service = SkeletonTelemetry(keys)
    host = f"[{GRPC_HOST}]" if ":" in GRPC_HOST and not GRPC_HOST.startswith("[") else GRPC_HOST
    address = f"{host}:{GRPC_PORT}"
    grpc_server, _ = create_grpc_server(address, service)
    app.state.grpc_server = grpc_server
    try:
        await grpc_server.start()
        logger.info("AI server started (gRPC %s, %d registered devices)", address, len(keys))
        yield
    finally:
        await grpc_server.stop(grace=3)
        logger.info("AI server stopped")


app = FastAPI(title="Fall Detection AI Server", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host=APP_HOST, port=APP_PORT)
