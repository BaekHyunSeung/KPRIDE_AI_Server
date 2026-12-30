import logging
import re
import secrets
import struct
import time
from uuid import UUID

import grpc
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ai_server.db import DB_ERRORS, NonceReused, SessionStore
from ai_server.frame_queue import FrameQueue
from ai_server.proto import fall_inference_pb2 as pb
from ai_server.proto import fall_inference_pb2_grpc as rpc


HANDSHAKE_SKEW_MS = 60_000
COORDINATE_EPSILON = 1e-6
CONNECT_SIGNING_DOMAIN = "SKELETON-CONNECT-V1"
BATCH_SIGNING_DOMAIN = b"SKELETON-BATCH-V1"
MAX_BATCH_SEQ = 2**63 - 1  # PostgreSQL bigint limit

logger = logging.getLogger("uvicorn.error")


class Rejected(ValueError):
    """The request violates the telemetry contract."""


def _check_uuid(value: str, field: str, version: int | None = None) -> None:
    try:
        parsed = UUID(value)
    except ValueError as exc:
        raise Rejected(f"invalid {field}") from exc
    if str(parsed) != value or (version is not None and parsed.version != version):
        raise Rejected(f"invalid {field}")


def _uuid7(now_ms: int) -> str:
    # UUIDv7 layout for Python versions that predate uuid.uuid7().
    bits = (now_ms << 80) | (7 << 76) | (secrets.randbits(12) << 64)
    bits |= (2 << 62) | secrets.randbits(62)
    return str(UUID(int=bits))


def _in_unit_range(value: float) -> bool:
    return -COORDINATE_EPSILON <= value <= 1 + COORDINATE_EPSILON


def _check_signature(
    key: bytes, signature: bytes, payload: bytes, field: str = "Ed25519 signature"
) -> None:
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(signature, payload)
    except InvalidSignature as exc:
        raise Rejected(f"invalid {field}") from exc


def _length_prefixed(value: bytes) -> bytes:
    return struct.pack("<I", len(value)) + value


def batch_signing_bytes(batch: pb.SkeletonBatch) -> bytes:
    # Must stay byte-identical to the edge signer: little-endian integers,
    # IEEE-754 float32 bits and u32 length prefixes.
    transform = batch.coord_transform
    parts = [
        _length_prefixed(BATCH_SIGNING_DOMAIN),
        _length_prefixed(batch.batch_id.encode()),
        _length_prefixed(batch.device_id.encode()),
        _length_prefixed(batch.session_id.encode()),
        struct.pack(
            "<Qqq4IBI",
            batch.batch_seq,
            batch.window_start_ts_ns,
            batch.window_end_ts_ns,
            transform.norm_width,
            transform.norm_height,
            transform.target_width,
            transform.target_height,
            transform.letterboxed,
            len(batch.frames),
        ),
    ]
    for frame in batch.frames:
        parts.append(
            struct.pack(
                "<QqfI",
                frame.frame_seq,
                frame.capture_ts_ns,
                frame.bbox_confidence,
                len(frame.keypoints),
            )
        )
        parts.extend(
            struct.pack("<Ifff", point.joint_id, point.x, point.y, point.confidence)
            for point in frame.keypoints
        )
    return b"".join(parts)


def _validate_batch(batch: pb.SkeletonBatch) -> None:
    _check_uuid(batch.batch_id, "batch_id", version=7)
    _check_uuid(batch.device_id, "device_id")
    _check_uuid(batch.session_id, "session_id", version=7)
    if not batch.batch_seq:
        raise Rejected("batch_seq must be at least 1")
    if batch.batch_seq > MAX_BATCH_SEQ:
        raise Rejected("batch_seq is too large")
    if len(batch.payload_signature) != 64:
        raise Rejected("payload_signature must be 64 bytes")
    if not 0 < batch.window_start_ts_ns <= batch.window_end_ts_ns:
        raise Rejected("invalid batch time range")
    transform = batch.coord_transform
    if not all((transform.norm_width, transform.norm_height, transform.target_width, transform.target_height)):
        raise Rejected("invalid coordinate transform")
    if not batch.frames:
        raise Rejected("batch has no frames")
    previous_seq = -1
    previous_timestamp = batch.window_start_ts_ns
    for frame in batch.frames:
        if frame.frame_seq <= previous_seq:
            raise Rejected("frame_seq must increase")
        if not previous_timestamp <= frame.capture_ts_ns <= batch.window_end_ts_ns:
            raise Rejected("capture timestamp out of order or outside batch time range")
        if not _in_unit_range(frame.bbox_confidence):
            raise Rejected("bbox_confidence outside [0, 1]")
        if bool(frame.keypoints) != (frame.bbox_confidence > 0):
            raise Rejected("inconsistent person detection state")
        joints = set()
        for point in frame.keypoints:
            if point.joint_id > 16 or point.joint_id in joints:
                raise Rejected("invalid or duplicate joint_id")
            joints.add(point.joint_id)
            if not all(map(_in_unit_range, (point.x, point.y, point.confidence))):
                raise Rejected("keypoint values outside [0, 1]")
        previous_seq = frame.frame_seq
        previous_timestamp = frame.capture_ts_ns


class SkeletonTelemetry(rpc.SkeletonTelemetryServiceServicer):
    def __init__(self, store: SessionStore, frames: FrameQueue) -> None:
        self.store = store
        self.frames = frames

    async def _device_key(self, device_id: str) -> bytes:
        key = await self.store.device_key(device_id)
        if key is None:
            raise Rejected("unknown device")
        return key

    async def Handshake(self, request, context):
        try:
            now_ms = time.time_ns() // 1_000_000
            _check_uuid(request.device_id, "device_id")
            key = await self._device_key(request.device_id)
            if abs(now_ms - request.timestamp_ms) > HANDSHAKE_SKEW_MS:
                raise Rejected("handshake timestamp outside allowed range")
            if not re.fullmatch(r"[0-9a-fA-F]{16,32}", request.nonce):
                raise Rejected("invalid nonce")
            signed = f"{CONNECT_SIGNING_DOMAIN}|{request.device_id}|{request.timestamp_ms}|{request.nonce}"
            _check_signature(key, request.signature, signed.encode("ascii"))
            session_id = _uuid7(now_ms)
            try:
                opened = await self.store.open_session(
                    request.device_id, key, request.nonce.lower(), session_id
                )
            except NonceReused as exc:
                raise Rejected("nonce already used") from exc
            if not opened:
                raise Rejected("unknown device")
        except Rejected as exc:
            return pb.ConnectResponse(success=False, message=str(exc))
        except DB_ERRORS:
            logger.exception("database error during handshake")
            return pb.ConnectResponse(success=False, message="server temporarily unavailable")
        return pb.ConnectResponse(success=True, session_id=session_id, message="session established")

    async def StreamKeypointBatches(self, request_iterator, context):
        async for batch in request_iterator:
            ack = pb.BatchAck(
                device_id=batch.device_id, session_id=batch.session_id, batch_id=batch.batch_id
            )
            try:
                _validate_batch(batch)
                key = await self.store.session_key(batch.session_id, batch.device_id)
                if key is None:
                    raise Rejected("device and session do not match")
                _check_signature(
                    key,
                    batch.payload_signature,
                    batch_signing_bytes(batch),
                    "payload_signature",
                )
                if not await self.store.touch_session(batch.session_id, batch.batch_seq):
                    raise Rejected("session expired or closed")
                self.frames.append(batch)
            except Rejected as exc:
                ack.error = str(exc)
            except DB_ERRORS:
                logger.exception("database error during batch reception")
                ack.error = "server temporarily unavailable"
            else:
                ack.success = True
                logger.info(
                    "received batch device=%s seq=%d id=%s frames=%d",
                    batch.device_id, batch.batch_seq, batch.batch_id, len(batch.frames),
                )
            yield ack


def create_grpc_server(
    address: str,
    service: SkeletonTelemetry,
) -> tuple[grpc.aio.Server, int]:
    server = grpc.aio.server(options=[("grpc.so_reuseport", 0)])
    rpc.add_SkeletonTelemetryServiceServicer_to_server(service, server)
    bound_port = server.add_insecure_port(address)
    if not bound_port:
        raise RuntimeError(f"could not bind gRPC to {address}")
    return server, bound_port
