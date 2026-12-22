import base64
import json
import re
import secrets
import time
from pathlib import Path
from uuid import UUID

import grpc
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ai_server.proto import fall_inference_pb2 as pb
from ai_server.proto import fall_inference_pb2_grpc as rpc


HANDSHAKE_SKEW_MS = 60_000
COORDINATE_EPSILON = 1e-6


class Rejected(ValueError):
    """The request violates the telemetry contract."""


def _check_uuid(value: str, field: str, version: int | None = None) -> None:
    try:
        parsed = UUID(value)
    except ValueError as exc:
        raise Rejected(f"invalid {field}") from exc
    if str(parsed) != value or (version is not None and parsed.version != version):
        raise Rejected(f"invalid {field}")


def _new_session_id(now_ms: int) -> str:
    # UUIDv7 layout for Python versions that predate uuid.uuid7().
    bits = (now_ms << 80) | (7 << 76) | (secrets.randbits(12) << 64)
    bits |= (2 << 62) | secrets.randbits(62)
    return str(UUID(int=bits))


def load_device_keys(path: Path | None) -> dict[str, Ed25519PublicKey]:
    if path is None:
        return {}
    with path.open(encoding="utf-8") as file:
        registry = json.load(file)
    if not isinstance(registry, dict):
        raise ValueError("device registry must be a JSON object")
    keys = {}
    for device_id, encoded_key in registry.items():
        _check_uuid(device_id, "device registry UUID")
        if not isinstance(encoded_key, str):
            raise ValueError("device public keys must be base64 strings")
        keys[device_id] = Ed25519PublicKey.from_public_bytes(
            base64.b64decode(encoded_key, validate=True)
        )
    return keys


def _check_signature(key: Ed25519PublicKey, signature: bytes, payload: bytes) -> None:
    try:
        key.verify(signature, payload)
    except InvalidSignature as exc:
        raise Rejected("invalid Ed25519 signature") from exc


def _validate_batch(batch: pb.SkeletonBatch) -> None:
    _check_uuid(batch.batch_id, "batch_id", version=7)
    _check_uuid(batch.device_id, "device_id")
    _check_uuid(batch.session_id, "session_id", version=7)
    if not batch.batch_seq:
        raise Rejected("batch_seq must be at least 1")
    if batch.payload_signature and len(batch.payload_signature) != 64:
        raise Rejected("payload_signature must be 64 bytes when provided")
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
        if not 0 <= frame.bbox_confidence <= 1:
            raise Rejected("bbox_confidence outside [0, 1]")
        if bool(frame.keypoints) != (frame.bbox_confidence > 0):
            raise Rejected("inconsistent person detection state")
        joints = set()
        for point in frame.keypoints:
            if point.joint_id > 16 or point.joint_id in joints:
                raise Rejected("invalid or duplicate joint_id")
            joints.add(point.joint_id)
            if not all(
                -COORDINATE_EPSILON <= value <= 1 + COORDINATE_EPSILON
                for value in (point.x, point.y, point.confidence)
            ):
                raise Rejected("keypoint values outside [0, 1]")
        previous_seq = frame.frame_seq
        previous_timestamp = frame.capture_ts_ns


class SkeletonTelemetry(rpc.SkeletonTelemetryServiceServicer):
    def __init__(self, device_keys: dict[str, Ed25519PublicKey]) -> None:
        self.device_keys = device_keys
        self._sessions: dict[str, str] = {}
        self._nonces: dict[tuple[str, str], int] = {}

    def _device_key(self, device_id: str) -> Ed25519PublicKey:
        key = self.device_keys.get(device_id)
        if key is None:
            raise Rejected("unknown device")
        return key

    async def Handshake(self, request, context):
        try:
            now_ms = time.time_ns() // 1_000_000
            _check_uuid(request.device_id, "device_id")
            key = self._device_key(request.device_id)
            if abs(now_ms - request.timestamp_ms) > HANDSHAKE_SKEW_MS:
                raise Rejected("handshake timestamp outside allowed range")
            if not re.fullmatch(r"[0-9a-fA-F]{16,32}", request.nonce):
                raise Rejected("invalid nonce")
            signed = f"SKELETON-CONNECT-V1|{request.device_id}|{request.timestamp_ms}|{request.nonce}"
            _check_signature(key, request.signature, signed.encode("ascii"))
            self._nonces = {
                nonce: expiry for nonce, expiry in self._nonces.items() if expiry >= now_ms
            }
            nonce = (request.device_id, request.nonce.lower())
            if nonce in self._nonces:
                raise Rejected("nonce already used")
            session_id = _new_session_id(now_ms)
            self._nonces[nonce] = request.timestamp_ms + HANDSHAKE_SKEW_MS
            self._sessions[session_id] = request.device_id
        except Rejected as exc:
            return pb.ConnectResponse(success=False, message=str(exc))
        return pb.ConnectResponse(success=True, session_id=session_id, message="session established")

    async def StreamKeypointBatches(self, request_iterator, context):
        async for batch in request_iterator:
            ack = pb.BatchAck(
                device_id=batch.device_id, session_id=batch.session_id, batch_id=batch.batch_id
            )
            try:
                _validate_batch(batch)
                if self._sessions.get(batch.session_id) != batch.device_id:
                    raise Rejected("device and session do not match")
            except Rejected as exc:
                ack.error = str(exc)
            else:
                # The rev01 contract reserves success=True for a persisted batch.
                ack.error = "batch validated; not persisted"
            yield ack


def create_grpc_server(
    address: str,
    service: SkeletonTelemetry,
) -> tuple[grpc.aio.Server, int]:
    server = grpc.aio.server()
    rpc.add_SkeletonTelemetryServiceServicer_to_server(service, server)
    bound_port = server.add_insecure_port(address)
    if not bound_port:
        raise RuntimeError(f"could not bind gRPC to {address}")
    return server, bound_port
