import asyncio
from datetime import timedelta
from pathlib import Path
from uuid import UUID

import asyncpg


SCHEMA = (Path(__file__).resolve().parent / "schema.sql").read_text(encoding="utf-8")
DB_ERRORS = (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, asyncio.TimeoutError)


class NonceReused(Exception):
    pass


class SessionStore:
    def __init__(self, pool: asyncpg.Pool, idle_timeout_sec: int) -> None:
        self.pool = pool
        self.idle_timeout = timedelta(seconds=idle_timeout_sec)

    @classmethod
    async def connect(cls, dsn: str, idle_timeout_sec: int) -> "SessionStore":
        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=10, command_timeout=5)
        try:
            await pool.execute(SCHEMA)
        except BaseException:
            await pool.close()
            raise
        return cls(pool, idle_timeout_sec)

    async def close(self) -> None:
        await self.pool.close()

    async def active_device_count(self) -> int:
        return await self.pool.fetchval("SELECT count(*) FROM devices WHERE is_active")

    async def device_key(self, device_id: str) -> bytes | None:
        return await self.pool.fetchval(
            "SELECT public_key FROM devices WHERE device_id = $1 AND is_active",
            UUID(device_id),
        )

    async def open_session(
        self, device_id: str, public_key: bytes, nonce: str, session_id: str
    ) -> bool:
        """Replace the device's active session. False if the device changed meanwhile."""
        device = UUID(device_id)
        try:
            async with self.pool.acquire() as conn, conn.transaction():
                # The row lock serializes concurrent handshakes of one device.
                locked = await conn.fetchval(
                    "SELECT 1 FROM devices WHERE device_id = $1 AND is_active "
                    "AND public_key = $2 FOR UPDATE",
                    device, public_key,
                )
                if locked is None:
                    return False
                await conn.execute(
                    "UPDATE sessions SET closed_at = now(), close_reason = "
                    "CASE WHEN last_seen_at <= now() - $2::interval "
                    "THEN 'idle_timeout' ELSE 'replaced' END "
                    "WHERE device_id = $1 AND closed_at IS NULL",
                    device, self.idle_timeout,
                )
                await conn.execute(
                    "INSERT INTO sessions (session_id, device_id, nonce) VALUES ($1, $2, $3)",
                    UUID(session_id), device, nonce,
                )
        except asyncpg.UniqueViolationError as exc:
            if exc.constraint_name == "sessions_device_nonce_key":
                raise NonceReused from exc
            raise
        return True

    async def session_key(self, session_id: str, device_id: str) -> bytes | None:
        return await self.pool.fetchval(
            "SELECT d.public_key FROM sessions s JOIN devices d USING (device_id) "
            "WHERE s.session_id = $1 AND s.device_id = $2 "
            "AND s.closed_at IS NULL AND d.is_active",
            UUID(session_id), UUID(device_id),
        )

    async def touch_session(self, session_id: str, batch_seq: int) -> bool:
        """Record a valid batch. False if the session is closed or has expired."""
        session = UUID(session_id)
        touched = await self.pool.fetchval(
            "UPDATE sessions SET last_seen_at = now(), "
            "last_batch_seq = GREATEST(last_batch_seq, $2) "
            "WHERE session_id = $1 AND closed_at IS NULL "
            "AND last_seen_at > now() - $3::interval RETURNING 1",
            session, batch_seq, self.idle_timeout,
        )
        if touched is None:
            await self.pool.execute(
                "UPDATE sessions SET closed_at = now(), close_reason = 'idle_timeout' "
                "WHERE session_id = $1 AND closed_at IS NULL "
                "AND last_seen_at <= now() - $2::interval",
                session, self.idle_timeout,
            )
            return False
        return True

    async def close_idle_sessions(self) -> None:
        await self.pool.execute(
            "UPDATE sessions SET closed_at = now(), close_reason = 'idle_timeout' "
            "WHERE closed_at IS NULL AND last_seen_at <= now() - $1::interval",
            self.idle_timeout,
        )

    async def close_all_sessions(self) -> None:
        await self.pool.execute(
            "UPDATE sessions SET closed_at = now(), close_reason = 'server_shutdown' "
            "WHERE closed_at IS NULL"
        )
