CREATE TABLE IF NOT EXISTS devices (
    device_id   uuid PRIMARY KEY,
    public_key  bytea NOT NULL UNIQUE CHECK (octet_length(public_key) = 32),
    name        text,
    is_active   boolean NOT NULL DEFAULT true,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS sessions (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id      uuid NOT NULL UNIQUE,
    device_id       uuid NOT NULL REFERENCES devices (device_id),
    nonce           text NOT NULL CHECK (nonce ~ '^[0-9a-f]{16,32}$'),
    last_batch_seq  bigint NOT NULL DEFAULT 0 CHECK (last_batch_seq >= 0),
    last_seen_at    timestamptz NOT NULL DEFAULT now(),
    created_at      timestamptz NOT NULL DEFAULT now(),
    closed_at       timestamptz,
    close_reason    text CHECK (close_reason IN
                      ('replaced', 'idle_timeout', 'server_shutdown', 'device_disabled')),
    CONSTRAINT sessions_device_nonce_key UNIQUE (device_id, nonce),
    CHECK ((closed_at IS NULL) = (close_reason IS NULL))
);

CREATE UNIQUE INDEX IF NOT EXISTS one_active_session_per_device
    ON sessions (device_id) WHERE closed_at IS NULL;

CREATE OR REPLACE FUNCTION close_disabled_device_sessions() RETURNS trigger AS $$
BEGIN
    UPDATE sessions
       SET closed_at = now(), close_reason = 'device_disabled'
     WHERE device_id = NEW.device_id AND closed_at IS NULL;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS devices_disabled ON devices;
CREATE TRIGGER devices_disabled
    AFTER UPDATE OF is_active ON devices
    FOR EACH ROW WHEN (OLD.is_active AND NOT NEW.is_active)
    EXECUTE FUNCTION close_disabled_device_sessions();
