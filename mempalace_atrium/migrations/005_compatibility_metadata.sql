-- PostgreSQL-backed metadata for the legacy MCP compatibility surface.
-- Canonical memory content remains in memory_revisions/memory_current.
CREATE SEQUENCE IF NOT EXISTS mempalace_compatibility_seq AS BIGINT;

CREATE TABLE IF NOT EXISTS mempalace_compatibility_records (
    record_type TEXT NOT NULL,
    record_id TEXT NOT NULL,
    record_sequence BIGINT NOT NULL DEFAULT nextval('mempalace_compatibility_seq'),
    payload_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (record_type, record_id)
);

CREATE INDEX IF NOT EXISTS mempalace_compatibility_type_sequence_idx
    ON mempalace_compatibility_records (record_type, record_sequence, record_id);
