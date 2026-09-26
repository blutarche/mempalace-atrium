-- Phase 1 canonical schema. PostgreSQL is authoritative; projections are disposable.
CREATE SEQUENCE IF NOT EXISTS memory_commit_seq AS BIGINT;

CREATE TABLE IF NOT EXISTS operations (
    operation_id TEXT PRIMARY KEY,
    principal TEXT NOT NULL,
    producer TEXT NOT NULL,
    operation_type TEXT NOT NULL CHECK (operation_type IN ('upsert', 'tombstone')),
    schema_version INTEGER NOT NULL DEFAULT 1,
    target_memory_id TEXT NOT NULL,
    expected_revision BIGINT,
    source_dedupe_key TEXT UNIQUE,
    payload_hash CHAR(64) NOT NULL,
    payload_json JSONB NOT NULL,
    payload_bytes INTEGER NOT NULL CHECK (payload_bytes >= 0),
    canonical_sequence BIGINT NOT NULL UNIQUE,
    state TEXT NOT NULL CHECK (state IN ('accepted', 'indexing', 'visible', 'quarantined', 'failed_before_commit')),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    lease_epoch BIGINT NOT NULL DEFAULT 0,
    error_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS memory_revisions (
    memory_id TEXT NOT NULL,
    revision BIGINT NOT NULL,
    parent_revision BIGINT,
    operation_id TEXT NOT NULL UNIQUE REFERENCES operations(operation_id),
    content TEXT NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_hash CHAR(64) NOT NULL,
    tombstone BOOLEAN NOT NULL DEFAULT FALSE,
    source_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    extractor_version TEXT NOT NULL,
    embedding_model_version TEXT,
    preprocessing_version TEXT,
    canonical_sequence BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (memory_id, revision)
);

-- Materialized current state: updated in the same transaction as each revision.
CREATE TABLE IF NOT EXISTS memory_current (
    memory_id TEXT PRIMARY KEY,
    revision BIGINT NOT NULL,
    parent_revision BIGINT,
    operation_id TEXT NOT NULL UNIQUE REFERENCES operations(operation_id),
    content TEXT NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_hash CHAR(64) NOT NULL,
    tombstone BOOLEAN NOT NULL DEFAULT FALSE,
    canonical_sequence BIGINT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    extractor_version TEXT NOT NULL,
    embedding_model_version TEXT,
    preprocessing_version TEXT,
    search_vector TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', coalesce(content, ''))) STORED
);
CREATE INDEX IF NOT EXISTS memory_current_search_idx ON memory_current USING GIN (search_vector);
CREATE INDEX IF NOT EXISTS memory_current_sequence_idx ON memory_current (canonical_sequence DESC);

CREATE TABLE IF NOT EXISTS operation_receipts (
    operation_id TEXT PRIMARY KEY REFERENCES operations(operation_id),
    acknowledged_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    response_json JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS projection_outbox (
    operation_id TEXT PRIMARY KEY REFERENCES operations(operation_id),
    state TEXT NOT NULL CHECK (state IN ('pending', 'leased', 'processed', 'quarantined')),
    payload_bytes INTEGER NOT NULL CHECK (payload_bytes >= 0),
    attempt_count INTEGER NOT NULL DEFAULT 0,
    fencing_epoch BIGINT NOT NULL DEFAULT 0,
    lease_owner TEXT,
    lease_until TIMESTAMPTZ,
    last_error JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    processed_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS projection_outbox_pending_idx ON projection_outbox (state, available_at, created_at);

CREATE TABLE IF NOT EXISTS index_generations (
    generation_id TEXT PRIMARY KEY,
    source_sequence BIGINT NOT NULL,
    manifest_json JSONB NOT NULL,
    embedding_model_version TEXT,
    preprocessing_version TEXT,
    collection_name TEXT,
    validation_status TEXT NOT NULL CHECK (validation_status IN ('candidate', 'validated', 'serving', 'superseded', 'rejected')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    validated_at TIMESTAMPTZ,
    promoted_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS index_generations_serving_idx ON index_generations (validation_status, source_sequence DESC);

CREATE INDEX IF NOT EXISTS operations_state_idx ON operations (state, canonical_sequence);
CREATE INDEX IF NOT EXISTS memory_revisions_sequence_idx ON memory_revisions (canonical_sequence);
