CREATE TABLE IF NOT EXISTS migration_dispositions (
    export_sha256 TEXT NOT NULL CHECK (export_sha256 ~ '^[0-9a-f]{64}$'),
    report_sha256 TEXT NOT NULL CHECK (report_sha256 ~ '^[0-9a-f]{64}$'),
    policy_version INTEGER NOT NULL,
    source_row_id TEXT NOT NULL,
    memory_id TEXT,
    disposition TEXT NOT NULL CHECK (
        disposition IN ('accept', 'legacy_source_hash_review_required', 'quarantine')
    ),
    reasons_json JSONB NOT NULL,
    evidence_json JSONB NOT NULL,
    record_json JSONB NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (export_sha256, source_row_id)
);

CREATE INDEX IF NOT EXISTS migration_dispositions_memory_idx
    ON migration_dispositions (memory_id);
