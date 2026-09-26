-- Separate mutable serving-cursor state from immutable checkpoint generations.
-- A checkpoint remains bound to its source sequence and snapshot. Incremental
-- Qdrant updates advance only this cursor after their fenced outbox commit.
ALTER TABLE index_generations
    DROP CONSTRAINT IF EXISTS index_generations_validation_status_check;
ALTER TABLE index_generations
    ADD CONSTRAINT index_generations_validation_status_check
    CHECK (validation_status IN ('candidate', 'validated', 'promoting', 'serving', 'superseded', 'rejected'));

CREATE TABLE IF NOT EXISTS qdrant_projection_state (
    alias TEXT PRIMARY KEY,
    checkpoint_generation_id TEXT NOT NULL REFERENCES index_generations(generation_id),
    collection_name TEXT NOT NULL,
    applied_through_sequence BIGINT NOT NULL CHECK (applied_through_sequence >= 0),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS qdrant_projection_state_checkpoint_idx
    ON qdrant_projection_state (checkpoint_generation_id);
