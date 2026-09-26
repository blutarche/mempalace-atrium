-- Persist integrity metadata for the optional Qdrant fast-recovery artifact.
ALTER TABLE index_generations ADD COLUMN IF NOT EXISTS snapshot_checksum CHAR(64);
ALTER TABLE index_generations ADD COLUMN IF NOT EXISTS snapshot_size BIGINT;
