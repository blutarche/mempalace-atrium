-- Bind derived Qdrant artifacts to the canonical generation they represent.
ALTER TABLE index_generations ADD COLUMN IF NOT EXISTS manifest_hash CHAR(64);
ALTER TABLE index_generations ADD COLUMN IF NOT EXISTS snapshot_name TEXT;
CREATE INDEX IF NOT EXISTS index_generations_manifest_hash_idx
    ON index_generations (manifest_hash);