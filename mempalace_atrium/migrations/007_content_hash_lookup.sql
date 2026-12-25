CREATE INDEX IF NOT EXISTS memory_current_content_hash_idx
    ON memory_current (content_hash, canonical_sequence, memory_id)
    WHERE NOT tombstone;
