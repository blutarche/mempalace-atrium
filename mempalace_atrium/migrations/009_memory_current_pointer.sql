-- memory_current becomes a pointer to its revision. It keeps only the columns
-- its indexes and lexical search need; every other head field is read from
-- memory_revisions. Binaries built before this migration cannot use it.

-- The dropped columns must be exact copies of the revision they point to.
DO $$
DECLARE
    drifted BIGINT;
BEGIN
    SELECT count(*) INTO drifted
    FROM memory_current AS c
    LEFT JOIN memory_revisions AS r
      ON r.memory_id = c.memory_id AND r.revision = c.revision
    WHERE r.memory_id IS NULL
       OR r.parent_revision IS DISTINCT FROM c.parent_revision
       OR r.operation_id <> c.operation_id
       OR r.content <> c.content
       OR r.metadata_json <> c.metadata_json
       OR r.content_hash <> c.content_hash
       OR r.tombstone <> c.tombstone
       OR r.canonical_sequence <> c.canonical_sequence
       OR r.created_at <> c.created_at
       OR r.extractor_version <> c.extractor_version
       OR r.embedding_model_version IS DISTINCT FROM c.embedding_model_version
       OR r.preprocessing_version IS DISTINCT FROM c.preprocessing_version;
    IF drifted > 0 THEN
        RAISE EXCEPTION 'memory_current has % head rows that differ from their revision', drifted;
    END IF;
END
$$;

-- Keeps the stored vectors; the trigger below maintains new ones.
ALTER TABLE memory_current ALTER COLUMN search_vector DROP EXPRESSION;

ALTER TABLE memory_current DROP CONSTRAINT IF EXISTS memory_current_operation_id_key;
ALTER TABLE memory_current DROP CONSTRAINT IF EXISTS memory_current_operation_id_fkey;
ALTER TABLE memory_current
    DROP COLUMN content,
    DROP COLUMN metadata_json,
    DROP COLUMN parent_revision,
    DROP COLUMN operation_id,
    DROP COLUMN created_at,
    DROP COLUMN extractor_version,
    DROP COLUMN embedding_model_version,
    DROP COLUMN preprocessing_version;

-- memory_revisions' primary key (memory_id, revision) is the referenced key.
ALTER TABLE memory_current
    ADD CONSTRAINT memory_current_revision_fkey
    FOREIGN KEY (memory_id, revision) REFERENCES memory_revisions (memory_id, revision);

-- The revision is the source of truth: head fields cannot drift from it.
CREATE OR REPLACE FUNCTION memory_current_from_revision() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    head RECORD;
BEGIN
    SELECT r.canonical_sequence, r.tombstone, r.content_hash, r.content
      INTO head
      FROM memory_revisions AS r
     WHERE r.memory_id = NEW.memory_id AND r.revision = NEW.revision;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'memory_current % points to missing revision %', NEW.memory_id, NEW.revision
            USING ERRCODE = 'foreign_key_violation';
    END IF;
    NEW.canonical_sequence := head.canonical_sequence;
    NEW.tombstone := head.tombstone;
    NEW.content_hash := head.content_hash;
    NEW.search_vector := to_tsvector('simple', coalesce(head.content, ''));
    RETURN NEW;
END
$$;

CREATE TRIGGER memory_current_from_revision
    BEFORE INSERT OR UPDATE ON memory_current
    FOR EACH ROW EXECUTE FUNCTION memory_current_from_revision();

-- Read-only head view with the pre-009 memory_current column names.
CREATE VIEW memory_current_full AS
SELECT c.memory_id, c.revision, r.parent_revision, r.operation_id,
       r.content, r.metadata_json, c.content_hash, c.tombstone,
       c.canonical_sequence, r.created_at, r.extractor_version,
       r.embedding_model_version, r.preprocessing_version, c.search_vector
FROM memory_current AS c
JOIN memory_revisions AS r
  ON r.memory_id = c.memory_id AND r.revision = c.revision;
