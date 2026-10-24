-- Generations keep only manifest_hash; restore re-derives the manifest from
-- PostgreSQL. The column stays so older binaries that select it read NULL.
ALTER TABLE index_generations ALTER COLUMN manifest_json DROP NOT NULL;
UPDATE index_generations SET manifest_json = NULL WHERE manifest_json IS NOT NULL;
