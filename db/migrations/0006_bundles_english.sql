-- English convergence point names and diacritic-insensitive search column.

DROP INDEX IF EXISTS bundles_search_trgm;

ALTER TABLE bundles
  ADD COLUMN IF NOT EXISTS suggested_cl_en text,
  ADD COLUMN IF NOT EXISTS search_norm text NOT NULL DEFAULT '';

UPDATE bundles
SET search_norm = lower(
  title_en || ' ' || title_ar || ' ' || coalesce(suggested_cl_ar, '') || ' ' || id
)
WHERE search_norm = '';

CREATE INDEX IF NOT EXISTS bundles_search_norm_trgm
  ON bundles USING gin (search_norm gin_trgm_ops);
