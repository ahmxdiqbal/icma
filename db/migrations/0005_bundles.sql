-- Clean bundle storage for the explorer, replacing the legacy review/auth tables.
-- Stores gzip-compressed JSON packages in payload_gz so all 20K+ bundles fit comfortably in Neon.

DROP VIEW IF EXISTS current_reviews;
DROP TABLE IF EXISTS reviews, judgements, analyses, reviewers;

CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE bundles (
  id              text        PRIMARY KEY,
  title_en        text        NOT NULL,
  title_ar        text        NOT NULL DEFAULT '',
  group_id        integer     NOT NULL,
  hadith_count    integer     NOT NULL,
  book_count      integer     NOT NULL,
  chain_count     integer     NOT NULL,
  narrator_count  integer     NOT NULL,
  matn_count      integer     NOT NULL DEFAULT 0,
  suggested_cl_ar text,
  generated_at    timestamptz NOT NULL,
  updated_at      timestamptz NOT NULL DEFAULT now(),
  payload_gz      bytea       NOT NULL
);

CREATE INDEX bundles_chain_count ON bundles (chain_count DESC, id);
CREATE INDEX bundles_group_id ON bundles (group_id);
CREATE INDEX bundles_search_trgm ON bundles USING gin (
  (title_en || ' ' || title_ar || ' ' || coalesce(suggested_cl_ar, '') || ' ' || id) gin_trgm_ops
);
