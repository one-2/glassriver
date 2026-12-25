-- glassriver: working state, data/work/work.sqlite (not committed).
-- The corpus, the gate's decisions and the chunks. Rebuildable from upstream.

CREATE TABLE IF NOT EXISTS corpus (
  arxiv_id    TEXT PRIMARY KEY,
  title       TEXT NOT NULL,
  abstract    TEXT NOT NULL,
  url         TEXT NOT NULL,
  published   TEXT,
  categories  TEXT,                       -- JSON list
  -- gate
  prefilter   REAL,                       -- max cosine to the gate prototypes
  gate        TEXT CHECK (gate IN ('yes','no','error')),
  gate_reason TEXT,
  -- fetch / chunk / extract
  source_fmt  TEXT CHECK (source_fmt IN ('latex','pdf','none')),
  fetch_error TEXT,
  chunked_at  TEXT,
  extracted_at TEXT,
  -- lineage ids (published database), copied to `processed` by live runs
  gate_lineage TEXT,
  extract_lineage TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
  id        INTEGER PRIMARY KEY,
  arxiv_id  TEXT NOT NULL REFERENCES corpus(arxiv_id),
  kind      TEXT NOT NULL CHECK (kind IN ('table','figure','text')),
  ref       TEXT NOT NULL,                -- "Table 3", "Figure 2 caption", "paragraph 41"
  text      TEXT NOT NULL,
  score     REAL NOT NULL,                -- locate score; higher = more likely to hold results
  extracted INTEGER,                      -- 1: rows are saved, the paper is not done; NULL otherwise
  UNIQUE (arxiv_id, ref)
);
