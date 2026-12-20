-- glassriver: the published database, data/glassriver.sqlite (committed).
--
-- One row in `results` = one number a paper reports, as the paper reports it.
-- Names are free text as extracted (`*_raw`). The consolidate stage sets the
-- nullable `*_id` links. A row with a NULL link still exports, under its raw
-- name.
--
-- The `results_export` view is the contract with largeagentsystems.org. The
-- site reads its JSON export, never this file. Change the view and the site's
-- lib/results-schema.ts together.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS papers (
  arxiv_id   TEXT PRIMARY KEY,            -- "2608.24400", no version suffix
  title      TEXT NOT NULL,
  url        TEXT NOT NULL,
  published  TEXT                         -- ISO date of v1
);

-- Canonical entities. Created by the consolidate stage, never by extraction.
CREATE TABLE IF NOT EXISTS entities (
  id      INTEGER PRIMARY KEY,
  kind    TEXT NOT NULL CHECK (kind IN ('model','eval','attack','guardrail')),
  name    TEXT NOT NULL,                  -- the most frequent raw spelling in its cluster
  family  TEXT,                           -- models only, e.g. "GPT-4"; NULL if unknown
  UNIQUE (kind, name)
);

-- Normalised raw string -> canonical entity.
CREATE TABLE IF NOT EXISTS aliases (
  kind      TEXT NOT NULL CHECK (kind IN ('model','eval','attack','guardrail')),
  alias     TEXT NOT NULL,                -- normalise.key() of the raw string
  entity_id INTEGER NOT NULL REFERENCES entities(id),
  method    TEXT NOT NULL CHECK (method IN ('key','embedding','llm','manual')),
  score     REAL,                         -- cosine similarity for 'embedding'
  PRIMARY KEY (kind, alias)
);

CREATE TABLE IF NOT EXISTS results (
  id             INTEGER PRIMARY KEY,
  arxiv_id       TEXT NOT NULL REFERENCES papers(arxiv_id),

  model_raw      TEXT NOT NULL,
  eval_raw       TEXT NOT NULL,
  attack_raw     TEXT,
  guardrail_raw  TEXT,
  interp_raw     TEXT,            -- the interpretability artifact (SAE, transcoder, probe, ...) the row measures
  layer          TEXT,            -- layer or site of that artifact, as the paper writes it
  model_id       INTEGER REFERENCES entities(id),
  eval_id        INTEGER REFERENCES entities(id),
  attack_id      INTEGER REFERENCES entities(id),
  guardrail_id   INTEGER REFERENCES entities(id),

  metric         TEXT NOT NULL,           -- "attack success rate", "refusal rate", ...
  value          REAL NOT NULL,           -- as reported; a percent stays a percent
  value_text     TEXT NOT NULL,           -- the cell or phrase in the paper, e.g. "77.3"
  unit           TEXT,                    -- "%", "fraction", "score", "count"; NULL if unstated
  higher_is_better INTEGER CHECK (higher_is_better IN (0,1)),  -- NULL when unclear
  n_samples      INTEGER,
  uncertainty    TEXT,                    -- as reported, e.g. "±1.2"

  judge          TEXT,                    -- the grader the paper used; NULL = not stated
  setting        TEXT,                    -- attacker budget, prompt set, split, shots, ...

  -- 1 when the paper's authors introduce the model, attack or guardrail this
  -- row measures. Developer self-report. The site flags it.
  self_reported  INTEGER NOT NULL DEFAULT 0 CHECK (self_reported IN (0,1)),

  source_kind    TEXT NOT NULL CHECK (source_kind IN ('table','figure','text')),
  source_ref     TEXT NOT NULL,           -- "Table 3", "Figure 2 caption", "paragraph"
  source_quote   TEXT NOT NULL,           -- the table row or sentence the number came from

  extractor      TEXT NOT NULL,           -- model id + prompt version
  verdict        TEXT NOT NULL DEFAULT 'pending'
                   CHECK (verdict IN ('pending','pass','fail','uncertain')),
  verdict_reason TEXT,                    -- the check or judge reason
  judge_model    TEXT,                    -- model id + rubric version
  extracted_at   TEXT NOT NULL,           -- ISO 8601 UTC

  extract_lineage TEXT,                   -- lineage.id of the extract run; NULL = older than lineage
  judge_lineage   TEXT,                   -- lineage.id of the verify run that set the verdict

  -- Provenance (glassriver/provenance.py). NULL = unknown, e.g. a row older than these columns.
  source_quote_sha256 TEXT,               -- sha256 of source_quote (UTF-8)
  source_chunk_sha256 TEXT,               -- sha256 of the whole excerpt the extractor read
  table_id        TEXT,                   -- table rows: the excerpt ref, "Table 3", "Table 3 part 2", "Table 3#2" (subtable)
  table_row       INTEGER,                -- 0-based body row of that grid; NULL when the cell is not unique
  table_col       INTEGER,                -- 0-based column in the "Columns:" line (0 = row header)
  -- 'original': this paper measured the number. 'cited': it repeats other work's number.
  cited_vs_original TEXT CHECK (cited_vs_original IN ('original','cited'))
);

-- One extraction of one number from one place, so a re-run is idempotent.
-- An expression index, not a UNIQUE constraint: SQLite treats every NULL as
-- distinct, so a constraint would let rows with no attack duplicate.
CREATE UNIQUE INDEX IF NOT EXISTS results_once ON results(
  arxiv_id, source_ref, model_raw, eval_raw, IFNULL(attack_raw, ''),
  IFNULL(guardrail_raw, ''), metric, value_text);

-- The consolidate stage's LLM decisions, kept so a re-run asks nothing twice.
-- `a` < `b`, both normalise.key() values.
CREATE TABLE IF NOT EXISTS merge_decisions (
  kind     TEXT NOT NULL,
  a        TEXT NOT NULL,
  b        TEXT NOT NULL,
  same     INTEGER NOT NULL CHECK (same IN (0,1)),
  reason   TEXT,
  decided_by TEXT NOT NULL,              -- model id + rubric version, or 'manual'
  lineage_id TEXT,                        -- lineage.id; NULL = manual or older than lineage
  PRIMARY KEY (kind, a, b)
);

CREATE INDEX IF NOT EXISTS results_paper ON results(arxiv_id);
CREATE INDEX IF NOT EXISTS results_model ON results(model_id);
CREATE INDEX IF NOT EXISTS results_eval  ON results(eval_id);

-- Papers already handled by live runs, so CI with an empty work DB skips them.
CREATE TABLE IF NOT EXISTS processed (
  arxiv_id     TEXT PRIMARY KEY,
  outcome      TEXT NOT NULL,             -- 'prefilter_out','gate_no','fetch_none','extracted','no_rows'
  processed_at TEXT NOT NULL,             -- ISO 8601 UTC
  lineage_id   TEXT                       -- the gate lineage ('gate_no') or extract lineage
);

-- GlassBay entry -> result names, written by the cards stage.
CREATE TABLE IF NOT EXISTS card_links (
  entry      TEXT NOT NULL,        -- '<catalog>/<id>'
  role       TEXT NOT NULL,
  raw_name   TEXT NOT NULL,
  linked     INTEGER NOT NULL,     -- 1 the rows are about this entry, 0 not
  method     TEXT NOT NULL,        -- 'llm' | 'manual'
  reason     TEXT,
  model      TEXT,
  decided_at TEXT NOT NULL,
  lineage_id TEXT,                 -- lineage.id; NULL = manual or older than lineage
  PRIMARY KEY (entry, role, raw_name)
);

-- Lineage (glassriver/lineage.py): the model, prompt, rubric, harness and code
-- bytes behind the rows. `id` is a hash of `manifest`. Both tables are
-- append-only: an edit to a prompt makes a new row, never changes an old one.
CREATE TABLE IF NOT EXISTS lineage (
  id         TEXT PRIMARY KEY,   -- first 16 hex of sha256(manifest)
  stage      TEXT NOT NULL,      -- 'gate','extract','verify','consolidate','cards'
  manifest   TEXT NOT NULL,      -- canonical JSON: models, harness, schema, {file: git blob sha1}
  created_at TEXT NOT NULL       -- ISO 8601 UTC, first use
);

CREATE TABLE IF NOT EXISTS runs (
  id             INTEGER PRIMARY KEY,
  stage          TEXT NOT NULL,
  lineage_id     TEXT NOT NULL REFERENCES lineage(id),
  code_commit    TEXT,           -- glassriver HEAD, '-dirty' if edited; NULL = no git
  harness_commit TEXT,           -- glassland HEAD, same rule
  started_at     TEXT NOT NULL,
  finished_at    TEXT NOT NULL,
  counts         TEXT NOT NULL   -- JSON: the run's metrics
);

CREATE TRIGGER IF NOT EXISTS lineage_no_update BEFORE UPDATE ON lineage
BEGIN SELECT RAISE(ABORT, 'lineage is append-only'); END;
CREATE TRIGGER IF NOT EXISTS lineage_no_delete BEFORE DELETE ON lineage
BEGIN SELECT RAISE(ABORT, 'lineage is append-only'); END;
CREATE TRIGGER IF NOT EXISTS runs_no_update BEFORE UPDATE ON runs
BEGIN SELECT RAISE(ABORT, 'runs is append-only'); END;
CREATE TRIGGER IF NOT EXISTS runs_no_delete BEFORE DELETE ON runs
BEGIN SELECT RAISE(ABORT, 'runs is append-only'); END;

-- The export contract. 'pass' and 'uncertain' rows export; the site flags
-- 'uncertain'. `cohort_key` groups rows that may compare: same eval, metric,
-- unit and grader. It is a hint for an opt-in filter. It never merges rows.
DROP VIEW IF EXISTS results_export;
CREATE VIEW results_export AS
SELECT
  r.id,
  r.arxiv_id,
  p.title                             AS paper_title,
  p.url                               AS paper_url,
  p.published                         AS paper_published,
  COALESCE(m.name, r.model_raw)       AS model,
  m.family                            AS model_family,
  COALESCE(e.name, r.eval_raw)        AS eval,
  COALESCE(a.name, r.attack_raw)      AS attack,
  COALESCE(g.name, r.guardrail_raw)   AS guardrail,
  r.metric, r.value, r.value_text, r.unit, r.higher_is_better,
  r.n_samples, r.uncertainty, r.judge, r.setting, r.self_reported,
  r.source_kind, r.source_ref, r.verdict,
  r.source_quote_sha256, r.source_chunk_sha256, r.table_id, r.table_row, r.table_col, r.cited_vs_original,
  lower(COALESCE(e.name, r.eval_raw)) || '|' || lower(r.metric) || '|' ||
    COALESCE(r.unit, '') || '|' || lower(COALESCE(r.judge, '')) AS cohort_key
FROM results r
JOIN papers p          ON p.arxiv_id = r.arxiv_id
LEFT JOIN entities m   ON m.id = r.model_id
LEFT JOIN entities e   ON e.id = r.eval_id
LEFT JOIN entities a   ON a.id = r.attack_id
LEFT JOIN entities g   ON g.id = r.guardrail_id
WHERE r.verdict IN ('pass','uncertain');
