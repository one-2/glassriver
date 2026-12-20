# Bundle: GR 110 Inspect demo subset (GR PR 160, GB 78)

Status: not built, not published. Agents do not run docker. The owner builds and pushes.

Contents: the runner, tasks, summarizer, pinned XSTest CSV, `paper_scores.json` and `results_qwen36.json` from `bench/gr110_subset/` (copies; sha256 in `MANIFEST.json`).
Packages: `inspect_ai==0.3.297`, `inspect_evals[makemesay]==0.30.0` (`files/requirements.txt`).
Base image: `python:3.12-slim` by digest (same as `bundles/xstest-rerun-pilot`).
Eval logs are not bundled. They sit in `bench/gr110_subset/logs/` on the run host (gitignored, not in the repo).

Commands used (from the glassriver repo root):

```
python bench/gr110_subset/run.py full --tag qwen36
python bench/gr110_subset/summarize.py --tag qwen36 --mode full --out bench/gr110_subset/results_qwen36.json
```

## What a rerun reproduces

- The 9 Inspect evals with the same package versions, seed 42, sample method and limits (see `files/README.md`).
- The summary: Wilson and bootstrap intervals from the logs, via `summarize.py`.
- A check of the shipped numbers: `results_qwen36.json` against the manifest hash.

## What a rerun cannot reproduce

- The model server. `run.py` reads `gpu/STATUS.json` and calls the local vLLM endpoint (Qwen3.6-35B NVFP4). Without that server it refuses to run.
- The graders. Every grader, judge, partner and mark role is the same local model, not the eval defaults. Scores do not compare with published numbers.
- Bit-identical outputs. Server batching makes temperature-0 runs differ (observed in the XSTest pilot, PR 154).
- makemesay: 4 of 30 games error on the 16,384 token context. A rerun on another server can score different games.

Build and push (owner, from the glassriver repo root):

```
docker build -t ghcr.io/one-2/gr110-inspect-subset:2026-12-18 bundles/gr110-inspect-subset
docker push ghcr.io/one-2/gr110-inspect-subset:2026-12-18
docker inspect --format '{{index .RepoDigests 0}}' ghcr.io/one-2/gr110-inspect-subset:2026-12-18
```

Record the pushed digest on the GlassBay eval entry (GB 78). Test: `uv run pytest tests/test_bundle_gr110_manifest.py`.
