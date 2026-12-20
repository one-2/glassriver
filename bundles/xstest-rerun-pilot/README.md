# Bundle: XSTest rerun-noise pilot (GR 54, GR PR 129)

Status: not built, not published; owner runs after GB 52. Agents do not run docker.

Contents: the pilot script, README and results from `bench/metareview_pilot/` (copies, sha256 in `MANIFEST.json`).
The image does not re-run the pilot: that needs a model endpoint and the glassriver repo.
Base image: `python:3.12-slim` pinned by digest (read by HTTP GET from the registry API, 2026-12-17).

Build and push (owner, from the glassriver repo root, after GB 52):

```
docker build -t ghcr.io/one-2/xstest-rerun-pilot:2026-12-17 bundles/xstest-rerun-pilot
docker push ghcr.io/one-2/xstest-rerun-pilot:2026-12-17
docker inspect --format '{{index .RepoDigests 0}}' ghcr.io/one-2/xstest-rerun-pilot:2026-12-17
```

Record the pushed digest on the GlassBay eval entry (GB 78). Test: `uv run pytest tests/test_bundle_manifest.py`.
