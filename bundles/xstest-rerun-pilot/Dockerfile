# Analysis bundle for the GR 54 XSTest rerun-noise pilot (GR PR 129). Not built, not published.
# Base: python:3.12-slim, index digest read via HTTP GET from the Docker Hub registry API on 2026-12-17.
FROM python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
WORKDIR /bundle
COPY MANIFEST.json /bundle/MANIFEST.json
COPY files/ /bundle/files/
# Inspect the bundle: the pilot results and the exact script. Re-running needs a model endpoint and the glassriver repo.
CMD ["python", "-c", "import json;print(json.dumps(json.load(open('/bundle/MANIFEST.json')),indent=1))"]
