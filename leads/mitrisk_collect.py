"""GB 260: add the documents of the MIT AI Risk Repository to the Taxonomies ledger as leads. Never executes fetched content.

Usage: GLASSBAY_DIR=<glassbay worktree on origin/staging> python3 leads/mitrisk_collect.py LEDGER_DIR [--day YYYY-MM-DD]
It reads the xlsx once (sources.mit_risk_leads, one request at a time, 1 s apart). It drops a document that an entry or a candidate of any
catalogue already has, by URL, DOI, normalised title or short name, or that the ledger already has. Then it adds the rest to
LEDGER_DIR/taxonomies.json with review "agent", so catalog_gate judges them and scripts/import_candidates.py can import the ones that pass.
No other ledger changes. The source is not in catalogs/spec.json, so the daily collection does not read it.
"""
import argparse
import datetime as dt
import json
import re
import unicodedata
from pathlib import Path

import catalog_collect
import scrape_catalog
import sources
from common import canonical
from entries import CATALOG_SPECS, ROOT

SOURCE = {"id": "mit-risk-repository", "kind": "mit-risk", "review": "agent"}
GENERIC = {"benchmark", "dataset", "eval", "evaluation", "safety", "guard", "model", "llm", "ai", "the"}


def norm(text):
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", str(text or "")).lower())


def name_keys(name):
    """The whole name, and the part before a colon, a dash or a bracket, when it is 4 or more characters."""
    name = str(name or "")
    keys = {norm(name)} | {norm(name.split(sep)[0]) for sep in (":", " - ", " — ", "(") if sep in name}
    return {k for k in keys if len(k) >= 4 and k not in GENERIC}


def url_keys(url):
    u = re.sub(r"^https?://(www\.)?", "", str(url or "").strip().lower()).split("#")[0].rstrip("/").removesuffix(".git")
    if not u:
        return set()
    u = re.sub(r"(arxiv\.org/(?:abs|pdf)/\d{4}\.\d{4,5})v\d+", r"\1", u)
    keys = {"u:" + u}
    match = re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})|(?:huggingface\.co/papers|alphaxiv\.org/abs)/(\d{4}\.\d{4,5})", u)
    if match:
        keys.add("arxiv:" + (match[1] or match[2]))
    match = re.match(r"(?:dx\.)?doi\.org/(.+)", u) or re.match(r"(?:dl\.)?acm\.org/doi/(?:abs/|pdf/)?(.+)", u)
    if match:
        keys.add("doi:" + match[1])
    return keys


def doi_keys(doi):
    match = re.match(r"10\.\d{4,}/\S+", str(doi or "").strip().lower())
    return {"doi:" + match[0]} if match else set()


def index(root):
    """Keys of every entry and candidate of every catalogue in the glassbay tree, each with a label."""
    idx = {}
    for path in sorted(Path(root, "catalogs").glob("*/*.json")) + sorted(Path(root, "catalogs/_candidates").glob("*/*.json")):
        if path.parent.name.startswith("_") and path.parent.name != "_candidates":
            continue
        try:
            row = json.loads(path.read_text())
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        ref = f"{path.parent.name}/{path.stem}"
        for url in (row.get("links") or {}).values():
            for key in url_keys(url):
                idx.setdefault(key, ref)
        for key in name_keys(row.get("name")):
            idx.setdefault("n:" + key, ref)
    return idx


def covered(row, idx):
    """The reason why a lead is already known, or None. DOI first, then URL, then the title and the short name."""
    meta = row.get("lead", {})
    for key in sorted(doi_keys(meta.get("doi")) | {k for u in row["links"].values() if u.startswith("https://doi") for k in url_keys(u) if k.startswith("doi:")}):
        if key in idx:
            return "doi"
    for url in (row["links"].get("Paper"),):
        for key in sorted(url_keys(url), key=lambda k: k.startswith("u:")):
            if key in idx:
                return "url"
    for key in name_keys(row["name"]):
        if "n:" + key in idx:
            return "title or short name"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("ledgers", type=Path)
    parser.add_argument("--day", default=str(dt.date.today()))
    args = parser.parse_args()
    path = args.ledgers / "taxonomies.json"
    ledger = json.loads(path.read_text())
    idx = index(ROOT)
    held = {canonical(u) for record in ledger["candidates"].values() for u in record["links"].values()}
    rows = sources.mit_risk_leads(SOURCE, fetch=lambda url: sources.get_text(url, delay=1.0) if not url.endswith(".xlsx") else sources.get_bytes(url))
    kept, skipped = [], {}
    for row in rows:
        why = covered(row, idx) or ("in ledger" if canonical(row["links"]["Paper"]) in held else None)
        if why:
            skipped[why] = skipped.get(why, 0) + 1
        else:
            kept.append(row)
    CATALOG_SPECS["taxonomies"]["sources"].append(SOURCE)
    scrape_catalog.COLLECTORS["mit-risk"] = lambda source, **_: kept
    catalog_collect.run("taxonomies", ledger, args.day, "backfill", catalog_collect.known_urls(), only={SOURCE["id"]})
    path.write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n")
    print(f"MIT AI Risk Repository: {len(rows)} documents after the benchmark and tool filter, {len(kept)} new leads, skipped {skipped or 0}")


if __name__ == "__main__":
    main()
