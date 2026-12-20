"""Collect, screen and rank catalog leads into one ledger per catalog. Never execute fetched content.

See docs/discovery-evals.md, discovery-guardrails.md, discovery-interp.md and discovery-datasets.md.
Daily mode searches new releases: Hugging Face by creation date, arXiv in a submission window.
Backfill mode searches the most used releases: Hugging Face by downloads, arXiv by relevance.
Usage:
  python3 leads/catalog_collect.py LEDGER_DIR [--day YYYY-MM-DD] [--days 2] [--backfill] [--pending pending.json]
"""
import argparse
import datetime as dt
import json
import re
from pathlib import Path

from common import canonical
from entries import CATALOG_SPECS, LEADS, ROOT, SPEC, entry_paths
import scrape_catalog

COOLDOWN_DAYS = 28
SHORTLIST = 8
KEEP_RUNS = 60
# The interp spec rejects a release with no paper and fewer downloads than this. An assumption: see discovery-interp.md.
SMALL_RELEASE = 100
QUANTIZED = re.compile(r"gguf|\bawq\b|gptq|exl2|\bmlx\b|bnb|int4|int8|4bit|8bit|onnx|-fp8\b|quant", re.I)
# arXiv leads need a topic word in the title or abstract. So do interp Hugging Face leads, in the name or tags,
# because the search term "sae" also matches names such as "Saegus".
SIGNAL = {
    "evals": re.compile(r"benchmark|evaluat|test suite|\beval", re.I),
    "guardrails": re.compile(r"classif|guard|moderat|detect|filter|monitor|safeguard", re.I),
    "interp": re.compile(r"sparse.?autoencoder|(?<![a-z])saes?(?![a-z])|transcoder|crosscoder|(?<![a-z])prob(es?|ing)(?![a-z])|steering|circuit|dictionary.?learning|saelens|gemma.?scope", re.I),
    "incidents": re.compile(r"incident|transcript|audit|failure|harm", re.I),
    "environments": re.compile(r"multi[\s\-–—]*agent|simulat|environment|negotiat|bargain|auction|testbed|agent societ|role[\s-]*play", re.I),
    # GR 105. A broad topic word screens out the clearly unrelated; the gate judges the rest.
    "mitigations": re.compile(r"monitor|control|oversight|defen[cs]e|safeguard|sandbox|protocol|sabotage|runtime|firewall|permission|intervention|guardrail", re.I),
    "taxonomies": re.compile(r"taxonom|threat model|risk (repository|categor|framework|landscape)|failure (mode|taxonom)|typolog|attack (surface|taxonom)|hazard", re.I),
    "modelcards": re.compile(r"model card|system card|safety (evaluation|eval|assessment)|technical report|red.?team", re.I),
}
# Collect planned Environments leads only when explicitly requested. Validation and discovery still use the active catalogues.
COLLECTABLE = set(SPEC["catalogs"]) | ({"environments"} & CATALOG_SPECS.keys())
# Sources that list papers. A paper needs a topic word in its title or abstract.
PAPERS = {"arxiv", "openalex", "neurips", "acl-anthology"}
RELEASE = re.compile(r"releas|open.source|publicly available|we provide|code (is|and)|github\.com|huggingface\.co", re.I)


SEEDS = LEADS / "research" / "seed-leads"


def seed_leads(source, **_):
    """Leads that a person or an agent listed by hand for a `manual` source: research/seed-leads/<source id>.json.
    Each item has `name` and `links`, and may set `review` ("agent" runs the gate), `view` and `snippet`.
    A source with no seed file is not scraped."""
    rows = json.loads((SEEDS / f"{source['id']}.json").read_text())
    return [{"source": source["id"], "name": row["name"], "links": row["links"], "details": {},
             **{k: row[k] for k in ("review", "view") if k in row},
             "lead": {k: row[k] for k in ("released", "snippet") if k in row}} for row in rows]


def collector_for(source):
    if source["kind"] == "manual" and (SEEDS / f"{source['id']}.json").exists():
        return seed_leads
    return scrape_catalog.COLLECTORS.get(source["kind"])


def key_of(lead):
    """The ledger key: the canonical URL of the release itself. Many releases cite one paper,
    so the paper is the key only for an arXiv lead, which has no other link."""
    for label in ("Weights", "Dataset", "Code", "Source", "Project", "Paper"):
        if label in lead["links"]:
            return canonical(lead["links"][label])
    return canonical(next(iter(lead["links"].values())))


def known_urls(pending=()):
    urls = set()
    for path in entry_paths(ROOT):
        urls.update(canonical(u) for u in json.loads(path.read_text())["links"].values())
    for row in pending:
        urls.update(canonical(u) for u in row["links"].values())
    return urls


def screen(catalog, source, lead):
    """Return a rejection reason that needs no judgment, or None. The agent decides the rest."""
    meta = lead.get("lead", {})
    text = lead["name"] + " " + meta.get("snippet", "")
    if source["kind"] in PAPERS:
        if not SIGNAL[catalog].search(text):
            return "no topic signal"
        if source["kind"] in ("arxiv", "openalex") and catalog in ("interp", "guardrails") and not (RELEASE.search(text) or meta.get("artifacts")):
            return "no-artifact"
    if catalog in ("guardrails", "interp") and QUANTIZED.search(lead["name"]):
        return "quantization"
    if catalog == "interp" and source["kind"] == "hf-hub" and not SIGNAL["interp"].search(lead["name"] + " " + " ".join(meta.get("tags", []))):
        return "no topic signal"
    if catalog == "interp" and source["kind"] == "hf-hub" and "Paper" not in lead["links"] and (meta.get("downloads") or 0) < SMALL_RELEASE:
        return "small-release"
    return None


def rank(row):
    """Sort key. A linked paper with public weights, data or code first, then downloads, then newest."""
    links = row["links"]
    complete = "Paper" in links and bool({"Weights", "Dataset", "Code"} & set(links) or row.get("artifacts"))
    released = int((row.get("released") or "0").replace("-", "") or 0)
    return (not complete, -(row.get("downloads") or row.get("stars") or row.get("cited") or 0), -released, row["key"])


def merge(record, lead, day, source):
    meta = lead.get("lead", {})
    record.setdefault("first", day)
    record["last"] = day
    record["name"] = lead["name"][:200]
    record["sources"] = sorted(set(record.get("sources", [])) | {source["id"]})
    record["queries"] = sorted(set(record.get("queries", [])) | ({meta["query"]} if meta.get("query") else set()))
    record["review"] = "agent" if "agent" in (record.get("review"), source["review"]) else "human"
    record["links"] = {**lead["links"], **record.get("links", {})}
    for name in ("details", "base_model", "base_model_url", "license", "params", "view"):
        if lead.get(name):
            record[name] = lead[name]
    for name in ("downloads", "likes", "stars", "cited", "released", "snippet", "artifacts", "tags"):
        if meta.get(name) not in (None, "", []):
            record[name] = meta[name]


def run(catalog, ledger, day, mode, known, fetch=None, limit=None, window=7, only=None):
    """One collection run over every source of the catalog. Updates and returns the ledger."""
    records = ledger.setdefault("candidates", {})
    coverage = []
    end = dt.date.fromisoformat(day)
    for source in CATALOG_SPECS[catalog]["sources"]:
        if only and source["id"] not in only:
            continue
        log = {"source": source["id"], "kind": source["kind"], "review": source["review"], "status": "incomplete", "count": 0}
        coverage.append(log)
        collector = collector_for(source)
        if not collector:
            log["status"] = "not scraped: " + source.get("note", "read the public page by hand")[:160]
            continue
        options = {"limit": limit or (100 if mode == "backfill" else 25)}
        if source["kind"] == "hf-hub":
            options["sort"] = "downloads" if mode == "backfill" else "createdAt"
        if source["kind"] == "arxiv" and mode == "daily":
            options.update(since=f"{end - dt.timedelta(days=window - 1):%Y%m%d}", until=f"{end:%Y%m%d}")
        if fetch:
            options["fetch"] = fetch
        try:
            for lead in collector(source, **options):
                if not lead["links"]:
                    continue
                key = key_of(lead)
                log["count"] += 1
                record = records.setdefault(key, {})
                merge(record, lead, day, {**source, "review": lead.get("review", source["review"])})
                urls = {canonical(u) for u in record["links"].values()}
                # A lead that the gate ruled out stays out, however often a source lists it again.
                record["reason"] = ("published" if urls & known else record.get("decision")
                                    or ("gated-out" if record.get("gate", {}).get("verdict") == "out" else None)
                                    or screen(catalog, source, lead) or ("candidate" if record["review"] == "agent" else "human-review"))
            log["status"] = "bounded sample" if log["count"] else "empty or parser mismatch"
        except (OSError, ValueError, KeyError, TypeError, AttributeError, scrape_catalog.ET.ParseError) as exc:
            log["error"] = str(exc)[:160]
    drop_shadowed(records)
    shortlist, human = choose(records, day)
    for row in shortlist:
        records[row["key"]]["suggested"] = day
    ledger.setdefault("runs", []).append({"day": day, "mode": mode, "coverage": coverage, "shortlist": shortlist, "human": human,
                                          "counts": counts(records)})
    ledger["runs"] = ledger["runs"][-KEEP_RUNS:]
    return ledger


def drop_shadowed(records):
    """Drop an unjudged lead when another lead holds all its URLs and more. A richer reader then replaces a poorer one,
    for example an Inspect lead with only a Code link, once the same eval has its paper and dataset. Judged leads stay."""
    urls = {key: {canonical(u) for u in record["links"].values()} for key, record in records.items()}
    owners = {}
    for key, found in urls.items():
        for url in found:
            owners.setdefault(url, []).append(key)
    for key, record in list(records.items()):
        if record.get("gate") or record.get("attempts") or record.get("decision") or not urls[key] or record["reason"] == "published":
            continue
        others = set.intersection(*(set(owners[u]) for u in urls[key])) - {key}
        if any(urls[o] > urls[key] for o in others):
            del records[key]


def choose(records, day):
    """Agent leads by rank, least recently suggested first. Leads screened out within the cooldown wait."""
    cutoff = str(dt.date.fromisoformat(day) - dt.timedelta(days=COOLDOWN_DAYS))
    rows = []
    for key, record in records.items():
        if record["reason"] not in ("candidate", "human-review") or record.get("screened_out", "") > cutoff:
            continue
        rows.append({"key": key, **{k: record.get(k) for k in ("name", "links", "sources", "downloads", "stars", "cited", "released", "snippet",
                                                                  "artifacts", "details", "base_model", "license", "params", "tags")},
                     "suggested": record.get("suggested", ""), "review": record["review"]})
    rows = [{k: v for k, v in row.items() if v not in (None, "", [], {})} | {"suggested": row["suggested"]} for row in rows]
    agent = sorted((r for r in rows if r["review"] == "agent"), key=lambda r: (r["suggested"], rank(r)))
    human = sorted((r for r in rows if r["review"] == "human"), key=lambda r: (r["suggested"], rank(r)))
    trim = lambda r: {k: v for k, v in r.items() if k not in ("suggested", "review")}
    return [trim(r) for r in agent[:SHORTLIST]], [trim(r) for r in human[:SHORTLIST]]


def counts(records):
    out = {}
    for record in records.values():
        out[record["reason"]] = out.get(record["reason"], 0) + 1
    return dict(sorted(out.items()))


def collection_mode():
    """"test" keeps the ledgers at the sample that the first backfill made. "prod" lets a backfill read every source in full."""
    path = LEADS / "research" / "collection-mode.json"
    return json.loads(path.read_text()).get("mode", "test") if path.exists() else "test"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ledgers", type=Path)
    parser.add_argument("--day", default=str(dt.date.today()))
    parser.add_argument("--days", type=int, default=7, help="arXiv submission window in daily mode. arXiv lists papers a day or more after submission")
    parser.add_argument("--backfill", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--pending", type=Path, help="JSON array of entries in open pull requests")
    parser.add_argument("--catalog", choices=sorted(COLLECTABLE), action="append")
    parser.add_argument("--source", action="append", help="Read this source only. Repeat for several. Use with --backfill --force to fill one source")
    parser.add_argument("--force", action="store_true", help="Backfill even when research/collection-mode.json says test")
    args = parser.parse_args()
    if args.backfill and not args.force and collection_mode() != "prod":
        print("Collection mode is test, so a backfill does nothing. Set research/collection-mode.json to prod, or use --force, optionally with --source.")
        return
    args.ledgers.mkdir(parents=True, exist_ok=True)
    known = known_urls(json.loads(args.pending.read_text()) if args.pending else [])
    for catalog in args.catalog or SPEC["catalogs"]:
        path = args.ledgers / f"{catalog}.json"
        ledger = json.loads(path.read_text()) if path.exists() else {}
        run(catalog, ledger, args.day, "backfill" if args.backfill else "daily", known, limit=args.limit, window=args.days, only=set(args.source or []))
        path.write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n")
        last = ledger["runs"][-1]
        print(f"## {catalog}: {len(last['shortlist'])} agent leads, {len(last['human'])} human leads, {last['counts']}")
        for row in last["coverage"]:
            print(f"- {row['source']} ({row['kind']}): {row['status']}, {row['count']} leads" + (f", error {row['error']}" if row.get("error") else ""))


if __name__ == "__main__":
    main()
