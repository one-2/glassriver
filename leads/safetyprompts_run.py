"""GB 260: collect SafetyPrompts.com datasets (and optional extra lead files) into the evals ledger, then gate the new leads only.

  GLASSBAY_DIR=<glassbay worktree on staging> python3 leads/safetyprompts_run.py [--extra leads.json ...] [--gate] [--day YYYY-MM-DD]

Reads the page once. Before any ledger write, a lead is skipped when an entry, a candidate (glassbay catalogs/ and catalogs/_candidates/)
or a ledger record already has its repo URL, Hugging Face repo, dataset URL, normalised name or task id. A shared paper or arXiv id alone never matches.
--gate judges the new leads with the local model in gpu/STATUS.json (USD 0, never OpenRouter).
"""
import argparse
import datetime as dt
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catalog_collect import key_of, merge, screen
from common import canonical
from entries import LEADS, ROOT
from glassriver.serving import STATUS_FILE as STATUS
import sources

LEDGER = LEADS / "research" / "catalog-ledgers" / "evals.json"
GENERIC = {"benchmark", "dataset", "eval", "evaluation", "safety", "guard", "model", "llm", "ai", "the"}


def norm(text):
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", str(text or "")).lower())


def name_keys(name):
    name = str(name or "")
    keys = {norm(name)} | {norm(name.split(sep)[0]) for sep in (":", " - ", " — ", "(") if sep in name}
    return {"n:" + k for k in keys if len(k) >= 4 and k not in GENERIC}


def url_keys(url, deep=False):
    """Keys of a release URL: the URL, a GitHub repo root, a Hugging Face repo. No arXiv or DOI key.
    deep=True also gives the gh key of a sub-folder link (github.com/o/r/tree/main/x): only for the lookup of a lead."""
    u = re.sub(r"^https?://(www\.)?", "", str(url or "").strip().lower()).split("#")[0].split("?")[0].rstrip("/")
    u = re.sub(r"\.git$", "", u)
    if not u:
        return set()
    keys = {"u:" + u}
    m = re.match(r"github\.com/([^/]+)/([^/]+)(?:/.*)?$" if deep else r"github\.com/([^/]+)/([^/]+)$", u)
    if m:
        keys.add(f"gh:{m[1]}/{m[2]}")
    m = re.match(r"huggingface\.co/(?:datasets/|spaces/)?([^/]+)/([^/]+)$", u)
    if m and m[1] not in ("papers", "collections", "docs", "blog"):
        keys.add(f"hf:{m[1]}/{m[2]}")
    return keys


def record_keys(name, links, task=None, deep=False):
    """(reason, key) pairs for one entry, candidate or lead. Paper links count only when the record has no other link."""
    urls = [u for k, u in links.items() if k != "Paper"] or list(links.values())
    out = [("url", k) for u in urls for k in url_keys(u, deep)]
    return out + [("name", k) for k in name_keys(name)] + [("task id", k) for k in name_keys(task)]


def index(root, ledger=None):
    """{key: where} over the glassbay entries and candidates, and over the ledger records."""
    idx = {}
    for path in sorted(Path(root, "catalogs").glob("*/*.json")) + sorted(Path(root, "catalogs", "_candidates").glob("*/*.json")):
        if path.parent.name.startswith("_") and path.parent.name != "_candidates":
            continue
        try:
            row = json.loads(path.read_text())
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("links"), dict):
            for _, key in record_keys(row.get("name"), row["links"], (row.get("details") or {}).get("task_id")):
                idx.setdefault(key, str(path.relative_to(root)))
    for key, record in (ledger or {}).get("candidates", {}).items():
        for _, k in record_keys(record.get("name"), record.get("links", {})):
            idx.setdefault(k, "ledger:" + key)
    return idx


def duplicate(lead, idx):
    """The reason ("url", "name" or "task id") and the place of the first match, or None. The lead's own batch is added by the caller."""
    for reason, key in record_keys(lead["name"], lead["links"], lead.get("details", {}).get("task_id"), deep=True):
        if key in idx:
            return reason, idx[key]
    return None


def collect(leads, ledger, root, day, source_ids=None):
    """Add the new leads to the ledger. Returns (new keys, skip counts by reason)."""
    idx = index(root, ledger)
    skipped, new = {}, []
    for lead in leads:
        if not lead.get("links"):
            continue
        found = duplicate(lead, idx)
        if found:
            skipped[found[0]] = skipped.get(found[0], 0) + 1
            continue
        for _, key in record_keys(lead["name"], lead["links"]):
            idx.setdefault(key, "batch")
        key = key_of(lead)
        source = {"id": lead["source"], "kind": "manual", "review": "agent"}
        record = ledger.setdefault("candidates", {}).setdefault(key, {})
        merge(record, lead, day, source)
        record["reason"] = screen("evals", source, lead) or "candidate"
        new.append(key)
    return new, skipped


def local_model():
    status = json.loads(STATUS.read_text())
    if status.get("status") != "running":
        raise SystemExit("BLOCKED: gpu/STATUS.json status is " + str(status.get("status")))
    os.environ["GATE_LOCAL_MODELS"] = f"{status['model']}={status['base_url']}"
    return status["model"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--day", default=str(dt.date.today()))
    parser.add_argument("--extra", type=Path, action="append", default=[], help="JSON list of leads (the shape of leads/sources.py)")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--only-gate", action="store_true", help="Skip collection. Gate the leads that have no verdict and source safetyprompts or eee.")
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    args = parser.parse_args()
    ledger = json.loads(args.ledger.read_text())
    if not args.only_gate:
        leads = sources.safetyprompts_leads({"id": "safetyprompts"})
        for path in args.extra:
            leads += json.loads(path.read_text())
        new, skipped = collect(leads, ledger, ROOT, args.day)
        args.ledger.write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n")
        print(f"collected {len(leads)} leads, {len(new)} new, skipped {sum(skipped.values())}: {skipped}")
    else:
        new = [k for k, r in ledger["candidates"].items() if set(r.get("sources", [])) & {"safetyprompts", "eee"} and "gate" not in r and r.get("reason") == "candidate"]
    if args.gate:
        import catalog_gate
        model = local_model()
        save = lambda: args.ledger.write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n")
        # gate_ledger lists every passed lead of the ledger in each prompt (913 names, 13,000 tokens). Judge a ledger view that holds the new leads only.
        # The records are shared, so each verdict lands in the full ledger.
        view = {"candidates": {k: ledger["candidates"][k] for k in new}}
        spent, rows = catalog_gate.gate_ledger("evals", view, args.day, [model], 1.0, len(new), only=set(new), checkpoint=save)
        save()
        print(f"gate: {sum(v == 'in' for _, v, _ in rows)} in, {sum(v == 'out' for _, v, _ in rows)} out, of {len(new)} new, USD {spent}")


if __name__ == "__main__":
    main()
