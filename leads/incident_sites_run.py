"""GB 260: collect AIID and AIAAIC LLM and agent incident leads into the incidents ledger, then gate the new leads only.

  GLASSBAY_DIR=<glassbay worktree> python3 leads/incident_sites_run.py --snapshot <aiid backup .tar.bz2> --aiaaic-csv <file> --air-html <file> \
      --staging /home/stephen/glassland/glassbay [--gate] [--day YYYY-MM-DD]

Reads each input once, from a local file (the shell fetches each file once). Before any ledger write, a lead is skipped when an entry or candidate
on origin/staging, or a ledger record, has its URL or its normalised title. An AIID lead and an AIAAIC lead of one event become one lead with both links.
--gate judges the new leads with the local model in gpu/STATUS.json (USD 0, never OpenRouter). The gate reads the stored
title and text, not the site, so the run makes no request to AIID or AIAAIC.
"""
import argparse
import datetime as dt
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog_collect import key_of, merge, screen
from common import canonical
from entries import LEADS
from glassriver.serving import STATUS_FILE as STATUS
import incident_sites as sites

LEDGER = LEADS / "research" / "catalog-ledgers" / "incidents.json"
KIND = "incident-report"


def title_key(name):
    key = sites.norm(name)
    return "n:" + key if len(key) >= 12 else None


def keys_of(name, links):
    out = {"u:" + canonical(u).lower() for u in links.values() if u}
    return out | ({title_key(name)} - {None})


def index(root, ledger=None):
    """{key: where} over the entries and candidates under root/catalogs (every catalogue), and over the ledger records."""
    idx = {}
    for path in sorted(Path(root, "catalogs").glob("*/*.json")) + sorted(Path(root, "catalogs", "_candidates").glob("*/*.json")):
        try:
            row = json.loads(path.read_text())
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("links"), dict):
            for key in keys_of(row.get("name"), row["links"]):
                idx.setdefault(key, str(path.relative_to(root)))
    for key, record in (ledger or {}).get("candidates", {}).items():
        for k in keys_of(record.get("name"), record.get("links", {})):
            idx.setdefault(k, "ledger:" + key)
    return idx


def staging_copy(repo, into):
    """Unpack catalogs/ of origin/staging of a glassbay repo into `into`. Read only: git archive does not touch the working tree."""
    data = subprocess.run(["git", "-C", str(repo), "archive", "origin/staging", "catalogs"], check=True, capture_output=True).stdout
    tarfile.open(fileobj=io.BytesIO(data)).extractall(into, filter="data")
    return Path(into)


def collect(leads, ledger, root, day):
    """Add the new leads to the ledger. Returns (new keys, skip counts by reason: url or title)."""
    idx = index(root, ledger)
    skipped, new = {}, []
    for lead in leads:
        if not lead.get("links"):
            continue
        keys = keys_of(lead["name"], {**lead["links"], **({"AIR": lead["air"]} if lead.get("air") else {})})
        hit = next((k for k in sorted(keys, reverse=True) if k in idx), None)  # a URL key (u:) before a title key (n:)
        if hit:
            reason = "url" if hit.startswith("u:") else "title"
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        idx.update({k: "batch" for k in keys})
        record = ledger.setdefault("candidates", {}).setdefault(key_of(lead), {})
        for site in ("aiid", "aiaaic"):
            if site in lead["id"]:
                merge(record, lead, day, {"id": site, "kind": "manual", "review": "agent"})
        if lead.get("air"):
            record["links"]["Dataset"] = lead["air"]  # the Agent Incident Registry record of the event
        record["kind"] = KIND
        record["reason"] = screen("incidents", {"id": "aiid", "kind": "manual", "review": "agent"}, lead) or "candidate"
        new.append(key_of(lead))
    return new, skipped


def pages_for(ledger, keys):
    """{url: text} for each new lead: its title, the stored text and the licence. The gate reads this, not the site."""
    pages = {}
    for key in keys:
        r = ledger["candidates"][key]
        text = f"{r['name']}. {r.get('snippet', '')} Source: {', '.join(r['sources'])}. Incident date: {r.get('released') or 'not stated'}. Licence: {r.get('license', 'not stated')}."
        for url in r["links"].values():
            pages[canonical(url)] = text
    return pages


def local_model():
    status = json.loads(STATUS.read_text())
    if status.get("status") != "running":
        raise SystemExit("BLOCKED: gpu/STATUS.json status is " + str(status.get("status")))
    os.environ["GATE_LOCAL_MODELS"] = f"{status['model']}={status['base_url']}"
    return status["model"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--day", default=str(dt.date.today()))
    parser.add_argument("--snapshot", type=Path, help="AIID weekly backup .tar.bz2")
    parser.add_argument("--aiaaic-csv", type=Path)
    parser.add_argument("--air-html", type=Path, help="Agent Incident Registry home page, for the record links")
    parser.add_argument("--staging", type=Path, help="glassbay git repo; its origin/staging is the dedupe baseline")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--only-gate", action="store_true", help="Skip collection. Gate the incident leads that have no verdict.")
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    args = parser.parse_args()
    ledger = json.loads(args.ledger.read_text())
    save = lambda: args.ledger.write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n")
    if not args.only_gate:
        aiid = sites.aiid_leads({"id": "aiid", "snapshot": args.snapshot})
        aiaaic = sites.aiaaic_leads({"id": "aiaaic"}, fetch=lambda url: args.aiaaic_csv.read_text(encoding="utf-8"))
        leads, pairs = sites.merge_sites(aiid, aiaaic)
        air = sites.air_index(args.air_html.read_text(encoding="utf-8", errors="replace")) if args.air_html else []
        with tempfile.TemporaryDirectory() as tmp:
            new, skipped = collect([air_linked(lead, air) for lead in leads], ledger, staging_copy(args.staging, tmp), args.day)
        save()
        linked = sum("air.enkryptai.com" in ledger["candidates"][k]["links"].get("Dataset", "") for k in new)
        print(f"read: aiid filtered {len(aiid)}, aiaaic filtered {len(aiaaic)}; merged {len(pairs)}; leads {len(leads)}; new {len(new)}; skipped {skipped}; air links {linked}")
    else:
        new = [k for k, r in ledger["candidates"].items() if r.get("kind") == KIND and "gate" not in r and r.get("reason") == "candidate"]
    if args.gate:
        import catalog_gate
        model = local_model()
        # gate_ledger lists every passed lead of the ledger in each prompt. Judge a view that holds the new leads only. The records are shared.
        view = {"candidates": {k: ledger["candidates"][k] for k in new}}
        pages = pages_for(ledger, new)
        spent, rows = catalog_gate.gate_ledger("incidents", view, args.day, [model], 1.0, len(new), only=set(new), checkpoint=save,
                                               read=lambda url: pages[canonical(url)])
        save()
        print(f"gate: {sum(v == 'in' for _, v, _ in rows)} in, {sum(v == 'out' for _, v, _ in rows)} out, of {len(new)} new, USD {spent}")


def air_linked(lead, air):
    """The lead with the URL of its Agent Incident Registry record in `air`, when the event is in the registry. collect() stores it as link Dataset."""
    url = sites.air_link(lead, air)
    return {**lead, "air": url} if url else lead


if __name__ == "__main__":
    main()
