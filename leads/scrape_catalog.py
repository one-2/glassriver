"""Collect leads for the catalogs from the public sources in catalogs/spec.json.

A lead is a draft. The scraper never writes into catalogs/. A reviewer completes the
required fields, checks every claim against the source and opens a pull request.
Sources of kind hf-hub, github-dir, mediawiki and arxiv are read through public APIs. Sources of
kind html and manual are not scraped here. Their entries in the spec say how to read them.
Usage: python3 scripts/scrape_catalog.py evals --out leads.json --limit 25
"""
import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
import urllib.parse
import urllib.request

from entries import ROOT, SPEC, entry_paths
import sources

AGENT = "GlassBay-scraper/1"
SPEC_VALUES = {name: SPEC["catalogs"]["evals"]["fields"][name]["values"] for name in ("modalities", "data_format")}
HF_EXPAND = {"models": ["cardData", "safetensors", "createdAt", "tags", "downloads", "likes"],
             "datasets": ["cardData", "createdAt", "tags", "downloads", "likes"]}


def fetch_json(url):
    """Read one public JSON document. One request per second at most."""
    time.sleep(1)
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read(8_000_000))


def fetch_text(url):
    """Read one public text document. arXiv asks for 3 seconds between API requests."""
    time.sleep(3)
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read(8_000_000).decode()


def dig(item, path):
    for key in path.split("."):
        item = item.get(key) if isinstance(item, dict) else None
    return item


def place(lead, target, value):
    """Write value at a target such as links.Weights, details.library, lead.released or license."""
    if value in (None, "", []):
        return
    if "." in target:
        group, key = target.split(".", 1)
        lead.setdefault(group, {})[key] = value
    else:
        lead[target] = value


def hf_lead(source, scope, item):
    kind = "datasets/" if scope == "datasets" else ""
    lead = {"source": source["id"], "id": item["id"], "name": item["id"], "links": {}, "details": {}}
    for path, target in source["map"].items():
        if path == "id":
            value = "https://huggingface.co/" + kind + item["id"]
        elif path.startswith("tags[arxiv:"):
            papers = [t.split(":", 1)[1] for t in item.get("tags", []) if t.startswith("arxiv:")]
            value = "https://arxiv.org/abs/" + papers[0] if papers else None
        elif path.startswith("tags[") and path.endswith(":*]"):
            prefix = path[5:-2]
            value = [t.split(":", 1)[1] for t in item.get("tags", []) if t.startswith(prefix)]
            allowed = {"modality:": SPEC_VALUES["modalities"], "format:": SPEC_VALUES["data_format"]}.get(prefix)
            value = [v for v in value if allowed is None or v in allowed] or None
        elif path == "createdAt":
            value = (item.get("createdAt") or "")[:10]
        else:
            value = dig(item, path)
        place(lead, target, value)
    lead["lead"] = {**lead.get("lead", {}), "downloads": item.get("downloads"), "likes": item.get("likes"), "query": source.get("_term"),
                    "tags": [t for t in item.get("tags", []) if not t.startswith(("region:", "endpoints"))][:20]}
    base = lead.pop("base_model", None)
    if isinstance(base, str) and re.fullmatch(r"[\w][\w.-]*/[\w.-]+", base):
        lead["base_model"], lead["base_model_url"] = base, "https://huggingface.co/" + base
    return lead


def hf_leads(source, fetch=fetch_json, limit=25, sort="downloads", **_):
    """sort="downloads" finds the most used releases (backfill). sort="createdAt" finds new ones (daily).
    A source can set its own sort, for example "likes". A source can list filters, which are Hub tags such as
    "ai-safety". Each filter is one request, and a term narrows it. Without a term the filter runs alone."""
    out = []
    sort = source.get("sort") or sort
    for term in source.get("search") or [""]:
        for tag in source.get("filters") or [""]:
            pairs = ([("search", term)] if term else []) + ([("filter", tag)] if tag else [])
            query = urllib.parse.urlencode(pairs + [("sort", sort), ("direction", -1), ("limit", limit)] + [("expand[]", e) for e in HF_EXPAND[source["scope"]]])
            for item in fetch(f"https://huggingface.co/api/{source['scope']}?{query}"):
                out.append(hf_lead({**source, "_term": term or tag}, source["scope"], item))
    return out


def github_leads(source, fetch=fetch_json, limit=None, **_):
    url = f"https://api.github.com/repos/{source['repo']}/contents/{source['path']}"
    out = []
    for item in fetch(url):
        # type: "file" reads files, with the extension removed. include is a regular expression for the name.
        if item["type"] != source.get("type", "dir") or not re.search(source.get("include", ""), item["name"], re.I):
            continue
        if item["type"] == "file":
            item = {**item, "name": item["name"].rsplit(".", 1)[0].removesuffix("_scenario")}
        lead = {"source": source["id"], "id": item["name"].replace("_", "-"), "name": item["name"], "links": {}, "details": {}}
        for path, target in source["map"].items():
            place(lead, target, item.get(path))
        for target, value in source.get("fixed", {}).items():
            place(lead, target, value)
        out.append(lead)
    return out


def mediawiki_leads(source, fetch=fetch_json, limit=25, **_):
    out = []
    for term in source["search"]:
        query = urllib.parse.urlencode({"action": "query", "list": "search", "srsearch": term, "srlimit": limit, "format": "json"})
        for hit in fetch(source["api"] + "?" + query)["query"]["search"]:
            page = source["api"].rsplit("/w/", 1)[0] + "/wiki/" + urllib.parse.quote(hit["title"].replace(" ", "_"))
            out.append({"source": source["id"], "id": str(hit["pageid"]), "name": hit["title"], "links": {"Source": page}, "details": {},
                        "lead": {"snippet": re.sub(r"<[^>]+>", "", hit["snippet"]), "words": hit.get("wordcount")}})
    return out


ARTIFACT = re.compile(r"https?://(?:github\.com|huggingface\.co)/[\w.-]+/[\w.-]+")


def arxiv_leads(source, fetch=fetch_text, limit=25, since=None, until=None, **_):
    """Search the arXiv API. With since and until (YYYYMMDD), search that submission window only."""
    out = []
    for term in source["query"]:
        query = " AND ".join("all:" + word for word in term.split())
        if since:
            query += f" AND submittedDate:[{since}0000 TO {until}2359]"
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": query, "max_results": limit, "sortBy": "submittedDate" if since else "relevance", "sortOrder": "descending"})
        for entry in ET.fromstring(fetch(url)).findall("{http://www.w3.org/2005/Atom}entry"):
            text = lambda tag: " ".join((entry.findtext("{http://www.w3.org/2005/Atom}" + tag) or "").split())
            match = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", text("id"))
            if not match:
                continue
            summary = text("summary")
            out.append({"source": source["id"], "id": match[1], "name": text("title"),
                        "links": {"Paper": "https://arxiv.org/abs/" + match[1]}, "details": {},
                        "lead": {"released": text("published")[:10], "snippet": summary[:600], "query": term,
                                 "artifacts": sorted({u.rstrip(".") for u in ARTIFACT.findall(summary)})}})
    return out


COLLECTORS = {"hf-hub": hf_leads, "github-dir": github_leads, "mediawiki": mediawiki_leads, "arxiv": arxiv_leads}
COLLECTORS.update(sources.COLLECTORS)


def known_urls():
    urls = set()
    for path in entry_paths(ROOT):
        urls.update(json.loads(path.read_text())["links"].values())
    return urls


def collect(catalog, fetch=None, limit=25, known=None):
    """Return leads for one catalog. Drop leads whose URLs are already in the site, and duplicates by URL."""
    known = known_urls() if known is None else known
    seen, leads, skipped = set(), [], []
    for source in SPEC["catalogs"][catalog]["sources"]:
        collector = COLLECTORS.get(source["kind"])
        if not collector:
            skipped.append({"source": source["id"], "kind": source["kind"], "why": "not scraped here; read the spec note"})
            continue
        for lead in collector(source, limit=limit, **({"fetch": fetch} if fetch else {})):
            urls = set(lead["links"].values())
            if urls & known or urls & seen:
                continue
            seen |= urls
            lead["catalog"] = catalog
            leads.append(lead)
    return {"catalog": catalog, "leads": leads, "skipped_sources": skipped}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("catalog", choices=sorted(SPEC["catalogs"]))
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=25)
    args = parser.parse_args()
    result = collect(args.catalog, limit=args.limit)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1, ensure_ascii=False)
    print(f"{len(result['leads'])} leads, {len(result['skipped_sources'])} sources not scraped")
