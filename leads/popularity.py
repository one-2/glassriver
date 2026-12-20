"""Refresh popularity.json from public metrics using the standard library.

Entries that link a Hugging Face model or dataset get its all-time downloads, downloads in the last 30 days, likes, trending score, creation date
and last update from Hugging Face. These are the fields of the Hub sort menu.
Papers on arXiv get their title and citation count from Semantic Scholar.
Run this by hand and commit the result. The site build reads the committed snapshot and makes no network requests.
"""
import datetime
import json
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from entries import ROOT, entries

HUB = re.compile(r"https://huggingface\.co/(datasets/)?([^/\s#?]+/[^/\s#?]+)")
EXPAND = "&".join(f"expand[]={f}" for f in ("downloadsAllTime", "downloads", "likes", "trendingScore", "createdAt", "lastModified"))
ARXIV = re.compile(r"https://arxiv\.org/abs/([\d.]+)(?:v\d+)?")


def fetch(url, body=None):
    """Return parsed JSON, or None when the source has no record."""
    headers = {"User-Agent": "catalog-metrics", "Content-Type": "application/json"}
    data = json.dumps(body).encode() if body else None
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code in (401, 404):
                return None
            if error.code != 429 or attempt == 7:
                raise
            time.sleep(10 * (attempt + 1))


def clean_title(title):
    """Semantic Scholar drops the spaces around "&" in some titles (for example "gpt-oss-120b&gpt-oss-20b").
    Add spaces only when 3 or more non-space characters touch the "&" on each side. "Q&A", "R&D" and "AT&T" stay unchanged."""
    return re.sub(r"(?<=\S\S\S)&(?=\S\S\S)", " & ", title)


def hub_repo(entry):
    """The first Weights or Dataset link on the Hub, as (kind, repository ID)."""
    for label in ("Weights", "Dataset"):
        if m := HUB.match(entry["links"].get(label, "")):
            return ("datasets" if m[1] else "models"), m[2]
    return None


def snapshot():
    all_entries = [(catalog, entry) for catalog, group in entries().items() for entry in group]
    urls = sorted({e["links"]["Paper"] for _, e in all_entries if "Paper" in e["links"]})
    arxiv = {url: m[1] for url in urls if (m := ARXIV.fullmatch(url))}
    found = fetch("https://api.semanticscholar.org/graph/v1/paper/batch?fields=title,citationCount",
                  {"ids": [f"arXiv:{number}" for number in arxiv.values()]}) if arxiv else []
    papers = {url: {"title": clean_title(paper["title"]), "citations": paper["citationCount"]}
              for url, paper in zip(arxiv, found) if paper}

    def downloads(item):
        catalog, entry = item
        repo = hub_repo(entry)
        record = repo and fetch(f"https://huggingface.co/api/{repo[0]}/{repo[1]}?{EXPAND}")
        if not record:
            return f"{catalog}/{entry['id']}", None
        return f"{catalog}/{entry['id']}", {"downloads": record.get("downloadsAllTime"), "downloads30": record.get("downloads"), "likes": record.get("likes"),
                                             "trending": record.get("trendingScore"), "created": record.get("createdAt"),
                                             "updated": record.get("lastModified")}

    with ThreadPoolExecutor(8) as pool:
        counts = {key: record for key, record in pool.map(downloads, all_entries) if record and record["downloads"] is not None}
    return {"updated": datetime.date.today().isoformat(), "papers": papers, "entries": counts}, len(urls)


if __name__ == "__main__":
    data, total = snapshot()
    (ROOT / "popularity.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"{len(data['entries'])} entries with downloads, {len(data['papers'])} of {total} papers with citations")
