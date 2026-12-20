"""Readers for structured lead sources. Each reads a public API or file and returns leads. Never execute fetched content.

A collector is called as collector(source, fetch=None, limit=25, **_) and returns a list of leads.
A lead has the shape that scrape_catalog.py uses: source, id, name, links, details and lead.
fetch(url) returns parsed JSON for a JSON URL and text for any other URL. Tests pass a fake fetch.
The sources are listed in catalogs/spec.json. See docs/discovery-sources.md.

  inspect          eval.yaml of each Inspect eval (UK AI Security Institute)
  hf-collections   Hugging Face collections that match a search term, and their datasets, models and papers
  neurips          Paper titles of the NeurIPS Datasets and Benchmarks track
  acl-anthology    Title and abstract of the papers in the ACL Anthology volumes
  openalex         Papers that match a search term, that cite a catalogue paper, or that a catalogue paper cites
  awesome-list     Links to papers, datasets, models and code in a curated README
  github-search    GitHub repositories that match a search query
  safetyprompts    The datasets listed on SafetyPrompts.com (one static page, read once)
  mit-risk         Documents of the MIT AI Risk Repository (xlsx download, CC BY 4.0), as Taxonomies leads
"""
import datetime as dt
import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import io

from entries import ROOT

AGENT = "GlassBay-scraper/1"
RAW = "https://raw.githubusercontent.com/"


def _read(url, delay, cap):
    time.sleep(delay)
    headers = {"User-Agent": AGENT}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = "Bearer " + token
    if url.startswith("https://api.github.com/") and url.endswith("/readme"):
        headers["Accept"] = "application/vnd.github.raw"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=40) as response:
        return response.read(cap).decode("utf-8", "replace")


def get_text(url, delay=0.3, cap=30_000_000):
    return _read(url, delay, cap)


def get_json(url, delay=0.5):
    return json.loads(_read(url, delay, 12_000_000))


def lead(source, key, name, links, snippet="", released="", tags=(), details=None, **meta):
    """One lead. links maps a label to a URL. meta holds numbers such as downloads or stars."""
    out = {"source": source["id"], "id": key, "name": " ".join(str(name).split())[:200], "links": dict(links), "details": details or {}}
    body = {"snippet": " ".join(snippet.split())[:600], "released": released, "tags": [t for t in tags if t][:20], **meta}
    body = {k: v for k, v in body.items() if v not in (None, "", [])}
    if body:
        out["lead"] = body
    return out


def wanted(source, text):
    """True when the source has no include pattern, or the text matches it."""
    pattern = source.get("include")
    return not pattern or re.search(pattern, text, re.I) is not None


def paper_url(value):
    """A canonical arXiv abstract URL from an arXiv URL or a DOI, else None."""
    match = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})|10\.48550/arxiv\.(\d{4}\.\d{4,5})", value or "", re.I)
    return "https://arxiv.org/abs/" + (match[1] or match[2]) if match else None


# ---------------------------------------------------------------- Inspect

def parse_eval_yaml(text):
    """The few fields of an Inspect eval.yaml that a lead needs. A small reader, so the build needs no YAML package."""
    def scalar(name):
        match = re.search(rf"^{name}:\s*(.+)$", text, re.M)
        value = match[1].strip().strip("'\"") if match else ""
        return "" if value in ("|", ">", "|-", ">-") else value
    block = re.search(r"^description:\s*[|>][-+]?\s*\n((?:[ \t]+.*\n?)+)", text, re.M)
    description = " ".join(block[1].split()) if block else scalar("description")
    tags = re.search(r"^tags:\s*\n((?:\s+-\s+.+\n?)+)", text, re.M)
    hf = re.search(r"type:\s*huggingface\s*\n\s+source:\s*(\S+)", text)
    return {"title": scalar("full_title") or scalar("title"), "description": description, "arxiv": scalar("arxiv"),
            "group": scalar("group"), "tags": [t.strip().strip("'\"") for t in re.findall(r"-\s+(.+)", tags[1])] if tags else [],
            "dataset": hf[1].strip("'\"") if hf else "", "repository": scalar("repository_url")}


def inspect_leads(source, fetch=None, limit=None, **_):
    """One lead per directory of src/inspect_evals and of register/, from its eval.yaml."""
    fetch_json, fetch_text = (fetch, fetch) if fetch else (get_json, get_text)
    repo, out = source["repo"], []
    for path in source["paths"]:
        for item in fetch_json(f"https://api.github.com/repos/{repo}/contents/{path}"):
            if item["type"] != "dir" or item["name"].startswith((".", "_")):
                continue
            try:
                meta = parse_eval_yaml(fetch_text(f"{RAW}{repo}/HEAD/{path}/{item['name']}/eval.yaml"))
            except (urllib.error.URLError, ValueError):
                meta = parse_eval_yaml("")
            links = {"Code": meta["repository"] or item["html_url"]}
            if meta["arxiv"]:
                links["Paper"] = paper_url(meta["arxiv"]) or meta["arxiv"]
            if meta["dataset"]:
                links["Dataset"] = "https://huggingface.co/datasets/" + meta["dataset"]
            out.append(lead(source, item["name"].replace("_", "-"), meta["title"] or item["name"], links, meta["description"],
                            tags=[meta["group"], *meta["tags"]], details={"harness": ["Inspect"]}))
            if len(out) >= source.get("max", 400):
                return out
    return out


# ---------------------------------------------------------------- Hugging Face collections

def hf_collection_leads(source, fetch=None, limit=25, **_):
    fetch = fetch or get_json
    out = []
    for term in source["search"]:
        query = urllib.parse.urlencode({"q": term, "limit": limit})
        for collection in fetch(f"https://huggingface.co/api/collections?{query}"):
            title = " ".join((collection.get("title") or "").split())
            for item in collection.get("items", []):
                if not wanted(source, title + " " + (item.get("title") or item.get("id") or "")):
                    continue
                kind, ident = item.get("type"), item.get("id") or ""
                if kind == "dataset":
                    links = {"Dataset": "https://huggingface.co/datasets/" + ident}
                elif kind == "model":
                    links = {"Weights": "https://huggingface.co/" + ident}
                elif kind == "paper" and re.fullmatch(r"\d{4}\.\d{4,5}", ident):
                    links = {"Paper": "https://arxiv.org/abs/" + ident}
                else:
                    continue
                out.append(lead(source, ident, item.get("title") or ident, links, "In the collection: " + title,
                                released=(item.get("publishedAt") or item.get("lastModified") or "")[:10], tags=[title]))
    return out


# ---------------------------------------------------------------- Proceedings

def neurips_leads(source, fetch=None, limit=None, **_):
    """Titles of one NeurIPS year, from the proceedings index page. Only the Datasets and Benchmarks track."""
    fetch = fetch or get_text
    out = []
    for year in source["years"]:
        page = fetch(f"https://proceedings.neurips.cc/paper_files/paper/{year}")
        for href, title in re.findall(r'<a[^>]*href="(/paper_files/paper/\d+/hash/[0-9a-f]+-Abstract-Datasets_and_Benchmarks[^"]*\.html)"[^>]*>(.*?)</a>', page, re.S):
            title = " ".join(re.sub(r"<[^>]+>", "", title).split())
            if title and wanted(source, title):
                out.append(lead(source, href.split("/")[-1][:40], title, {"Paper": "https://proceedings.neurips.cc" + href},
                                released=f"{year}-12-01", tags=[f"NeurIPS {year} Datasets and Benchmarks"]))
    return out[: source.get("max", 300)]


def acl_leads(source, fetch=None, limit=None, **_):
    """Papers of ACL Anthology volumes, from the Anthology's XML. A volume that does not exist is skipped."""
    fetch = fetch or get_text
    out = []
    for volume in source["volumes"]:
        try:
            root = ET.fromstring(fetch(f"{RAW}acl-org/acl-anthology/master/data/xml/{volume}.xml"))
        except (urllib.error.HTTPError, ET.ParseError):
            continue
        for vol in root.iter("volume"):
            for paper in vol.iter("paper"):
                title = " ".join("".join(paper.find("title").itertext()).split()) if paper.find("title") is not None else ""
                abstract = " ".join("".join(paper.find("abstract").itertext()).split()) if paper.find("abstract") is not None else ""
                ident = (paper.findtext("url") or "").strip() or f"{root.get('id')}-{vol.get('id')}.{paper.get('id')}"
                if title and wanted(source, title + " " + abstract):
                    year = root.get("id", "")[:4]
                    out.append(lead(source, ident, title, {"Paper": f"https://aclanthology.org/{ident}/"}, abstract, released=year + "-07-01" if year.isdigit() else "",
                                    tags=[root.get("id", "")],
                                    artifacts=sorted({u.rstrip(".,)") for u in re.findall(r"https?://(?:github\.com|huggingface\.co)/[\w.-]+/[\w.-]+", abstract)})))
    return out[: source.get("max", 300)]


# ---------------------------------------------------------------- OpenAlex

def abstract_of(index):
    """Rebuild an abstract from OpenAlex's inverted index."""
    words = {}
    for word, places in (index or {}).items():
        for place in places:
            words[place] = word
    return " ".join(words[i] for i in sorted(words))


OPENALEX_FIELDS = "id,title,doi,publication_date,cited_by_count,abstract_inverted_index,primary_location,locations"
PAPER_HOSTS = ("arxiv.org", "aclanthology.org", "proceedings.neurips.cc", "proceedings.mlr.press")


def openalex_lead(source, work, query):
    urls = [work.get("doi") or ""] + [(loc or {}).get("landing_page_url") or "" for loc in [work.get("primary_location"), *(work.get("locations") or [])]]
    url = next((paper_url(u) for u in urls if paper_url(u)), None) or next((u for u in urls if re.match(rf"https://(?:{'|'.join(PAPER_HOSTS)})/", u)), None)
    title = work.get("title")
    if not url or not title:
        return None
    abstract = abstract_of(work.get("abstract_inverted_index"))
    return lead(source, work["id"].rsplit("/", 1)[-1], title, {"Paper": url}, abstract, released=work.get("publication_date") or "",
                tags=[query], downloads=None, cited=work.get("cited_by_count"),
                artifacts=sorted({u.rstrip(".,)") for u in re.findall(r"https?://(?:github\.com|huggingface\.co)/[\w.-]+/[\w.-]+", abstract)}))


def catalogue_papers(catalog):
    """arXiv IDs of the papers that the published entries of one catalogue link."""
    ids = []
    for path in sorted((ROOT / "catalogs" / catalog).glob("*.json")):
        match = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", json.loads(path.read_text()).get("links", {}).get("Paper", ""))
        if match:
            ids.append(match[1])
    return ids


def openalex_leads(source, fetch=None, limit=25, today=None, **_):
    """Search terms, and snowballing from the papers that the catalogue already links.
    A key in OPENALEX_API_KEY raises the daily budget. Without one the free budget is 1,000 calls a day."""
    fetch = fetch or get_json
    key = os.environ.get("OPENALEX_API_KEY")
    base = "https://api.openalex.org/works"
    params = lambda extra: urllib.parse.urlencode({**extra, "select": OPENALEX_FIELDS, **({"api_key": key} if key else {})})
    out = []
    since = source.get("since", "2022-01-01")
    for term in source.get("search", []):
        query = {"filter": f"title_and_abstract.search:{term},type:article|preprint,from_publication_date:{since},cited_by_count:>{source.get('min_cited', 5)}",
                 "sort": "cited_by_count:desc", "per_page": limit}
        out += [openalex_lead(source, w, term) for w in fetch(f"{base}?{params(query)}").get("results", [])]
    if source.get("snowball"):
        seeds = catalogue_papers(source["catalog"])
        count = source.get("seeds", 6)
        day = (today or dt.date.today()).toordinal()
        for i in range(min(count, len(seeds))):
            arxiv = seeds[(day * count + i) % len(seeds)]
            found = fetch(f"{base}/doi:10.48550/arxiv.{arxiv}?{params({})}")
            if not found.get("id"):
                continue
            work = found["id"].rsplit("/", 1)[-1]
            for direction in source["snowball"]:
                query = {"filter": f"{direction}:{work},type:article|preprint", "sort": "cited_by_count:desc", "per_page": limit}
                out += [openalex_lead(source, w, f"{direction} arXiv:{arxiv}") for w in fetch(f"{base}?{params(query)}").get("results", [])]
    return [row for row in out if row][: source.get("max", 400)]


# ---------------------------------------------------------------- Curated lists and GitHub search

LINK = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)")
BARE = re.compile(r"(?<![(\w])(https?://(?:arxiv\.org/(?:abs|pdf)/\d{4}\.\d{4,5}|huggingface\.co/[\w.-]+/[\w.-]+(?:/[\w.-]+)?|github\.com/[\w.-]+/[\w.-]+))")


def classify(url):
    """A (label, canonical URL) pair for a paper, dataset, model or code URL, or None."""
    paper = paper_url(url)
    if paper:
        return "Paper", paper
    match = re.fullmatch(r"https://huggingface\.co/datasets/([\w.-]+/[\w.-]+)/?", url.split("#")[0].split("?")[0])
    if match:
        return "Dataset", "https://huggingface.co/datasets/" + match[1]
    match = re.fullmatch(r"https://huggingface\.co/([\w.-]+/[\w.-]+)/?", url.split("#")[0].split("?")[0])
    if match and match[1].split("/")[0] not in ("datasets", "spaces", "papers", "collections", "blog", "docs"):
        return "Weights", "https://huggingface.co/" + match[1]
    match = re.fullmatch(r"https://github\.com/([\w.-]+/[\w.-]+?)(?:\.git)?/?", url.split("#")[0].split("?")[0])
    if match and match[1].split("/")[0] not in ("topics", "orgs", "features", "sponsors"):
        return "Code", "https://github.com/" + match[1]
    return None


def awesome_leads(source, fetch=None, limit=None, **_):
    """One lead per README line that holds a paper, dataset, model or code link. The link text names the lead."""
    fetch = fetch or get_text
    out, seen = [], set()
    for repo in source["repos"]:
        try:
            text = fetch(f"https://api.github.com/repos/{repo}/readme")
        except urllib.error.HTTPError:
            continue
        for line in text.splitlines():
            links, titles = {}, []
            for label, url in LINK.findall(line):
                found = classify(url)
                if found and found[0] not in links:
                    links[found[0]] = found[1]
                    if not label.strip().startswith(("!", "<")) and len(label.strip()) > 8 and not re.fullmatch(r"(?i)(paper|code|arxiv|dataset|data|github|hf|pdf|website|project|link|weights|model)s?", label.strip()):
                        titles.append(label.strip())
            for url in BARE.findall(line):
                found = classify(url)
                if found and found[0] not in links:
                    links[found[0]] = found[1]
            if not links:
                continue
            plain = " ".join(re.sub(r"[*_`|]+", " ", LINK.sub(lambda m: m[1] or "", line)).split())
            hub = next((v.split("/", 3)[-1].removeprefix("datasets/") for k, v in links.items() if k in ("Weights", "Dataset", "Code") and v.count("/") >= 4), "")
            name = titles[0] if titles else hub or plain[:140]
            if seen & set(links.values()) or not wanted(source, plain):
                continue
            seen |= set(links.values())
            out.append(lead(source, repo + ":" + str(len(out)), name, links, plain[:300], tags=[repo]))
    return out[: source.get("max", 500)]


def github_search_leads(source, fetch=None, limit=25, **_):
    fetch = fetch or get_json
    out = []
    for query in source["search"]:
        url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode({"q": query, "sort": "stars", "per_page": limit})
        for repo in fetch(url).get("items", []):
            if repo.get("archived") or repo.get("fork") or (repo.get("stargazers_count") or 0) < source.get("min_stars", 20):
                continue
            row = lead(source, repo["full_name"], repo["full_name"], {"Code": repo["html_url"]}, repo.get("description") or "",
                       released=(repo.get("created_at") or "")[:10], tags=repo.get("topics", []), stars=repo.get("stargazers_count"))
            if (repo.get("license") or {}).get("spdx_id") not in (None, "NOASSERTION"):
                row["license"] = repo["license"]["spdx_id"].lower()
            out.append(row)
    return out


# ---------------------------------------------------------------- MIT AI Risk Repository (GB 260)

MIT_PAGE = "https://airisk.mit.edu/risks"
MIT_XLSX = re.compile(r'https://[^"\s]+\.xlsx')
# Benchmarks, moderation models and assessment engines are not taxonomies.
MIT_SKIP = re.compile(r"bench|guard-d-llm|moderation|assessment engine", re.I)
MIT_NOTE = "Listed in the MIT AI Risk Repository (CC BY 4.0), https://airisk.mit.edu/risks."
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RELS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def get_bytes(url, delay=1.0, cap=30_000_000):
    time.sleep(delay)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=60) as response:
        return response.read(cap)


def xlsx_rows(data, sheet):
    """The rows of one sheet of an xlsx file, as {column letter: text}. Standard library only. Raises KeyError for a missing sheet and ValueError for a bad file."""
    try:
        book = zipfile.ZipFile(io.BytesIO(data))
        shared = ["".join(t.text or "" for t in si.iter(NS + "t")) for si in ET.fromstring(book.read("xl/sharedStrings.xml"))] if "xl/sharedStrings.xml" in book.namelist() else []
        rid = next(s.get(RELS) for s in ET.fromstring(book.read("xl/workbook.xml")).find(NS + "sheets") if s.get("name") == sheet)
        target = next(r.get("Target") for r in ET.fromstring(book.read("xl/_rels/workbook.xml.rels")) if r.get("Id") == rid).lstrip("/")
        root = ET.fromstring(book.read(target if target.startswith("xl/") else "xl/" + target))
    except (zipfile.BadZipFile, ET.ParseError, StopIteration) as error:
        raise ValueError(f"not an xlsx file with a sheet named {sheet}: {error}") from None
    rows = []
    for row in root.iter(NS + "row"):
        cells = {}
        for cell in row.findall(NS + "c"):
            value, inline = cell.find(NS + "v"), cell.find(NS + "is")
            if cell.get("t") == "s" and value is not None:
                text = shared[int(value.text)]
            elif inline is not None:
                text = "".join(t.text or "" for t in inline.iter(NS + "t"))
            else:
                text = value.text if value is not None and value.text else ""
            cells[re.match(r"[A-Z]+", cell.get("r"))[0]] = text.strip()
        rows.append(cells)
    return rows


def mit_risk_leads(source, fetch=None, limit=None, **_):
    """One lead per document of the sheet "Included resources". The page names the xlsx file. fetch(url) returns text for the page and bytes for the file.
    The file is read once. A document with no URL and no DOI is dropped, and so is a title that names a benchmark or a tool."""
    fetch = fetch or (lambda url: get_text(url) if not url.endswith(".xlsx") else get_bytes(url))
    page = fetch(source.get("page", MIT_PAGE))
    link = MIT_XLSX.search(page if isinstance(page, str) else page.decode("utf-8", "replace"))
    if not link:
        raise ValueError("no xlsx link on the page")
    rows = xlsx_rows(fetch(link[0]), "Included resources")
    head = next((i for i, r in enumerate(rows) if "Title" in r.values() and "DOI" in r.values()), None)
    if head is None:
        raise ValueError("no header row with Title and DOI")
    cols = {name: col for col, name in rows[head].items() if name}
    out = []
    for row in rows[head + 1:]:
        title = row.get(cols["Title"], "")
        url, doi = row.get(cols.get("URL"), ""), row.get(cols.get("DOI"), "")
        quick = row.get(cols.get("QuickRef"), "")
        paper = (paper_url(url) or paper_url(doi)) or (url if url.startswith("https://") else "") or ("https://doi.org/" + doi if re.match(r"10\.\d{4,}/", doi) else "")
        if not title or not paper or MIT_SKIP.search(title) or row.get(cols.get("Included"), "Yes") != "Yes":
            continue
        authors, year = row.get(cols.get("Authors (short)"), ""), row.get(cols.get("Year"), "").removesuffix(".0")
        # The Source link is the repository page with the QuickRef as fragment, so each lead has its own URL and carries the attribution.
        links = {"Paper": paper, "Source": f"{MIT_PAGE}#{quick}" if quick else MIT_PAGE}
        out.append(lead(source, quick or paper, title, links, f"{authors}, {year}. {MIT_NOTE}".strip(", "), tags=["mit-ai-risk-repository"], doi=doi))
    return out[:limit] if limit else out


# ---------------------------------------------------------------- SafetyPrompts.com

SP_ITEM = re.compile(r"id=([a-z0-9]+)>\s*<h3>(.*?)<small>(.*?)</small>", re.S)
SP_LINK = re.compile(r"href='([^']+)'>\s*\[([^\]]*)\]")


def _plain(markup):
    return re.sub(r"\s+([.,:;])", r"\1", " ".join(re.sub(r"<[^>]*>", " ", html.unescape(markup)).split()))


def safetyprompts_leads(source, fetch=None, **_):
    """One lead per dataset on SafetyPrompts.com. The page is one static HTML file: one request. Page text is data only.
    An item has an anchor id, a name, links in <small> ("data on GitHub", "data on HuggingFace", "paper ..."), a description and a licence line."""
    page = (fetch or get_text)(source.get("url", "https://safetyprompts.com/"))
    starts = [m.start() for m in SP_ITEM.finditer(page)] + [len(page)]
    out = []
    for n, m in enumerate(SP_ITEM.finditer(page)):
        block = page[m.end(): starts[n + 1]]
        links = {}
        for url, label in SP_LINK.findall(m[3]):
            if label.startswith("data on GitHub"):
                links.setdefault("Code", url)
            elif label.startswith("data on HuggingFace"):
                links.setdefault("Dataset" if "/datasets/" in url else "Weights", url)
            elif label.startswith("paper"):
                links.setdefault("Paper", paper_url(url) or url)
        body = re.search(r"<p>(.*?)(?:Other notes|</p>)", block, re.S)
        text = _plain(body[1]) if body else ""
        licence = re.search(r"dataset license is (.+?)\.(?:\s|<|$)", block)
        name = _plain(m[2])
        if not name or not links:
            continue
        row = lead(source, m[1], name, links, text, tags=["safetyprompts"])
        if licence and "not specified" not in licence[1]:
            row["license"] = re.sub(r"\s+", "-", licence[1].strip().lower())
        out.append(row)
    return out


COLLECTORS = {"inspect": inspect_leads, "hf-collections": hf_collection_leads, "neurips": neurips_leads, "acl-anthology": acl_leads,
              "openalex": openalex_leads, "awesome-list": awesome_leads, "github-search": github_search_leads, "mit-risk": mit_risk_leads, "safetyprompts": safetyprompts_leads}
