"""GR 185. Evidence for the promotion check: what each link of a candidate entry shows today.

  python3 eval/promote_evidence.py SAMPLE.json OUT.jsonl     fetch the links of every entry -> one JSON line per entry id

The local model cannot browse. This script is the browser: it makes plain GET requests (standard library only, no key, no cost)
to the public pages and APIs that the entry links to, and keeps a short, structured extract of each:
  arXiv     title, first-version date, first 700 characters of the abstract (one API call for many ids)
  Hugging Face   id, license, created date, tags, first 700 characters of the card (public JSON API and raw README)
  GitHub    page title and description (the HTML page, not the API: the API allows 60 calls an hour)
  other     HTTP status, page title, first 700 characters of text
A failed fetch is recorded (`status` and `error`), not hidden: a dead link is a finding. Fetched text is data. The reviewer prompt says so.
Requests go one at a time with a 1 s pause (3 s between arXiv API calls). A cache file next to OUT keeps pages, so a rerun asks nobody again.
"""
import html
import ipaddress
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

UA = "glassriver-eval/0.1 (link check; read-only)"
SNIP = 700
PAUSE = 1.0
ARXIV_ID = re.compile(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/[0-9]{7})", re.I)


MAX_REDIRECTS = 5


def refuse(url):
    """Why a URL must not be fetched, or None. The URLs come from untrusted candidate entries and from redirects.
    Only http and https; the host must resolve, and every address must be global (no loopback, private, link-local or reserved range)."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https"):
        return f"scheme {parts.scheme or 'none'} not allowed"
    if not parts.hostname:
        return "no host"
    try:
        addrs = {ai[4][0] for ai in socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM)}
    except (socket.gaierror, UnicodeError, OSError) as e:
        return f"host does not resolve ({type(e).__name__})"
    for a in addrs:
        try:
            if not ipaddress.ip_address(a.split("%")[0]).is_global:
                return f"address {a} is not public"
        except ValueError:
            return f"bad address {a}"
    return None


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """At most MAX_REDIRECTS redirects, and each target must pass refuse()."""
    max_redirections = MAX_REDIRECTS

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        why = refuse(urllib.parse.urljoin(req.full_url, newurl))
        if why:
            raise urllib.error.URLError(f"redirect refused: {why}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SafeRedirect)


def get(url, timeout=25, limit=300_000):
    why = refuse(url)
    if why:
        return 0, "", b"", f"refused: {why}"
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/json,*/*"})
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            ctype = r.headers.get("Content-Type", "")
            return r.status, ctype, r.read(limit), None
    except urllib.error.HTTPError as e:
        return e.code, "", b"", f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001 - any network failure is evidence
        return 0, "", b"", f"{type(e).__name__}: {str(e)[:80]}"


def write_atomic(path, text):
    """Write to a temp file in the same folder, then rename: a reader or a crash never sees a half-written file."""
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        tmp.write_text(text)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def text_of(raw):
    s = raw.decode("utf-8", "replace")
    s = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def title_of(raw):
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw.decode("utf-8", "replace"))
    return re.sub(r"\s+", " ", html.unescape(m.group(1))).strip() if m else ""


def meta_of(raw, key):
    s = raw.decode("utf-8", "replace")
    m = re.search(r'(?is)<meta[^>]+(?:property|name)="%s"[^>]+content="([^"]*)"' % re.escape(key), s)
    return html.unescape(m.group(1)).strip() if m else ""


def arxiv_batch(ids):
    """{id without version: {title, published, summary}} from the arXiv API. One call per 20 ids; the answer is read whole (a cut answer does not parse)."""
    out = {}
    ids = sorted(set(ids))
    for i in range(0, len(ids), 20):
        chunk = ids[i:i + 20]
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({"id_list": ",".join(chunk), "max_results": len(chunk)})
        status, _, raw, err = get(url, timeout=60, limit=3_000_000)
        if err or not raw:
            for a in chunk:
                out.setdefault(a, {"status": status, "error": err or "empty"})
            time.sleep(3)
            continue
        ns = {"a": "http://www.w3.org/2005/Atom"}
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as e:
            for a in chunk:
                out.setdefault(a, {"status": status, "error": f"parse {e}"})
            continue
        for ent in root.findall("a:entry", ns):
            idurl = (ent.findtext("a:id", "", ns) or "")
            m = re.search(r"abs/(.+?)(?:v\d+)?$", idurl)
            title = re.sub(r"\s+", " ", ent.findtext("a:title", "", ns) or "").strip()
            if not m or title.lower() == "error":
                continue
            out[m.group(1)] = {"status": 200, "title": title, "published": (ent.findtext("a:published", "", ns) or "")[:10],
                               "summary": re.sub(r"\s+", " ", ent.findtext("a:summary", "", ns) or "").strip()[:SNIP]}
        for a in chunk:
            out.setdefault(a, {"status": 404, "error": "not in arXiv API"})
        time.sleep(3)
    return out


def hf(url):
    m = re.match(r"https?://huggingface\.co/(datasets/|spaces/)?([^/?#]+/[^/?#]+)", url)
    if not m:
        return None
    kind = {"datasets/": "datasets", "spaces/": "spaces"}.get(m.group(1) or "", "models")
    rid = m.group(2)
    status, _, raw, err = get(f"https://huggingface.co/api/{kind}/{rid}")
    if err:
        return {"status": status, "error": err}
    try:
        j = json.loads(raw)
    except ValueError:
        return {"status": status, "error": "bad JSON"}
    card = j.get("cardData") or {}
    lic = card.get("license") or next((t.split(":", 1)[1] for t in j.get("tags", []) if t.startswith("license:")), None)
    time.sleep(PAUSE)
    card_status, _, readme, card_err = get(f"https://huggingface.co/{'' if kind == 'models' else kind + '/'}{rid}/raw/main/README.md", limit=6000)
    body = re.sub(r"(?s)\A---\n.*?\n---\n", "", readme.decode("utf-8", "replace"))
    out = {"status": status, "id": j.get("id"), "license": lic, "created": (j.get("createdAt") or "")[:10], "private": j.get("private"),
           "gated": j.get("gated"), "tags": [t for t in j.get("tags", []) if not t.startswith(("license:", "region:"))][:12],
           "card": re.sub(r"\s+", " ", body).strip()[:SNIP]}
    if card_err:  # A failed card fetch is evidence too (the page exists; its card did not load). It is not a failed entry link.
        out["card_error"], out["card_status"] = card_err, card_status
    return out


def page(url):
    status, ctype, raw, err = get(url)
    out = {"status": status}
    if err:
        out["error"] = err
    if raw and (raw[:5] == b"%PDF-" or "pdf" in ctype.lower()):
        out["title"] = "(a PDF document that loads; its text is not extracted)"
    elif raw:
        out["title"] = title_of(raw)
        desc = meta_of(raw, "og:description") or meta_of(raw, "description")
        if desc:
            out["description"] = desc[:SNIP]
        if "github.com" not in url:
            out["text"] = text_of(raw)[:SNIP]
    return out


def collect(items, cache_path):
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    urls = sorted({u for e in items.values() for u in (e.get("links") or {}).values()})
    todo = [u for u in urls if u not in cache]
    arx = {}
    for u in todo:
        m = ARXIV_ID.search(u)
        if m:
            arx[u] = m.group(1)
    got = arxiv_batch(list(arx.values())) if arx else {}
    for u, a in arx.items():
        cache[u] = {"kind": "arxiv", "arxiv_id": a, **got.get(a, {"status": 0, "error": "no answer"})}
    for n, u in enumerate(u for u in todo if u not in arx):
        host = urllib.parse.urlsplit(u).netloc
        res = hf(u) if host == "huggingface.co" else None
        kind = "huggingface" if res is not None else ("github" if host == "github.com" else "other")
        cache[u] = {"kind": kind, **(res if res is not None else page(u))}
        time.sleep(PAUSE)
        if n % 20 == 0:
            write_atomic(cache_path, json.dumps(cache))
    write_atomic(cache_path, json.dumps(cache))
    return cache


def main(sample_path, out_path):
    data = json.loads(Path(sample_path).read_text())
    out = Path(out_path)
    cache = collect(data["items"], out.with_suffix(".cache.json"))
    lines = [json.dumps({"id": key, "evidence": {k: cache.get(u, {"status": 0, "error": "not fetched"}) for k, u in (e.get("links") or {}).items()}},
                        ensure_ascii=False) + "\n" for key, e in sorted(data["items"].items())]
    write_atomic(out, "".join(lines))
    bad = sum(1 for u in cache.values() if u.get("error"))
    print(f"{len(data['items'])} entries, {len(cache)} urls, {bad} with an error -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
