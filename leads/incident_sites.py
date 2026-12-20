"""GB 260: incident leads from the AI Incident Database (AIID) and the AIAAIC Repository. Never execute fetched content.

Same call shape as leads/sources.py: collector(source, fetch=None, **_) returns leads. A lead has source, id, name, links, details, lead.
  aiid_leads    AIID incidents from the weekly snapshot (incidents.bson). The terms of use ban bots and spiders ("high-volume" access),
                so the snapshot is the one bulk route. The incidents collection is CC BY-SA. fetch(url) returns the bytes of incidents.bson.
  aiaaic_leads  AIAAIC incidents from the Google Sheet CSV export (one request). AIAAIC content is CC BY-SA 4.0. fetch(url) returns text.
llm_agent() is the deterministic filter: owner decision 2026-12-18, LLM and agent incidents only.
merge_sites() joins an AIID and an AIAAIC lead of one event. air_index() and air_link() find the Agent Incident Registry record of an event.
"""
import csv
import datetime as dt
import io
import json
import re
import struct
import tarfile
import unicodedata

import sources

AIID_SNAPSHOTS = "https://incidentdatabase.ai/research/snapshots/"
AIID_CITE = "https://incidentdatabase.ai/cite/{}/"
AIAAIC_CSV = "https://docs.google.com/spreadsheets/d/1Bn55B4xz21-_Rgdr8BBb2lt0n_4rzLGxFADMlVW0PYI/export?format=csv&gid=888071280"
AIR_RECORD = "https://air.enkryptai.com/i/{}/"
LICENSE = "cc-by-sa-4.0"


# ---------------------------------------------------------------- BSON (stdlib reader for the Mongo dump)

def _value(kind, b, i):
    if kind == 1:
        return struct.unpack_from("<d", b, i)[0], i + 8
    if kind == 2:
        n = struct.unpack_from("<i", b, i)[0]
        return b[i + 4:i + 3 + n].decode("utf-8", "replace"), i + 4 + n
    if kind in (3, 4):
        n = struct.unpack_from("<i", b, i)[0]
        out = _document(b[i:i + n])
        return (list(out.values()) if kind == 4 else out), i + n
    if kind == 5:
        return None, i + 5 + struct.unpack_from("<i", b, i)[0]
    if kind == 7:
        return b[i:i + 12].hex(), i + 12
    if kind == 8:
        return bool(b[i]), i + 1
    if kind in (9, 17, 18):
        return struct.unpack_from("<q", b, i)[0], i + 8
    if kind == 10:
        return None, i
    if kind == 16:
        return struct.unpack_from("<i", b, i)[0], i + 4
    if kind == 19:
        return None, i + 16
    raise ValueError(f"BSON type {kind} not supported")


def _document(b):
    out, i = {}, 4
    while b[i] != 0:
        kind, end = b[i], b.index(0, i + 1)
        key = b[i + 1:end].decode("utf-8", "replace")
        out[key], i = _value(kind, b, end + 1)
    return out


def bson_documents(data):
    """The documents of a .bson dump, in order. Raises ValueError on a cut or malformed file."""
    i = 0
    try:
        while i < len(data):
            size = struct.unpack_from("<i", data, i)[0]
            if size < 5 or i + size > len(data):
                raise ValueError("cut or malformed BSON")
            yield _document(data[i:i + size])
            i += size
    except (struct.error, IndexError) as error:
        raise ValueError(f"malformed BSON: {error}") from None


def snapshot_member(path, name):
    """The bytes of one file (for example incidents.bson) of an AIID snapshot .tar.bz2. Reads the archive once, writes nothing to disk."""
    with tarfile.open(path, "r:bz2") as tar:
        for member in tar:
            if member.isfile() and member.name.rsplit("/", 1)[-1] == name:
                return tar.extractfile(member).read()
    raise ValueError(f"{name} not in {path}")


# ---------------------------------------------------------------- the LLM and agent filter

# Words that name an LLM, a chatbot, an LLM product or an AI agent, or text that an LLM wrote. "generative AI" and "AI-generated" alone do not
# match: they also cover deepfakes and images. Deterministic. It runs before the gate and only narrows the pool.
LLM_AGENT = re.compile(r"""\b(?:
    chat\s?bots? | llms? | large\s+language\s+models? | language\s+models? | chatgpt | gpt[-\s]?\d[\w.]* | claude | gemini | bard | grok
    | copilot | llama | mistral | deepseek | perplexity | character\.?ai | replika | meta\s+ai | bing\s+(?:chat|ai) | ai\s+overviews?
    | ai\s+(?:agents?|assistants?|chat) | agentic | autonomous\s+agents? | (?:coding|software|intelligent|browser)\s+agents?
    | (?:ai|llm|chatbot)[-\s](?:generated|written|drafted|authored)\s+(?:text|articles?|essays?|books?|briefs?|filings?|citations?|references?|responses?|answers?|code|summar\w+|reviews?|statements?)
    | hallucinat\w+ | fabricated\s+(?:citations?|cases?|quotes?) | fake\s+(?:citations?|case\s+law) | prompt\s+injection | jailbreak\w*
)\b""", re.I | re.X)
# AIID implicated-system slugs and AIAAIC technology labels that already say LLM or agent.
AIID_TAGS = {"large-language-models", "chatbots", "ai-agent-systems", "chatgpt", "claude", "grok", "gemini", "copilot", "claude-code", "openai-ai-agents",
             "openai-large-language-models", "gpt-4o", "gpt-4", "xai-grok", "google-gemini", "llm-integrated-code-assistants"}
AIAAIC_TECH = re.compile(r"large language model|chatbot|agentic ai|bot/intelligent agent|natural language", re.I)


def llm_agent(text, tags=(), tech=""):
    """True when the text, an AIID implicated-system slug or an AIAAIC technology label names an LLM or an agent."""
    return bool(LLM_AGENT.search(text or "") or set(tags) & AIID_TAGS or AIAAIC_TECH.search(tech or ""))


# ---------------------------------------------------------------- collectors

def _record(source, key, name, links, snippet, released, tags, **meta):
    row = sources.lead(source, key, name, links, snippet, released=released, tags=tags, **meta)
    row["license"] = LICENSE
    return row


def aiid_leads(source, fetch=None, limit=None, **_):
    """One lead per AIID incident that passes llm_agent(). The link is the incident page /cite/<id>/. A title that ends "(migrated to Issue)" is
    an AIID issue, not an incident: skipped. A document with no incident_id or title is skipped. Text of the snapshot is data only."""
    data = (fetch or (lambda url: snapshot_member(source["snapshot"], "incidents.bson")))(source.get("url", AIID_SNAPSHOTS))
    out = []
    for doc in bson_documents(data):
        number, title = doc.get("incident_id"), " ".join(str(doc.get("title") or "").split())
        if not isinstance(number, int) or not title or title.endswith("(migrated to Issue)"):
            continue
        description = " ".join(str(doc.get("description") or "").split())
        systems = [t for t in doc.get("implicated_systems") or [] if isinstance(t, str)]
        if not llm_agent(f"{title} {description}", systems):
            continue
        date = str(doc.get("date") or "")
        out.append(_record(source, f"aiid-{number}", title, {"Source": AIID_CITE.format(number)}, description,
                           date if re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) else "", ["incident-report"] + systems[:3]))
    return out[:limit] if limit else out


def aiaaic_leads(source, fetch=None, limit=None, **_):
    """One lead per AIAAIC incident that passes llm_agent(). Rows start after the header that holds "Incident headline". The link is the AIAAIC
    page in the Summary/links column; a row with no https link is skipped. An unclosed quote or a short row never raises."""
    text = (fetch or sources.get_text)(source.get("url", AIAAIC_CSV))
    try:
        rows = list(csv.reader(io.StringIO(text)))
    except csv.Error:
        return []
    start = next((n for n, r in enumerate(rows) if "Incident headline" in r), None)
    if start is None:
        return []
    names = ("AIAAIC ID#", "Incident headline", "Occurred", "Developer", "System name", "Technology", "Purpose", "Summary/links")
    col = {name: rows[start].index(name) for name in names if name in rows[start]}
    if len(col) < len(names):
        return []
    out = []
    for r in rows[start + 1:]:
        def cell(name):
            return " ".join(r[col[name]].split()) if col[name] < len(r) else ""
        ident, name, url = cell("AIAAIC ID#"), cell("Incident headline"), cell("Summary/links")
        if not ident.startswith("AIAAIC") or not name or not url.startswith("https://"):
            continue
        if not llm_agent(f"{name} {cell('System name')} {cell('Developer')} {cell('Purpose')}", tech=cell("Technology")):
            continue
        year = cell("Occurred")
        parts = [f"{label}: {cell(label)}" for label in ("System name", "Developer", "Technology", "Purpose") if cell(label)]
        out.append(_record(source, ident.lower(), name, {"Project": url}, ". ".join(parts), "", ["incident-report"],
                           year=year if re.fullmatch(r"\d{4}", year) else ""))
    return out[:limit] if limit else out


# ---------------------------------------------------------------- one event on two sites, and the Agent Incident Registry

STOPWORDS = set("the and for with from that this its into over after than without reportedly allegedly alleged accused reported found study uses using used generated false fake".split())


def norm(text):
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", str(text or "")).lower())


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", str(text or "")).lower()) if len(w) > 2 and w not in STOPWORDS}


def overlap(a, b):
    """(Jaccard, share of the shorter set, shared word count) of the content words of two titles. Zeros when a title has fewer than 2 words."""
    x, y = words(a), words(b)
    if len(x) < 2 or len(y) < 2:
        return 0.0, 0.0, 0
    both = len(x & y)
    return both / len(x | y), both / min(len(x), len(y)), both


def same_event(a, b):
    """True when two titles share most words: Jaccard 0.5, or the shorter title sits in the longer at 0.8, or 3 shared words at Jaccard 0.4."""
    jaccard, contained, shared = overlap(a, b)
    return jaccard >= 0.5 or contained >= 0.8 or (shared >= 3 and jaccard >= 0.4)


def _year(lead):
    meta = lead.get("lead", {})
    return int((meta.get("released") or meta.get("year") or "0")[:4] or 0)


def merge_sites(aiid, aiaaic):
    """Join an AIID lead and an AIAAIC lead of one event: same_event() on the titles, years within 1. An AIID lead takes the best AIAAIC lead; one AIAAIC lead joins one AIID lead. The merged lead keeps the AIID name and
    text and both links. Returns (leads, [(AIID id, AIAAIC id)])."""
    free, pairs, out = list(aiaaic), [], []
    for lead in aiid:
        best, score = None, 0.0
        for other in free:
            jaccard = overlap(lead["name"], other["name"])[0]
            if abs(_year(lead) - _year(other)) <= 1 and same_event(lead["name"], other["name"]) and jaccard >= score:
                best, score = other, jaccard
        if best:
            free.remove(best)
            pairs.append((lead["id"], best["id"]))
            lead = {**lead, "links": {**lead["links"], **best["links"]}, "id": f"{lead['id']}+{best['id']}"}
        out.append(lead)
    return out + free, pairs


def air_index(page):
    """The Agent Incident Registry records that its home page embeds: [{public_id, date_disclosed, title}]. [] when none. Only the
    quoted fields are read, as data."""
    found = []
    for m in re.finditer(r'"public_id":"(AIR-\d{4}-\d{4})".{0,200}?"date_disclosed":"(\d{4}-\d{2}-\d{2})","title":"((?:[^"\\]|\\.)*)"', page or ""):
        try:
            found.append({"public_id": m[1], "date_disclosed": m[2], "title": json.loads('"' + m[3] + '"')})
        except ValueError:
            continue
    return found


def air_link(lead, records, days=120):
    """The AIR record URL of the lead's event, or None. A record matches when its disclosure date is within `days` of the incident date
    (AIID) or within a year of the incident year (AIAAIC), and the titles share words (Jaccard 0.34 or containment 0.7: AIR titles are long)."""
    date = lead.get("lead", {}).get("released") or ""
    for rec in records:
        if date:
            try:
                if abs((dt.date.fromisoformat(rec["date_disclosed"]) - dt.date.fromisoformat(date)).days) > days:
                    continue
            except ValueError:
                continue
        elif abs(int(rec["date_disclosed"][:4]) - _year(lead)) > 1:
            continue
        jaccard, contained, _ = overlap(lead["name"], rec["title"])
        if jaccard >= 0.34 or contained >= 0.7:
            return AIR_RECORD.format(rec["public_id"])
    return None
