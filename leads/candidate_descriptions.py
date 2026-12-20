"""GR 144. One-line plain descriptions for the GlassBay candidates, written by the local model.

  python3 leads/candidate_descriptions.py run [--keys FILE] [--limit N] [--out FILE]   describe the candidates not yet done (resumable)
  python3 leads/candidate_descriptions.py status                                         counts: done, failed, not yet done
  python3 leads/candidate_descriptions.py compact                                        rewrite the output sorted, one row per candidate

Input: the candidate files of the glassbay ref (default origin/staging, read with `git show`; the working tree is never read).
Each record adds what the ledgers and the GR 66 queue hold about the lead (the full gate reason, the quote, the snippet, the base model).
Output: leads/research/candidate-descriptions.jsonl, one row per candidate:
  {"key", "catalog", "id", "name", "description", "model", "prompt", "at"}   or   {"key", ..., "description": null, "error"}.
`key` is the lead key (the URL that identifies the release). The importer in glassbay reads `description` in place of the gate reason.

Model: the endpoint `local_qwen36` of config.yaml, checked against gpu/STATUS.json (same model, server running). Local only, USD 0.
Requests in flight: the per-agent cap of the STATUS.json note (config.concurrency). A row is appended and flushed as soon as it is
done, so a stop or a server restart loses at most the requests in flight. A run starts again where it stopped.
"""
import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from glassriver import config  # noqa: E402
from glassriver.llm import Client, fill, gather_bounded, prompt  # noqa: E402

GLASSBAY = Path(os.environ.get("GLASSBAY_DIR") or "/home/stephen/glassland/glassbay")
REF = os.environ.get("GLASSBAY_REF", "origin/staging")
LEDGERS = ROOT / "leads/research/catalog-ledgers"
QUEUE = Path(os.environ.get("GR66_QUEUE") or "/home/stephen/glassland/gpu/queue-gr66")
STATUS = Path("/home/stephen/glassland/gpu/STATUS.json")
OUT = ROOT / "leads/research/candidate-descriptions.jsonl"
ENDPOINT = "local_qwen36"
PROMPT = "describe.md"
CATALOG_TITLE = {"evals": "evaluation", "guardrails": "guardrail", "interp": "interpretability", "incidents": "dataset",
                 "environments": "multi-agent environment", "mitigations": "mitigation", "taxonomies": "taxonomy",
                 "modelcards": "model card", "modelorgs": "model organism"}
SCHEMA = {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"], "additionalProperties": False}
MIN_WORDS, MAX_WORDS, MAX_CHARS = 8, 45, 320
MAX_NOTES = 700  # characters of gate notes sent to the model
PASSES = 3  # a run asks again for failures this many times in all
BANNED = re.compile(
    r"\b(gate|gated|scope|in-scope|unchecked|not checked|passed|passes|listed entr\w+|separate release|"
    r"researchers? (?:can|could|may)|useful for|powerful|comprehensive|state-of-the-art|novel)\b|https?://|[`*#\n\r]|<|>", re.I)


def url_key(url):
    return url.strip().rstrip("/").lower()


def own_urls(links):
    """The URLs that identify a release: every link but Paper; a paper-only release is identified by its paper."""
    return {url_key(u) for k, u in links.items() if k != "Paper"} or {url_key(u) for u in links.values()}


# ---- input -----------------------------------------------------------------------------------------------------------

def git(*args):
    return subprocess.check_output(["git", "-C", str(GLASSBAY), *args], text=True)


def candidate_files(ref=REF):
    """Every candidate file of the ref: (catalog, id, dict). The ref is read through git, never the working tree."""
    names = [n for n in git("ls-tree", "-r", "--name-only", ref, "catalogs/_candidates/").split("\n") if n.endswith(".json")]
    out = []
    for name in names:
        try:
            data = json.loads(git("show", f"{ref}:{name}"))
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("name") and isinstance(data.get("links"), dict):
            out.append((data.get("catalog") or name.split("/")[2], data.get("id") or Path(name).stem, data))
    return sorted(out, key=lambda x: (x[0], x[1]))


def lead_index():
    """url_key -> {"lead", "gate"} from the ledgers (reason candidate, gate in) and the GR 66 queue results (verdict in)."""
    index = {}

    def add(lead, gate):
        urls = own_urls(lead.get("links") or {})
        if lead.get("key"):
            urls.add(url_key(lead["key"]))
        for url in urls:
            index.setdefault(url, {"lead": lead, "gate": gate})

    for path in sorted(LEDGERS.glob("*.json")):
        try:
            leads = json.loads(path.read_text())["candidates"]
        except (OSError, ValueError, KeyError):
            continue
        for key, lead in leads.items():
            if (lead.get("gate") or {}).get("verdict") == "in":
                add({**lead, "key": key}, lead["gate"])
    for path in sorted((QUEUE / "items").glob("*.json")) if (QUEUE / "items").is_dir() else []:
        try:
            items = {i["id"]: i for i in json.loads(path.read_text())}
        except (OSError, ValueError, KeyError, TypeError):
            continue
        results = QUEUE / "results" / path.name.replace(".json", ".jsonl")
        for line in results.read_text().splitlines() if results.exists() else []:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            item = items.get(row.get("id"))
            if item and row.get("verdict") == "in" and row.get("reason") != "unread":
                add(item["lead"], {"why": row.get("why") or "", "quote": row.get("quote") or ""})
    return index


def clean(text, limit):
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def record(catalog, data, index):
    """What the model sees for one candidate. No tier, no date and no 'not checked' text: those are not facts about the release."""
    found = next((index[u] for u in sorted(own_urls(data["links"])) if u in index), None)
    lead, gate = (found["lead"], found["gate"]) if found else ({}, {})
    notes = clean(gate.get("why") or data.get("behavior") or "", MAX_NOTES)
    tags = [t for t in (data.get("tags") or lead.get("tags") or []) if isinstance(t, str) and ":" not in t][:12]
    rec = {"name": data["name"], "kind_of_catalogue": CATALOG_TITLE.get(catalog, catalog), "links": data["links"], "licence": data.get("license"),
           "parameters": data.get("params") or lead.get("params"), "published": (data.get("source") or {}).get("published") or lead.get("released"),
           "base_model": lead.get("base_model"), "tags": tags, "details": data.get("details") or None,
           "snippet": clean(lead.get("snippet"), 300) or None, "notes": notes, "quote": clean(gate.get("quote"), 300) or None}
    key = lead.get("key") or sorted(own_urls(data["links"]))[0]
    return key, {k: v for k, v in rec.items() if v not in (None, "", [], {})}, bool(found)


# ---- output ----------------------------------------------------------------------------------------------------------

def check(text, name=""):
    """None when the description is acceptable, else the reason it is not. A word of the release name is not banned: it is a name."""
    if not isinstance(text, str):
        return "not text"
    words = len(text.split())
    if not MIN_WORDS <= words <= MAX_WORDS or len(text) > MAX_CHARS:
        return f"length {words} words, {len(text)} characters"
    own = {w.lower() for w in re.findall(r"[A-Za-z]+", name)}
    found = BANNED.search(re.sub(r"[A-Za-z]+", lambda m: "" if m.group(0).lower() in own else m.group(0), text) if own else text)
    if found:
        return f"banned text {found.group(0)!r}"
    if text[0] in "\"'" or not text.rstrip().endswith("."):
        return "not one plain sentence"
    if re.search(r"[a-z0-9)]\. [A-Z]", text):  # a second sentence; "U.S. English" and "et al. (2020)" are not
        return "more than one sentence"
    return None


def load_style():
    """The US -> Australian spelling table of the glassbay spec (read through git)."""
    style = json.loads(git("show", f"{REF}:catalogs/spec.json"))["style"]
    return style["spelling"], set(style["lowercase_only"])


def australian(text, style):
    table, lowercase_only = style

    def swap(m):
        word = m.group(0)
        low = word.lower()
        if low not in table or (low in lowercase_only and word != low):
            return word
        new = table[low]
        return new.upper() if word.isupper() and len(word) > 1 else new[0].upper() + new[1:] if word[0].isupper() else new

    return re.sub(r"(?<![\w/.:_`-])[A-Za-z]+(?![\w/_`-])", swap, text)


def rows(path):
    """Rows of the output file. A line cut by a stop is skipped. The last row of a key wins."""
    out = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("key"):
            out[row["key"]] = row
    return out


def lineage():
    return hashlib.sha256(prompt(PROMPT).encode()).hexdigest()[:12]


def serving_endpoint(cfg):
    """The endpoint, if gpu/STATUS.json says that its model is running. Else exit."""
    ep = config.endpoint(cfg, "describe", ENDPOINT)
    try:
        status = json.loads(STATUS.read_text())
    except (OSError, ValueError):
        raise SystemExit(f"cannot read {STATUS}")
    if status.get("status") != "running" or status.get("model") != ep["model"] or ep["base_url"].rstrip("/") != status.get("base_url", "").rstrip("/"):
        raise SystemExit(f"STATUS.json runs {status.get('model')} at {status.get('base_url')} ({status.get('status')}); {ENDPOINT} needs {ep['model']} at {ep['base_url']}")
    return ep


# ---- run -------------------------------------------------------------------------------------------------------------

async def describe(client, system, rec, style, tries=2, name=""):
    """(description, None) or (None, reason). A reply that fails check() is asked again once."""
    why = "no answer"
    for _ in range(tries):
        out = await client.json(system, "<record>\n" + json.dumps(rec, ensure_ascii=False, indent=1) + "\n</record>", SCHEMA, "describe", max_tokens=400)
        text = australian(re.sub(r"\s+", " ", str(out.get("description", ""))).strip(), style)
        why = check(text, name)
        if why is None:
            return text, None
    return None, why


def run(args):
    cfg = config.load()
    ep = serving_endpoint(cfg)
    style = load_style()
    system = fill(PROMPT)
    index = lead_index()
    todo_all = []
    for catalog, ident, data in candidate_files():
        key, rec, joined = record(catalog, data, index)
        todo_all.append({"key": key, "catalog": catalog, "id": ident, "name": data["name"], "rec": rec})
    wanted = None
    if args.keys:
        data = json.loads(Path(args.keys).read_text())
        wanted = set(data["keys"] if isinstance(data, dict) else data)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    version = lineage()
    for number in range(1, PASSES + 1):
        done = {k for k, r in rows(out).items() if r.get("description")}
        todo = [t for t in todo_all if t["key"] not in done and (wanted is None or f"{t['catalog']}/{t['id']}" in wanted)]
        if args.limit:
            todo = todo[:args.limit]
        print(f"pass {number}: {len(todo)} to do, {len(done)} done, {len(todo_all)} candidates", flush=True)
        if not todo:
            break
        started, count, failed = time.monotonic(), 0, 0

        async def go():
            nonlocal count, failed
            client = Client(ep, timeout=600.0)

            async def one(item):
                nonlocal count, failed
                try:
                    text, why = await describe(client, system, item["rec"], style, name=item["name"])
                except BaseException:
                    count += 1
                    failed += 1
                    raise
                row = {"key": item["key"], "catalog": item["catalog"], "id": item["id"], "name": item["name"], "description": text,
                       "model": ep["model"], "prompt": f"{PROMPT}@{version}", "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                if why:
                    row["error"] = why
                with open(out, "a") as f:  # one row per write: a stop leaves at most a cut last line, which rows() skips
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
                failed += text is None
                if count % 25 == 0 or count == len(todo):
                    print(f"  {count}/{len(todo)} asked, {failed} failed, {time.monotonic() - started:.0f} s", flush=True)
                return row

            try:
                return await gather_bounded(todo, one, config.concurrency(cfg, ep))
            finally:
                await client.aclose()

        results = asyncio.run(go())
        errors = [r for _, r in results if isinstance(r, BaseException)]
        for err in errors[:3]:
            print(f"  error: {type(err).__name__}: {str(err)[:200]}", flush=True)
        if errors and number < PASSES:
            time.sleep(60)  # the server may be restarting; the client already waited about 5 minutes for it
        elif not errors and all(r.get("description") for r in rows(out).values() if r["key"] in {t["key"] for t in todo}):
            break  # every item of this pass has a description
    status(args)


def status(args):
    have = rows(Path(args.out))
    total = len(candidate_files())
    ok = sum(1 for r in have.values() if r.get("description"))
    print(f"candidates {total}; described {ok}; failed {len(have) - ok}; not yet asked {max(0, total - len(have))}")


def compact(args):
    out = Path(args.out)
    have = rows(out)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(have[k], ensure_ascii=False) + "\n" for k in sorted(have, key=lambda k: (have[k]["catalog"], have[k]["id"]))))
    tmp.replace(out)
    print(f"{len(have)} rows")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("run", "status", "compact"))
    parser.add_argument("--keys", help="JSON list of 'catalog/id', or an object with that list under 'keys' (the eval sample)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)
    {"run": run, "status": status, "compact": compact}[args.command](args)


if __name__ == "__main__":
    main()
