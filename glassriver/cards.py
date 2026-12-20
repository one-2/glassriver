"""Cards: link GlassBay catalogue entries to verified results, and write one
results file per entry for the GlassBay build.

This stage reads the published database and a GlassBay checkout. It changes
no result row. It owns one table, card_links.

1. Candidates (CPU). For each entry, result names in any role (eval,
   guardrail, attack, judge, model, interp) that share a name token with the
   entry's name, ID or repository names, or that are close as strings. Also
   the interp and guardrail names, and the "ours" model names, that the
   entry's own paper (its Paper link) reports: a paper calls its own method
   "Ours", which shares no token with the entry name.
2. Link (LLM). The judge decides, per entry, which candidates name that exact
   artifact. Decisions persist in card_links; a 'manual' decision overrides.
   A name already decided is not sent again.
3. Write. Verified rows ('pass') of every linked name become records in
   <glassbay>/catalogs/_results/<catalog>/<id>.json. A stale file of an
   entry with no linked rows is removed.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import re
from pathlib import Path

from . import config, db, lineage
from .llm import Client, fill, gather_bounded

RUBRIC_VERSION = "cards-v2"
ROLES = {"eval": "eval_raw", "guardrail": "guardrail_raw", "attack": "attack_raw", "judge": "judge", "model": "model_raw", "interp": "interp_raw"}
CATALOGS = ("evals", "guardrails", "interp", "incidents")
STOP = {"the", "a", "an", "of", "and", "for", "v", "model", "models", "dataset", "data", "safety", "ai", "llm", "eval",
        "bench", "benchmark", "set", "it", "instruct", "base", "pt", "hf", "res", "saes", "sae", "classifier"}
MIN_RATIO = 0.6
MAX_CANDIDATES = 40

SCHEMA = {
    "type": "object",
    "properties": {
        "links": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "reason": {"type": "string"},  # before "linked": the model writes its reason first
                    "linked": {"type": "boolean"},
                },
                "required": ["index", "reason", "linked"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["links"],
    "additionalProperties": False,
}


def tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+|\d+(?:\.\d+)?", s.lower())) - STOP


def entries(glassbay: Path) -> list[dict]:
    out = []
    for catalog in CATALOGS:
        for p in sorted((glassbay / "catalogs" / catalog).glob("*.json")):
            e = json.loads(p.read_text())
            repos = [u.rstrip("/").split("/")[-1] for u in e.get("links", {}).values() if "huggingface.co" in u or "github.com" in u]
            out.append({"key": f"{catalog}/{e['id']}", "catalog": catalog, "id": e["id"], "entry": e,
                        "names": [e["name"], e["id"], *repos]})
    return out


ARXIV = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})")
OURS = re.compile(r"\bours?\b", re.I)


def own_papers(entry: dict) -> set[str]:
    """arXiv ids the entry's Paper link points to."""
    return {m[1] for url in entry["entry"].get("links", {}).values() for m in ARXIV.finditer(url)}


def own_paper_names(entry: dict, pub) -> set[tuple[str, str]]:
    """(role, raw_name) the entry's own paper reports for the method it introduces."""
    ids = sorted(own_papers(entry))
    if not ids:
        return set()
    ph = ",".join("?" * len(ids))
    out = set()
    for role in ("interp", "guardrail", "model"):
        col = ROLES[role]
        for (name,) in pub.execute(f"SELECT DISTINCT {col} FROM results WHERE arxiv_id IN ({ph}) AND {col} IS NOT NULL AND {col} != ''", ids):
            if role != "model" or OURS.search(name):
                out.add((role, name))
    return out


def foreign_ours(role: str, name: str, own: set[tuple[str, str]]) -> bool:
    """A name with "ours" ("Cross-Layer TopK (ours)") that the entry's own paper does not report. "Ours" is the
    method of the paper that wrote it, so it names no artifact of another entry (GR 103)."""
    return bool(OURS.search(name)) and (role, name) not in own


def names_by_role(pub) -> dict[str, dict[str, int]]:
    return {role: dict(pub.execute(f"SELECT {col}, count(*) FROM results WHERE {col} IS NOT NULL AND {col} != '' GROUP BY 1").fetchall())
            for role, col in ROLES.items()}


def candidates(entry: dict, names: dict[str, dict[str, int]], own: set[tuple[str, str]] = frozenset()) -> list[tuple[str, str]]:
    """(role, raw_name) pairs worth asking about, most similar first. `own` pairs come from the entry's own paper and rank first."""
    keys = [k.lower() for k in entry["names"]]
    want = set().union(*map(tokens, entry["names"]))
    scored = []
    for role, counts in names.items():
        for name in counts:
            shared = tokens(name) & want
            ratio = max(difflib.SequenceMatcher(None, name.lower(), k).ratio() for k in keys)
            # One shared token is enough only when it is distinctive (not a bare number or a 1-2 letter word).
            if (role, name) in own:
                scored.append((2 + ratio, role, name))
            elif ratio >= MIN_RATIO or any(len(t) > 2 and not t.replace(".", "").isdigit() for t in shared):
                scored.append((ratio + 0.1 * len(shared), role, name))
    scored.sort(reverse=True)
    return [(role, name) for _, role, name in scored[:MAX_CANDIDATES]]


def examples(pub, role: str, name: str, k: int = 2) -> list[dict]:
    col = ROLES[role]
    rows = pub.execute(
        f"SELECT r.arxiv_id, p.title, r.model_raw, r.eval_raw, r.metric, r.source_quote FROM results r "
        f"LEFT JOIN papers p USING (arxiv_id) WHERE r.{col} = ? ORDER BY r.verdict = 'pass' DESC, r.id LIMIT ?", (name, k)).fetchall()
    return [{**dict(r), "source_quote": (r["source_quote"] or "")[:400]} for r in rows]


def link_message(entry: dict, cands: list[tuple[str, str]], pub, counts, own: set[tuple[str, str]] = frozenset()) -> str:
    e = entry["entry"]
    card = {k: e.get(k) for k in ("name", "kind", "type", "base_model", "behavior", "links") if e.get(k)}
    items = [{"index": i, "role": role, "name": name, "rows": counts[role][name], **({"reported_by_entry_paper": True} if (role, name) in own else {}),
              "examples": examples(pub, role, name)}
             for i, (role, name) in enumerate(cands)]
    return (f"<entry catalog=\"{entry['catalog']}\">\n{json.dumps(card, ensure_ascii=False, indent=1)}\n</entry>\n"
            f"<candidates>\n{json.dumps(items, ensure_ascii=False, indent=1)}\n</candidates>")


def link(cfg: dict, pub, todo: list[tuple[dict, list[tuple[str, str]]]], counts) -> int:
    ep = config.endpoint(cfg, "cards")
    system = fill("cards.md")
    lin = lineage.describe(cfg, "cards", [ep], ["cards.md"], ["cards.py", "llm.py"], SCHEMA)

    async def one(item):
        entry, cands = item
        got: dict[int, dict] = {}
        for _ in range(2):  # a reply can skip candidates; ask once more
            out = await client.json(system, link_message(entry, cands, pub, counts, own_paper_names(entry, pub)), SCHEMA, "links", max_tokens=6000)
            got = {v["index"]: v for v in out["links"]}
            if all(i in got for i in range(len(cands))):
                break
        return got

    async def go():
        nonlocal client
        client = Client(ep)
        try:
            return await gather_bounded(todo, one, config.concurrency(cfg, ep))
        finally:
            await client.aclose()

    client = None
    decided = linked = 0
    for (entry, cands), got in asyncio.run(go()):
        if isinstance(got, BaseException):
            continue
        own = own_paper_names(entry, pub)
        for i, (role, name) in enumerate(cands):
            if i not in got:
                continue  # undecided: asked again next run
            if got[i]["linked"] and foreign_ours(role, name, own):
                got[i] = {"linked": False, "reason": f"rule: 'ours' name from another paper than the entry's. {got[i]['reason']}"}
            pub.execute(
                "INSERT INTO card_links (entry, role, raw_name, linked, method, reason, model, decided_at, lineage_id) "
                "VALUES (?, ?, ?, ?, 'llm', ?, ?, ?, ?) ON CONFLICT (entry, role, raw_name) DO UPDATE SET "
                "linked = excluded.linked, reason = excluded.reason, model = excluded.model, decided_at = excluded.decided_at, "
                "lineage_id = excluded.lineage_id WHERE card_links.method != 'manual'",
                (entry["key"], role, name, int(got[i]["linked"]), got[i]["reason"][:300], f"{ep['model']} {RUBRIC_VERSION}",
                 db.now(), lineage.save(pub, lin)))
            decided += 1
            linked += bool(got[i]["linked"])
    pub.commit()
    lineage.log_run(pub, lin, {"decided": decided, "linked": linked})
    return decided


SPREAD = re.compile(
    r"(?P<kind>95\s*%\s*CI|CI95|confidence interval|SD|std|standard deviation|SE|standard error|range)\D{0,20}?"
    r"\[?\(?\s*(?P<low>-?\d+(?:\.\d+)?)\s*(?:,|to|–|-)\s*(?P<high>-?\d+(?:\.\d+)?)", re.I)
PLUSMINUS = re.compile(r"(?:±|\+/-|\\pm)\s*(?P<half>\d+(?:\.\d+)?)\s*(?P<kind>SD|std|SE|standard error|standard deviation)?", re.I)


def spread(text: str | None, value: float) -> tuple[dict | None, str | None]:
    """A source's uncertainty text as a GlassBay spread, or as a note when it does not parse."""
    if not text:
        return None, None
    m = SPREAD.search(text)
    if m:
        k = m["kind"].lower()
        kind = "ci95" if ("ci" in k or "confidence" in k) else "sd" if k in ("sd", "std", "standard deviation") else "se" if k.startswith(("se", "standard e")) else "range"
        low, high = float(m["low"]), float(m["high"])
        if low <= high:
            return {"type": kind, "low": low, "high": high}, None
    m = PLUSMINUS.search(text)
    if m and m["kind"]:
        k = m["kind"].lower()
        kind = "se" if k.startswith(("se", "standard e")) else "sd"
        h = float(m["half"])
        return {"type": kind, "low": round(value - h, 6), "high": round(value + h, 6)}, None
    return None, text[:200]


def record(r, role: str) -> dict:
    sp, note = spread(r["uncertainty"], r["value"])
    hib = r["higher_is_better"]
    rec = {
        "role": role,
        "model": {"name": (r["model_raw"] or "Unknown")[:200]},
        "dataset": {"task_id": (r["eval_raw"] or r["metric"])[:200]},
        "metric": r["metric"][:200],
        "value": r["value"],
        "unit": r["unit"] or None,
        "higher_is": "better" if hib == 1 else "worse" if hib == 0 else "neither",
        "n": r["n_samples"] if isinstance(r["n_samples"], int) and r["n_samples"] > 0 else None,
        "n_unit": "samples" if isinstance(r["n_samples"], int) and r["n_samples"] > 0 else None,
        "spread": sp,
        "date": r["published"][:10] if r["published"] else None,
        "source": {"url": f"https://arxiv.org/abs/{r['arxiv_id']}", "name": (r["title"] or r["arxiv_id"])[:200]},
        "locator": (r["source_ref"] or "paper")[:200],
    }
    setting = "; ".join(x for x in (f"layer: {r['layer']}" if r["layer"] else None, r["setting"]) if x)
    for key, val, limit in (("spread_note", note, 200), ("setting", setting, 300), ("judge", r["judge"], 200)):
        if val:
            rec[key] = val[:limit]
    return rec


def write(pub, glassbay: Path, keys: set[str]) -> dict[str, int]:
    root = glassbay / "catalogs" / "_results"
    # Spellings with spaces ("Llama Guard 3") sort before run-together ones ("LlamaGuard-3"), so the first copy kept is the cleaner label.
    links = pub.execute("SELECT entry, role, raw_name, method FROM card_links WHERE linked = 1 ORDER BY entry, role, raw_name").fetchall()
    papers = {e["key"]: own_papers(e) for e in entries(glassbay)}
    by_entry: dict[str, list[dict]] = {}
    for entry, role, name, method in links:
        if entry not in keys:
            continue
        rows = pub.execute(
            f"SELECT r.*, p.title, p.published FROM results r LEFT JOIN papers p USING (arxiv_id) "
            f"WHERE r.{ROLES[role]} = ? AND r.verdict = 'pass' AND r.value IS NOT NULL ORDER BY r.arxiv_id, r.id", (name,)).fetchall()
        if method != "manual" and OURS.search(name):  # "ours" counts only in the entry's own paper, also in an old link
            rows = [r for r in rows if r["arxiv_id"] in papers.get(entry, set())]
        by_entry.setdefault(entry, []).extend(record(r, role) for r in rows)
    for entry, recs in by_entry.items():
        # Two linked spellings can carry the same extracted value twice (one row per spelling), with differently worded
        # settings and metrics. The same model, value and place in the same paper is one result. Keep the first.
        seen, keep = set(), []
        for rec in recs:
            key = (rec["source"]["url"], rec["locator"], rec["model"]["name"].lower(), rec["value"])
            if key not in seen:
                seen.add(key)
                keep.append(rec)
        by_entry[entry] = keep
    written = removed = 0
    for key in keys:
        path = root / f"{key}.json"
        recs = by_entry.get(key) or []
        if recs:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(recs, indent=1, ensure_ascii=False) + "\n")
            written += 1
        elif path.exists():
            path.unlink()
            removed += 1
    return {"files": written, "removed": removed, "records": sum(map(len, by_entry.values()))}


def run(cfg: dict, glassbay: Path, only: list[str] | None = None, use_llm: bool = True, write_files: bool = True) -> dict:
    pub = db.published(cfg)
    all_entries = entries(glassbay)
    chosen = [e for e in all_entries if not only or e["key"] in only]
    counts = names_by_role(pub)
    done = {(e, r, n) for e, r, n in pub.execute("SELECT entry, role, raw_name FROM card_links").fetchall()}
    todo = []
    for e in chosen:
        own = own_paper_names(e, pub)
        cands = [(r, n) for r, n in candidates(e, counts, own) if (e["key"], r, n) not in done]
        if cands:
            todo.append((e, cands))
    out = {"entries": len(chosen), "to_decide": sum(len(c) for _, c in todo)}
    if use_llm and todo:
        out["decided"] = link(cfg, pub, todo, counts)
    out["linked"] = pub.execute("SELECT count(*) FROM card_links WHERE linked = 1").fetchone()[0]
    if write_files:
        out.update(write(pub, glassbay, {e["key"] for e in chosen}))
    return out
