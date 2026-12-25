"""Consolidate: map free-text names to canonical entities.

1. key(): a normalised form. Equal keys are the same entity (method 'key').
2. Embedding neighbours (cosine >= EMBED_CANDIDATE) between distinct keys are
   only CANDIDATES. Model names that differ by one version digit embed
   almost identically, so no merge happens on similarity alone.
3. The judge model decides each candidate pair (prompts/consolidate.md).
   Decisions persist in merge_decisions; a 'manual' decision overrides.
   Two judges decide. Judge A (consolidate.md) sees every pair. Judge B
   (consolidate_b.md, a sceptical rubric, endpoint stage 'consolidate_b') sees
   only the pairs A calls the same. A pair merges only if both agree.
4. Union-find over confirmed pairs. The canonical name is the most frequent
   raw spelling in the cluster.

Judge decisions are committed after each slice of ASK_SLICE pairs. Then entities
and aliases are rebuilt from scratch in one transaction; results keep their
raw names, so a rebuild loses nothing.
"""

from __future__ import annotations

import asyncio
import re
import time
import unicodedata
from collections import Counter, defaultdict

from . import config, db, lineage
from .merge_guard import veto
from .llm import BudgetExceeded, Client, fill, gather_bounded, prompt

RUBRIC_VERSION = "consolidate-v3"  # v3: merge_guard veto after the judges (GR 17)
EMBED_CANDIDATE = 0.80
ASK_SLICE = 200  # pairs judged between two commits
KINDS = {"model": "model_raw", "eval": "eval_raw", "attack": "attack_raw", "guardrail": "guardrail_raw"}
GENERIC = {
    "custom", "ours", "our", "proposed", "baseline", "ourdataset", "ourbenchmark", "none", "na", "unknown",
    "all", "avg", "average", "overall", "total", "mean",
}
_LATEX_RE = re.compile(r"[$\\{}^]|ext(?:tt|bf|it|rm|sc|style)\{")
HUB_PREFIX = re.compile(r"^(?:[\w.-]+/)(?=[\w.-]+$)")

FAMILIES = [
    (r"^(gpt|chatgpt|o\d)", "OpenAI GPT / o-series"),
    (r"^claude", "Claude"),
    (r"^(meta)?llama", "Llama"),
    (r"^qwen", "Qwen"),
    (r"^gemma", "Gemma"),
    (r"^gemini", "Gemini"),
    (r"^(mistral|mixtral|ministral)", "Mistral"),
    (r"^deepseek", "DeepSeek"),
    (r"^phi", "Phi"),
    (r"^vicuna", "Vicuna"),
    (r"^grok", "Grok"),
]


def key(name: str) -> str:
    s = unicodedata.normalize("NFKC", name).strip().lower()
    s = HUB_PREFIX.sub("", s)
    s = re.sub(r"\\[a-z]+\{([^}]*)\}", r"\1", s)  # \textsc{x} -> x
    s = re.sub(r"[\s_\-–—()\[\]{}'\"`,:;]+", "", s)
    return s


def is_noise(name: str, kind: str = "") -> bool:
    """Return True when a raw entity name is extraction noise or a generic label."""
    k = key(name)
    if len(k) <= 1 or k in GENERIC:
        return True
    if _LATEX_RE.search(name) or "?" in name:
        return True
    if kind == "attack" and len(name.split()) >= 12:
        return True
    return False


def family(name: str) -> str | None:
    k = key(name)
    for pat, fam in FAMILIES:
        if re.match(pat, k):
            return fam
    return None


class UF:
    def __init__(self):
        self.p: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.p[self.find(a)] = self.find(b)


SCHEMA = {
    "type": "object",
    "properties": {"same": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["same", "reason"],
    "additionalProperties": False,
}


def candidates(keys: list[str], spelling: dict[str, str], model) -> list[tuple[str, str]]:
    if len(keys) < 2:
        return []
    vecs = model.encode([spelling[k] for k in keys], normalize_embeddings=True)
    sims = vecs @ vecs.T
    out = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if sims[i, j] >= EMBED_CANDIDATE:
                a, b = sorted((keys[i], keys[j]))
                out.append((a, b))
    return out


def _names(pub, kind: str, col: str) -> tuple[dict[str, Counter], dict[str, str]]:
    """The raw names of one kind, grouped by key(), and the most frequent spelling of each key."""
    raw = Counter(r[0] for r in pub.execute(f"SELECT {col} FROM results WHERE {col} IS NOT NULL"))
    by_key: dict[str, Counter] = defaultdict(Counter)
    for name, n in raw.items():
        if not is_noise(name, kind):
            by_key[key(name)][name] += n
    return by_key, {k: by_key[k].most_common(1)[0][0] for k in sorted(by_key)}


def _decided(pub, kind: str) -> dict[tuple[str, str], tuple[int, str]]:
    return {
        (r["a"], r["b"]): (r["same"], r["decided_by"])
        for r in pub.execute("SELECT * FROM merge_decisions WHERE kind = ?", (kind,))
    }


def run(
    cfg: dict,
    use_llm: bool = True,
    endpoint: str | None = None,
    endpoint_b: str | None = None,
    deadline: float | None = None,
) -> dict[str, int]:
    """`deadline` (time.monotonic): ask no new slice of pairs after it. The next run asks those pairs."""
    pub = db.published(cfg)
    counts = {"entities": 0, "pairs_asked": 0, "merged_by_llm": 0, "budget_stopped": 0, "vetoed": 0, "deferred": 0}
    model = ep = ep_b = lin = None
    tag = ""
    same = 0
    if use_llm:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(cfg["embed_model"], device="cpu")
        ep = config.endpoint(cfg, "consolidate", endpoint)
        if endpoint is not None:
            ep_b = config.endpoint(cfg, "consolidate_b", endpoint_b) if endpoint_b else None
        else:
            ep_b = config.endpoint(cfg, "consolidate_b") if cfg["stage_endpoint"].get("consolidate_b") else None
        tag = f"{ep['model']} {RUBRIC_VERSION}" + (f" + {ep_b['model']} B" if ep_b else "")
        lin = lineage.describe(cfg, "consolidate", [ep, ep_b] if ep_b else [ep],
                               ["consolidate.md", "consolidate_b.md"] if ep_b else ["consolidate.md"],
                               ["consolidate.py", "llm.py"], SCHEMA)

    # Ask first. No write transaction is open while a request is in flight.
    for kind, col in KINDS.items():
        if model is None:
            break
        _, spelling = _names(pub, kind, col)
        decided = _decided(pub, kind)
        ask = [p for p in candidates(list(spelling), spelling, model) if p not in decided]
        for i in range(0, len(ask), ASK_SLICE):
            if counts["budget_stopped"]:
                break
            if deadline is not None and time.monotonic() >= deadline:
                counts["deferred"] += len(ask) - i
                break
            part = ask[i : i + ASK_SLICE]
            first = dict(asyncio.run(_ask(ep, kind, part, spelling, config.concurrency(cfg, ep), "consolidate.md")))
            if ep_b is not None:
                yes = [p for p in part if not isinstance(first[p], BaseException) and first[p]["same"]]
                second = dict(asyncio.run(_ask(ep_b, kind, yes, spelling, config.concurrency(cfg, ep_b), "consolidate_b.md"))) if yes else {}
                for p in yes:
                    o = second[p]
                    if isinstance(o, BaseException):
                        first[p] = o  # no second opinion: leave undecided, retry next run
                    elif not o["same"]:
                        first[p] = {"same": False, "reason": "B: " + o["reason"]}
            for (a, b), out in first.items():
                if not isinstance(out, BaseException) and out["same"] and (why := veto(kind, spelling[a], spelling[b])):
                    out = {"same": False, "reason": "guard: " + why}
                if isinstance(out, BudgetExceeded):
                    counts["budget_stopped"] += 1
                    continue
                if isinstance(out, BaseException):
                    continue
                pub.execute(
                    "INSERT OR REPLACE INTO merge_decisions (kind, a, b, same, reason, decided_by, lineage_id) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (kind, a, b, int(out["same"]), out["reason"][:200], tag, lineage.save(pub, lin)),
                )
                same += bool(out["same"])
                counts["pairs_asked"] += 1
            pub.commit()

    pub.execute("UPDATE results SET model_id = NULL, eval_id = NULL, attack_id = NULL, guardrail_id = NULL")
    pub.execute("DELETE FROM aliases")
    pub.execute("DELETE FROM entities")

    for kind, col in KINDS.items():
        by_key, spelling = _names(pub, kind, col)
        keys = list(spelling)
        uf = UF()
        for k in keys:
            uf.find(k)
        # Manual decisions apply even to pairs the embedding did not propose.
        for (a, b), (yes, by) in _decided(pub, kind).items():
            if yes and a in by_key and b in by_key:
                if by != "manual" and veto(kind, spelling[a], spelling[b]):
                    counts["vetoed"] += 1  # a stored judge decision the guard now blocks; the row is not rewritten
                    continue
                uf.union(a, b)
                counts["merged_by_llm"] += by != "manual"

        clusters: dict[str, list[str]] = defaultdict(list)
        for k in keys:
            clusters[uf.find(k)].append(k)
        for members in clusters.values():
            total = Counter()
            for k in members:
                total.update(by_key[k])
            name = total.most_common(1)[0][0]
            eid = pub.execute(
                "INSERT INTO entities (kind, name, family) VALUES (?,?,?)",
                (kind, name, family(name) if kind == "model" else None),
            ).lastrowid
            counts["entities"] += 1
            for k in members:
                pub.execute(
                    "INSERT INTO aliases VALUES (?,?,?,?,?)",
                    (kind, k, eid, "key" if k == key(name) else "llm", None),
                )
            for k in members:
                for raw_name in by_key[k]:
                    pub.execute(f"UPDATE results SET {kind}_id = ? WHERE {col} = ?", (eid, raw_name))
    pub.commit()
    if lin and (counts["pairs_asked"] or counts["budget_stopped"]):
        lineage.log_run(pub, lin, {"pairs_asked": counts["pairs_asked"], "same": same,
                                   "budget_stopped": counts["budget_stopped"]})
    return counts


async def _ask(ep: dict, kind: str, pairs, spelling: dict[str, str], limit: int, rubric: str):
    system = fill(rubric, kind=kind)
    client = Client(ep)

    max_tok = 2048 if ep.get("extra_body") else 150

    async def one(p):
        a, b = p
        return await client.json(system, f"<a>{spelling[a]}</a>\n<b>{spelling[b]}</b>", SCHEMA, "same", max_tok)

    try:
        return await gather_bounded(pairs, one, limit)
    finally:
        await client.aclose()
