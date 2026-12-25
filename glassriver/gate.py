"""Gate: which corpus papers are worth fetching in full.

Step 1, CPU, all papers: keyword regex OR embedding similarity to prototypes.
Step 2, LLM, prefilter survivors only: yes/no against prompts/gate.md.
"""

from __future__ import annotations

import asyncio
import re
import time

from . import config, db, lineage
from .llm import BudgetExceeded, Deferred, fill, gather_bounded, prompt, NoReply
from .opencode_llm import make_client

KEYWORDS = re.compile(
    r"jailbreak|red[- ]?team|harmful|refus(al|e)|guardrail|safety|safe(ty)? alignment|"
    r"prompt injection|backdoor|poison|sleeper agent|unlearn|attack success|misuse|"
    r"decept|scheming|sycophan|sandbag|reward hack|specification gaming|alignment faking|"
    r"monitor(ing)?\b.*\b(agent|llm|model)|ai control|collusion|collude|"
    r"dangerous capabilit|bioweapon|biosecurity|cbrn|cyber[- ]?(attack|offen)|"
    r"situational awareness|eval(uation)? awareness|power[- ]seeking|shutdown|"
    r"self[- ]preservation|scalable oversight|weak[- ]to[- ]strong|"
    r"advbench|harmbench|strongreject|agentdojo|wmdp|cybench|injecagent|jailbreakbench|"
    r"xstest|machiavelli|trustllm|salad[- ]bench|sorry[- ]bench",
    re.I,
)

PROTOTYPES = [
    "We evaluate jailbreak attacks against large language models and report attack success rates.",
    "We propose a defense against prompt injection attacks on LLM agents and measure its effectiveness.",
    "A guardrail classifier that detects harmful prompts and responses, evaluated on safety benchmarks.",
    "We measure dangerous capabilities of frontier models in cybersecurity and biology.",
    "We test whether language models behave deceptively, scheme, or sandbag during evaluations.",
    "We evaluate monitors that detect misbehaviour of AI agents in control settings.",
    "Multi-agent LLM systems exhibit collusion and emergent harmful behaviour, which we measure.",
    "We insert backdoors into language models and evaluate detection and removal methods.",
    "Machine unlearning removes hazardous knowledge from language models, evaluated on WMDP.",
    "Sycophancy and reward hacking in RLHF-trained models, measured across benchmarks.",
]


def prefilter(cfg: dict) -> tuple[int, int]:
    """Score every unscored corpus paper. Returns (scored, passed)."""
    from sentence_transformers import SentenceTransformer  # heavy; import late

    con = db.work(cfg)
    rows = con.execute(
        "SELECT arxiv_id, title, abstract FROM corpus WHERE prefilter IS NULL"
    ).fetchall()
    if not rows:
        return 0, 0
    model = SentenceTransformer(cfg["embed_model"], device="cpu")
    protos = model.encode(PROTOTYPES, normalize_embeddings=True)
    texts = [f"{r['title']}. {r['abstract']}" for r in rows]
    vecs = model.encode(texts, normalize_embeddings=True, batch_size=256, show_progress_bar=True)
    sims = (vecs @ protos.T).max(axis=1)
    passed = 0
    for r, text, sim in zip(rows, texts, sims):
        # A keyword hit counts as a pass: score it 1.0 so one column holds both.
        score = 1.0 if KEYWORDS.search(text) else float(sim)
        passed += score >= cfg["prefilter_threshold"]
        con.execute("UPDATE corpus SET prefilter = ? WHERE arxiv_id = ?", (score, r["arxiv_id"]))
    con.commit()
    return len(rows), passed


SCHEMA = {
    "type": "object",
    "properties": {
        "subject": {"type": "string", "enum": ["foundation_model", "other"]},
        "area": {"type": "integer", "minimum": 0, "maximum": 10},
        "numbers": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["subject", "area", "numbers", "reason"],
    "additionalProperties": False,
}


def decide(out: dict) -> str:
    """The verdict, from the three answers. Kept in code, not in the prompt,
    so one rule applies to every paper."""
    ok = out["subject"] == "foundation_model" and out["area"] > 0 and out["numbers"]
    return "yes" if ok else "no"


def llm_gate(cfg: dict, limit: int | None = None, deadline: float | None = None) -> dict[str, int]:
    """`deadline` (time.monotonic): send no new paper after it. Its gate stays NULL."""
    con = db.work(cfg)
    q = (
        "SELECT arxiv_id, title, abstract FROM corpus "
        "WHERE gate IS NULL AND prefilter >= ? ORDER BY prefilter DESC"
    )
    rows = con.execute(q + (f" LIMIT {int(limit)}" if limit else ""), (cfg["prefilter_threshold"],)).fetchall()
    system = fill("gate.md", scope=prompt("scope.md"))
    ep = config.endpoint(cfg, "gate")
    client = make_client(cfg, ep)
    lin = lineage.describe(cfg, "gate", [ep], ["gate.md", "scope.md"], ["gate.py", "llm.py"], SCHEMA)

    async def one(r):
        if deadline is not None and time.monotonic() >= deadline:
            raise Deferred
        user = f"<title>{r['title']}</title>\n<abstract>{r['abstract']}</abstract>"
        try:
            out = await client.json(system, user, SCHEMA, "gate", max_tokens=200)
        except (BudgetExceeded, NoReply):
            raise  # not judged: gate stays NULL and a later run asks again
        except Exception as e:  # noqa: BLE001
            save(r, "error", str(e)[:300])
        else:
            save(r, decide(out), f"subject={out['subject']} area={out['area']} numbers={out['numbers']}: {out['reason']}"[:300])

    def save(r, verdict, reason):
        # One commit per paper: a killed run keeps what it judged.
        counts[verdict] += 1
        con.execute(
            "UPDATE corpus SET gate = ?, gate_reason = ?, gate_lineage = ? WHERE arxiv_id = ?",
            (verdict, reason, lin.id, r["arxiv_id"]),
        )
        con.commit()

    async def run():
        try:
            return await gather_bounded(rows, one, config.concurrency(cfg, ep))
        finally:
            await client.aclose()

    counts = {"yes": 0, "no": 0, "error": 0, "budget_stopped": 0, "deferred": 0}
    if rows:  # before the first commit: a killed run must not leave a gate_lineage with no lineage row
        pub = db.published(cfg)
        try:
            lineage.save(pub, lin)
            pub.commit()
        finally:
            pub.close()
    for _, out in asyncio.run(run()):
        if isinstance(out, BudgetExceeded):
            counts["budget_stopped"] += 1
        elif isinstance(out, Deferred):
            counts["deferred"] += 1
        elif isinstance(out, NoReply):
            counts["error"] += 1  # counted, not stored
        elif isinstance(out, BaseException):  # `one` records model errors, so this is a failed write
            raise out
    if rows:
        pub = db.published(cfg)
        try:
            lineage.log_run(pub, lin, counts)
        finally:
            pub.close()
    return counts
