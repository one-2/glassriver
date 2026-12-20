"""GR 65. Ground-truth labels for the catalogue gate (leads, not papers).

  python3 eval/gate_gold_v2.py sample            draw the seeded sample -> eval/gate_gold_v2_sample.json
  python3 eval/gate_gold_v2.py inputs OUT_DIR    write the rubric and the label batches for the labellers (no pipeline verdict inside)
  python3 eval/gate_gold_v2.py build LABELS_DIR  merge the labeller batches + pipeline verdicts -> eval/gate_gold_v2.jsonl
  python3 eval/gate_gold_v2.py score             agreement of the pipeline verdict with the labels (Wilson 95%) and the disagreements

Read-only on the database and ledgers. The labeller input never holds the pipeline verdict (ledger "reason").
"""
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "leads"))
LEDGERS = ROOT / "leads/research/catalog-ledgers"
SAMPLE = ROOT / "eval/gate_gold_v2_sample.json"
GOLD = ROOT / "eval/gate_gold_v2.jsonl"
SEED = 6501
CATALOGS = ["evals", "guardrails", "incidents", "interp", "mitigations", "modelcards", "taxonomies"]
# stratum -> (ledger reason, number of leads). The pipeline verdict: published = in, gated-out = out, candidate = none.
STRATA = {"published": ("published", 54), "gated-out": ("gated-out", 90), "unjudged": ("candidate", 81)}
VERDICT = {"published": "in", "gated-out": "out"}
LEAD_FIELDS = ("name", "links", "downloads", "released", "snippet", "license", "tags")
BATCH = 25


def ledgers():
    return {c: json.loads((LEDGERS / f"{c}.json").read_text())["candidates"] for c in CATALOGS}


def seen():
    """Keys that the prompt work or another label set has seen: gate-labels.json (tune + heldout) and the GR 65 heldout sample (on its branch)."""
    keys = set()
    data = json.loads((ROOT / "leads/research/gate-labels.json").read_text())
    for split in ("labels", "heldout"):
        for leads in data.get(split, {}).values():
            keys |= set(leads)
    extra = ROOT / "eval/gate_gold_v2_exclude.json"  # Optional: {"leads": {catalog: [key]}} of the GR 65 heldout sample.
    if extra.exists():
        for ks in json.loads(extra.read_text())["leads"].values():
            keys |= set(ks)
    return keys


def sample():
    led, skip = ledgers(), seen()
    rng = random.Random(SEED)
    chosen, strata, pools = {}, {}, {}
    for name, (reason, n) in STRATA.items():
        pool = sorted((c, k) for c in CATALOGS for k, v in led[c].items()
                      if v.get("reason") == reason and k not in skip and v.get("links"))
        pools[name] = len(pool)
        for c, k in rng.sample(pool, n):
            chosen.setdefault(c, []).append(k)
            strata[f"{c}|{k}"] = name
    SAMPLE.write_text(json.dumps({"note": f"GR 65 gold v2 sample. python random.Random({SEED}).sample over the sorted (catalog, key) pool per stratum, "
                                  "from the ledgers on origin/main. Excluded: leads in gate-labels.json and the GR 65 heldout sample. Leads need a link.",
                                  "seed": SEED, "pool": pools, "leads": chosen, "strata": strata}, indent=1) + "\n")
    print(pools, {c: len(v) for c, v in chosen.items()})


def items():
    led = ledgers()
    data = json.loads(SAMPLE.read_text())
    return [(c, k, data["strata"][f"{c}|{k}"], led[c][k]) for c in CATALOGS for k in data["leads"].get(c, [])]


def inputs(out):
    import catalog_gate as g
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = items()
    rubric = ["# Rubric per catalogue\nPlaceholders {lead} and {pages} are replaced by the lead record and the pages you read yourself.\n"]
    for c in sorted({r[0] for r in rows}):  # Listed names exclude entries that link a sampled lead, so the list does not reveal a published lead.
        text = g.RUBRIC.format(catalog=c, use=g.USES[c], extra=g.EXTRA[c], scope=g.scope_text(c), listed=g.listed_names(c, hide=[u for r in rows if r[0] == c for u in r[3]["links"].values()]),
                               lead="{lead}", pages="{pages}")
        rubric.append(f"\n\n========== CATALOGUE {c} ==========\n{text}")
    (out / "rubric.md").write_text("".join(rubric))
    rng = random.Random(SEED)
    rng.shuffle(rows)
    for i in range(0, len(rows), BATCH):
        lines = []
        for c, k, _, v in rows[i:i + BATCH]:
            lines.append(json.dumps({"id": f"{c}|{k}", "catalog": c, "lead": {f: v[f] for f in LEAD_FIELDS if v.get(f) not in (None, "", [])}}, ensure_ascii=False))
        (out / f"batch-{i // BATCH + 1:02d}.jsonl").write_text("\n".join(lines) + "\n")
    print(len(rows), "leads in", -(-len(rows) // BATCH), "batches")


def build(labels_dir, out=GOLD):
    stratum = {f"{c}|{k}": (s, v.get("reason")) for c, k, s, v in items()}
    rows, bad = {}, []
    for path in sorted(Path(labels_dir).glob("batch-*.labels.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:  # A cut-off or malformed line is rejected, not fatal.
                bad.append(line[:40])
                continue
            if not isinstance(r, dict):
                bad.append(line[:40])
                continue
            if r.get("id") not in stratum or r.get("verdict") not in ("in", "out") or not r.get("reason") or not str(r.get("source", "")).startswith("http"):
                bad.append(r.get("id"))
                continue
            s, led = stratum[r["id"]]
            catalog, key = r["id"].split("|", 1)
            rows[r["id"]] = {"id": r["id"], "catalog": catalog, "url": key, "label": r["verdict"], "reason": r["reason"], "source": r["source"],
                             "stratum": s, "pipeline": VERDICT.get(s)}
    Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()))
    print(len(rows), "labels written; rejected:", bad)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def score(path=GOLD):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    judged = [r for r in rows if r["pipeline"]]
    agree = sum(r["pipeline"] == r["label"] for r in judged)
    lo, hi = wilson(agree, len(judged))
    if not rows or not judged:
        print(f"labels n={len(rows)}; no pipeline verdict to compare")
        return
    print(f"labels n={len(rows)} (in {sum(r['label'] == 'in' for r in rows)}); pipeline verdict present n={len(judged)}; agree {agree} = {agree / len(judged):.3f}, Wilson 95% {lo:.3f} to {hi:.3f}")
    for s in ("published", "gated-out"):
        sub = [r for r in judged if r["stratum"] == s]
        a = sum(r["pipeline"] == r["label"] for r in sub)
        l, h = wilson(a, len(sub))
        print(f"  {s}: n={len(sub)} agree {a} = {a / max(len(sub), 1):.3f}, Wilson {l:.3f} to {h:.3f}")
    print("label in-rate among unjudged:", sum(r["label"] == "in" for r in rows if not r["pipeline"]), "of", sum(1 for r in rows if not r["pipeline"]))
    print("disagreements:")
    for r in judged:
        if r["pipeline"] != r["label"]:
            print(f"  {r['id']} pipeline={r['pipeline']} label={r['label']}: {r['reason']} ({r['source']})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"sample": sample, "inputs": lambda: inputs(sys.argv[2]), "build": lambda: build(sys.argv[2]), "score": score}[cmd]()
