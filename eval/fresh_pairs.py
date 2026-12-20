"""Draw fresh candidate pairs for the GR 17 retest: embedding cosine in [LO, HI),
not in merge_decisions, not in the earlier held-out file. No model call.
Pairs are sampled with a fixed seed, so a rerun gives the same file.
Usage: python eval/fresh_pairs.py OUT.jsonl [N]
"""
import difflib, json, random, re, sys
from collections import Counter, defaultdict
from sentence_transformers import SentenceTransformer
from glassriver import config, db
from glassriver.consolidate import KINDS, GENERIC, key, is_noise

LO, HI, SEED = 0.55, 0.68, 17
TOK = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def plausible(x, y):
    """Cheap lexical screen (no model): the pair could be one name. Token overlap or near-equal text."""
    tx, ty = set(TOK.findall(x.lower())), set(TOK.findall(y.lower()))
    return len(tx & ty) / max(1, len(tx | ty)) >= 0.5 or difflib.SequenceMatcher(None, x.lower(), y.lower()).ratio() >= 0.8

cfg = config.load()
n_out = int(sys.argv[2]) if len(sys.argv) > 2 else 120
con = db.readonly(cfg)
model = SentenceTransformer(cfg["embed_model"], device="cpu")
old = {(d["kind"], d["a"], d["b"]) for d in map(json.loads, open("eval/heldout_pairs.jsonl"))}
allp = []
for kind, col in KINDS.items():
    by = defaultdict(Counter)
    for (n,) in con.execute(f"SELECT {col} FROM results WHERE {col} IS NOT NULL"):
        if not is_noise(n, kind):
            by[key(n)][n] += 1
    keys = sorted(by)
    sp = {k: by[k].most_common(1)[0][0] for k in keys}
    seen = {(r["a"], r["b"]) for r in con.execute("SELECT a,b FROM merge_decisions WHERE kind=?", (kind,))}
    v = model.encode([sp[k] for k in keys], normalize_embeddings=True)
    s = v @ v.T
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if LO <= s[i, j] < HI:
                a, b = sorted((keys[i], keys[j]))
                if (a, b) not in seen and (kind, a, b) not in old and plausible(sp[a], sp[b]):
                    allp.append({"kind": kind, "a": a, "b": b, "spell_a": sp[a], "spell_b": sp[b]})
random.Random(SEED).shuffle(allp)
print("candidates", len(allp), Counter(p["kind"] for p in allp), file=sys.stderr)
open(sys.argv[1], "w").write("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in allp[:n_out]))
