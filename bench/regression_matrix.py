"""Item-level regression matrix across runs (GR 59). Reads result files on disk; no model call.

  python3 bench/regression_matrix.py                                   # default inputs, every pair
  python3 bench/regression_matrix.py --base qwen3-30b --detail        # compare each run with one run, list the items
  python3 bench/regression_matrix.py FILE ... --use majority          # explicit files; majority over repeats

Inputs (the kind is read from the file):
  gate_bakeoff.py --out files   (bench/results/gate-*.json)     one run per file, config = its tag
  gatevar-*.jsonl queue files   (gpu/queue-gr66/results)         labelled gate rows, repeats, config = file stem
  merge-variants.jsonl          (gpu/queue-gr66/results)         one config per rubric and mode, repeats
Other files and rows without a hand label are counted and left out.

An item is right for a config when the verdict equals the hand label. Labels "either" are left out. A row with an
error verdict or no parsable answer is invalid. Items stay paired by (task, item), so only configs of one task compare.
--use first (default) takes repeat 0, so a repeated config is one run like the others. --use majority takes the
majority of the repeats; a tied item is left out of that config. --split-repeats makes every repeat its own config, so the
pairs of one config's repeats show the flip rate between two runs of the same setup (the noise floor of a swap).

For each pair (base, other): gained = other right, base wrong; lost = base right, other wrong. McNemar exact two-sided
p on the discordant items; a paired difference interval (Newcombe 1998, method 10). The p values are not corrected for
the number of pairs. The items of one config are not independent of those of another config on the same model.
"""
import argparse
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from glassriver.evalsci import wilson  # noqa: E402

DEFAULT_INPUTS = [ROOT / "bench" / "results", Path("/home/stephen/glassland/gpu/queue-gr66/results")]
FLAGGED = "?"  # cell: item missing or invalid for a config


# ---------------------------------------------------------------- loading
def gate_item(row):
    return f"{row['catalog']}|{row['key']}", row["catalog"]


def gate_correct(row):
    """True or False, or None for an invalid row. Rows labelled "either" are filtered before this call."""
    verdict = row.get("verdict")
    if row.get("error") or verdict not in ("in", "out"):
        return None
    return verdict == row["label"]


def load_gate_bakeoff(data):
    for row in data["rows"]:
        if row.get("label") in ("in", "out"):
            item, group = gate_item(row)
            yield dict(task="gate", config=data["tag"], item=item, group=group, repeat=0, correct=gate_correct(row))


def load_gatevar(rows, name):
    for row in rows:
        if row.get("label") in ("in", "out"):
            item, group = gate_item(row)
            yield dict(task="gate", config=name, item=item, group=group, repeat=row.get("repeat", 0), correct=gate_correct(row))


def load_merge(rows):
    for row in rows:
        _, _, _, source, index = row["id"].split("|")
        answer = row.get("answer")
        same = answer.get("same") if isinstance(answer, dict) else None
        yield dict(task="merge", config=f"merge:{row['rubric']}|{row['mode']}", item=f"{source}|{index}", group=row.get("kind", ""),
                   repeat=row["repeat"], correct=None if not isinstance(same, bool) or row["label"] not in ("same", "different")
                   else same == (row["label"] == "same"))


def load_file(path):
    """(records, note). note is None, or why the file gave no records."""
    try:
        if path.suffix == ".json":
            data = json.loads(path.read_text())
            if isinstance(data, dict) and "rows" in data and "tag" in data and "model" in data:
                return list(load_gate_bakeoff(data)), None
            return [], "not a gate_bakeoff.py output"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        return [], f"unreadable ({type(exc).__name__})"
    if not rows or not all(isinstance(r, dict) for r in rows):
        return [], "empty or not a list of objects"
    if path.name == "merge-variants.jsonl":
        try:
            return list(load_merge(rows)), None
        except (KeyError, ValueError):
            return [], "malformed merge rows"
    if path.name.startswith("gatevar-") and all("verdict" in r for r in rows):
        return list(load_gatevar(rows, path.stem)), None
    return [], "no hand label in the rows"


def expand(paths):
    for p in paths:
        yield from sorted(p.glob("*.json*")) if p.is_dir() else [p]


# ---------------------------------------------------------------- reduction
def reduce_config(records, use):
    """{item: (right or None, right repeats, valid repeats)} for one config. None = left out."""
    by_item = defaultdict(list)
    for r in records:
        by_item[r["item"]].append(r)
    out = {}
    for item, reps in by_item.items():
        valid = [r for r in reps if r["correct"] is not None]
        right = sum(r["correct"] for r in valid)
        if use == "first":
            first = min(reps, key=lambda r: r["repeat"])
            out[item] = (first["correct"], right, len(valid))
        else:
            out[item] = (None if 2 * right == len(valid) else 2 * right > len(valid), right, len(valid))
    return out


def build(records, use, split=False):
    """{task: {config: {item: (...)}}} and {item: group}. split: every repeat is its own config "name#rN"."""
    cfg, group = defaultdict(lambda: defaultdict(list)), {}
    for r in records:
        cfg[r["task"]][f"{r['config']}#r{r['repeat']}" if split else r["config"]].append(r)
        group[r["item"]] = r["group"]
    return {t: {c: reduce_config(rs, use) for c, rs in sorted(cs.items())} for t, cs in cfg.items()}, group


# ---------------------------------------------------------------- statistics
def mcnemar_p(b, c):
    """Exact two-sided McNemar p from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_interval(a, b, c, d):
    """95% interval for P(other right) - P(base right) on n = a+b+c+d paired items.
    a both right, b base only, c other only, d neither. Newcombe 1998, method 10 (continuity-corrected phi)."""
    n = a + b + c + d
    if n == 0:
        return None
    p1, p2 = (a + c) / n, (a + b) / n  # other, base
    (l1, u1), (l2, u2) = wilson(p1, n), wilson(p2, n)
    r1, r2, c1, c2 = a + b, c + d, a + c, b + d
    denom = math.sqrt(r1 * r2 * c1 * c2)
    if denom == 0:
        phi = 0.0
    else:
        diff = a * d - b * c
        corr = max(diff - n / 2, 0) if diff >= 0 else min(diff + n / 2, 0)  # toward zero
        phi = corr / denom
    delta = p1 - p2
    lo = delta - math.sqrt(max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2)))
    hi = delta + math.sqrt(max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2)))
    return delta, max(-1.0, lo), min(1.0, hi)


def compare(base, other):
    """Paired counts of two configs ({item: (right, ...)}) on the items both judge. Returns a dict."""
    both = {i for i in base.keys() & other.keys() if base[i][0] is not None and other[i][0] is not None}
    a = b = c = d = 0
    lost, gained = [], []
    for i in sorted(both):
        x, y = base[i][0], other[i][0]
        a += x and y
        d += not x and not y
        if x and not y:
            b += 1
            lost.append(i)
        elif y and not x:
            c += 1
            gained.append(i)
    interval = paired_interval(a, b, c, d)
    return dict(n=len(both), both=a, lost=b, gained=c, neither=d, p=mcnemar_p(b, c), interval=interval,
                left_out=len(base.keys() | other.keys()) - len(both), lost_items=lost, gained_items=gained)


# ---------------------------------------------------------------- report
def pct(x):
    return f"{100 * x:.1f}"


def summary_table(configs):
    lines = ["| config | items | right | accuracy % (Wilson 95%) | left out | repeats |", "|---|---|---|---|---|---|"]
    for name, items in configs.items():
        judged = [v[0] for v in items.values() if v[0] is not None]
        n, k = len(judged), sum(judged)
        ci = wilson(k / n, n) if n else (0.0, 0.0)
        reps = Counter(v[2] for v in items.values())
        lines.append(f"| {name} | {n} | {k} | {pct(k / n) if n else '-'} ({pct(ci[0])} to {pct(ci[1])}) | {len(items) - n} | "
                     + ", ".join(f"{r}x{m}" for r, m in sorted(reps.items())) + " |")
    return "\n".join(lines)


def cell(v):
    if v is None:
        return "."
    ok, right, valid = v
    if ok is None:
        return f"{FLAGGED}{right}/{valid}"
    return ("Y" if ok else "n") if valid <= 1 else f"{'Y' if ok else 'n'} {right}/{valid}"


def short(item, group):
    """The item without its group prefix, safe in a markdown cell."""
    name = item[len(group) + 1:] if group and item.startswith(group + "|") else item
    return " ".join(name.replace("|", "/").split())


def matrix_table(configs, group, labels, rows=40):
    items = sorted({i for c in configs.values() for i in c})

    def verdicts(i):
        return [c[i][0] for c in configs.values() if i in c and c[i][0] is not None]

    always_right = [i for i in items if verdicts(i) and all(verdicts(i))]
    always_wrong = [i for i in items if verdicts(i) and not any(verdicts(i))]
    mixed = [i for i in items if i not in always_right and i not in always_wrong and verdicts(i)]
    out = [f"items {len(items)}: right in every config {len(always_right)}, wrong in every config {len(always_wrong)}, mixed {len(mixed)}", ""]
    if mixed:
        out += ["| item | group | " + " | ".join(labels) + " | right |", "|" + "---|" * (len(configs) + 3)]
        # Items nearest an even split of the configs first: those are the ones that flip.
        for i in sorted(mixed, key=lambda i: (abs(2 * sum(verdicts(i)) - len(verdicts(i))), i))[:rows]:
            out.append(f"| {short(i, group[i])} | {group[i]} | " + " | ".join(cell(c.get(i)) for c in configs.values())
                       + f" | {sum(verdicts(i))}/{len(verdicts(i))} |")
    if len(mixed) > rows:
        out.append(f"\n{len(mixed) - rows} more mixed items not shown (--rows)")
    if always_wrong:
        out += ["", "Wrong in every config: " + "; ".join(short(i, group[i]) for i in always_wrong)]
    return "\n".join(out)


def pair_table(configs, pairs, detail, group):
    head = ["base", "other", "n", "base right", "other right", "lost", "gained", "McNemar p", "delta % (95% interval)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), ]
    details = []
    results = []
    for x, y in pairs:
        r = compare(configs[x], configs[y])
        results.append((x, y, r))
        if r["n"] == 0:
            lines.append(f"| {x} | {y} | 0 | | | | | | no common item |")
            continue
        delta, lo, hi = r["interval"]
        lines.append(f"| {x} | {y} | {r['n']} | {r['both'] + r['lost']} | {r['both'] + r['gained']} | {r['lost']} | {r['gained']} | "
                     f"{r['p']:.3f} | {pct(delta)} ({pct(lo)} to {pct(hi)}) |")
        if detail and (r["lost"] or r["gained"]):
            details.append(f"{x} -> {y}")
            details += [f"  lost [{group[i]}] {short(i, group[i])}" for i in r["lost_items"]]
            details += [f"  gained [{group[i]}] {short(i, group[i])}" for i in r["gained_items"]]
    return "\n".join(lines), "\n".join(details), results


def report(records, use="first", base=None, detail=False, tasks=None, rows=40, split=False):
    by_task, group = build(records, use, split)
    out = []
    for task, configs in sorted(by_task.items()):
        if tasks and task not in tasks:
            continue
        configs = {c: v for c, v in configs.items() if any(x[0] is not None for x in v.values())}
        if base and base not in configs:
            continue
        out += [f"## task {task} (use {use})", "", summary_table(configs), ""]
        names = list(configs)
        labels = [f"C{i + 1}" for i in range(len(names))]
        out += ["Columns: " + "; ".join(f"{label} = {n}" for label, n in zip(labels, names)),
                "Cells: Y right, n wrong, . missing, ? tied; a repeated config also shows right/valid repeats.", "",
                matrix_table(configs, group, labels, rows), ""]
        pairs = [(base, n) for n in names if n != base] if base else list(itertools.combinations(names, 2))
        table, details, _ = pair_table(configs, pairs, detail, group)
        out += [f"### pairs ({len(pairs)}; p not corrected)", "", table]
        if details:
            out += ["", "```", details, "```"]
        out.append("")
    return "\n".join(out) if out else "no comparable runs"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path, help="files or directories (default: bench/results and the queue results)")
    ap.add_argument("--use", choices=("first", "majority"), default="first")
    ap.add_argument("--base", help="compare every other config with this one (default: every pair)")
    ap.add_argument("--task", action="append", help="gate or merge (default: all)")
    ap.add_argument("--rows", type=int, default=40, help="most mixed items to list per task (default 40)")
    ap.add_argument("--split-repeats", action="store_true",
                    help="treat each repeat as a config: pairs of one config's repeats give the run-to-run flip rate")
    ap.add_argument("--detail", action="store_true", help="list the lost and gained items of each pair")
    args = ap.parse_args()
    records, skipped = [], []
    for path in expand(args.paths or DEFAULT_INPUTS):
        recs, note = load_file(path)
        records += recs
        if note:
            skipped.append(f"{path.name}: {note}")
    print(f"records {len(records)}; files left out {len(skipped)}" + "".join(f"\n  {s}" for s in skipped) + "\n")
    print(report(records, args.use, args.base, args.detail, args.task, args.rows, args.split_repeats))


if __name__ == "__main__":
    main()
