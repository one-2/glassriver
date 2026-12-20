"""Item-level verdict flips between two gate bake-off runs (GR 59), by catalogue and lead tag. No model call.

  python3 bench/flip_report.py EARLIER.json LATER.json    # two gate_bakeoff.py --out files

Gained: the later run lets in a lead that the earlier run rejected. Lost: the reverse. "label in" / "label out" is the hand
label of the item, so lost label-in and gained label-out are regressions. Items that one run lacks, or that errored in
either run, are counted and left out. Tags come from the current catalogue ledgers, without "key:value" metadata tags. A lead can have several tags.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# Hub metadata tags such as "license:mit" or "library:polars" say nothing about the topic.
METADATA = re.compile(r"[a-z_0-9]+:\S")
LEDGERS = Path(__file__).resolve().parents[1] / "leads" / "research" / "catalog-ledgers"
# Gained or lost, then the hand label. An "either" label is neither right nor wrong.
COLUMNS = [(change, label) for change in ("gained", "lost") for label in ("in", "out", "either")]


def compare(rows, earlier):
    """Returns (common, flipped, skipped). common = later rows that both runs judged; flipped = those that changed."""
    before = {(r["catalog"], r["key"]): r["verdict"] for r in earlier}
    after = {(r["catalog"], r["key"]) for r in rows}
    skipped = {"only earlier": len(before.keys() - after), "only later": 0, "error": 0}
    common, flipped = [], []
    for r in rows:
        was = before.get((r["catalog"], r["key"]))
        if was is None:
            skipped["only later"] += 1
        elif "error" in (was, r["verdict"]):
            skipped["error"] += 1
        else:
            common.append({**r, "was": was})
            if (was == "in") != (r["verdict"] == "in"):
                flipped.append({**common[-1], "change": "gained" if r["verdict"] == "in" else "lost"})
    return common, flipped, skipped


def lead_tags(rows):
    """{(catalog, key): tags} from the ledgers, for the leads in rows."""
    out = {}
    for catalog in sorted({r["catalog"] for r in rows}):
        path = LEDGERS / f"{catalog}.json"
        leads = json.loads(path.read_text())["candidates"] if path.exists() else {}
        for r in rows:
            if r["catalog"] == catalog:
                lead = leads.get(r["key"])
                out[catalog, r["key"]] = ["(not in ledger)"] if lead is None else sorted({t for t in lead.get("tags") or [] if not METADATA.match(t)}) or ["(no tags)"]
    return out


def table(name, groups, common, flipped):
    """Markdown table. groups(row) returns the groups of one row. Only groups with a flip are listed."""
    items, right_before, right_after, counts = Counter(), Counter(), Counter(), defaultdict(Counter)
    for r in common:
        for group in groups(r):
            items[group] += 1
            right_before[group] += r["label"] == ("in" if r["was"] == "in" else "out")
            right_after[group] += r["label"] == ("in" if r["verdict"] == "in" else "out")
    for r in flipped:
        for group in groups(r):
            counts[group][r["change"], r["label"]] += 1
    columns = [c for c in COLUMNS if c[1] != "either" or any(r["label"] == "either" for r in common)]
    head = [name, "items", "right earlier", "right later", *(f"{change}, label {label}" for change, label in columns)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for group in sorted(counts, key=lambda g: (-sum(counts[g].values()), g)):
        cells = [group.replace("|", "/"), items[group], right_before[group], right_after[group], *(counts[group][c] for c in columns)]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    return "\n".join(lines)


def report(rows, earlier):
    common, flipped, skipped = compare(rows, earlier)
    gained = sum(r["change"] == "gained" for r in flipped)
    out = [f"items in both runs {len(common)}; flips {len(flipped)}: gained {gained}, lost {len(flipped) - gained}; "
           + "left out: " + ", ".join(f"{k} {v}" for k, v in skipped.items())]
    if not flipped:
        return out[0]
    tags = lead_tags(common)
    of = lambda r: tags[r["catalog"], r["key"]]  # noqa: E731
    out += ["", table("catalogue", lambda r: [r["catalog"]], common, flipped), "", table("tag", of, common, flipped), "",
            "| change | label | catalogue | item | tags |", "|---|---|---|---|---|"]
    for r in sorted(flipped, key=lambda r: (r["change"], r["label"], r["catalog"], r["key"])):
        out.append(f"| {r['change']} | {r['label']} | {r['catalog']} | {r['key']} | {', '.join(of(r)).replace('|', '/')} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("earlier", type=Path)
    ap.add_argument("later", type=Path)
    args = ap.parse_args()
    earlier, later = (json.loads(p.read_text()) for p in (args.earlier, args.later))
    print(f"== {earlier['tag']} ({earlier['model']}) -> {later['tag']} ({later['model']}) ==")
    print(report(later["rows"], earlier["rows"]))


if __name__ == "__main__":
    main()
