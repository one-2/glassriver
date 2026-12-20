"""Summaries of the queue results: python -m gpuq.report --run-dir DIR [--write]

Prints counts and, for the labelled sets, the score of each variant with its spread over repeats. --write also writes
DIR/reports/extract-<variant>-r<n>.jsonl (input of eval/extract_score.py) and DIR/reports/human-review.jsonl (GR 51:
rejected leads that 2 of 3 judges let in, and accepted leads that the second judge rejects). No model call."""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


def rows(folder, name):
    path = Path(folder) / "results" / f"{name}.jsonl"
    out = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            row = json.loads(line)
            out[row["id"]] = row
        except (ValueError, KeyError):
            continue
    return list(out.values())


def wilson(k, n, z=1.96):
    if not n:
        return "n=0"
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return f"{k}/{n} = {p:.3f} (95% {c - h:.3f} to {c + h:.3f})"


def spread(values):
    return f"mean {sum(values) / len(values):.3f}, range {min(values):.3f} to {max(values):.3f}, repeats {len(values)}" if values else "none"


def by_repeat(data, key):
    groups = defaultdict(list)
    for row in data:
        groups[(key(row), row["repeat"])].append(row)
    out = defaultdict(list)
    for (name, _), group in sorted(groups.items()):
        out[name].append(group)
    return out


def gate(folder):
    for path in sorted((Path(folder) / "results").glob("*.jsonl")):
        data = rows(folder, path.stem)
        if not data or "verdict" not in data[0]:
            continue
        print(f"\n{path.stem}: {wilson(sum(r['verdict'] == 'in' for r in data), len(data))} in; {dict(Counter(r['reason'] for r in data))}")
        if "label" in data[0]:
            scores = [sum((r["verdict"] == "in") == (r["label"] == "in") for r in g) / len(g)
                      for g in by_repeat(data, lambda r: "")[""]]
            print(f"  agreement with the hand labels: {spread(scores)}; labelled leads {len({r['catalog'] + r['key'] for r in data})}")


def merge(folder):
    data = rows(folder, "merge-variants")
    for (rubric, mode), groups in sorted(by_repeat(data, lambda r: (r["rubric"], r["mode"])).items()):
        print(f"\nmerge {rubric} {mode}:")
        for label, text in (("different", "false merges"), ("same", "true merges")):
            shares = [[bool((r["answer"] or {}).get("same")) for r in g if r.get("label") == label] for g in groups]
            shares = [sum(s) / len(s) for s in shares if s]
            print(f"  {text} (share of '{label}' pairs judged same): {spread(shares)}")
        print(f"  no answer: {sum(r['answer'] is None for g in groups for r in g)}/{sum(map(len, groups))}")


def verify(folder):
    data = rows(folder, "verify-variants")
    for (rubric, mode), groups in sorted(by_repeat(data, lambda r: (r["rubric"], r["mode"])).items()):
        shares = defaultdict(list)
        for group in groups:
            seen = Counter()
            passed = Counter()
            for row in group:
                got = {v.get("index"): v.get("verdict") for v in (row["answer"] or {}).get("verdicts", [])}
                for i, label in enumerate(row["labels"]):
                    kind = "OK rows" if label == "OK" else "unsure rows" if label == "U" else "error rows"
                    seen[kind] += 1
                    passed[kind] += got.get(i) == "pass"
            for kind in seen:
                shares[kind].append(passed[kind] / seen[kind])
        print(f"\nverify {rubric} {mode}: share of rows that pass")
        for kind, values in sorted(shares.items()):
            print(f"  {kind}: {spread(values)}")


def extract(folder, out):
    data = rows(folder, "extract-variants")
    for (prompt, mode), groups in sorted(by_repeat(data, lambda r: (r["prompt"], r["mode"])).items()):
        print(f"\nextract {prompt} {mode}: no answer {sum(r['answer'] is None for g in groups for r in g)}/{sum(map(len, groups))}")
        if not out:
            continue
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "leads"))  # gpuq.studies imports catalog_gate
        from glassriver.extract import filter_rows
        from gpuq.studies import chunks
        excerpts = chunks()
        for group in groups:
            path = out / f"extract-{prompt}-{mode}-r{group[0]['repeat']}.jsonl"
            with open(path, "w") as f:
                for row in group:
                    c = excerpts[row["arxiv_id"], row["ref"]]
                    try:
                        found = None if row["answer"] is None else filter_rows(row["answer"]["rows"], {"text": c["text"], "kind": c["kind"]})
                    except (KeyError, TypeError, AttributeError):  # A think answer without the schema can have other fields.
                        found = None
                    f.write(json.dumps({"arxiv_id": row["arxiv_id"], "ref": row["ref"], "rows": found}) + "\n")
            print(f"  wrote {path}: score it with eval/extract_score.py {path} --split heldout")


def review(folder):
    """Leads for a person to check."""
    second = {r["id"]: r for r in rows(folder, "audit-rejected")}
    third = {r["id"]: r for r in rows(folder, "audit-flips")}
    accepted = rows(folder, "audit-accepted")
    out = [{"kind": "rejected, 2 of 3 let in", **third[i]} for i in third if third[i]["verdict"] == "in"]
    out += [{"kind": "accepted, second judge rejects", **r} for r in accepted if r["verdict"] == "out" and r["reason"] != "unread"]
    print(f"\naudit: second judge lets in {wilson(sum(r['verdict'] == 'in' for r in second.values()), len(second))} of rejected leads; "
          f"third vote agrees for {sum(r['verdict'] == 'in' for r in third.values())}/{len(third)}; "
          f"second judge rejects {wilson(sum(r['verdict'] == 'out' for r in accepted), len(accepted))} of accepted leads")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    out = args.run_dir / "reports" if args.write else None
    if out:
        out.mkdir(exist_ok=True)
    gate(args.run_dir)
    merge(args.run_dir)
    verify(args.run_dir)
    extract(args.run_dir, out)
    flagged = review(args.run_dir)
    if out:
        (out / "human-review.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in flagged))


if __name__ == "__main__":
    main()
