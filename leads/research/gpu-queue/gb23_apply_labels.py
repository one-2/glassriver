"""GB 23: settle the leads whose two gate verdicts differ, with the blind labels in gb23-disputed-labels.jsonl. No model, no network.

Usage: python3 leads/research/gpu-queue/gb23_apply_labels.py [--ledgers DIR] [--write]
Each label row names the verdict now in the ledger (`ledger_verdict`, the GR 66 row), the verdict of the 2026-12-18 re-gate and the label.
The label equals one of the two. When it equals the ledger verdict, the record stays as it is. When it equals the re-gate verdict,
the record takes the re-gate gate (old gate to `gate_prev`, new gate marked with `label` and `labeller`). An "out" lead reopened as "in" goes back to
reason "candidate" (its `screened_out` and `agent_reason` are removed). An "in" lead made "out" gets reason "gated-out" as gate_ledger sets it.
A record whose current gate verdict is not `ledger_verdict` is skipped (the ledger changed since the labels). It is the one writer for GB 23.
Running it again changes nothing."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gb23_apply as apply_  # noqa: E402
import gb23_verdicts as verdicts  # noqa: E402

LABELS = Path(__file__).resolve().parent / "gb23-disputed-labels.jsonl"


def read_labels(path=LABELS):
    """The label rows. A line that is not a JSON object with an id and a verdict is skipped."""
    out = []
    for line in Path(path).read_bytes().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if (isinstance(row, dict) and isinstance(row.get("id"), str) and isinstance(row.get("labeller"), str) and row["labeller"]
                and row.get("label") in ("in", "out") and row.get("ledger_verdict") in ("in", "out") and row.get("regate_verdict") in ("in", "out")):
            out.append(row)
    return out


def apply(ledgers, labels, chosen):
    """Change `ledgers` in place. `chosen` is verdicts.resolve(): the re-gate row of each lead. Returns counts by outcome."""
    count = {"kept": 0, "to in": 0, "to out": 0, "ledger changed": 0, "no record": 0, "no re-gate row": 0, "re-gate changed": 0}
    for row in labels:
        catalog, _, key = row["id"].partition("|")
        record = ledgers.get(catalog, {}).get("candidates", {}).get(key)
        fresh = chosen.get(row["id"])
        if record is None:
            count["no record"] += 1
        elif (record.get("gate") or {}).get("verdict") != row["ledger_verdict"]:
            count["ledger changed"] += 1
        elif row["label"] == row["ledger_verdict"]:
            count["kept"] += 1
        elif fresh is None or fresh["reason"] in verdicts.NOT_JUDGED:
            count["no re-gate row"] += 1
        elif fresh["verdict"] != row["regate_verdict"] or fresh["verdict"] != row["label"]:
            count["re-gate changed"] += 1  # the re-gate row is not the one that was labelled
        else:
            gate = {**apply_.gate_record(fresh), "label": row["label"], "labeller": row["labeller"]}
            record["gate_prev"] = record["gate"]
            record["gate"] = gate
            if gate["verdict"] == "out":
                record["reason"] = "gated-out"
                record["screened_out"] = gate["day"]
                record["agent_reason"] = f"gate: {gate['reason']}: {gate['why']}"[:400]
            else:
                record["reason"] = "candidate"
                record.pop("screened_out", None)
                record.pop("agent_reason", None)
            count[f"to {gate['verdict']}"] += 1
    return count


def write_all(folder, ledgers):
    """Write every ledger to a .part file, then rename each over its ledger. A failed write leaves the ledgers as they were."""
    parts = []
    try:
        for catalog, ledger in ledgers.items():
            part = Path(folder) / f"{catalog}.json.part"
            parts.append((part, Path(folder) / f"{catalog}.json"))
            part.write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n")  # as catalog_collect writes it
        for part, target in parts:
            part.replace(target)
    finally:
        for part, _ in parts:
            part.unlink(missing_ok=True)  # only a part that was not renamed is left


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ledgers", type=Path, default=apply_.LEDGERS)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    ledgers = {c: json.loads((args.ledgers / f"{c}.json").read_text()) for c in apply_.CATALOGS}
    labels = read_labels()
    count = apply(ledgers, labels, verdicts.resolve())
    print(f"{len(labels)} labels; " + ", ".join(f"{k} {v}" for k, v in count.items()))
    if args.write:
        write_all(args.ledgers, ledgers)
    return count


if __name__ == "__main__":
    main()
