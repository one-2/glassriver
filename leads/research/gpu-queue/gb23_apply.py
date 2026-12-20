"""GB 23: write the gate verdicts of the GB 23 files into the catalog ledgers. No model, no network.

Usage: python3 leads/research/gpu-queue/gb23_apply.py [--ledgers DIR] [--write]
Without --write it prints the counts and writes nothing. It is the one writer of these ledgers for GB 23.
It follows `catalog_gate.gate_ledger`: a record gets `gate`; an "out" record also gets reason "gated-out", `screened_out` and
`agent_reason`, and it stays in the ledger (nothing is deleted). An "in" record stays a "candidate", so scripts/import_candidates.py
in glassbay writes it as an unchecked candidate. One verdict per lead comes from gb23_verdicts.resolve (re-gate first, GR 66 second).
A lead with no judged row (unread or no-answer) is left as it is. A record is changed only when it is still ungated:
review "agent", reason "candidate", no `gate` and no `attempts`. Running it again changes nothing."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gb23_verdicts as verdicts  # noqa: E402

LEDGERS = Path(__file__).resolve().parents[1] / "catalog-ledgers"
CATALOGS = ("evals", "guardrails", "interp", "incidents")


def gate_record(row):
    """The `gate` field of one result row, in the shape of catalog_gate.gate_ledger (judges is the list of served models)."""
    return {"verdict": row["verdict"], "reason": row["reason"], "why": row.get("why") or "", "quote": row.get("quote") or "",
            "cost": 0.0, "day": str(row.get("at", ""))[:10], "judges": [row.get("model") or "unknown"],
            "code": row.get("code") or "", "source": row["source"]}


def apply(ledgers, chosen):
    """Change the records in `ledgers` ({catalog: ledger dict}) in place. Returns counts: applied (by verdict), skipped (by cause)."""
    count = {"in": 0, "out": 0, "not judged": 0, "unknown catalog": 0, "no record": 0, "already gated": 0, "not an open lead": 0}
    for lead_id, row in sorted(chosen.items()):
        if row["reason"] in verdicts.NOT_JUDGED:
            count["not judged"] += 1
            continue
        catalog, _, key = lead_id.partition("|")
        if catalog not in ledgers:
            count["unknown catalog"] += 1
            continue
        record = ledgers[catalog]["candidates"].get(key)
        if record is None:
            count["no record"] += 1
        elif "gate" in record or "attempts" in record:
            count["already gated"] += 1
        elif record.get("review") != "agent" or record.get("reason") != "candidate":
            count["not an open lead"] += 1
        else:
            gate = gate_record(row)
            record["gate"] = gate
            if gate["verdict"] == "out":
                record["reason"] = "gated-out"
                record["screened_out"] = gate["day"]
                record["agent_reason"] = f"gate: {gate['reason']}: {gate['why']}"[:400]
            count[gate["verdict"]] += 1
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ledgers", type=Path, default=LEDGERS)
    parser.add_argument("--write", action="store_true", help="save the ledgers (default: print counts only)")
    args = parser.parse_args(argv)
    ledgers = {c: json.loads((args.ledgers / f"{c}.json").read_text()) for c in CATALOGS}
    chosen = verdicts.resolve()
    count = apply(ledgers, chosen)
    print(f"{len(chosen)} leads with a row; " + ", ".join(f"{k} {v}" for k, v in count.items()))
    if args.write:
        for catalog, ledger in ledgers.items():
            (args.ledgers / f"{catalog}.json").write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n")  # as catalog_collect writes it
    return count


if __name__ == "__main__":
    main()
