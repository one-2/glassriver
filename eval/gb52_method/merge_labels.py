"""Merge new labels into eval/gb52_method/labels.jsonl (GR 179).

  python3 eval/gb52_method/merge_labels.py emit.jsonl new_labels.jsonl "<labeller description>"

`emit.jsonl` is the output of `score.py --emit`. `new_labels.jsonl` holds one {key, label, codes, note} line per row.
A row whose key is in the pool already is skipped. A label line with no emitted row, or an unknown label, is an error.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODES = {"OK", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "U"}


def main(emit: Path, new: Path, labeller: str, pool: Path = HERE / "labels.jsonl") -> int:
    rows = {d["key"]: d for d in (json.loads(x) for x in emit.read_text().splitlines() if x.strip())}
    have = {json.loads(x)["key"] for x in pool.read_text().splitlines() if x.strip()} if pool.exists() else set()
    added = 0
    with pool.open("a") as f:
        for x in new.read_text().splitlines():
            if not x.strip():
                continue
            d = json.loads(x)
            if d["key"] not in rows:
                raise SystemExit(f"label for unknown key {d['key']}")
            if d["label"] not in CODES:
                raise SystemExit(f"unknown label {d['label']!r} for key {d['key']}")
            if d["key"] in have:
                continue
            r = rows[d["key"]]
            f.write(json.dumps({"key": d["key"], "arxiv_id": r["arxiv_id"], "chunk_ref": r["chunk_ref"], "row": r["row"],
                                "label": d["label"], "codes": d.get("codes", []), "note": d.get("note", ""),
                                "rubric": "extract-rubric-v1", "labeller": labeller}, ensure_ascii=False) + "\n")
            added += 1
    print(f"merge: {added} labels added, {len(rows) - added} emitted rows without a new label")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))
