"""Count the MultiAgentBay card values that cite one arXiv paper and are among the joined rows of the same model.

This checks that a value exists for the model, not that it sits in the same column, so a chance match counts.
A card value with unit `100 - ...` is compared as 100 minus the value. A cell `a/b` also counts as 100a/b (1 decimal).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def cell_values(text: str) -> list[float]:
    """The numbers that one joined cell stands for."""
    text = text.strip().replace("\u2212", "-")
    out = []
    fraction = re.match(r"(\d+)\s*/\s*(\d+)", text)
    if fraction and int(fraction[2]):
        out.append(round(100 * int(fraction[1]) / int(fraction[2]), 1))
    number = re.match(r"[-+]?\d[\d,]*(\.\d+)?", text)
    if number:
        out.append(float(number[0].replace(",", "")))
    return out


def card_values(node):
    """Every dict of a card that has a numeric value and a source."""
    if isinstance(node, dict):
        value = node.get("value")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and node.get("source"):
            yield node
        node = list(node.values())
    if isinstance(node, list):
        for child in node:
            yield from card_values(child)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mab", type=Path, required=True)
    ap.add_argument("--joined", type=Path, required=True)
    ap.add_argument("--arxiv", required=True)
    a = ap.parse_args(argv)
    have: dict = {}
    for line in a.joined.read_text().splitlines():
        r = json.loads(line)
        if r["source"] == "paper" and r["arxiv"] == a.arxiv:
            have.setdefault(r["model"], set()).update(cell_values(r["value"]))
    found, missed = 0, []
    for path in sorted(a.mab.glob("cards/*.json")):
        card = json.loads(path.read_text())
        for v in card_values(card):
            if a.arxiv not in str(v["source"]) or card["model"] not in have:
                continue
            want = 100 - v["value"] if str(v.get("unit", "")).startswith("100 -") else v["value"]
            if any(abs(want - x) < 1e-9 for x in have[card["model"]]):
                found += 1
            else:
                missed.append(f"{card['model']}: {v['value']} ({v.get('location')})")
    print(f"{found} of {found + len(missed)} card values found")
    for m in missed:
        print("missed:", m)


if __name__ == "__main__":
    main()
