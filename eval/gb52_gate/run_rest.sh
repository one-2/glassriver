#!/bin/bash
# Run every gate step that needs no agent: extract (batches), verify, cards, second passes, samples.
# Usage: G=<scratch gate dir> GLASSBAY=<glassbay checkout> eval/gb52_gate/run_rest.sh
# Log: $G/batch.log (extract) and $G/rest.log (all later steps). One step at a time, 4 calls in flight.
# Writes only scratch databases under $G. Labelling is left to do; it needs an agent or a person.
set -u
G=${G:?set G to the scratch gate directory}
GLASSBAY=${GLASSBAY:?set GLASSBAY to a glassbay staging checkout}
cd "$(dirname "$0")/../.."
export VIRTUAL_ENV=
up() { [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8311/v1/models)" = 200 ]; }
step() { up || { echo "STOP server down before: $1"; exit 1; }; echo "== $(date +%T) $1"; shift; "$@" || { echo "STOP step failed"; exit 1; }; }
gr() { uv run --no-sync python -m glassriver.cli --config "$G/cfg/config.yaml" "$@"; }
split() { uv run --no-sync python eval/gb52_gate/split_calls.py --config "$G/cfg/config.yaml" "$@"; }

G=$G eval/gb52_gate/run_extract_batches.sh
left=$(python3 -c "import sqlite3;print(sqlite3.connect('$G/work/work.sqlite').execute('select count(*) from corpus where extracted_at is null').fetchone()[0])")
[ "$left" = 0 ] || { echo "STOP extract not complete: $left papers left"; exit 1; }

step "verify (unchanged)" gr verify
step "verify (split 15)" split verify --size 15
# Links are measured from zero on the final rows.
python3 -c "import sqlite3;c=sqlite3.connect('$G/pub.sqlite');c.execute('delete from card_links');c.commit()"
step "keys" uv run --no-sync python - "$G" "$GLASSBAY" <<'P'
import json, sqlite3, sys
from pathlib import Path
from glassriver import cards
G, GB = sys.argv[1], Path(sys.argv[2])
pub = sqlite3.connect(f"file:{G}/pub.sqlite?mode=ro", uri=True)
pub.row_factory = sqlite3.Row
ids = open(f"{G}/heldout_ids.txt").read().split()
q = ",".join("?" * len(ids))
new = set()
for role, col in cards.ROLES.items():
    old = {r[0] for r in pub.execute(f"select distinct {col} from results where arxiv_id not in ({q}) and {col} is not null", ids)}
    for (n,) in pub.execute(f"select distinct {col} from results where arxiv_id in ({q}) and verdict != 'fail' and {col} != ''", ids):
        if n not in old:
            new.add((role, n))
counts = cards.names_by_role(pub)
keys = [e["key"] for e in cards.entries(GB) if new & set(cards.candidates(e, counts, cards.own_paper_names(e, pub)))]
json.dump(sorted(keys), open(f"{G}/link_keys.json", "w"))
json.dump(sorted(new), open(f"{G}/new_names.json", "w"))
print(f"{len(new)} new names, {len(keys)} entries")
P
step "cards (unchanged)" gr cards --glassbay "$GLASSBAY" --no-write --only $(python3 -c "import json;print(' '.join(json.load(open('$G/link_keys.json'))))")
step "cards (split 8)" split cards --size 8 --glassbay "$GLASSBAY" --keys "$G/link_keys.json"
step "sample rows" python3 eval/gb52_gate.py sample-rows --pub "$G/pub.sqlite" --work "$G/work/work.sqlite" --ids "$G/heldout_ids.txt" --out "$G/final" --n 150
step "sample links" python3 eval/gb52_gate.py sample-links --pub "$G/pub.sqlite" --out "$G/final" --n 400
echo "== $(date +%T) done"
