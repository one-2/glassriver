#!/bin/bash
# Extract in batches of 4 papers, so that a server crash loses at most one batch.
# G = scratch gate directory (cfg/config.yaml, work/work.sqlite). Never point it at the canonical database.
# A batch with a transient error (connect, HTTP 5xx, timeout) is retried once; INSERT OR IGNORE keeps rows
# unique. HTTP 400 (prompt too long) is deterministic and is not retried. A dead server stops the script.
G=${G:?set G to the scratch gate directory}
cd "$(dirname "$0")/../.."
LOG=$G/work/logs/api_calls.jsonl
up() { [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8311/v1/models)" = 200 ]; }
tries=0
for i in $(seq 1 16); do
  ids=$(python3 -c "
import sqlite3;c=sqlite3.connect('$G/work/work.sqlite')
print(' '.join(r[0] for r in c.execute('select arxiv_id from corpus where chunked_at is not null and extracted_at is null order by arxiv_id limit 4')))")
  [ -z "$ids" ] && break
  up || { echo "STOP server down before batch" >> "$G/batch.log"; break; }
  before=$(cat "$LOG" 2>/dev/null | wc -l)
  out=$(VIRTUAL_ENV= uv run --no-sync python -m glassriver.cli --config "$G/cfg/config.yaml" extract --endpoint local_qwen36 --limit 4 2>&1)
  new=$(tail -n +$((before + 1)) "$LOG")
  bad=$(echo "$new" | grep -cE '"error": "(ConnectError|ReadTimeout|RemoteProtocolError|HTTP 5)')
  long=$(echo "$new" | grep -c '"error": "HTTP 400')
  echo "$(date +%T) batch $i try $tries ids=$ids transient=$bad http400=$long: $(echo "$out" | tr -d '\n ' | tail -c 200)" >> "$G/batch.log"
  echo "$out" | grep -q '"papers":' || { echo "STOP bad output" >> "$G/batch.log"; break; }
  up || { echo "STOP server down during batch" >> "$G/batch.log"; break; }
  if echo "$out" | grep -Eq '"errors": [1-9]' && [ "$bad" -gt 0 ] && [ $tries -lt 1 ]; then tries=1; continue; fi
  tries=0
  python3 - "$G" $ids <<P
import sqlite3,sys
c=sqlite3.connect(sys.argv[1]+'/work/work.sqlite')
for a in sys.argv[2:]: c.execute("update corpus set extracted_at=coalesce(extracted_at,datetime('now')) where arxiv_id=?",(a,))
c.commit()
P
done
echo finished >> "$G/batch.log"
