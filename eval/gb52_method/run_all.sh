#!/bin/bash
# Run GB 52 method variants one after another (one run at a time keeps the agent at 8 requests or less).
# Usage: eval/gb52_method/run_all.sh "control-r1:" "roles-r1:--rules" "colmap-r1:--colmap" ...
# Each argument is NAME:FLAGS. A finished run (meta.json with failed_items 0) is skipped. Log: runs/run_all.log.
set -u
cd "$(dirname "$0")/../.."
export VIRTUAL_ENV=
LOG=eval/gb52_method/runs/run_all.log
mkdir -p eval/gb52_method/runs
for spec in "$@"; do
  name=${spec%%:*}; flags=${spec#*:}
  meta=eval/gb52_method/runs/$name/meta.json
  if [ -f "$meta" ] && python3 -c "import json,sys;sys.exit(0 if json.load(open('$meta'))['failed_items']==0 else 1)"; then
    echo "== $(date -u +%T) skip $name (done)" >> "$LOG"; continue
  fi
  echo "== $(date -u +%T) start $name $flags" >> "$LOG"
  # shellcheck disable=SC2086
  uv run --no-sync python eval/gb52_method/run.py --name "$name" $flags >> "$LOG" 2>&1
  echo "== $(date -u +%T) end $name exit $?" >> "$LOG"
done
