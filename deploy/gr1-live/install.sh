#!/usr/bin/env bash
# Write the systemd user units for the daily GR 1 live update. It does not enable or start them.
# Usage: bash deploy/gr1-live/install.sh
# Then run: systemctl --user enable --now glassriver-live.timer
# The run needs the GPU scheduler tick (gpusched-tick.service, tools/gpu/install-sched-timers.sh in glassland).
# Do not enable that script's gr1-live.timer as well: it starts the same job without the skip checks.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${GLASSLAND_ROOT:-/home/stephen/glassland}"
UNIT_DIR="${UNIT_DIR:-$HOME/.config/systemd/user}"
mkdir -p "$UNIT_DIR" "$ROOT/gpu/sched"
cat > "$UNIT_DIR/glassriver-live.service" <<UNIT
[Unit]
Description=Glassriver daily live update (GR 1), queued by the GPU scheduler

[Service]
Type=oneshot
Environment=PYTHONUNBUFFERED=1
Environment=GLASSLAND_ROOT=$ROOT
Environment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=/usr/bin/python3 $DIR/run_live.py
TimeoutStartSec=9h
StandardOutput=append:$ROOT/gpu/sched/glassriver-live.log
StandardError=append:$ROOT/gpu/sched/glassriver-live.log
UNIT
cat > "$UNIT_DIR/glassriver-live.timer" <<UNIT
[Unit]
Description=Glassriver daily live update at 08:15 UTC

[Timer]
OnCalendar=*-*-* 08:15:00 UTC
Persistent=true

[Install]
WantedBy=timers.target
UNIT
if [ "${NO_SYSTEMCTL:-}" != 1 ]; then systemctl --user daemon-reload; fi
echo "wrote glassriver-live.service and glassriver-live.timer in $UNIT_DIR. Not enabled, not started."
