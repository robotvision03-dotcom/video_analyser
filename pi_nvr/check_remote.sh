#!/bin/bash
set -e
sleep 2
echo "=== cloudflared ==="
systemctl is-active cloudflared-nvr.service || true
systemctl is-enabled cloudflared-nvr.service || true
grep -E 'https://.*trycloudflare.com|ERR |failed' /tmp/cloudflared_nvr.log | tail -20 || true
echo "=== events API filter ==="
cd /opt/nvr
python3 - <<'PY'
from events import summarize_events
import json
from pathlib import Path
ev = summarize_events(20)
print("shown:", [(e.get("type"), (e.get("message") or "")[:70]) for e in ev])
raw = json.loads(Path("/mnt/nvr/system/events.json").read_text())
print("stored types:", [e.get("type") for e in raw])
PY
