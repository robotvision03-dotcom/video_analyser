#!/bin/bash
set -euo pipefail
TS=$(date +%Y%m%d_%H%M%S)
BK=/opt/nvr/backups_$TS
mkdir -p "$BK"
cp -a /opt/nvr/recorder.py /opt/nvr/app.py /opt/nvr/cleanup.py "$BK/" 2>/dev/null || true
echo "Backup: $BK"

install -m 644 /tmp/nvr_deploy/motion_detect.py /opt/nvr/motion_detect.py
install -m 644 /tmp/nvr_deploy/recorder.py /opt/nvr/recorder.py
install -m 644 /tmp/nvr_deploy/app.py /opt/nvr/app.py
if [ ! -f /opt/nvr/zones.json ]; then
  install -m 644 /tmp/nvr_deploy/zones.json /opt/nvr/zones.json
fi
chown omid:omid /opt/nvr/motion_detect.py /opt/nvr/recorder.py /opt/nvr/app.py /opt/nvr/zones.json

echo "Syntax check..."
/usr/bin/python3 -m py_compile /opt/nvr/motion_detect.py /opt/nvr/recorder.py
/home/omid/yolo-pose/venv/bin/python -m py_compile /opt/nvr/app.py /opt/nvr/motion_detect.py

echo "Restarting services (brief recording interruption)..."
sudo systemctl restart nvr-recorder
sudo systemctl restart nvr-dashboard
sleep 3
systemctl is-active nvr-recorder
systemctl is-active nvr-dashboard
cat /tmp/nvr-camera-status.json || true
echo DEPLOY_OK
