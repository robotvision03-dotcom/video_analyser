#!/bin/bash
set -e
install -m 644 /tmp/nvr-dashboard.service /etc/systemd/system/nvr-dashboard.service
install -d /etc/systemd/system/nvr-dashboard.service.d
install -m 644 /tmp/nvr-dashboard-network.conf /etc/systemd/system/nvr-dashboard.service.d/network.conf
install -d /etc/systemd/system/nvr-recorder.service.d
install -m 644 /tmp/nvr-recorder-timeout.conf /etc/systemd/system/nvr-recorder.service.d/timeout.conf
systemctl daemon-reload
systemctl reset-failed nvr-dashboard.service nvr-recorder.service || true
systemctl enable nvr-dashboard.service
systemctl restart nvr-dashboard.service
sleep 2
systemctl is-active nvr-dashboard.service
ss -ltnp | grep 8080 || true
systemctl status nvr-dashboard.service --no-pager -l | head -25
echo eth0:
ip -br link show eth0 || true
systemctl is-active nvr-recorder.service || true
