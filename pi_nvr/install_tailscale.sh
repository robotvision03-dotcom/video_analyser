#!/bin/bash
set -euo pipefail
cd /tmp
rm -rf /tmp/tailscale_extract
mkdir -p /tmp/tailscale_extract
tar -xzf /tmp/tailscale_arm64.tgz -C /tmp/tailscale_extract
DIR=$(find /tmp/tailscale_extract -maxdepth 1 -type d -name 'tailscale_*' | head -1)
echo "DIR=$DIR"
ls -la "$DIR"
install -m 755 "$DIR/tailscale" /usr/sbin/tailscale
install -m 755 "$DIR/tailscaled" /usr/sbin/tailscaled
mkdir -p /var/lib/tailscale /var/run/tailscale
cat >/etc/systemd/system/tailscaled.service <<'EOF'
[Unit]
Description=Tailscale node agent
Documentation=https://tailscale.com/docs/
Wants=network-online.target
After=network-online.target NetworkManager.service systemd-resolved.service

[Service]
ExecStart=/usr/sbin/tailscaled --state=/var/lib/tailscale/tailscaled.state --socket=/run/tailscale/tailscaled.sock --port=41641
ExecStopPost=/usr/sbin/tailscaled --cleanup
Restart=on-failure
RuntimeDirectory=tailscale
RuntimeDirectoryMode=0755
StateDirectory=tailscale
StateDirectoryMode=0700
Type=notify

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now tailscaled
sleep 2
systemctl is-active tailscaled
tailscale version
echo INSTALL_OK
