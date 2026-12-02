#!/usr/bin/env bash
# CPE180P Security Hardening Script for Headless VirtualBox Ubuntu VM
set -euo pipefail

SUBNET="${1:-192.168.56.0/24}"

echo "[Security] Configuring UFW firewall (subnet: $SUBNET)..."
sudo ufw --force reset
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow 22/tcp comment "SSH key-based administration"
sudo ufw allow from "$SUBNET" to any port 8000 proto tcp comment "EdgePPE FastAPI service"
sudo ufw --force enable
sudo ufw status verbose

echo "[Security] Hardening SSH daemon (disable password authentication)..."
sudo sed -i 's/^#*PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
sudo sed -i 's/^#*PubkeyAuthentication.*/PubkeyAuthentication yes/' /etc/ssh/sshd_config
sudo systemctl restart ssh
echo "[DONE] UFW and SSH key-only access configured."
