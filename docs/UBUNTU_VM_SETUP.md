# Headless Ubuntu Server VM Setup Guide (Oracle VM VirtualBox + Docker + UFW)

This guide configures the **dedicated headless Ubuntu Server Linux VM** in Oracle VM VirtualBox to host the containerized **EdgePPE-Vision** FastAPI + ONNX Runtime inference service, communicating with a client running on **Windows 11 or Ubuntu WSL2**.

---

## 1. VirtualBox VM Compute & Storage Sizing

* **OS**: Ubuntu Server 22.04 LTS / 24.04 LTS (Headless, no GUI)
* **vCPU Cores**: 2 vCPUs
* **RAM**: 2 GB – 4 GB (Container memory capped at `512 MB`)
* **Storage**: **20 GB VDI** (Dynamically allocated)
* **Network Adapter**:
  * **Adapter 1**: `Host-Only Adapter` (`VirtualBox Host-Only Ethernet Adapter`, e.g., `192.168.56.x`) **OR** `Bridged Adapter`
  * *(Optional Adapter 2)*: `NAT` for outbound `apt` / Docker Hub / Git access if using Host-Only on Adapter 1

Launch the VM in **Headless Start** mode from VirtualBox Manager or CLI:
```powershell
VBoxManage startvm "CPE180P-EdgePPE-VM" --type headless
```

---

## 2. SSH Key Authentication & UFW Firewall Hardening

1. **Enforce SSH Key-Based Login** (`/etc/ssh/sshd_config`):
   ```bash
   sudo sed -i 's/^#*PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
   sudo sed -i 's/^#*PubkeyAuthentication.*/PubkeyAuthentication yes/' /etc/ssh/sshd_config
   sudo systemctl restart ssh
   ```

2. **Configure UFW Firewall** (or run `bash scripts/setup_vm_ufw.sh`):
   ```bash
   sudo ufw default deny incoming
   sudo ufw default allow outgoing
   sudo ufw allow 22/tcp comment "SSH access"
   sudo ufw allow from 192.168.56.0/24 to any port 8000 proto tcp comment "FastAPI Inference API (Host-Only subnet)"
   sudo ufw enable
   sudo ufw status verbose
   ```

---

## 3. Docker & Docker Compose Installation inside the Headless VM

```bash
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 git
sudo usermod -aG docker $USER
newgrp docker
```

---

## 4. Deploying the Containerized Microservice

1. Clone your repository and place your generated `.onnx` models in `models/` (since `*.onnx` is ignored by `.gitignore`):
   ```bash
   git clone https://github.com/Paul-Aldrei-Tamayo/EdgePPE-Vision.git ~/EdgePPE-Vision
   cd ~/EdgePPE-Vision
   ```
2. Build and start the non-root container (`python:3.10-slim`, port `8000`, `512 MB` memory limit):
   ```bash
   docker compose up -d --build
   ```
3. Verify non-root execution, resource footprint, and health:
   ```bash
   docker exec edgeppe-vision-api id
   docker stats --no-stream edgeppe-vision-api
   curl http://localhost:8000/api/v1/health
   ```

---

## 5. Testing from Windows 11 / Ubuntu WSL2 Client

From your Windows 11 or Ubuntu WSL2 terminal:
```bash
python client/wsl_win_client.py --server http://<VM_HOST_ONLY_IP>:8000 --source samples/images/test.jpg
```
Check real-time latency SLA compliance and data drift telemetry:
```bash
curl http://<VM_HOST_ONLY_IP>:8000/api/v1/metrics
```
