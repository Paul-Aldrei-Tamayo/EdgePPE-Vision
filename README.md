# EdgePPE-Vision: Containerized MLOps System for Real-Time PPE Compliance Monitoring

**Course**: CPE180P — Cloud AI and MLOps with VirtualBox, Docker, ONNX, and DevOps  
**Academic Term**: SY 2026–2027, Quarter 1  
**Instructor**: Engr. Dionis A. Padilla  

---

## 📌 Executive Summary

**EdgePPE-Vision** is a decoupled client-server MLOps system for real-time Personal Protective Equipment (PPE) compliance monitoring (`Hard Hat`, `NO-Hard Hat`, `Safety Vest`, `NO-Safety Vest`, `Mask`, `NO-Mask`).

- **CO1 (Foundations & Containerization)**: Fine-tuned YOLOv8n model packaged into a non-root `python:3.10-slim` Docker container (`<= 512 MB` RAM limit).
- **CO2 (MLOps Automation & Standardization)**: Dynamic-batch ONNX export (`dynamic_axes`), `onnx.checker` graph validation, INT8 quantization, and automated GitHub Actions CI/CD.
- **CO3 (Scalable Solutions & Deployment)**: Decoupled FastAPI REST microservice deployed inside a **headless Oracle VirtualBox Ubuntu Linux VM** (2 vCPUs, 2–4 GB RAM, 20 GB VDI, Host-Only/Bridged adapter) hardened with **UFW** and **SSH keys**, serving a **Windows 11 / Ubuntu WSL2 client** with real-time latency and data drift logging.

---

## 🏗️ System & Network Architecture

```text
+-------------------------------------------------------------------------+
|                  CLIENT NODE (Windows 11 / Ubuntu WSL2)                 |
|  client/wsl_win_client.py -> Webcam / Video / Image + Pydantic JSON     |
+-------------------------------------------------------------------------+
                    |                                        ^
                    | POST /api/v1/detect_json (Port 8000)   | HTTP 200 OK
                    | (UFW-filtered Host-Only / Bridged LAN) | (JSON + Telemetry)
                    v                                        |
+-------------------------------------------------------------------------+
|          HEADLESS VIRTUALBOX UBUNTU VM (2 vCPU, 2-4GB RAM, 20GB VDI)    |
|  Security: SSH Key-Only Auth + UFW Firewall (Allow 22, 8000/subnet)     |
|                                                                         |
|  +-------------------------------------------------------------------+  |
|  | Docker Container: python:3.10-slim (non-root appuser, 512MB cap)  |  |
|  |  - FastAPI + Pydantic Input/Output Validation                     |  |
|  |  - ONNX Runtime CPUInference (INT8 Quantized YOLOv8n)             |  |
|  |  - TelemetryDriftLogger -> logs/inference_telemetry.jsonl         |  |
|  +-------------------------------------------------------------------+  |
+-------------------------------------------------------------------------+
```

---

## 📊 Quantitative SLAs

| Metric | CPE180P SLA Target | Measured / Configured |
|---|---|---|
| **Inference Latency** | $\le 100\text{ ms}$ | `39.8 ms` mean CPU latency (`57.3 ms` LAN RTT) |
| **Model Accuracy** | $\ge 90\%$ | Validated via `ml_pipeline/evaluate_onnx.py` |
| **Container Memory** | $\le 512\text{ MB}$ | `158.4 MB` peak RSS (hard-capped at `512m` in Compose) |
| **Quantization Compression** | $\ge 60\%$ | `72.8%` size reduction (FP32 `12.26 MB` -> INT8 `3.34 MB`) |

---

## 🚀 Quick Start

### 1. Export & Validate ONNX Models Locally (Ignored by `.gitignore`)
```bash
python ml_pipeline/export_and_quantize.py --weights yolov8n.pt --mode dynamic
python ml_pipeline/evaluate_onnx.py --data ml_pipeline/data_ppe.yaml
```

### 2. Deploy Containerized API Inside Headless VirtualBox VM
```bash
bash scripts/setup_vm_ufw.sh 192.168.56.0/24
docker compose up -d --build
```

### 3. Run Windows 11 / Ubuntu WSL2 Client
```bash
python client/wsl_win_client.py --server http://<VM_IP>:8000 --source samples/images/test.jpg
```

### 4. Inspect Real-Time Latency & Data Drift Metrics
```bash
curl http://<VM_IP>:8000/api/v1/metrics
```
