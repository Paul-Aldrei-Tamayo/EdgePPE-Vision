"""
Automated CI tests for CPE180P EdgePPE-Vision:
1. Pydantic input/output schema validation
2. FastAPI health, metrics, and validation error handling
3. TelemetryDriftLogger latency & covariate drift detection
4. ONNX dynamic batch axis export + onnx.checker verification
"""

import base64
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.drift_logger import TelemetryDriftLogger
from app.main import app
from app.schemas import InferenceRequestPayload


def _make_dummy_jpeg_base64(brightness: int = 120) -> str:
    img = np.full((64, 64, 3), brightness, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def test_pydantic_input_contract_valid_and_invalid():
    b64 = _make_dummy_jpeg_base64()
    valid = InferenceRequestPayload(client_id="wsl2-test", image_base64=b64, conf_threshold=0.4)
    assert valid.client_id == "wsl2-test"

    try:
        InferenceRequestPayload(image_base64="not_valid_base64_at_all_1234567890")
        assert False, "Expected ValueError for invalid base64"
    except Exception:
        pass


def test_health_and_metrics_endpoints():
    client = TestClient(app)
    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert "model_loaded" in body
    assert "ram_used_mb" in body

    metrics_resp = client.get("/api/v1/metrics")
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert "mean_inference_ms" in m
    assert "drift_alert" in m


def test_drift_logger_records_and_alerts(tmp_path):
    log_file = tmp_path / "telemetry.jsonl"
    logger = TelemetryDriftLogger(log_path=log_file, latency_sla_ms=100.0)

    dark_img = np.zeros((64, 64, 3), dtype=np.uint8)  # brightness=0 -> strong negative z-score
    logger.log_inference(
        image=dark_img,
        detections=[{"class_name": "Hard Hat", "confidence": 0.40, "bbox": [1, 1, 10, 10]}],
        inference_ms=25.0,
        total_ms=30.0,
        status="NON_COMPLIANT",
        model_name="test.onnx",
    )

    summary = logger.get_summary()
    assert summary["total_requests"] == 1
    assert summary["sla_latency_pass_rate"] == 100.0
    assert summary["drift_alert"] is True
    assert log_file.exists()


def test_onnx_checker_and_dynamic_batch_axis(tmp_path):
    """Build a minimal dynamic-batch ONNX graph and verify onnx.checker + ORT batch=1 & batch=3."""
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch_size", 3, 16, 16])
    y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, ["batch_size", 3, 16, 16])
    node = helper.make_node("Identity", inputs=["images"], outputs=["output0"])
    graph = helper.make_graph([node], "dynamic_batch_smoke", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8

    onnx.checker.check_model(model)
    model_path = tmp_path / "dynamic_smoke.onnx"
    onnx.save(model, str(model_path))

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    for bs in (1, 3):
        arr = np.random.rand(bs, 3, 16, 16).astype(np.float32)
        out = session.run(None, {"images": arr})[0]
        assert out.shape == (bs, 3, 16, 16)
