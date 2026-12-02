"""
EdgePPE-Vision: FastAPI Inference Microservice
Course: CPE180P - Cloud AI and MLOps with VirtualBox, Docker, ONNX, and DevOps

Exposes decoupled REST endpoints inside a containerized Ubuntu VirtualBox VM
for Windows 11 / Ubuntu WSL2 clients. Provides ONNX Runtime acceleration,
Pydantic input/output validation, and real-time latency & data drift logging.
"""

import os
import time
import base64
import psutil
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Request, Query, HTTPException, status
from fastapi.responses import Response, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .config import (
    BACKEND_DIR,
    PROJECT_ROOT,
    FP32_MODEL_PATH,
    INT8_MODEL_PATH,
    ACTIVE_MODEL,
    MANDATORY_GEAR,
    VIOLATION_CLASSES,
)
from .schemas import (
    DetectionResponse,
    ServerHealthResponse,
    DetectionItem,
    ComplianceDetails,
    InferenceRequestPayload,
    DriftMetricsResponse,
)
from .detector import ONNXDetector
from .compliance import ComplianceEngine
from .drift_logger import TelemetryDriftLogger

app = FastAPI(
    title="EdgePPE-Vision Inference API",
    description="CPE180P Containerized ONNX Runtime PPE Compliance & Drift-Monitored Microservice",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates_dir = BACKEND_DIR / "templates"
static_dir = BACKEND_DIR / "static"
samples_dir = PROJECT_ROOT / "samples"
logs_dir = PROJECT_ROOT / "logs"

templates_dir.mkdir(parents=True, exist_ok=True)
static_dir.mkdir(parents=True, exist_ok=True)
logs_dir.mkdir(parents=True, exist_ok=True)

templates = Jinja2Templates(directory=str(templates_dir))
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
if samples_dir.exists():
    app.mount("/samples", StaticFiles(directory=str(samples_dir)), name="samples")

use_int8 = (ACTIVE_MODEL.lower() == "int8") and os.path.exists(INT8_MODEL_PATH)
initial_model = INT8_MODEL_PATH if use_int8 else FP32_MODEL_PATH

try:
    detector = ONNXDetector(model_path=initial_model)
    print(f"[FastAPI Server] Model loaded successfully: {initial_model} (INT8: {detector.is_quantized})")
except Exception as e:
    print(f"[FastAPI Server] Warning: Detector not initialized ({e})")
    detector = None

compliance_engine = ComplianceEngine(
    mandatory_gear=MANDATORY_GEAR,
    violation_classes=VIOLATION_CLASSES,
)

telemetry_logger = TelemetryDriftLogger(
    log_path=logs_dir / "inference_telemetry.jsonl",
    baseline_path=PROJECT_ROOT / "models" / "baseline_profile.json",
    latency_sla_ms=100.0,
)


def decode_bytes_to_image(image_bytes: bytes) -> np.ndarray:
    """Decode raw bytes into an OpenCV BGR frame."""
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No image data received. Provide a multipart file, raw JPEG body, or base64 JSON.",
        )
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Unable to decode image bytes into a valid visual frame.",
        )
    return image


async def decode_image_request(request: Request, file: Optional[UploadFile] = None) -> np.ndarray:
    """Decode image from multipart UploadFile or raw POST bytes."""
    image_bytes = await file.read() if file is not None else await request.body()
    return decode_bytes_to_image(image_bytes)


def _execute_detection_pipeline(
    image: np.ndarray,
    conf_threshold: Optional[float],
    iou_threshold: Optional[float],
    enforce_mask: bool,
    client_id: str,
) -> DetectionResponse:
    if detector is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")

    t_start = time.perf_counter()
    detections, latency_ms = detector.detect(
        image,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )
    compliance_result = compliance_engine.evaluate(detections, enforce_mask=enforce_mask)
    total_ms = (time.perf_counter() - t_start) * 1000.0

    telemetry_logger.log_inference(
        image=image,
        detections=detections,
        inference_ms=latency_ms,
        total_ms=total_ms,
        status=compliance_result["status"],
        model_name=os.path.basename(detector.model_path),
        client_id=client_id,
    )

    return DetectionResponse(
        status=compliance_result["status"],
        inference_time_ms=latency_ms,
        total_detected=len(detections),
        detections=[DetectionItem(**d) for d in detections],
        compliance_details=ComplianceDetails(
            is_compliant=compliance_result["is_compliant"],
            mandatory_present=compliance_result["mandatory_present"],
            missing_mandatory=compliance_result["missing_mandatory"],
            violations_detected=compliance_result["violations_detected"],
            summary=compliance_result["summary"],
        ),
    )


@app.get("/", response_class=HTMLResponse)
async def get_dashboard(request: Request):
    """Interactive EdgePPE-Vision Web Dashboard."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "model_type": "INT8 Quantized" if (detector and detector.is_quantized) else "FP32 Baseline",
            "classes": detector.labels if detector else [],
            "mandatory": MANDATORY_GEAR,
            "violations": VIOLATION_CLASSES,
        },
    )


@app.post("/api/v1/detect", response_model=DetectionResponse)
async def detect_ppe(
    request: Request,
    file: Optional[UploadFile] = File(None),
    conf_threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    iou_threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    enforce_mask: bool = Query(False, description="Flag NO-Mask as a safety violation if True"),
    client_id: str = Query("http-client", description="Client identifier for telemetry"),
):
    """Primary REST endpoint accepting multipart image upload or raw JPEG bytes."""
    image = await decode_image_request(request, file)
    return _execute_detection_pipeline(image, conf_threshold, iou_threshold, enforce_mask, client_id)


@app.post("/api/v1/detect_json", response_model=DetectionResponse)
async def detect_ppe_json(payload: InferenceRequestPayload):
    """Pydantic-validated JSON inference endpoint for decoupled WSL2/Windows clients."""
    image_bytes = base64.b64decode(payload.image_base64)
    image = decode_bytes_to_image(image_bytes)
    return _execute_detection_pipeline(
        image,
        payload.conf_threshold,
        payload.iou_threshold,
        payload.enforce_mask,
        payload.client_id,
    )


@app.post("/api/v1/detect_visual")
async def detect_visual(
    request: Request,
    file: Optional[UploadFile] = File(None),
    conf_threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    iou_threshold: Optional[float] = Query(None, ge=0.0, le=1.0),
    enforce_mask: bool = Query(False),
    return_base64: bool = Query(False),
):
    """Returns annotated frame with bounding boxes and compliance HUD."""
    if detector is None:
        raise HTTPException(status_code=503, detail="Inference engine not initialized.")

    t_start = time.perf_counter()
    image = await decode_image_request(request, file)
    detections, latency_ms = detector.detect(image, conf_threshold, iou_threshold)
    compliance_result = compliance_engine.evaluate(detections, enforce_mask=enforce_mask)
    total_ms = (time.perf_counter() - t_start) * 1000.0

    telemetry_logger.log_inference(
        image=image,
        detections=detections,
        inference_ms=latency_ms,
        total_ms=total_ms,
        status=compliance_result["status"],
        model_name=os.path.basename(detector.model_path),
        client_id="web-visual",
    )

    annotated = detector.draw_overlays(image, detections, status=compliance_result["status"])
    hud_text = f"Latency: {latency_ms:.1f}ms | Mode: {'INT8' if detector.is_quantized else 'FP32'}"
    cv2.putText(annotated, hud_text, (10, annotated.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    success, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode annotated frame.")

    if return_base64:
        encoded = base64.b64encode(buffer).decode("utf-8")
        return {
            "status": compliance_result["status"],
            "inference_time_ms": latency_ms,
            "total_detected": len(detections),
            "image_base64": f"data:image/jpeg;base64,{encoded}",
            "compliance_details": compliance_result,
        }

    return Response(content=buffer.tobytes(), media_type="image/jpeg")


@app.get("/api/v1/health", response_model=ServerHealthResponse)
@app.get("/health")
async def health_check():
    """Server health and container resource telemetry endpoint."""
    mem = psutil.virtual_memory()
    return ServerHealthResponse(
        status="healthy" if detector else "degraded",
        model_loaded=os.path.basename(detector.model_path) if detector else "none",
        quantization="INT8 Quantized" if (detector and detector.is_quantized) else "FP32 Baseline",
        device="CPU (ONNX Runtime CPUExecutionProvider)",
        cpu_percent=psutil.cpu_percent(interval=None),
        ram_used_mb=round(mem.used / (1024 * 1024), 2),
        ram_total_mb=round(mem.total / (1024 * 1024), 2),
    )


@app.get("/api/v1/metrics", response_model=DriftMetricsResponse)
async def get_drift_and_latency_metrics():
    """Returns real-time latency SLA compliance and covariate/prediction drift telemetry."""
    return DriftMetricsResponse(**telemetry_logger.get_summary())


@app.get("/api/v1/info")
async def get_system_info():
    """Returns detailed EdgePPE-Vision model configuration and classes."""
    return {
        "project": "EdgePPE-Vision: Containerized MLOps PPE Compliance Monitoring",
        "course": "CPE180P - Cloud AI and MLOps with VirtualBox, Docker, ONNX, and DevOps",
        "active_model": os.path.basename(detector.model_path) if detector else None,
        "quantization": "INT8" if (detector and detector.is_quantized) else "FP32",
        "input_resolution": f"{detector.img_size}x{detector.img_size}" if detector else "640x640",
        "target_classes": detector.labels if detector else [],
        "mandatory_gear": MANDATORY_GEAR,
        "violation_classes": VIOLATION_CLASSES,
        "threads": detector.num_threads if detector else 1,
    }


@app.post("/api/v1/switch_model")
async def switch_model(use_int8: bool = Query(..., description="True for INT8, False for FP32")):
    """Dynamically switch between FP32 baseline and INT8 quantized model."""
    if detector is None:
        raise HTTPException(status_code=503, detail="Detector not ready.")

    success = detector.switch_model(use_int8=use_int8)
    if not success:
        raise HTTPException(
            status_code=400,
            detail=f"Target model file not found ({'INT8' if use_int8 else 'FP32'}). Check models/ directory.",
        )

    return {
        "success": True,
        "active_model": os.path.basename(detector.model_path),
        "is_quantized": detector.is_quantized,
    }
