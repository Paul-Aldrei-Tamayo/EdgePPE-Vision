"""
EdgePPE-Vision: Pydantic Data Models & Input/Output Validation Contracts
Course: CPE180P - Cloud AI and MLOps with VirtualBox, Docker, ONNX, and DevOps
"""

import base64
from typing import List, Optional, Dict
from pydantic import BaseModel, Field, field_validator


class InferenceRequestPayload(BaseModel):
    """
    Validated JSON input contract for decoupled client-server REST inference
    (e.g., Windows 11 / Ubuntu WSL2 client -> VirtualBox Linux VM).
    """
    client_id: str = Field(
        default="wsl2-client-01",
        min_length=2,
        max_length=64,
        description="Identifier of the sending client node"
    )
    image_base64: str = Field(
        ...,
        min_length=32,
        description="Base64-encoded JPEG/PNG image string (raw or data-URI prefixed)"
    )
    conf_threshold: float = Field(
        default=0.35,
        ge=0.05,
        le=0.95,
        description="Minimum confidence threshold"
    )
    iou_threshold: float = Field(
        default=0.45,
        ge=0.10,
        le=0.95,
        description="IoU threshold for NMS"
    )
    enforce_mask: bool = Field(
        default=False,
        description="Flag NO-Mask as a safety violation when True"
    )

    @field_validator("image_base64")
    @classmethod
    def validate_base64_image(cls, value: str) -> str:
        raw = value.split(",", 1)[1] if value.startswith("data:image/") and "," in value else value
        try:
            decoded = base64.b64decode(raw, validate=True)
        except Exception as exc:
            raise ValueError("Invalid base64 image payload.") from exc
        if len(decoded) < 16:
            raise ValueError("Decoded image payload is too small to be a valid image.")
        if len(decoded) > 10 * 1024 * 1024:
            raise ValueError("Image payload exceeds 10 MB limit.")
        return raw


class DetectionItem(BaseModel):
    class_name: str = Field(..., description="Detected PPE or violation category name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence score")
    bbox: List[int] = Field(..., min_length=4, max_length=4, description="Bounding box [x1, y1, x2, y2]")


class ComplianceDetails(BaseModel):
    is_compliant: bool = Field(..., description="True if mandatory gear is worn and no violations detected")
    mandatory_present: List[str] = Field(default_factory=list, description="Mandatory PPE items detected")
    missing_mandatory: List[str] = Field(default_factory=list, description="Mandatory PPE items missing")
    violations_detected: List[str] = Field(default_factory=list, description="Violation classes detected (NO-*)")
    summary: str = Field(..., description="Human-readable safety compliance summary")


class DetectionResponse(BaseModel):
    status: str = Field(..., description="'COMPLIANT' or 'NON_COMPLIANT'")
    inference_time_ms: float = Field(..., ge=0.0, description="ONNX model execution time in ms")
    total_detected: int = Field(..., ge=0, description="Total number of detected objects")
    detections: List[DetectionItem] = Field(default_factory=list, description="List of detected items")
    compliance_details: Optional[ComplianceDetails] = Field(None, description="Detailed breakdown of compliance")


class ServerHealthResponse(BaseModel):
    status: str
    service: str = "EdgePPE-Vision Inference Server"
    model_loaded: str
    quantization: str
    device: str
    cpu_percent: float
    ram_used_mb: float
    ram_total_mb: float


class DriftMetricsResponse(BaseModel):
    total_requests: int
    mean_inference_ms: float
    p95_inference_ms: float
    mean_total_ms: float
    sla_latency_pass_rate: float
    mean_brightness: float
    baseline_brightness: float
    brightness_z_score: float
    mean_confidence: float
    drift_alert: bool
    drift_reasons: List[str] = Field(default_factory=list)
    class_counts: Dict[str, int] = Field(default_factory=dict)
