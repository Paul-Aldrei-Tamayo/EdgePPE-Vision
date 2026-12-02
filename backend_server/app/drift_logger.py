"""
EdgePPE-Vision: Real-Time Latency & Data Drift Logger
Course: CPE180P - Cloud AI and MLOps with VirtualBox, Docker, ONNX, and DevOps

Persists structured JSONL telemetry for every inference request and monitors
latency SLA compliance (<= 100 ms) alongside input/prediction data drift.
"""

import json
import os
import threading
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


class TelemetryDriftLogger:
    """Thread-safe JSONL telemetry logger and rolling window drift detector."""

    def __init__(
        self,
        log_path: Path,
        baseline_path: Optional[Path] = None,
        window_size: int = 100,
        latency_sla_ms: float = 100.0,
    ):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.window_size = window_size
        self.latency_sla_ms = latency_sla_ms
        self._lock = threading.Lock()

        self.baseline = self._load_baseline(baseline_path)
        self._inference_ms = deque(maxlen=window_size)
        self._total_ms = deque(maxlen=window_size)
        self._brightness = deque(maxlen=window_size)
        self._confidences = deque(maxlen=window_size)
        self._class_counts: Counter = Counter()
        self._total_requests = 0

    @staticmethod
    def _load_baseline(baseline_path: Optional[Path]) -> Dict[str, Any]:
        default_baseline = {
            "mean_brightness": 120.0,
            "std_brightness": 35.0,
            "mean_contrast": 55.0,
            "baseline_mean_confidence": 0.72,
        }
        if baseline_path and os.path.exists(baseline_path):
            try:
                with open(baseline_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                default_baseline.update(data)
            except Exception:
                pass
        return default_baseline

    @staticmethod
    def extract_image_stats(image: np.ndarray) -> Dict[str, Any]:
        """Compute lightweight visual statistics for covariate drift monitoring."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = image.shape[:2]
        return {
            "width": int(w),
            "height": int(h),
            "mean_brightness": round(float(np.mean(gray)), 3),
            "mean_contrast": round(float(np.std(gray)), 3),
        }

    def log_inference(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        inference_ms: float,
        total_ms: float,
        status: str,
        model_name: str,
        client_id: str = "http-client",
    ) -> Dict[str, Any]:
        """Record one inference event to memory window and JSONL log file."""
        img_stats = self.extract_image_stats(image)
        confs = [float(d.get("confidence", 0.0)) for d in detections]
        mean_conf = round(float(np.mean(confs)), 4) if confs else 0.0

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "client_id": client_id,
            "model": model_name,
            "status": status,
            "inference_time_ms": round(float(inference_ms), 3),
            "total_time_ms": round(float(total_ms), 3),
            "sla_latency_ok": float(inference_ms) <= self.latency_sla_ms,
            "image_stats": img_stats,
            "num_detections": len(detections),
            "mean_confidence": mean_conf,
            "classes": [d.get("class_name", "unknown") for d in detections],
        }

        with self._lock:
            self._total_requests += 1
            self._inference_ms.append(float(inference_ms))
            self._total_ms.append(float(total_ms))
            self._brightness.append(img_stats["mean_brightness"])
            if confs:
                self._confidences.extend(confs)
            for cls_name in record["classes"]:
                self._class_counts[cls_name] += 1

            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

        return record

    def get_summary(self) -> Dict[str, Any]:
        """Return rolling latency SLA stats and z-score data drift indicators."""
        with self._lock:
            inf_arr = np.array(self._inference_ms, dtype=np.float32) if self._inference_ms else np.array([0.0])
            tot_arr = np.array(self._total_ms, dtype=np.float32) if self._total_ms else np.array([0.0])
            bri_arr = np.array(self._brightness, dtype=np.float32) if self._brightness else np.array([self.baseline["mean_brightness"]])
            conf_arr = np.array(self._confidences, dtype=np.float32) if self._confidences else np.array([self.baseline["baseline_mean_confidence"]])

            mean_bri = float(np.mean(bri_arr))
            base_bri = float(self.baseline["mean_brightness"])
            base_std = max(float(self.baseline.get("std_brightness", 35.0)), 1.0)
            z_score = (mean_bri - base_bri) / base_std

            mean_conf = float(np.mean(conf_arr))
            sla_pass = float(np.mean(inf_arr <= self.latency_sla_ms)) * 100.0 if self._inference_ms else 100.0

            drift_reasons = []
            if self._brightness and abs(z_score) > 2.0:
                drift_reasons.append(f"Input brightness z-score={z_score:.2f} exceeds |2.0| threshold")
            if self._confidences and (self.baseline["baseline_mean_confidence"] - mean_conf) > 0.15:
                drift_reasons.append(f"Mean confidence dropped to {mean_conf:.2f} vs baseline {self.baseline['baseline_mean_confidence']:.2f}")

            return {
                "total_requests": self._total_requests,
                "mean_inference_ms": round(float(np.mean(inf_arr)), 2),
                "p95_inference_ms": round(float(np.percentile(inf_arr, 95)), 2),
                "mean_total_ms": round(float(np.mean(tot_arr)), 2),
                "sla_latency_pass_rate": round(sla_pass, 2),
                "mean_brightness": round(mean_bri, 2),
                "baseline_brightness": round(base_bri, 2),
                "brightness_z_score": round(z_score, 3),
                "mean_confidence": round(mean_conf, 3),
                "drift_alert": len(drift_reasons) > 0,
                "drift_reasons": drift_reasons,
                "class_counts": dict(self._class_counts),
            }
