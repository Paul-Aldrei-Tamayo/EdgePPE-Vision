"""
EdgePPE-Vision: ONNX Accuracy (mAP@0.5 / Precision / Recall) & Drift Baseline Generator
Course: CPE180P - Cloud AI and MLOps with VirtualBox, Docker, ONNX, and DevOps

Evaluates exported FP32 and INT8 ONNX models against the validation dataset
to verify the >= 90% accuracy SLA, and computes image intensity baseline statistics
for production data drift monitoring.
"""

import os
import json
import argparse
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent


def compute_baseline_profile(images_dir: Path, output_path: Path, max_images: int = 200) -> dict:
    """Compute reference brightness, contrast, and channel mean/std for drift detection."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = [p for p in images_dir.rglob("*") if p.suffix.lower() in exts][:max_images]
    if not image_files:
        raise FileNotFoundError(f"No images found in {images_dir} to compute baseline profile.")

    brightness_vals = []
    contrast_vals = []
    rgb_means = []

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness_vals.append(float(np.mean(gray)))
        contrast_vals.append(float(np.std(gray)))
        rgb_means.append(np.mean(img[:, :, ::-1], axis=(0, 1)).tolist())

    profile = {
        "sample_count": len(brightness_vals),
        "mean_brightness": round(float(np.mean(brightness_vals)), 3),
        "std_brightness": round(float(np.std(brightness_vals)), 3),
        "mean_contrast": round(float(np.mean(contrast_vals)), 3),
        "std_contrast": round(float(np.std(contrast_vals)), 3),
        "mean_rgb": [round(float(x), 3) for x in np.mean(rgb_means, axis=0)],
        "baseline_mean_confidence": 0.72,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    print(f"[Baseline] Saved drift reference profile ({len(brightness_vals)} images) -> {output_path}")
    return profile


def evaluate_onnx(model_path: str, data_yaml: str, imgsz: int = 640) -> dict:
    """Run Ultralytics validation on an ONNX model and check >= 90% accuracy SLA."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    print(f"\n[Evaluation] Evaluating {model_path} on {data_yaml}...")
    model = YOLO(model_path, task="detect")
    metrics = model.val(data=data_yaml, imgsz=imgsz, split="val", verbose=False)

    map50 = float(metrics.box.map50) * 100.0
    map50_95 = float(metrics.box.map) * 100.0
    precision = float(metrics.box.mp) * 100.0
    recall = float(metrics.box.mr) * 100.0

    summary = {
        "model": os.path.basename(model_path),
        "mAP50_percent": round(map50, 2),
        "mAP50_95_percent": round(map50_95, 2),
        "precision_percent": round(precision, 2),
        "recall_percent": round(recall, 2),
        "passes_sla_90": map50 >= 90.0,
    }
    print(f"[Evaluation Result] {json.dumps(summary, indent=2)}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate ONNX models & generate drift baseline")
    parser.add_argument("--data", type=str, default=str(CURRENT_DIR / "data_ppe.yaml"))
    parser.add_argument("--fp32", type=str, default=str(PROJECT_ROOT / "models" / "yolov8n_ppe.onnx"))
    parser.add_argument("--int8", type=str, default=str(PROJECT_ROOT / "models" / "yolov8n_ppe_int8.onnx"))
    parser.add_argument("--baseline-dir", type=str, default=str(PROJECT_ROOT / "samples" / "images"))
    parser.add_argument("--baseline-out", type=str, default=str(PROJECT_ROOT / "models" / "baseline_profile.json"))
    parser.add_argument("--skip-val", action="store_true", help="Only generate drift baseline JSON")
    args = parser.parse_args()

    compute_baseline_profile(Path(args.baseline_dir), Path(args.baseline_out))

    if not args.skip_val:
        results = []
        for path in (args.fp32, args.int8):
            if os.path.exists(path):
                results.append(evaluate_onnx(path, args.data))
        report_path = PROJECT_ROOT / "benchmarking" / "accuracy_report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[Saved] Accuracy report -> {report_path}")


if __name__ == "__main__":
    main()
