"""
EdgePPE-Vision: Model Export, Dynamic Axes Validation & INT8 Quantization Script
Course: CPE180P - Cloud AI and MLOps with VirtualBox, Docker, ONNX, and DevOps

Exports YOLOv8n PyTorch weights to ONNX FP32 with dynamic batch axes,
validates the graph via onnx.checker, applies Post-Training INT8 Quantization,
and verifies dynamic-batch inference via ONNX Runtime.
"""

import os
import sys
import time
import argparse
import shutil
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_dynamic,
    quantize_static,
    QuantType,
    CalibrationMethod,
    QuantFormat,
)
from ultralytics import YOLO

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
sys.path.append(str(CURRENT_DIR))

from calibrate import PPECalibrationDataReader


def validate_onnx_model(onnx_path: str, img_size: int = 640, test_batches: tuple = (1, 2)):
    """
    Validates ONNX graph integrity with onnx.checker and tests dynamic batch axes
    in ONNX Runtime.
    """
    print(f"\n[ONNX Validation] Checking graph integrity: {onnx_path}")
    model_proto = onnx.load(onnx_path)
    onnx.checker.check_model(model_proto)
    print("[ONNX Validation] onnx.checker.check_model PASSED.")

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    print(f"[ONNX Validation] Input '{input_name}' shape: {input_meta.shape}")

    for batch_size in test_batches:
        dummy = np.random.uniform(0, 1, (batch_size, 3, img_size, img_size)).astype(np.float32)
        outputs = session.run(None, {input_name: dummy})
        if outputs[0].shape[0] != batch_size:
            raise RuntimeError(
                f"Dynamic batch validation failed: expected batch {batch_size}, got {outputs[0].shape[0]}"
            )
        print(f"[ONNX Validation] Dynamic batch={batch_size} -> output shape {outputs[0].shape} (PASS)")


def export_yolo_to_onnx(pt_path: str, output_onnx_path: str, img_size: int = 640):
    """
    Export YOLOv8 PyTorch model to standard ONNX IR with dynamic batch axes.
    Ultralytics wraps torch.onnx.export with dynamic_axes={'images': {0: 'batch'}, ...}.
    """
    print(f"\n[Step 1/4] Loading PyTorch weights from: {pt_path}")
    model = YOLO(pt_path)

    print(f"Exporting to ONNX format (opset=12, imgsz={img_size}, dynamic=True)...")
    exported_file = model.export(
        format="onnx",
        imgsz=img_size,
        opset=12,
        simplify=True,
        dynamic=True,
    )

    if Path(exported_file).resolve() != Path(output_onnx_path).resolve():
        os.makedirs(os.path.dirname(output_onnx_path), exist_ok=True)
        shutil.copy(exported_file, output_onnx_path)

    validate_onnx_model(output_onnx_path, img_size=img_size, test_batches=(1, 2))
    print(f"[Export Success] Validated FP32 ONNX model saved to: {output_onnx_path}")
    return output_onnx_path


def quantize_model_dynamic(fp32_onnx_path: str, int8_onnx_path: str):
    """Apply Dynamic Quantization (Float32 to Int8)."""
    print("\n[Step 2/4] Performing Dynamic INT8 Quantization...")
    os.makedirs(os.path.dirname(int8_onnx_path), exist_ok=True)
    quantize_dynamic(
        model_input=fp32_onnx_path,
        model_output=int8_onnx_path,
        weight_type=QuantType.QUInt8,
        per_channel=False,
        reduce_range=False,
    )
    print(f"[Dynamic Quantization Success] Saved INT8 ONNX to: {int8_onnx_path}")
    return int8_onnx_path


def quantize_model_static(fp32_onnx_path: str, int8_onnx_path: str, sample_dir: str, img_size: int = 640):
    """Apply Post-Training Static Quantization (Float32 to Int8) using calibration dataset."""
    print("\n[Step 2/4] Performing Static INT8 Quantization with Calibration Data...")
    os.makedirs(os.path.dirname(int8_onnx_path), exist_ok=True)

    session = ort.InferenceSession(fp32_onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    print(f"Model Input Name: '{input_name}', Shape: {session.get_inputs()[0].shape}")

    reader = PPECalibrationDataReader(
        image_dir=sample_dir,
        input_name=input_name,
        img_size=img_size,
        max_samples=40,
    )

    try:
        quantize_static(
            model_input=fp32_onnx_path,
            model_output=int8_onnx_path,
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            per_channel=False,
        )
        print(f"[Static Quantization Success] Saved INT8 ONNX to: {int8_onnx_path}")
        return int8_onnx_path
    except Exception as e:
        print(f"[Static Quantization Warning] Static quantization encountered issue: {e}")
        print("Falling back to Dynamic Quantization...")
        return quantize_model_dynamic(fp32_onnx_path, int8_onnx_path)


def benchmark_quick(model_path: str, num_runs: int = 15, img_size: int = 640):
    """Quick latency check on CPU."""
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    dummy = np.random.uniform(0, 1, (1, 3, img_size, img_size)).astype(np.float32)

    for _ in range(3):
        session.run(None, {input_name: dummy})

    latencies = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy})
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    return float(np.mean(latencies)), float(np.median(latencies))


def main():
    parser = argparse.ArgumentParser(description="EdgePPE-Vision ONNX Export & INT8 Quantization Tool")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="Path to PyTorch .pt weights")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "models"), help="Output directory")
    parser.add_argument("--samples-dir", type=str, default=str(PROJECT_ROOT / "samples" / "images"), help="Calibration images")
    parser.add_argument("--mode", type=str, choices=["dynamic", "static"], default="dynamic", help="Quantization mode")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image dimension")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    fp32_onnx = os.path.join(args.output_dir, "yolov8n_ppe.onnx")
    int8_onnx = os.path.join(args.output_dir, "yolov8n_ppe_int8.onnx")

    # 1. Export & validate FP32 ONNX with dynamic axes
    export_yolo_to_onnx(args.weights, fp32_onnx, img_size=args.imgsz)

    # 2. Quantize to INT8
    if args.mode == "static":
        quantize_model_static(fp32_onnx, int8_onnx, args.samples_dir, img_size=args.imgsz)
    else:
        quantize_model_dynamic(fp32_onnx, int8_onnx)

    # 3. Validate quantized ONNX graph & dynamic batch execution
    validate_onnx_model(int8_onnx, img_size=args.imgsz, test_batches=(1, 2))

    # 4. Report size & latency SLAs
    fp32_size = os.path.getsize(fp32_onnx) / (1024 * 1024)
    int8_size = os.path.getsize(int8_onnx) / (1024 * 1024)
    reduction = ((fp32_size - int8_size) / fp32_size) * 100.0

    fp32_mean, _ = benchmark_quick(fp32_onnx, img_size=args.imgsz)
    int8_mean, _ = benchmark_quick(int8_onnx, img_size=args.imgsz)

    print("\n" + "=" * 60)
    print("CPE180P EdgePPE-Vision ONNX Validation & Quantization Report")
    print("=" * 60)
    print(f"FP32 ONNX Model Size : {fp32_size:.2f} MB")
    print(f"INT8 ONNX Model Size : {int8_size:.2f} MB ({reduction:.2f}% reduction)")
    print(f"FP32 Inference Mean  : {fp32_mean:.2f} ms")
    print(f"INT8 Inference Mean  : {int8_mean:.2f} ms (SLA Target: <= 100 ms)")
    print(f"Speedup Factor       : {fp32_mean / max(int8_mean, 1e-6):.2f}x")
    print("=" * 60)
    print("[SUCCESS] Validated ONNX models are ready in 'models/' (ignored by git).\n")


if __name__ == "__main__":
    main()
