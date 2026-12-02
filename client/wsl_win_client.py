"""
EdgePPE-Vision: Windows 11 / Ubuntu WSL2 Decoupled Client
Course: CPE180P - Cloud AI and MLOps with VirtualBox, Docker, ONNX, and DevOps

Sends images, video frames, or webcam frames from Windows/WSL2 to the
headless VirtualBox Linux VM running the containerized FastAPI + ONNX service.
Supports both raw JPEG streaming (/api/v1/detect) and Pydantic JSON (/api/v1/detect_json).
"""

import argparse
import base64
import time
from pathlib import Path

import cv2
import requests


def send_frame_json(server_url: str, frame, client_id: str, conf: float = 0.35) -> dict:
    """Encode frame as base64 and send to Pydantic-validated /api/v1/detect_json endpoint."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG.")

    payload = {
        "client_id": client_id,
        "image_base64": base64.b64encode(buf.tobytes()).decode("utf-8"),
        "conf_threshold": conf,
        "iou_threshold": 0.45,
        "enforce_mask": False,
    }
    t0 = time.perf_counter()
    resp = requests.post(f"{server_url.rstrip('/')}/api/v1/detect_json", json=payload, timeout=10)
    rtt_ms = (time.perf_counter() - t0) * 1000.0
    resp.raise_for_status()
    data = resp.json()
    data["client_rtt_ms"] = round(rtt_ms, 2)
    return data


def draw_hud(frame, result: dict):
    """Overlay bounding boxes, compliance banner, and latency telemetry."""
    annotated = frame.copy()
    status = result.get("status", "UNKNOWN")
    banner_color = (0, 200, 0) if status == "COMPLIANT" else (0, 0, 220)
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), banner_color, -1)
    cv2.putText(
        annotated,
        f"STATUS: {status} | Inf: {result.get('inference_time_ms', 0):.1f}ms | RTT: {result.get('client_rtt_ms', 0):.1f}ms",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    for det in result.get("detections", []):
        x1, y1, x2, y2 = det["bbox"]
        cls_name = det["class_name"]
        conf = det["confidence"]
        color = (0, 0, 255) if cls_name.startswith("NO-") else (0, 255, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f"{cls_name} {conf:.2f}", (x1, max(y1 - 6, 48)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return annotated


def main():
    parser = argparse.ArgumentParser(description="EdgePPE-Vision Windows/WSL2 Client")
    parser.add_argument("--server", type=str, default="http://192.168.56.101:8000", help="VirtualBox VM FastAPI URL")
    parser.add_argument("--source", type=str, default="0", help="Image path, video path, or webcam index (0)")
    parser.add_argument("--client-id", type=str, default="win11-wsl2-client", help="Client identifier")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--no-gui", action="store_true", help="Headless CLI mode (recommended inside WSL2 without X11)")
    args = parser.parse_args()

    src_path = Path(args.source)
    if src_path.is_file() and src_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        frame = cv2.imread(str(src_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {src_path}")
        res = send_frame_json(args.server, frame, args.client_id, args.conf)
        print(res)
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video/webcam source: {args.source}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            res = send_frame_json(args.server, frame, args.client_id, args.conf)
            print(f"[{res['status']}] objects={res['total_detected']} inf={res['inference_time_ms']}ms rtt={res['client_rtt_ms']}ms")

            if not args.no_gui:
                cv2.imshow("EdgePPE-Vision Client (Windows/WSL2)", draw_hud(frame, res))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
