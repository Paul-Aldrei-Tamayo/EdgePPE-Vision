# Run this inside your local EdgePPE-Vision git repository to untrack ignored binaries/datasets
Write-Host "Untracking ONNX models, datasets, and logs from Git index (files remain on disk)..." -ForegroundColor Cyan

$targets = @(
    "yolov8n.onnx",
    "models/yolov8n_ppe.onnx",
    "models/yolov8n_ppe_int8.onnx",
    "PPE_dataset",
    "PPE_detection_YOLO/app.log"
)

foreach ($t in $targets) {
    if (Test-Path $t) {
        git rm -r --cached --ignore-unmatch $t
    }
}

Write-Host "Done. Verify with 'git status' before committing." -ForegroundColor Green
