"""
Interactive Flood Segmentation & Uncertainty Web Dashboard.
Supports both pre-loaded benchmark scenes and custom Sentinel-1 SAR file uploads (.tif / .npy).
Authors: Tushar Sati, Arpit, Guide: Ms. Isha Chopra
"""

import os
import sys
import json
import base64
import io
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.models import build_model, DeepEnsemble
from src.data import load_sar_tensor, sar_to_false_color
from src.evaluation import compute_classification_metrics

# Global Cache for Loaded Models to ensure fast inference
MODELS_CACHE = {}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
UPLOAD_DIR = REPO_ROOT / "sample_data" / "uploaded"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def get_model(model_type: str = "ensemble"):
    """Loads and caches models on demand."""
    if model_type in MODELS_CACHE:
        return MODELS_CACHE[model_type]

    checkpoints_dir = REPO_ROOT / "checkpoints"
    if model_type == "ensemble":
        ckpt_paths = [
            str(checkpoints_dir / "ensemble_seed_2026.pt"),
            str(checkpoints_dir / "ensemble_seed_2027.pt"),
            str(checkpoints_dir / "ensemble_seed_2028.pt")
        ]
        print(f"[Dashboard] Initializing Deep Ensemble on {DEVICE}...")
        model = DeepEnsemble.from_checkpoints(ckpt_paths, device=DEVICE)
    else:
        ckpt_path = str(checkpoints_dir / "baseline_unet.pt")
        print(f"[Dashboard] Initializing Reference U-Net on {DEVICE}...")
        model = build_model(ckpt_path, device=DEVICE)

    MODELS_CACHE[model_type] = model
    return model


def array_to_base64_png(arr: np.ndarray, cmap: str = None, vmin: float = None, vmax: float = None) -> str:
    """Converts a 2D or 3D numpy array to a base64-encoded PNG image string."""
    fig = plt.figure(figsize=(5, 5), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    if arr.ndim == 3:
        ax.imshow(arr)
    else:
        ax.imshow(arr, cmap=cmap or "gray", vmin=vmin, vmax=vmax)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def get_available_scenes():
    """Discovers available sample chips in sample_data directory."""
    sample_dir = REPO_ROOT / "sample_data"
    scenes = []

    # India Samples
    india_dir = sample_dir / "india_val_sample"
    if india_dir.exists():
        for f in sorted(india_dir.glob("*_S1.tif")):
            chip_id = f.stem.replace("_S1", "")
            lbl_file = india_dir / f"{chip_id}_label.tif"
            desc = "Major Flood (76% Inundation)" if "1018317" in chip_id else ("Moderate Flood (21% Inundation)" if "1068117" in chip_id else "Littoral River Channel (14%)")
            scenes.append({
                "id": chip_id,
                "name": f"Sen1Floods11 India Val: {chip_id}",
                "description": desc,
                "image_path": str(f.relative_to(REPO_ROOT)),
                "label_path": str(lbl_file.relative_to(REPO_ROOT)) if lbl_file.exists() else None
            })

    # Global Samples
    global_dir = sample_dir / "global_cross_event_sample"
    if global_dir.exists():
        for f in sorted(global_dir.glob("*_S1.tif")):
            chip_id = f.stem.replace("_S1", "")
            lbl_file = global_dir / f"{chip_id}_label.tif"
            scenes.append({
                "id": chip_id,
                "name": f"Global Cross-Event: {chip_id}",
                "description": "Zero-shot cross-continent validation chip",
                "image_path": str(f.relative_to(REPO_ROOT)),
                "label_path": str(lbl_file.relative_to(REPO_ROOT)) if lbl_file.exists() else None
            })

    return scenes


class DashboardHandler(BaseHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/" or parsed.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(DASHBOARD_HTML.encode("utf-8"))
        elif parsed.path == "/api/scenes":
            scenes = get_available_scenes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(scenes).encode("utf-8"))
        elif parsed.path == "/api/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "healthy", "device": DEVICE}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/api/predict":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)
            req = json.loads(post_data.decode("utf-8"))

            is_upload = req.get("is_upload", False)
            model_type = req.get("model_type", "ensemble")
            threshold = float(req.get("threshold", 0.45))
            triage_pct = float(req.get("triage_percentile", 90.0))

            # Handle Custom Upload vs Pre-fed Scene
            if is_upload:
                file_b64 = req.get("file_b64")
                file_name = req.get("file_name", "custom_sar.tif")
                if not file_b64:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "No file content provided"}).encode("utf-8"))
                    return

                # Decode and save to UPLOAD_DIR
                file_bytes = base64.b64decode(file_b64)
                target_path = UPLOAD_DIR / file_name
                with open(target_path, "wb") as f:
                    f.write(file_bytes)
                scene_path = target_path
                label_path = None
            else:
                scene_path = REPO_ROOT / req.get("image_path")
                label_path = req.get("label_path")

            if not scene_path.exists():
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": f"Image file not found: {scene_path}"}).encode("utf-8"))
                return

            try:
                tensor, vv_db, vh_db = load_sar_tensor(scene_path, device=DEVICE)
            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": f"Error loading SAR raster: {str(e)}"}).encode("utf-8"))
                return

            h, w = vv_db.shape

            # Run Inference
            if model_type == "ensemble":
                ensemble = get_model("ensemble")
                res = ensemble.predict(tensor, threshold=threshold, triage_percentile=triage_pct)
            else:
                single_model = get_model("baseline")
                with torch.no_grad():
                    logits = single_model(tensor)
                    prob = torch.softmax(logits, dim=1)[:, 1].squeeze().cpu().numpy()
                eps = 1e-7
                p_clamped = np.clip(prob, eps, 1.0 - eps)
                entropy = -(p_clamped * np.log2(p_clamped) + (1.0 - p_clamped) * np.log2(1.0 - p_clamped))
                cutoff = np.percentile(entropy, triage_pct)
                res = {
                    "flood_probability": prob,
                    "binary_flood_mask": (prob >= threshold).astype(np.uint8),
                    "shannon_entropy": entropy.astype(np.float32),
                    "epistemic_variance": np.zeros_like(prob, dtype=np.float32),
                    "triage_mask": (entropy >= cutoff).astype(np.uint8)
                }

            # Generate Base64 Visualizations
            sar_rgb = sar_to_false_color(vv_db, vh_db)
            b64_sar = array_to_base64_png(sar_rgb)
            b64_prob = array_to_base64_png(res["flood_probability"], cmap="Blues", vmin=0.0, vmax=1.0)
            b64_entropy = array_to_base64_png(res["shannon_entropy"], cmap="inferno", vmin=0.0, vmax=1.0)
            b64_var = array_to_base64_png(res["epistemic_variance"], cmap="magma", vmin=0.0, vmax=0.05)

            # Binary Flood Mask Overlay (Blue on Dark Gray)
            flood_overlay = np.zeros((h, w, 3), dtype=np.uint8)
            flood_overlay[res["binary_flood_mask"] == 0] = [30, 35, 45]     # Dark gray land
            flood_overlay[res["binary_flood_mask"] == 1] = [0, 168, 255]    # Bright blue flood
            b64_flood = array_to_base64_png(flood_overlay)

            # Triage Overlay (Emergency Red Alert on Ambiguous Pixels)
            triage_vis = np.copy(flood_overlay)
            triage_vis[res["triage_mask"] == 1] = [255, 75, 43]             # Vivid Orange-Red alert
            b64_triage = array_to_base64_png(triage_vis)

            # Ground Truth Evaluation if available
            eval_metrics = None
            b64_gt = None
            if label_path and (REPO_ROOT / label_path).exists():
                import rasterio
                with rasterio.open(REPO_ROOT / label_path) as src:
                    gt_arr = src.read(1)
                eval_metrics = compute_classification_metrics(res["binary_flood_mask"], gt_arr)

                gt_overlay = np.zeros((h, w, 3), dtype=np.uint8)
                gt_overlay[gt_arr == 0] = [30, 35, 45]
                gt_overlay[gt_arr == 1] = [46, 213, 115]  # Green for ground truth
                gt_overlay[gt_arr == -1] = [15, 18, 24]   # Black for ignore
                b64_gt = array_to_base64_png(gt_overlay)

            # Operational stats
            total_pixels = h * w
            flood_pixels = int(np.count_nonzero(res["binary_flood_mask"]))
            triage_pixels = int(np.count_nonzero(res["triage_mask"]))

            response_payload = {
                "source_mode": "custom_upload" if is_upload else "benchmark_scene",
                "filename": scene_path.name,
                "dimensions": [h, w],
                "flood_pixels": flood_pixels,
                "flood_area_km2": round(flood_pixels * 0.0001, 3),
                "flood_percentage": round((flood_pixels / total_pixels) * 100.0, 2),
                "triage_pixels": triage_pixels,
                "triage_area_km2": round(triage_pixels * 0.0001, 3),
                "mean_entropy": round(float(np.mean(res["shannon_entropy"])), 4),
                "max_epistemic_var": round(float(np.max(res["epistemic_variance"])), 5),
                "eval_metrics": eval_metrics,
                "images": {
                    "sar_composite": b64_sar,
                    "flood_mask": b64_flood,
                    "flood_probability": b64_prob,
                    "shannon_entropy": b64_entropy,
                    "epistemic_variance": b64_var,
                    "triage_alert": b64_triage,
                    "ground_truth": b64_gt
                }
            }

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response_payload).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SAR Flood Inundation & Uncertainty Dashboard</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-base: #0f172a;
            --bg-surface: #1e293b;
            --bg-card: #334155;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --accent-primary: #38bdf8;
            --accent-green: #34d399;
            --accent-alert: #f97316;
            --accent-danger: #ef4444;
            --border: #475569;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: var(--bg-base);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
        }

        header {
            background-color: var(--bg-surface);
            border-bottom: 1px solid var(--border);
            padding: 1rem 2rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .header-title h1 {
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--accent-primary);
            letter-spacing: -0.025em;
        }

        .header-title p {
            font-size: 0.85rem;
            color: var(--text-muted);
            margin-top: 0.2rem;
        }

        .header-badge {
            background: rgba(56, 189, 248, 0.15);
            color: var(--accent-primary);
            border: 1px solid var(--accent-primary);
            padding: 0.35rem 0.85rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
        }

        .main-container {
            display: grid;
            grid-template-columns: 360px 1fr;
            gap: 1.5rem;
            padding: 1.5rem 2rem;
            flex: 1;
        }

        .control-panel {
            background-color: var(--bg-surface);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1.5rem;
            display: flex;
            flex-direction: column;
            gap: 1.25rem;
            height: fit-content;
        }

        .panel-heading {
            font-size: 0.95rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            border-bottom: 1px solid var(--border);
            padding-bottom: 0.5rem;
        }

        .tab-buttons {
            display: flex;
            background: var(--bg-card);
            border-radius: 8px;
            padding: 0.25rem;
            gap: 0.25rem;
        }

        .tab-btn {
            flex: 1;
            padding: 0.5rem 0.6rem;
            border: none;
            background: transparent;
            color: var(--text-muted);
            font-size: 0.8rem;
            font-weight: 600;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.2s;
        }

        .tab-btn.active {
            background: var(--accent-primary);
            color: #0f172a;
        }

        .form-group {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }

        label {
            font-size: 0.85rem;
            font-weight: 500;
            color: var(--text-main);
        }

        select, input[type="range"] {
            width: 100%;
        }

        select {
            background-color: var(--bg-card);
            border: 1px solid var(--border);
            color: var(--text-main);
            padding: 0.6rem 0.8rem;
            border-radius: 6px;
            font-size: 0.85rem;
            outline: none;
        }

        .upload-dropzone {
            border: 2px dashed var(--border);
            border-radius: 8px;
            padding: 1.25rem;
            text-align: center;
            background: rgba(0,0,0,0.15);
            cursor: pointer;
            transition: all 0.2s;
        }

        .upload-dropzone:hover, .upload-dropzone.dragover {
            border-color: var(--accent-primary);
            background: rgba(56, 189, 248, 0.05);
        }

        .upload-dropzone p {
            font-size: 0.8rem;
            color: var(--text-muted);
            margin-top: 0.25rem;
        }

        .upload-file-info {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.8rem;
            background: var(--bg-card);
            padding: 0.5rem 0.75rem;
            border-radius: 6px;
            border: 1px solid var(--accent-primary);
            color: var(--accent-primary);
        }

        .range-value {
            font-size: 0.8rem;
            color: var(--accent-primary);
            font-weight: 600;
            text-align: right;
        }

        .radio-group {
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
            background: var(--bg-card);
            padding: 0.75rem;
            border-radius: 6px;
        }

        .radio-option {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.85rem;
            cursor: pointer;
        }

        button.btn-primary {
            background: linear-gradient(135deg, #0284c7, #0369a1);
            color: white;
            border: none;
            padding: 0.75rem 1.25rem;
            border-radius: 8px;
            font-weight: 600;
            font-size: 0.9rem;
            cursor: pointer;
            transition: all 0.2s;
            margin-top: 0.5rem;
        }

        button.btn-primary:hover {
            background: linear-gradient(135deg, #0369a1, #075985);
            transform: translateY(-1px);
        }

        .dashboard-content {
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
        }

        .stats-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1rem;
        }

        .stat-card {
            background-color: var(--bg-surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 1rem 1.25rem;
            display: flex;
            flex-direction: column;
            gap: 0.25rem;
        }

        .stat-label {
            font-size: 0.75rem;
            font-weight: 500;
            color: var(--text-muted);
            text-transform: uppercase;
        }

        .stat-value {
            font-size: 1.4rem;
            font-weight: 700;
            color: var(--accent-primary);
        }

        .stat-sub {
            font-size: 0.75rem;
            color: var(--text-muted);
        }

        .visual-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1rem;
        }

        .panel-card {
            background-color: var(--bg-surface);
            border: 1px solid var(--border);
            border-radius: 10px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
        }

        .panel-header {
            padding: 0.75rem 1rem;
            background: rgba(0,0,0,0.2);
            border-bottom: 1px solid var(--border);
            font-size: 0.85rem;
            font-weight: 600;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .panel-img-container {
            width: 100%;
            aspect-ratio: 1 / 1;
            background: #000;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
        }

        .panel-img-container img {
            width: 100%;
            height: 100%;
            object-fit: cover;
        }

        .eval-banner {
            background: rgba(52, 211, 153, 0.1);
            border: 1px solid var(--accent-green);
            border-radius: 8px;
            padding: 0.75rem 1rem;
            display: flex;
            gap: 2rem;
            font-size: 0.85rem;
        }

        .eval-item strong {
            color: var(--accent-green);
            margin-left: 0.25rem;
        }

        footer {
            margin-top: auto;
            border-top: 1px solid var(--border);
            padding: 1rem 2rem;
            text-align: center;
            font-size: 0.8rem;
            color: var(--text-muted);
            background: var(--bg-surface);
        }
    </style>
</head>
<body>
    <header>
        <div class="header-title">
            <h1>Sentinel-1 SAR Adaptive Flood Inundation & Uncertainty Dashboard</h1>
            <p>Option C Two-Tier Benchmark Architecture &bull; Authors: Tushar Sati, Arpit &bull; Mentor: Ms. Isha Chopra</p>
        </div>
        <div class="header-badge">Live Inference Engine</div>
    </header>

    <div class="main-container">
        <!-- Sidebar Controls -->
        <div class="control-panel">
            <div class="panel-heading">Input Selection</div>

            <!-- Tab Switcher: Benchmark vs Custom Upload -->
            <div class="tab-buttons">
                <button class="tab-btn active" id="tabPreset" onclick="switchMode('preset')">Pre-loaded Chips</button>
                <button class="tab-btn" id="tabUpload" onclick="switchMode('upload')">Upload Custom SAR</button>
            </div>

            <!-- Mode 1: Pre-loaded Scene Dropdown -->
            <div id="presetContainer" class="form-group">
                <label for="sceneSelect">Select Benchmark Scene</label>
                <select id="sceneSelect"></select>
                <span id="sceneDesc" style="font-size: 0.75rem; color: var(--text-muted);"></span>
            </div>

            <!-- Mode 2: Custom File Upload -->
            <div id="uploadContainer" class="form-group" style="display: none;">
                <label>Upload Sentinel-1 SAR Raster</label>
                <div class="upload-dropzone" id="dropzone" onclick="document.getElementById('sarFileInput').click()">
                    <span style="font-size: 1.5rem;">🛰️</span>
                    <strong style="display:block; font-size:0.85rem; margin-top:0.35rem;">Choose File or Drag & Drop</strong>
                    <p>Supports dual-pol GeoTIFF (<code>.tif</code>) or NumPy (<code>.npy</code>)</p>
                </div>
                <input type="file" id="sarFileInput" accept=".tif,.tiff,.npy" style="display: none;" onchange="handleFileSelect(event)">
                <div id="fileInfoBox" class="upload-file-info" style="display: none;">
                    <span id="uploadedFileName">filename.tif</span>
                    <span id="uploadedFileSize" style="font-size: 0.75rem; opacity: 0.8;">-- KB</span>
                </div>
            </div>

            <div class="panel-heading" style="margin-top: 0.5rem;">Model & Triage Settings</div>

            <div class="form-group">
                <label>Model Architecture</label>
                <div class="radio-group">
                    <label class="radio-option">
                        <input type="radio" name="modelType" value="ensemble" checked>
                        <span><strong>Candidate B:</strong> 3-Seed Deep Ensemble</span>
                    </label>
                    <label class="radio-option">
                        <input type="radio" name="modelType" value="baseline">
                        <span><strong>Candidate A:</strong> Baseline Reference U-Net</span>
                    </label>
                </div>
            </div>

            <div class="form-group">
                <div style="display:flex; justify-content:space-between;">
                    <label for="thresholdRange">Decision Threshold (&tau;)</label>
                    <span id="thresholdVal" class="range-value">0.450</span>
                </div>
                <input type="range" id="thresholdRange" min="0.10" max="0.90" step="0.025" value="0.45">
            </div>

            <div class="form-group">
                <div style="display:flex; justify-content:space-between;">
                    <label for="triageRange">Emergency Triage Alert (% Top Risk)</label>
                    <span id="triageVal" class="range-value">Top 10%</span>
                </div>
                <input type="range" id="triageRange" min="80" max="98" step="2" value="90">
            </div>

            <button class="btn-primary" id="runBtn" onclick="runAnalysis()">Run Flood Segmentation</button>
        </div>

        <!-- Dashboard Outputs -->
        <div class="dashboard-content">
            <!-- Key Metric Cards -->
            <div class="stats-grid">
                <div class="stat-card">
                    <span class="stat-label">Inundated Area</span>
                    <span class="stat-value" id="statArea">-- km&sup2;</span>
                    <span class="stat-sub" id="statPercent">--% of scene</span>
                </div>
                <div class="stat-card">
                    <span class="stat-label">Triage Flagged Area</span>
                    <span class="stat-value" style="color: var(--accent-alert);" id="statTriage">-- km&sup2;</span>
                    <span class="stat-sub">High ambiguity zone</span>
                </div>
                <div class="stat-card">
                    <span class="stat-label">Mean Predictive Entropy</span>
                    <span class="stat-value" id="statEntropy">--</span>
                    <span class="stat-sub">H(p) in bits</span>
                </div>
                <div class="stat-card">
                    <span class="stat-label">Epistemic Disagreement</span>
                    <span class="stat-value" id="statVar">--</span>
                    <span class="stat-sub">&sigma;&sup2; multi-model variance</span>
                </div>
            </div>

            <!-- Ground Truth Banner if available -->
            <div id="evalBanner" class="eval-banner" style="display: none;">
                <div class="eval-item">Validation Flood IoU: <strong id="valIoU">--</strong></div>
                <div class="eval-item">F1 Score: <strong id="valF1">--</strong></div>
                <div class="eval-item">Pixel Accuracy: <strong id="valAcc">--</strong></div>
                <div class="eval-item">Recall: <strong id="valRecall">--</strong></div>
            </div>

            <!-- 6 Visual Panels -->
            <div class="visual-grid">
                <div class="panel-card">
                    <div class="panel-header">
                        <span>(a) Dual-Pol SAR Composite</span>
                        <span style="font-size:0.7rem; color:var(--text-muted);">VV / VH / Ratio</span>
                    </div>
                    <div class="panel-img-container" id="containerSar">
                        <img id="imgSar" src="" alt="SAR Composite">
                    </div>
                </div>

                <div class="panel-card">
                    <div class="panel-header">
                        <span>(b) Predicted Flood Mask</span>
                        <span id="maskHeaderTau" style="font-size:0.7rem; color:var(--accent-primary);">&tau;=0.45</span>
                    </div>
                    <div class="panel-img-container" id="containerFlood">
                        <img id="imgFlood" src="" alt="Predicted Flood">
                    </div>
                </div>

                <div class="panel-card">
                    <div class="panel-header">
                        <span>(c) Ground Truth Mask</span>
                        <span id="gtHeaderLabel" style="font-size:0.7rem; color:var(--accent-green);">Manual Verification</span>
                    </div>
                    <div class="panel-img-container" id="containerGt">
                        <img id="imgGt" src="" alt="Ground Truth">
                    </div>
                </div>

                <div class="panel-card">
                    <div class="panel-header">
                        <span>(d) Predictive Shannon Entropy</span>
                        <span style="font-size:0.7rem; color:#f59e0b;">H(p) [0 - 1 Bit]</span>
                    </div>
                    <div class="panel-img-container" id="containerEntropy">
                        <img id="imgEntropy" src="" alt="Shannon Entropy">
                    </div>
                </div>

                <div class="panel-card">
                    <div class="panel-header">
                        <span>(e) Epistemic Variance</span>
                        <span style="font-size:0.7rem; color:#ec4899;">Disagreement &sigma;&sup2;</span>
                    </div>
                    <div class="panel-img-container" id="containerVar">
                        <img id="imgVar" src="" alt="Epistemic Variance">
                    </div>
                </div>

                <div class="panel-card">
                    <div class="panel-header">
                        <span>(f) Emergency Triage Alert</span>
                        <span style="font-size:0.7rem; color:var(--accent-alert);">Auto Flagged</span>
                    </div>
                    <div class="panel-img-container" id="containerTriage">
                        <img id="imgTriage" src="" alt="Triage Alert">
                    </div>
                </div>
            </div>
        </div>
    </div>

    <footer>
        Option C Two-Tier Framework for Reproducible Remote Sensing Research &bull; Designed for Sentinel-1 C-band SAR Flood Delineation
    </footer>

    <script>
        let availableScenes = [];
        let currentMode = 'preset'; // 'preset' or 'upload'
        let customFileB64 = null;
        let customFileName = '';

        async function initDashboard() {
            try {
                const res = await fetch('/api/scenes');
                availableScenes = await res.json();
                const sel = document.getElementById('sceneSelect');
                sel.innerHTML = '';
                availableScenes.forEach((s, idx) => {
                    const opt = document.createElement('option');
                    opt.value = idx;
                    opt.innerText = s.name;
                    sel.appendChild(opt);
                });
                updateSceneDesc();
                sel.addEventListener('change', updateSceneDesc);

                // Auto run first scene on load
                runAnalysis();
            } catch (e) {
                console.error('Failed to initialize dashboard:', e);
            }
        }

        function switchMode(mode) {
            currentMode = mode;
            if (mode === 'preset') {
                document.getElementById('tabPreset').classList.add('active');
                document.getElementById('tabUpload').classList.remove('active');
                document.getElementById('presetContainer').style.display = 'flex';
                document.getElementById('uploadContainer').style.display = 'none';
            } else {
                document.getElementById('tabUpload').classList.add('active');
                document.getElementById('tabPreset').classList.remove('active');
                document.getElementById('presetContainer').style.display = 'none';
                document.getElementById('uploadContainer').style.display = 'flex';
            }
        }

        function handleFileSelect(event) {
            const file = event.target.files[0];
            if (!file) return;

            customFileName = file.name;
            const sizeKB = (file.size / 1024).toFixed(1);
            document.getElementById('uploadedFileName').innerText = file.name;
            document.getElementById('uploadedFileSize').innerText = `${sizeKB} KB`;
            document.getElementById('fileInfoBox').style.display = 'flex';

            const reader = new FileReader();
            reader.onload = function(e) {
                // Remove data:...;base64, header prefix
                const fullStr = e.target.result;
                customFileB64 = fullStr.split(',')[1];
            };
            reader.readAsDataURL(file);
        }

        // Drag and drop handlers
        const dropzone = document.getElementById('dropzone');
        dropzone.addEventListener('dragover', (e) => { e.preventDefault(); dropzone.classList.add('dragover'); });
        dropzone.addEventListener('dragleave', () => { dropzone.classList.remove('dragover'); });
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropzone.classList.remove('dragover');
            if (e.dataTransfer.files.length > 0) {
                document.getElementById('sarFileInput').files = e.dataTransfer.files;
                handleFileSelect({ target: { files: e.dataTransfer.files } });
            }
        });

        function updateSceneDesc() {
            const idx = document.getElementById('sceneSelect').value;
            const scene = availableScenes[idx];
            if (scene) {
                document.getElementById('sceneDesc').innerText = scene.description;
            }
        }

        // Sliders live text
        document.getElementById('thresholdRange').addEventListener('input', (e) => {
            document.getElementById('thresholdVal').innerText = parseFloat(e.target.value).toFixed(3);
        });
        document.getElementById('triageRange').addEventListener('input', (e) => {
            const pct = 100 - parseInt(e.target.value);
            document.getElementById('triageVal').innerText = `Top ${pct}%`;
        });

        async function runAnalysis() {
            const btn = document.getElementById('runBtn');
            btn.disabled = true;
            btn.innerText = 'Segmenting SAR Raster...';

            const modelType = document.querySelector('input[name="modelType"]:checked').value;
            const threshold = parseFloat(document.getElementById('thresholdRange').value);
            const triagePct = parseFloat(document.getElementById('triageRange').value);

            let payload = {
                model_type: modelType,
                threshold: threshold,
                triage_percentile: triagePct
            };

            if (currentMode === 'preset') {
                const sceneIdx = document.getElementById('sceneSelect').value;
                const scene = availableScenes[sceneIdx];
                if (!scene) {
                    alert('Please select a valid scene');
                    btn.disabled = false;
                    btn.innerText = 'Run Flood Segmentation';
                    return;
                }
                payload.is_upload = false;
                payload.image_path = scene.image_path;
                payload.label_path = scene.label_path;
            } else {
                if (!customFileB64) {
                    alert('Please choose or drag-and-drop a Sentinel-1 image (.tif or .npy) first!');
                    btn.disabled = false;
                    btn.innerText = 'Run Flood Segmentation';
                    return;
                }
                payload.is_upload = true;
                payload.file_b64 = customFileB64;
                payload.file_name = customFileName;
            }

            try {
                const res = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });

                const data = await res.json();
                if (data.error) {
                    alert('Inference Error: ' + data.error);
                    return;
                }

                // Update Stats
                document.getElementById('statArea').innerText = `${data.flood_area_km2} km²`;
                document.getElementById('statPercent').innerText = `${data.flood_percentage}% of scene`;
                document.getElementById('statTriage').innerText = `${data.triage_area_km2} km²`;
                document.getElementById('statEntropy').innerText = data.mean_entropy;
                document.getElementById('statVar').innerText = data.max_epistemic_var;
                document.getElementById('maskHeaderTau').innerText = `τ = ${threshold.toFixed(3)}`;

                // Update Images
                document.getElementById('imgSar').src = 'data:image/png;base64,' + data.images.sar_composite;
                document.getElementById('imgFlood').src = 'data:image/png;base64,' + data.images.flood_mask;
                document.getElementById('imgEntropy').src = 'data:image/png;base64,' + data.images.shannon_entropy;
                document.getElementById('imgVar').src = 'data:image/png;base64,' + data.images.epistemic_variance;
                document.getElementById('imgTriage').src = 'data:image/png;base64,' + data.images.triage_alert;

                // Ground Truth
                const evalBanner = document.getElementById('evalBanner');
                if (data.images.ground_truth && data.eval_metrics) {
                    evalBanner.style.display = 'flex';
                    document.getElementById('gtHeaderLabel').innerText = 'Manual Verification';
                    document.getElementById('imgGt').src = 'data:image/png;base64,' + data.images.ground_truth;
                    document.getElementById('valIoU').innerText = (data.eval_metrics.flood_iou * 100).toFixed(2) + '%';
                    document.getElementById('valF1').innerText = (data.eval_metrics.flood_f1 * 100).toFixed(2) + '%';
                    document.getElementById('valAcc').innerText = (data.eval_metrics.pixel_accuracy * 100).toFixed(2) + '%';
                    document.getElementById('valRecall').innerText = (data.eval_metrics.recall * 100).toFixed(2) + '%';
                } else {
                    evalBanner.style.display = 'none';
                    document.getElementById('gtHeaderLabel').innerText = 'No Ground Truth (Custom Scene)';
                    document.getElementById('imgGt').src = 'data:image/png;base64,' + data.images.flood_mask;
                }
            } catch (e) {
                alert('Error running segmentation: ' + e.message);
            } finally {
                btn.disabled = false;
                btn.innerText = 'Run Flood Segmentation';
            }
        }

        window.onload = initDashboard;
    </script>
</body>
</html>
"""


def main():
    port = 8501
    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, DashboardHandler)
    print(f"=================================================================")
    print(f"  SAR Flood Inundation & Uncertainty Web Dashboard is LIVE!     ")
    print(f"  URL: http://localhost:{port}                                  ")
    print(f"  Modes: Pre-loaded Benchmark Chips & Custom SAR Upload (.tif)  ")
    print(f"=================================================================")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
