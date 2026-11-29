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
    <title>Sentinel-1 SAR Adaptive Flood Inundation & Uncertainty AI</title>
    <!-- Fonts -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
    <!-- Three.js for 3D WebGL Scene -->
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <style>
        :root {
            --bg-void: #030712;
            --bg-glass: rgba(11, 17, 32, 0.75);
            --bg-card: rgba(15, 23, 42, 0.65);
            --bg-card-hover: rgba(30, 41, 59, 0.75);
            --border-glass: rgba(255, 255, 255, 0.08);
            --border-glass-glow: rgba(56, 189, 248, 0.35);
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --text-dim: #64748b;
            --accent-cyan: #38bdf8;
            --accent-cyan-glow: #00f0ff;
            --accent-indigo: #818cf8;
            --accent-purple: #c084fc;
            --accent-emerald: #34d399;
            --accent-amber: #fbbf24;
            --accent-rose: #f43f5e;
            --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            --font-mono: 'JetBrains Mono', monospace;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            -webkit-font-smoothing: antialiased;
        }

        html {
            scroll-behavior: smooth;
        }

        body {
            font-family: var(--font-sans);
            background-color: var(--bg-void);
            color: var(--text-main);
            min-height: 100vh;
            overflow-x: hidden;
            position: relative;
            line-height: 1.5;
        }

        /* 3D WebGL Background Canvas */
        #webgl-canvas {
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            z-index: 0;
            pointer-events: none;
            opacity: 0.85;
        }

        /* Ambient Radial Gradient Mesh */
        .ambient-mesh {
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            z-index: 1;
            pointer-events: none;
            background: 
                radial-gradient(ellipse 80% 50% at 50% -20%, rgba(56, 189, 248, 0.18), transparent 70%),
                radial-gradient(ellipse 60% 40% at 100% 40%, rgba(129, 140, 248, 0.12), transparent 70%),
                radial-gradient(ellipse 50% 30% at 0% 70%, rgba(192, 132, 252, 0.08), transparent 60%);
        }

        /* Page Content Wrapper */
        .content-layer {
            position: relative;
            z-index: 2;
            display: flex;
            flex-direction: column;
            min-height: 100vh;
        }

        /* Top Navigation Header (Frosted Glass) */
        header.nav-header {
            position: sticky;
            top: 0;
            z-index: 100;
            background: rgba(3, 7, 18, 0.82);
            backdrop-filter: blur(24px) saturate(190%);
            -webkit-backdrop-filter: blur(24px) saturate(190%);
            border-bottom: 1px solid var(--border-glass);
            padding: 0.85rem 2.5rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            transition: all 0.3s ease;
        }

        .brand-cluster {
            display: flex;
            align-items: center;
            gap: 1rem;
            text-decoration: none;
            color: inherit;
        }

        .brand-icon-wrap {
            position: relative;
            width: 38px;
            height: 38px;
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.2), rgba(129, 140, 248, 0.1));
            border: 1px solid var(--accent-cyan);
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 0 15px rgba(56, 189, 248, 0.3);
        }

        .brand-icon-wrap svg {
            width: 20px;
            height: 20px;
            fill: none;
            stroke: var(--accent-cyan);
            stroke-width: 2;
        }

        .brand-title {
            font-size: 1.1rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            background: linear-gradient(135deg, #ffffff 30%, var(--accent-cyan) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .version-badge {
            font-family: var(--font-mono);
            font-size: 0.65rem;
            font-weight: 600;
            padding: 0.18rem 0.55rem;
            background: rgba(56, 189, 248, 0.1);
            border: 1px solid rgba(56, 189, 248, 0.3);
            border-radius: 999px;
            color: var(--accent-cyan);
            letter-spacing: 0.05em;
        }

        .nav-telemetry {
            display: flex;
            align-items: center;
            gap: 1.5rem;
            font-family: var(--font-mono);
            font-size: 0.72rem;
            color: var(--text-muted);
        }

        .telemetry-item {
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }

        .pulse-beacon {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: var(--accent-emerald);
            box-shadow: 0 0 10px var(--accent-emerald);
            animation: pulse-ring 2s infinite;
        }

        @keyframes pulse-ring {
            0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7); }
            70% { transform: scale(1.1); box-shadow: 0 0 0 8px rgba(52, 211, 153, 0); }
            100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
        }

        .nav-actions {
            display: flex;
            align-items: center;
            gap: 1rem;
        }

        .nav-link-btn {
            font-size: 0.82rem;
            font-weight: 500;
            color: var(--text-muted);
            text-decoration: none;
            padding: 0.45rem 0.85rem;
            border-radius: 8px;
            transition: all 0.2s;
        }

        .nav-link-btn:hover {
            color: var(--text-main);
            background: rgba(255, 255, 255, 0.05);
        }

        .nav-btn-highlight {
            font-size: 0.8rem;
            font-weight: 600;
            color: #030712;
            background: linear-gradient(135deg, var(--accent-cyan), #38bdf8);
            border: none;
            padding: 0.5rem 1rem;
            border-radius: 8px;
            cursor: pointer;
            text-decoration: none;
            display: flex;
            align-items: center;
            gap: 0.4rem;
            box-shadow: 0 0 18px rgba(56, 189, 248, 0.4);
            transition: all 0.2s;
        }

        .nav-btn-highlight:hover {
            transform: translateY(-1px);
            box-shadow: 0 0 25px rgba(56, 189, 248, 0.6);
        }

        /* Hero Showcase Section */
        .hero-section {
            padding: 3.5rem 2.5rem 2rem;
            max-width: 1440px;
            margin: 0 auto;
            width: 100%;
        }

        .hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.6rem;
            padding: 0.35rem 0.9rem;
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--accent-cyan);
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 1.25rem;
            box-shadow: 0 0 20px rgba(56, 189, 248, 0.15);
        }

        .hero-title {
            font-size: 2.85rem;
            font-weight: 800;
            line-height: 1.15;
            letter-spacing: -0.035em;
            max-width: 950px;
            background: linear-gradient(135deg, #ffffff 0%, #cbd5e1 40%, var(--accent-cyan) 85%, var(--accent-indigo) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 1rem;
        }

        .hero-desc {
            font-size: 1.05rem;
            color: var(--text-muted);
            max-width: 820px;
            line-height: 1.6;
            margin-bottom: 2rem;
            font-weight: 400;
        }

        /* Telemetry Ribbon */
        .telemetry-ribbon {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1.25rem;
            margin-bottom: 2.5rem;
        }

        .telemetry-card {
            background: var(--bg-card);
            border: 1px solid var(--border-glass);
            border-radius: 14px;
            padding: 1.15rem 1.4rem;
            backdrop-filter: blur(20px);
            position: relative;
            overflow: hidden;
            transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .telemetry-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 2px;
            background: linear-gradient(90deg, transparent, var(--accent-cyan), transparent);
            opacity: 0.6;
        }

        .telemetry-card:hover {
            border-color: var(--border-glass-glow);
            transform: translateY(-2px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4), 0 0 20px rgba(56, 189, 248, 0.1);
        }

        .telemetry-label {
            font-family: var(--font-mono);
            font-size: 0.7rem;
            font-weight: 600;
            color: var(--text-dim);
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.4rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .telemetry-val {
            font-size: 1.45rem;
            font-weight: 700;
            color: #ffffff;
            letter-spacing: -0.02em;
        }

        .telemetry-sub {
            font-size: 0.75rem;
            color: var(--text-muted);
            margin-top: 0.2rem;
        }

        /* Main Workspace Layout (Two-Column) */
        .workspace-grid {
            display: grid;
            grid-template-columns: 390px 1fr;
            gap: 1.75rem;
            max-width: 1440px;
            margin: 0 auto 3rem;
            padding: 0 2.5rem;
            width: 100%;
            align-items: start;
        }

        /* Left Cockpit Control Suite */
        .cockpit-panel {
            background: var(--bg-glass);
            border: 1px solid var(--border-glass);
            border-radius: 18px;
            padding: 1.75rem;
            backdrop-filter: blur(24px) saturate(190%);
            -webkit-backdrop-filter: blur(24px) saturate(190%);
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.1);
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
            position: sticky;
            top: 5rem;
        }

        .cockpit-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid var(--border-glass);
            padding-bottom: 0.9rem;
        }

        .cockpit-title {
            font-size: 0.95rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #ffffff;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .cockpit-title svg {
            width: 16px;
            height: 16px;
            stroke: var(--accent-cyan);
        }

        .hud-chip {
            font-family: var(--font-mono);
            font-size: 0.65rem;
            padding: 0.2rem 0.5rem;
            background: rgba(56, 189, 248, 0.1);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 6px;
            color: var(--accent-cyan);
        }

        /* Tab Switcher */
        .tab-switcher {
            display: flex;
            background: rgba(0, 0, 0, 0.35);
            border: 1px solid var(--border-glass);
            border-radius: 10px;
            padding: 0.25rem;
            gap: 0.25rem;
        }

        .tab-btn {
            flex: 1;
            padding: 0.6rem 0.8rem;
            border: none;
            background: transparent;
            color: var(--text-muted);
            font-size: 0.8rem;
            font-weight: 600;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1);
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.4rem;
        }

        .tab-btn.active {
            background: linear-gradient(135deg, rgba(56, 189, 248, 0.25), rgba(129, 140, 248, 0.15));
            color: #ffffff;
            border: 1px solid rgba(56, 189, 248, 0.4);
            box-shadow: 0 4px 15px rgba(56, 189, 248, 0.15);
        }

        /* Form Controls */
        .form-block {
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
        }

        .form-label-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .form-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--text-main);
            letter-spacing: -0.01em;
        }

        .form-value-tag {
            font-family: var(--font-mono);
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--accent-cyan);
            background: rgba(56, 189, 248, 0.1);
            padding: 0.15rem 0.45rem;
            border-radius: 4px;
            border: 1px solid rgba(56, 189, 248, 0.2);
        }

        select.custom-select {
            background-color: rgba(3, 7, 18, 0.6);
            border: 1px solid var(--border-glass);
            color: var(--text-main);
            padding: 0.75rem 0.9rem;
            border-radius: 10px;
            font-size: 0.85rem;
            outline: none;
            width: 100%;
            transition: border-color 0.2s;
            cursor: pointer;
        }

        select.custom-select:focus {
            border-color: var(--accent-cyan);
            box-shadow: 0 0 15px rgba(56, 189, 248, 0.2);
        }

        /* 3D Holographic Dropzone */
        .hologram-dropzone {
            border: 2px dashed rgba(56, 189, 248, 0.3);
            border-radius: 12px;
            padding: 1.6rem 1rem;
            text-align: center;
            background: radial-gradient(circle at center, rgba(56, 189, 248, 0.05) 0%, rgba(3, 7, 18, 0.4) 100%);
            cursor: pointer;
            transition: all 0.3s;
            position: relative;
            overflow: hidden;
        }

        .hologram-dropzone:hover, .hologram-dropzone.dragover {
            border-color: var(--accent-cyan);
            background: radial-gradient(circle at center, rgba(56, 189, 248, 0.12) 0%, rgba(3, 7, 18, 0.6) 100%);
            box-shadow: 0 0 25px rgba(56, 189, 248, 0.2);
        }

        .dropzone-radar-anim {
            width: 48px;
            height: 48px;
            margin: 0 auto 0.75rem;
            position: relative;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .dropzone-radar-anim::before, .dropzone-radar-anim::after {
            content: '';
            position: absolute;
            border: 1px solid var(--accent-cyan);
            border-radius: 50%;
            animation: radar-sweep 2.5s infinite linear;
        }

        .dropzone-radar-anim::before {
            width: 100%;
            height: 100%;
            opacity: 0.4;
        }

        .dropzone-radar-anim::after {
            width: 60%;
            height: 60%;
            opacity: 0.7;
            animation-duration: 1.8s;
        }

        @keyframes radar-sweep {
            0% { transform: scale(0.6); opacity: 0.8; }
            100% { transform: scale(1.4); opacity: 0; }
        }

        .dropzone-title {
            font-size: 0.88rem;
            font-weight: 600;
            color: #ffffff;
            margin-bottom: 0.25rem;
        }

        .dropzone-desc {
            font-size: 0.75rem;
            color: var(--text-muted);
        }

        .file-loaded-banner {
            display: none;
            align-items: center;
            justify-content: space-between;
            padding: 0.65rem 0.85rem;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid var(--accent-cyan);
            border-radius: 8px;
            font-size: 0.8rem;
            color: #ffffff;
            margin-top: 0.5rem;
        }

        /* Model Radio Selection Cards */
        .model-cards-group {
            display: flex;
            flex-direction: column;
            gap: 0.6rem;
        }

        .model-card-option {
            position: relative;
            display: flex;
            align-items: flex-start;
            gap: 0.75rem;
            padding: 0.8rem 0.95rem;
            background: rgba(3, 7, 18, 0.45);
            border: 1px solid var(--border-glass);
            border-radius: 10px;
            cursor: pointer;
            transition: all 0.2s;
        }

        .model-card-option:hover {
            border-color: rgba(255, 255, 255, 0.2);
            background: rgba(255, 255, 255, 0.03);
        }

        .model-card-option input[type="radio"] {
            margin-top: 0.2rem;
            accent-color: var(--accent-cyan);
            cursor: pointer;
        }

        .model-info-block {
            display: flex;
            flex-direction: column;
        }

        .model-name {
            font-size: 0.82rem;
            font-weight: 600;
            color: #ffffff;
        }

        .model-subtext {
            font-size: 0.72rem;
            color: var(--text-muted);
            margin-top: 0.15rem;
        }

        /* Sliders */
        input[type="range"] {
            -webkit-appearance: none;
            width: 100%;
            height: 6px;
            border-radius: 4px;
            background: rgba(255, 255, 255, 0.1);
            outline: none;
            cursor: pointer;
            margin: 0.4rem 0;
        }

        input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: var(--accent-cyan);
            border: 2px solid #ffffff;
            box-shadow: 0 0 10px var(--accent-cyan);
            cursor: pointer;
            transition: transform 0.15s;
        }

        input[type="range"]::-webkit-slider-thumb:hover {
            transform: scale(1.2);
            box-shadow: 0 0 18px var(--accent-cyan-glow);
        }

        /* Cinematic Action CTA Button */
        .btn-cinematic-run {
            position: relative;
            background: linear-gradient(135deg, #0284c7 0%, #0369a1 50%, #4338ca 100%);
            color: #ffffff;
            border: none;
            padding: 0.95rem 1.5rem;
            border-radius: 12px;
            font-size: 0.92rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.6rem;
            box-shadow: 0 0 25px rgba(2, 132, 199, 0.45);
            transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1);
            overflow: hidden;
            width: 100%;
            margin-top: 0.5rem;
        }

        .btn-cinematic-run::before {
            content: '';
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(circle, rgba(255, 255, 255, 0.25) 0%, transparent 60%);
            transform: scale(0);
            transition: transform 0.5s ease-out;
        }

        .btn-cinematic-run:hover::before {
            transform: scale(1);
        }

        .btn-cinematic-run:hover {
            transform: translateY(-2px);
            box-shadow: 0 0 35px rgba(56, 189, 248, 0.65);
        }

        .btn-cinematic-run:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
            box-shadow: none;
        }

        /* Right Content: KPIs + 6 Visualizer Panels */
        .visualizer-suite {
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
        }

        /* 4 KPI Glass Cards */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1.25rem;
        }

        .kpi-glass-card {
            background: var(--bg-card);
            border: 1px solid var(--border-glass);
            border-radius: 16px;
            padding: 1.3rem;
            backdrop-filter: blur(20px);
            position: relative;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: all 0.3s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .kpi-glass-card::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 2px;
            background: linear-gradient(90deg, transparent, var(--accent-cyan), transparent);
            opacity: 0.5;
        }

        .kpi-glass-card:hover {
            border-color: var(--border-glass-glow);
            transform: translateY(-3px);
            box-shadow: 0 15px 35px rgba(0, 0, 0, 0.4), 0 0 25px rgba(56, 189, 248, 0.15);
        }

        .kpi-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.5rem;
        }

        .kpi-title {
            font-family: var(--font-mono);
            font-size: 0.72rem;
            font-weight: 600;
            color: var(--text-dim);
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }

        .kpi-icon {
            width: 18px;
            height: 18px;
            stroke: var(--accent-cyan);
            opacity: 0.8;
        }

        .kpi-number {
            font-size: 1.85rem;
            font-weight: 800;
            color: #ffffff;
            letter-spacing: -0.03em;
            line-height: 1.1;
        }

        .kpi-footer {
            font-size: 0.75rem;
            color: var(--text-muted);
            margin-top: 0.5rem;
            display: flex;
            align-items: center;
            gap: 0.35rem;
        }

        /* Validation Banner */
        .eval-status-ribbon {
            background: linear-gradient(135deg, rgba(52, 211, 153, 0.12), rgba(16, 185, 129, 0.05));
            border: 1px solid rgba(52, 211, 153, 0.3);
            border-radius: 12px;
            padding: 0.85rem 1.5rem;
            display: none;
            align-items: center;
            justify-content: space-around;
            backdrop-filter: blur(16px);
        }

        .eval-metric-node {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.82rem;
            color: var(--text-main);
        }

        .eval-metric-node strong {
            font-family: var(--font-mono);
            font-size: 0.95rem;
            color: var(--accent-emerald);
        }

        /* 6 Visual Panels Grid */
        .panels-hex-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1.25rem;
        }

        .visual-panel-card {
            background: var(--bg-card);
            border: 1px solid var(--border-glass);
            border-radius: 16px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            backdrop-filter: blur(20px);
            position: relative;
            transition: all 0.35s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .visual-panel-card:hover {
            border-color: var(--border-glass-glow);
            transform: translateY(-4px) scale(1.01);
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.6), 0 0 30px rgba(56, 189, 248, 0.15);
        }

        .panel-top-bar {
            padding: 0.75rem 1rem;
            background: rgba(3, 7, 18, 0.65);
            border-bottom: 1px solid var(--border-glass);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .panel-name {
            font-size: 0.82rem;
            font-weight: 600;
            color: #ffffff;
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }

        .panel-badge {
            font-family: var(--font-mono);
            font-size: 0.68rem;
            font-weight: 600;
            padding: 0.15rem 0.45rem;
            border-radius: 5px;
            letter-spacing: 0.02em;
        }

        /* Canvas Image Frame */
        .panel-frame {
            position: relative;
            width: 100%;
            aspect-ratio: 1 / 1;
            background: #020408;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            cursor: pointer;
        }

        .panel-frame img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            transition: transform 0.4s ease;
        }

        .visual-panel-card:hover .panel-frame img {
            transform: scale(1.04);
        }

        /* HUD Crosshairs in Panel Corners */
        .hud-corner {
            position: absolute;
            width: 8px;
            height: 8px;
            border-color: rgba(56, 189, 248, 0.4);
            pointer-events: none;
            z-index: 10;
        }
        .hud-corner.tl { top: 6px; left: 6px; border-top: 1px solid; border-left: 1px solid; }
        .hud-corner.tr { top: 6px; right: 6px; border-top: 1px solid; border-right: 1px solid; }
        .hud-corner.bl { bottom: 6px; left: 6px; border-bottom: 1px solid; border-left: 1px solid; }
        .hud-corner.br { bottom: 6px; right: 6px; border-bottom: 1px solid; border-right: 1px solid; }

        .frame-inspect-overlay {
            position: absolute;
            inset: 0;
            background: rgba(3, 7, 18, 0.6);
            backdrop-filter: blur(4px);
            display: flex;
            align-items: center;
            justify-content: center;
            opacity: 0;
            transition: opacity 0.25s ease;
            gap: 0.5rem;
            color: #ffffff;
            font-size: 0.8rem;
            font-weight: 600;
        }

        .visual-panel-card:hover .frame-inspect-overlay {
            opacity: 1;
        }

        /* Architecture Pipeline Section */
        .pipeline-section {
            max-width: 1440px;
            margin: 2rem auto 4rem;
            padding: 0 2.5rem;
            width: 100%;
        }

        .section-header {
            text-align: center;
            margin-bottom: 2.5rem;
        }

        .section-tag {
            font-family: var(--font-mono);
            font-size: 0.75rem;
            color: var(--accent-cyan);
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.4rem;
        }

        .section-title {
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            color: #ffffff;
        }

        .pipeline-cards-row {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1.5rem;
            position: relative;
        }

        .pipeline-step-card {
            background: var(--bg-card);
            border: 1px solid var(--border-glass);
            border-radius: 16px;
            padding: 1.6rem;
            backdrop-filter: blur(20px);
            position: relative;
            transition: all 0.3s;
        }

        .pipeline-step-card:hover {
            border-color: var(--border-glass-glow);
            transform: translateY(-4px);
            box-shadow: 0 15px 35px rgba(0, 0, 0, 0.4), 0 0 20px rgba(56, 189, 248, 0.15);
        }

        .step-num {
            font-family: var(--font-mono);
            font-size: 0.75rem;
            font-weight: 700;
            color: var(--accent-cyan);
            background: rgba(56, 189, 248, 0.1);
            padding: 0.2rem 0.55rem;
            border-radius: 6px;
            display: inline-block;
            margin-bottom: 0.8rem;
        }

        .step-name {
            font-size: 1.05rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 0.5rem;
        }

        .step-desc {
            font-size: 0.82rem;
            color: var(--text-muted);
            line-height: 1.55;
        }

        /* Lightbox Modal */
        .lightbox-overlay {
            position: fixed;
            inset: 0;
            z-index: 999;
            background: rgba(3, 7, 18, 0.88);
            backdrop-filter: blur(20px);
            display: none;
            align-items: center;
            justify-content: center;
            padding: 2rem;
            opacity: 0;
            transition: opacity 0.3s ease;
        }

        .lightbox-overlay.active {
            display: flex;
            opacity: 1;
        }

        .lightbox-modal {
            background: rgba(15, 23, 42, 0.95);
            border: 1px solid var(--border-glass-glow);
            border-radius: 20px;
            max-width: 800px;
            width: 100%;
            overflow: hidden;
            box-shadow: 0 25px 60px rgba(0, 0, 0, 0.8), 0 0 50px rgba(56, 189, 248, 0.25);
            display: flex;
            flex-direction: column;
        }

        .lightbox-header {
            padding: 1.1rem 1.5rem;
            background: rgba(3, 7, 18, 0.6);
            border-bottom: 1px solid var(--border-glass);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .lightbox-title-block h3 {
            font-size: 1.1rem;
            font-weight: 700;
            color: #ffffff;
        }

        .lightbox-title-block p {
            font-size: 0.78rem;
            color: var(--text-muted);
        }

        .lightbox-close-btn {
            background: rgba(255, 255, 255, 0.08);
            border: none;
            color: #ffffff;
            width: 32px;
            height: 32px;
            border-radius: 50%;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.2s;
        }

        .lightbox-close-btn:hover {
            background: rgba(239, 68, 68, 0.3);
            color: #ef4444;
        }

        .lightbox-body {
            padding: 1.5rem;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #000000;
        }

        .lightbox-body img {
            max-width: 100%;
            max-height: 65vh;
            object-fit: contain;
            border-radius: 8px;
        }

        .lightbox-footer {
            padding: 1rem 1.5rem;
            background: rgba(3, 7, 18, 0.6);
            border-top: 1px solid var(--border-glass);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        /* Footer */
        footer.cinematic-footer {
            background: rgba(3, 7, 18, 0.95);
            border-top: 1px solid var(--border-glass);
            padding: 2rem 2.5rem;
            text-align: center;
            margin-top: auto;
            font-size: 0.8rem;
            color: var(--text-muted);
        }

        .footer-telemetry {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 2rem;
            margin-bottom: 1rem;
            font-family: var(--font-mono);
            font-size: 0.72rem;
        }

        /* Responsive Breakpoints */
        @media (max-width: 1200px) {
            .workspace-grid {
                grid-template-columns: 1fr;
            }
            .cockpit-panel {
                position: static;
            }
            .telemetry-ribbon, .kpi-grid, .pipeline-cards-row {
                grid-template-columns: repeat(2, 1fr);
            }
            .panels-hex-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }

        @media (max-width: 768px) {
            header.nav-header {
                padding: 0.75rem 1rem;
            }
            .nav-telemetry {
                display: none;
            }
            .hero-section, .workspace-grid, .pipeline-section {
                padding: 1.5rem 1rem;
            }
            .hero-title {
                font-size: 2rem;
            }
            .telemetry-ribbon, .kpi-grid, .panels-hex-grid, .pipeline-cards-row {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <!-- Three.js 3D Background Canvas -->
    <canvas id="webgl-canvas"></canvas>
    <div class="ambient-mesh"></div>

    <div class="content-layer">
        <!-- Floating Glass Navigation Header -->
        <header class="nav-header">
            <a href="#" class="brand-cluster">
                <div class="brand-icon-wrap">
                    <svg viewBox="0 0 24 24">
                        <circle cx="12" cy="12" r="3"></circle>
                        <path d="M4.93 4.93a10 10 0 0 1 14.14 0"></path>
                        <path d="M7.76 7.76a6 6 0 0 1 8.48 0"></path>
                    </svg>
                </div>
                <div>
                    <div class="brand-title">SENTINEL-1 SAR AI</div>
                </div>
                <span class="version-badge">v2.4 CINEMATIC 3D</span>
            </a>

            <div class="nav-telemetry">
                <div class="telemetry-item">
                    <span class="pulse-beacon"></span>
                    <span>C-BAND 5.405 GHz</span>
                </div>
                <div class="telemetry-item">
                    <span>POL: VV+VH</span>
                </div>
                <div class="telemetry-item">
                    <span>GSD: 10m</span>
                </div>
                <div class="telemetry-item">
                    <span>CONSENSUS: M=3</span>
                </div>
            </div>

            <div class="nav-actions">
                <a href="#cockpit" class="nav-link-btn">Cockpit</a>
                <a href="#visualizer" class="nav-link-btn">Visualizer</a>
                <a href="#pipeline" class="nav-link-btn">Architecture</a>
                <a href="#cockpit" class="nav-btn-highlight">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>
                    <span>Run Engine</span>
                </a>
            </div>
        </header>

        <!-- Cinematic Hero Showcase -->
        <section class="hero-section">
            <div class="hero-pill">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"></circle><path d="m9 12 2 2 4-4"></path></svg>
                Autonomous Deep Learning Radar Intelligence
            </div>
            <h1 class="hero-title">Adaptive Flood Inundation &amp; Epistemic Uncertainty Mapping</h1>
            <p class="hero-desc">
                High-fidelity dual-polarization Sentinel-1 SAR flood segmentation powered by a 3-seed Deep Ensemble architecture. Quantifying Bayesian predictive entropy and flagging emergency rescue triage alerts in near real-time.
            </p>

            <!-- Mission Telemetry Ribbon -->
            <div class="telemetry-ribbon">
                <div class="telemetry-card tilt-card">
                    <div class="telemetry-label">Spatial Resolution <span>S-1 IWS</span></div>
                    <div class="telemetry-val">10 Meters</div>
                    <div class="telemetry-sub">Ground Sampling Distance (GSD)</div>
                </div>
                <div class="telemetry-card tilt-card">
                    <div class="telemetry-label">Polarization Channels <span>Radar</span></div>
                    <div class="telemetry-val">Dual VV + VH</div>
                    <div class="telemetry-sub">Co-polar + Cross-polar Backscatter</div>
                </div>
                <div class="telemetry-card tilt-card">
                    <div class="telemetry-label">Deep Ensemble <span>Bayesian</span></div>
                    <div class="telemetry-val">3-Seed Models</div>
                    <div class="telemetry-sub">Disagreement Variance Decomposition</div>
                </div>
                <div class="telemetry-card tilt-card">
                    <div class="telemetry-label">Triage Calibration <span>AUROC</span></div>
                    <div class="telemetry-val">0.8520</div>
                    <div class="telemetry-sub">Top 10% Rescue Alert Precision</div>
                </div>
            </div>
        </section>

        <!-- Workspace Section (Cockpit + Visualizer Suite) -->
        <main class="workspace-grid" id="cockpit">
            <!-- Left Cockpit Control Suite -->
            <aside class="cockpit-panel tilt-card">
                <div class="cockpit-header">
                    <div class="cockpit-title">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path></svg>
                        SAR Ingestion Cockpit
                    </div>
                    <span class="hud-chip">LIVE CONSOLE</span>
                </div>

                <!-- Ingestion Mode Tabs -->
                <div class="tab-switcher">
                    <button class="tab-btn active" id="tabPreset" onclick="switchMode('preset')">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"></circle><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"></path><path d="M2 12h20"></path></svg>
                        Benchmark Archive
                    </button>
                    <button class="tab-btn" id="tabUpload" onclick="switchMode('upload')">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="17 8 12 3 7 8"></polyline><line x1="12" y1="3" x2="12" y2="15"></line></svg>
                        Upload Custom SAR
                    </button>
                </div>

                <!-- Mode 1: Benchmark Scene Selector -->
                <div id="presetContainer" class="form-block">
                    <div class="form-label-row">
                        <label class="form-label" for="sceneSelect">Select Benchmark Scene</label>
                        <span class="hud-chip">VERIFIED TILES</span>
                    </div>
                    <select id="sceneSelect" class="custom-select"></select>
                    <span id="sceneDesc" style="font-size: 0.75rem; color: var(--text-muted); margin-top: 0.2rem;"></span>
                </div>

                <!-- Mode 2: Holographic Custom File Upload -->
                <div id="uploadContainer" class="form-block" style="display: none;">
                    <div class="form-label-row">
                        <label class="form-label">Upload Sentinel-1 SAR Raster</label>
                        <span class="hud-chip">GEO-TIFF / NPY</span>
                    </div>
                    <div class="hologram-dropzone" id="dropzone" onclick="document.getElementById('sarFileInput').click()">
                        <div class="dropzone-radar-anim">
                            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="var(--accent-cyan)" stroke-width="2"><path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path></svg>
                        </div>
                        <div class="dropzone-title">Select File or Drag &amp; Drop</div>
                        <div class="dropzone-desc">Dual-pol GeoTIFF (<code>.tif</code>) or NumPy (<code>.npy</code>)</div>
                    </div>
                    <input type="file" id="sarFileInput" accept=".tif,.tiff,.npy" style="display: none;" onchange="handleFileSelect(event)">
                    <div id="fileInfoBox" class="file-loaded-banner">
                        <span id="uploadedFileName" style="font-weight: 600;">scene.tif</span>
                        <span id="uploadedFileSize" style="font-family: var(--font-mono); font-size: 0.72rem;">0 KB</span>
                    </div>
                </div>

                <!-- Model Architecture Selection -->
                <div class="form-block">
                    <div class="form-label-row">
                        <label class="form-label">Neural Network Architecture</label>
                    </div>
                    <div class="model-cards-group">
                        <label class="model-card-option">
                            <input type="radio" name="modelType" value="ensemble" checked>
                            <div class="model-info-block">
                                <span class="model-name">Candidate B: 3-Seed Deep Ensemble</span>
                                <span class="model-subtext">Seeds 2026, 2027, 2028 &bull; Bayesian Entropy &amp; Variance</span>
                            </div>
                        </label>
                        <label class="model-card-option">
                            <input type="radio" name="modelType" value="baseline">
                            <div class="model-info-block">
                                <span class="model-name">Candidate A: Reference Baseline U-Net</span>
                                <span class="model-subtext">Single deterministic model &bull; Standard cross-entropy</span>
                            </div>
                        </label>
                    </div>
                </div>

                <!-- Decision Threshold Slider -->
                <div class="form-block">
                    <div class="form-label-row">
                        <label class="form-label" for="thresholdRange">Decision Threshold (&tau;)</label>
                        <span id="thresholdVal" class="form-value-tag">&tau; = 0.450</span>
                    </div>
                    <input type="range" id="thresholdRange" min="0.10" max="0.90" step="0.025" value="0.45">
                    <div style="display: flex; justify-content: space-between; font-size: 0.68rem; color: var(--text-dim); font-family: var(--font-mono);">
                        <span>0.10 (Sensitive)</span>
                        <span>0.45 (Optimal)</span>
                        <span>0.90 (Conservative)</span>
                    </div>
                </div>

                <!-- Emergency Triage Alert Slider -->
                <div class="form-block">
                    <div class="form-label-row">
                        <label class="form-label" for="triageRange">Emergency Triage Alert (&alpha;)</label>
                        <span id="triageVal" class="form-value-tag" style="color: var(--accent-amber); border-color: rgba(251, 191, 36, 0.3); background: rgba(251, 191, 36, 0.1);">Top 10% Risk</span>
                    </div>
                    <input type="range" id="triageRange" min="80" max="98" step="2" value="90">
                    <div style="display: flex; justify-content: space-between; font-size: 0.68rem; color: var(--text-dim); font-family: var(--font-mono);">
                        <span>Top 20%</span>
                        <span>Top 10% (Paper Default)</span>
                        <span>Top 2%</span>
                    </div>
                </div>

                <!-- Launch Button -->
                <button class="btn-cinematic-run" id="runBtn" onclick="runAnalysis()">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>
                    <span>Run Flood Segmentation</span>
                </button>
            </aside>

            <!-- Right Visualizer Suite -->
            <section class="visualizer-suite" id="visualizer">
                <!-- 4 KPI Holographic Stat Cards -->
                <div class="kpi-grid">
                    <div class="kpi-glass-card tilt-card">
                        <div class="kpi-header">
                            <span class="kpi-title">Inundated Surface</span>
                            <svg class="kpi-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"></path></svg>
                        </div>
                        <div class="kpi-number" id="statArea">-- km&sup2;</div>
                        <div class="kpi-footer">
                            <span id="statPercent">--% of scene coverage</span>
                        </div>
                    </div>

                    <div class="kpi-glass-card tilt-card">
                        <div class="kpi-header">
                            <span class="kpi-title">Triage Alert Zone</span>
                            <svg class="kpi-icon" style="stroke: var(--accent-rose);" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
                        </div>
                        <div class="kpi-number" style="color: var(--accent-rose);" id="statTriage">-- km&sup2;</div>
                        <div class="kpi-footer">
                            <span>High ambiguity rescue dispatch</span>
                        </div>
                    </div>

                    <div class="kpi-glass-card tilt-card">
                        <div class="kpi-header">
                            <span class="kpi-title">Shannon Predictive Entropy</span>
                            <svg class="kpi-icon" style="stroke: var(--accent-amber);" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M2 12h20M2 12l5-5m-5 5 5 5M22 12l-5-5m5 5-5 5"></path></svg>
                        </div>
                        <div class="kpi-number" id="statEntropy">--</div>
                        <div class="kpi-footer">
                            <span>H(p) in information bits [0 - 1.0]</span>
                        </div>
                    </div>

                    <div class="kpi-glass-card tilt-card">
                        <div class="kpi-header">
                            <span class="kpi-title">Epistemic Disagreement</span>
                            <svg class="kpi-icon" style="stroke: var(--accent-purple);" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M16 16v1a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h11a2 2 0 0 1 2 2v1"></path><path d="M18 8h4a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2h-4"></path><circle cx="8" cy="12" r="2"></circle></svg>
                        </div>
                        <div class="kpi-number" id="statVar">--</div>
                        <div class="kpi-footer">
                            <span>&sigma;&sup2; multi-model divergence</span>
                        </div>
                    </div>
                </div>

                <!-- Ground Truth Evaluation Banner -->
                <div id="evalBanner" class="eval-status-ribbon">
                    <div class="eval-metric-node">
                        <span>Validation Flood IoU:</span>
                        <strong id="valIoU">--</strong>
                    </div>
                    <div class="eval-metric-node">
                        <span>F1-Score:</span>
                        <strong id="valF1">--</strong>
                    </div>
                    <div class="eval-metric-node">
                        <span>Pixel Accuracy:</span>
                        <strong id="valAcc">--</strong>
                    </div>
                    <div class="eval-metric-node">
                        <span>Recall (Sensitivity):</span>
                        <strong id="valRecall">--</strong>
                    </div>
                </div>

                <!-- 6 Visualizer Panels Grid -->
                <div class="panels-hex-grid">
                    <!-- (a) Dual-Pol SAR Composite -->
                    <div class="visual-panel-card tilt-card" onclick="openLightbox('(a) Dual-Pol SAR Composite', document.getElementById('imgSar').src, 'Sentinel-1 C-Band False-Color Backscatter: Red=VV, Green=VH, Blue=VV/VH Ratio')">
                        <div class="panel-top-bar">
                            <span class="panel-name">
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--accent-cyan)" stroke-width="2"><circle cx="12" cy="12" r="10"></circle><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"></path></svg>
                                (a) Dual-Pol SAR Composite
                            </span>
                            <span class="panel-badge" style="background: rgba(56, 189, 248, 0.15); color: var(--accent-cyan); border: 1px solid rgba(56, 189, 248, 0.3);">VV / VH / RATIO</span>
                        </div>
                        <div class="panel-frame">
                            <div class="hud-corner tl"></div><div class="hud-corner tr"></div>
                            <div class="hud-corner bl"></div><div class="hud-corner br"></div>
                            <img id="imgSar" src="" alt="SAR Composite">
                            <div class="frame-inspect-overlay">
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
                                <span>Click to Inspect High-Res</span>
                            </div>
                        </div>
                    </div>

                    <!-- (b) Predicted Flood Mask -->
                    <div class="visual-panel-card tilt-card" onclick="openLightbox('(b) Consensus Flood Inundation Mask', document.getElementById('imgFlood').src, 'Neural Segmentation: Bright Cyan denotes flooded surface terrain')">
                        <div class="panel-top-bar">
                            <span class="panel-name">
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--accent-cyan)" stroke-width="2"><path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"></path></svg>
                                (b) Predicted Flood Mask
                            </span>
                            <span id="maskHeaderTau" class="panel-badge" style="background: rgba(2, 132, 199, 0.2); color: #38bdf8; border: 1px solid rgba(2, 132, 199, 0.4);">&tau; = 0.450</span>
                        </div>
                        <div class="panel-frame">
                            <div class="hud-corner tl"></div><div class="hud-corner tr"></div>
                            <div class="hud-corner bl"></div><div class="hud-corner br"></div>
                            <img id="imgFlood" src="" alt="Predicted Flood">
                            <div class="frame-inspect-overlay">
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
                                <span>Click to Inspect High-Res</span>
                            </div>
                        </div>
                    </div>

                    <!-- (c) Ground Truth Mask -->
                    <div class="visual-panel-card tilt-card" onclick="openLightbox('(c) Ground Truth Mask', document.getElementById('imgGt').src, 'Expert Analyst Verification Mask: Green=Permanent/Inundated Water')">
                        <div class="panel-top-bar">
                            <span class="panel-name">
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--accent-emerald)" stroke-width="2"><polyline points="20 6 9 17 4 12"></polyline></svg>
                                (c) Ground Truth Mask
                            </span>
                            <span id="gtHeaderLabel" class="panel-badge" style="background: rgba(52, 211, 153, 0.15); color: var(--accent-emerald); border: 1px solid rgba(52, 211, 153, 0.3);">MANUAL REFERENCE</span>
                        </div>
                        <div class="panel-frame">
                            <div class="hud-corner tl"></div><div class="hud-corner tr"></div>
                            <div class="hud-corner bl"></div><div class="hud-corner br"></div>
                            <img id="imgGt" src="" alt="Ground Truth">
                            <div class="frame-inspect-overlay">
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
                                <span>Click to Inspect High-Res</span>
                            </div>
                        </div>
                    </div>

                    <!-- (d) Predictive Shannon Entropy -->
                    <div class="visual-panel-card tilt-card" onclick="openLightbox('(d) Predictive Shannon Entropy', document.getElementById('imgEntropy').src, 'Information Entropy: Bright yellow/red marks boundary blur and speckle ambiguity')">
                        <div class="panel-top-bar">
                            <span class="panel-name">
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--accent-amber)" stroke-width="2"><path d="M12 2v20M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path></svg>
                                (d) Predictive Shannon Entropy
                            </span>
                            <span class="panel-badge" style="background: rgba(251, 191, 36, 0.15); color: var(--accent-amber); border: 1px solid rgba(251, 191, 36, 0.3);">H(p) [0 - 1 BIT]</span>
                        </div>
                        <div class="panel-frame">
                            <div class="hud-corner tl"></div><div class="hud-corner tr"></div>
                            <div class="hud-corner bl"></div><div class="hud-corner br"></div>
                            <img id="imgEntropy" src="" alt="Shannon Entropy">
                            <div class="frame-inspect-overlay">
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
                                <span>Click to Inspect High-Res</span>
                            </div>
                        </div>
                    </div>

                    <!-- (e) Epistemic Variance -->
                    <div class="visual-panel-card tilt-card" onclick="openLightbox('(e) Epistemic Model Variance', document.getElementById('imgVar').src, 'Ensemble Disagreement Variance: Identifies where independent model seeds diverge')">
                        <div class="panel-top-bar">
                            <span class="panel-name">
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--accent-purple)" stroke-width="2"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon></svg>
                                (e) Epistemic Model Variance
                            </span>
                            <span class="panel-badge" style="background: rgba(192, 132, 252, 0.15); color: var(--accent-purple); border: 1px solid rgba(192, 132, 252, 0.3);">&sigma;&sup2; DISAGREEMENT</span>
                        </div>
                        <div class="panel-frame">
                            <div class="hud-corner tl"></div><div class="hud-corner tr"></div>
                            <div class="hud-corner bl"></div><div class="hud-corner br"></div>
                            <img id="imgVar" src="" alt="Epistemic Variance">
                            <div class="frame-inspect-overlay">
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
                                <span>Click to Inspect High-Res</span>
                            </div>
                        </div>
                    </div>

                    <!-- (f) Emergency Triage Alert -->
                    <div class="visual-panel-card tilt-card" onclick="openLightbox('(f) Emergency Triage Alert', document.getElementById('imgTriage').src, 'Automated First-Responder Alert: Bright Red marks top-10% highest ambiguity for drone dispatch')">
                        <div class="panel-top-bar">
                            <span class="panel-name">
                                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="var(--accent-rose)" stroke-width="2"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"></path></svg>
                                (f) Emergency Triage Alert
                            </span>
                            <span class="panel-badge" style="background: rgba(244, 63, 94, 0.18); color: var(--accent-rose); border: 1px solid rgba(244, 63, 94, 0.4);">RESCUE ALERT</span>
                        </div>
                        <div class="panel-frame">
                            <div class="hud-corner tl"></div><div class="hud-corner tr"></div>
                            <div class="hud-corner bl"></div><div class="hud-corner br"></div>
                            <img id="imgTriage" src="" alt="Triage Alert">
                            <div class="frame-inspect-overlay">
                                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line><line x1="11" y1="8" x2="11" y2="14"></line><line x1="8" y1="11" x2="14" y2="11"></line></svg>
                                <span>Click to Inspect High-Res</span>
                            </div>
                        </div>
                    </div>
                </div>
            </section>
        </main>

        <!-- Pipeline Architecture Section -->
        <section class="pipeline-section" id="pipeline">
            <div class="section-header">
                <div class="section-tag">Option C Two-Tier Benchmark Architecture</div>
                <h2 class="section-title">End-to-End Scientific Processing Pipeline</h2>
            </div>
            <div class="pipeline-cards-row">
                <div class="pipeline-step-card tilt-card">
                    <span class="step-num">STAGE 01</span>
                    <h4 class="step-name">Orbital SAR Acquisition</h4>
                    <p class="step-desc">Dual-polarization Sentinel-1 C-band (5.405 GHz) radar backscatter ingestion. Dynamic range clamping to [-35 dB, 0 dB] and canonical normalization.</p>
                </div>
                <div class="pipeline-step-card tilt-card">
                    <span class="step-num">STAGE 02</span>
                    <h4 class="step-name">Dual-Stream U-Net</h4>
                    <p class="step-desc">110-tensor convolutional backbone processing VV and VH bands with skip connections, batch normalization, and spatial resolution preservation.</p>
                </div>
                <div class="pipeline-step-card tilt-card">
                    <span class="step-num">STAGE 03</span>
                    <h4 class="step-name">Deep Ensemble Consensus</h4>
                    <p class="step-desc">Tri-seed neural ensemble computing consensus probability and decomposing uncertainty into Shannon entropy and epistemic variance.</p>
                </div>
                <div class="pipeline-step-card tilt-card">
                    <span class="step-num">STAGE 04</span>
                    <h4 class="step-name">Emergency Triage Alert</h4>
                    <p class="step-desc">Automated percentile filtering flags top-10% ambiguity regions for targeted UAV aerial reconnaissance and rescue dispatch validation.</p>
                </div>
            </div>
        </section>

        <!-- Lightbox Modal -->
        <div id="lightboxModal" class="lightbox-overlay" onclick="closeLightbox()">
            <div class="lightbox-modal" onclick="event.stopPropagation()">
                <div class="lightbox-header">
                    <div class="lightbox-title-block">
                        <h3 id="lightboxTitle">Layer Inspection</h3>
                        <p id="lightboxSubtitle">High-Resolution Radar Product</p>
                    </div>
                    <button class="lightbox-close-btn" onclick="closeLightbox()">&times;</button>
                </div>
                <div class="lightbox-body">
                    <img id="lightboxImg" src="" alt="High-Res Inspection">
                </div>
                <div class="lightbox-footer">
                    <span style="font-family: var(--font-mono); font-size: 0.75rem; color: var(--text-dim);">RESOLUTION: 512 &times; 512 &bull; 10m GSD</span>
                    <button onclick="downloadActiveImage()" class="nav-btn-highlight" style="padding: 0.4rem 0.8rem; font-size: 0.75rem;">
                        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="7 10 12 15 17 10"></polyline><line x1="12" y1="15" x2="12" y2="3"></line></svg>
                        <span>Download PNG</span>
                    </button>
                </div>
            </div>
        </div>

        <!-- Cinematic Footer -->
        <footer class="cinematic-footer">
            <div class="footer-telemetry">
                <span>SYSTEM: SENTINEL-1 INFERENCE PIPELINE</span>
                <span>LATENCY: &lt; 3.2s</span>
                <span>AUROC: 0.8520</span>
                <span>ECE: 0.0094</span>
            </div>
            <p>Designed for High-Reliability Remote Sensing Inundation Intelligence &bull; Authors: Tushar Sati, Arpit &bull; Mentor: Ms. Isha Chopra</p>
        </footer>
    </div>

    <!-- Interactive Script -->
    <script>
        let availableScenes = [];
        let currentMode = 'preset'; // 'preset' or 'upload'
        let customFileB64 = null;
        let customFileName = '';

        // 1. Initialize Three.js 3D Background & Holographic Earth/Radar Orb
        function initThreeScene() {
            const canvas = document.getElementById('webgl-canvas');
            if (!canvas || typeof THREE === 'undefined') return;

            const scene = new THREE.Scene();
            const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 1000);
            camera.position.z = 24;

            const renderer = new THREE.WebGLRenderer({ canvas: canvas, alpha: true, antialias: true });
            renderer.setSize(window.innerWidth, window.innerHeight);
            renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

            // Starfield Particle Matrix (Cosmic Depth)
            const particleCount = 900;
            const geom = new THREE.BufferGeometry();
            const positions = new Float32Array(particleCount * 3);
            const colors = new Float32Array(particleCount * 3);

            for (let i = 0; i < particleCount * 3; i += 3) {
                positions[i] = (Math.random() - 0.5) * 85;
                positions[i + 1] = (Math.random() - 0.5) * 85;
                positions[i + 2] = (Math.random() - 0.5) * 60;

                colors[i] = 0.2 + Math.random() * 0.25;
                colors[i + 1] = 0.65 + Math.random() * 0.35;
                colors[i + 2] = 0.95;
            }

            geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
            geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));

            const pMaterial = new THREE.PointsMaterial({
                size: 0.13,
                vertexColors: true,
                transparent: true,
                opacity: 0.65
            });

            const particles = new THREE.Points(geom, pMaterial);
            scene.add(particles);

            // Holographic Rotating Wireframe Globe (Earth)
            const globeRadius = 6.8;
            const globeGeom = new THREE.SphereGeometry(globeRadius, 32, 32);
            const wireMat = new THREE.MeshBasicMaterial({
                color: 0x0284c7,
                wireframe: true,
                transparent: true,
                opacity: 0.16
            });
            const globe = new THREE.Mesh(globeGeom, wireMat);
            globe.position.set(15, 2.5, -4);
            scene.add(globe);

            // Glowing Inner Core
            const coreGeom = new THREE.SphereGeometry(globeRadius * 0.98, 20, 20);
            const coreMat = new THREE.MeshBasicMaterial({
                color: 0x0369a1,
                transparent: true,
                opacity: 0.08
            });
            const core = new THREE.Mesh(coreGeom, coreMat);
            globe.add(core);

            // Sentinel-1 Orbit Ring
            const orbitGeom = new THREE.RingGeometry(globeRadius * 1.48, globeRadius * 1.51, 64);
            const orbitMat = new THREE.MeshBasicMaterial({
                color: 0x38bdf8,
                side: THREE.DoubleSide,
                transparent: true,
                opacity: 0.32
            });
            const orbit = new THREE.Mesh(orbitGeom, orbitMat);
            orbit.rotation.x = Math.PI / 2.8;
            globe.add(orbit);

            // Sentinel-1 Satellite Model
            const satGroup = new THREE.Group();
            const bodyGeom = new THREE.BoxGeometry(0.4, 0.22, 0.22);
            const bodyMat = new THREE.MeshBasicMaterial({ color: 0x00f0ff });
            const body = new THREE.Mesh(bodyGeom, bodyMat);
            satGroup.add(body);

            // Solar Panels
            const panelGeom = new THREE.BoxGeometry(0.8, 0.02, 0.25);
            const panelMat = new THREE.MeshBasicMaterial({ color: 0x0284c7 });
            const panel = new THREE.Mesh(panelGeom, panelMat);
            satGroup.add(panel);

            satGroup.position.set(globeRadius * 1.49, 0, 0);
            orbit.add(satGroup);

            // Mouse Interaction Parallax
            let mouseX = 0;
            let mouseY = 0;
            let targetX = 0;
            let targetY = 0;

            window.addEventListener('mousemove', (e) => {
                mouseX = (e.clientX - window.innerWidth / 2) * 0.0004;
                mouseY = (e.clientY - window.innerHeight / 2) * 0.0004;
            });

            window.addEventListener('resize', () => {
                camera.aspect = window.innerWidth / window.innerHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(window.innerWidth, window.innerHeight);
            });

            // Animation Loop
            let clock = new THREE.Clock();
            function animate() {
                requestAnimationFrame(animate);
                const delta = clock.getDelta();

                targetX += (mouseX - targetX) * 0.05;
                targetY += (mouseY - targetY) * 0.05;

                camera.position.x = targetX * 10;
                camera.position.y = -targetY * 10;
                camera.lookAt(0, 0, 0);

                particles.rotation.y += 0.0004;
                globe.rotation.y += 0.0018;
                orbit.rotation.z += 0.007;

                renderer.render(scene, camera);
            }
            animate();
        }

        // 2. 3D Tilt Micro-Interaction for Cards
        function init3DTilt() {
            const cards = document.querySelectorAll('.tilt-card');
            cards.forEach(card => {
                card.addEventListener('mousemove', (e) => {
                    const rect = card.getBoundingClientRect();
                    const x = e.clientX - rect.left;
                    const y = e.clientY - rect.top;
                    const centerX = rect.width / 2;
                    const centerY = rect.height / 2;
                    const rotateX = ((y - centerY) / centerY) * -5;
                    const rotateY = ((x - centerX) / centerX) * 5;

                    card.style.transform = `perspective(1000px) rotateX(${rotateX}deg) rotateY(${rotateY}deg) translateY(-2px)`;
                });

                card.addEventListener('mouseleave', () => {
                    card.style.transform = 'perspective(1000px) rotateX(0deg) rotateY(0deg) translateY(0px)';
                });
            });
        }

        // 3. Lightbox Functions
        function openLightbox(title, imgSrc, subtitle) {
            if (!imgSrc || imgSrc === window.location.href) return;
            document.getElementById('lightboxTitle').innerText = title;
            document.getElementById('lightboxSubtitle').innerText = subtitle || '';
            document.getElementById('lightboxImg').src = imgSrc;
            document.getElementById('lightboxModal').classList.add('active');
        }

        function closeLightbox() {
            document.getElementById('lightboxModal').classList.remove('active');
        }

        function downloadActiveImage() {
            const src = document.getElementById('lightboxImg').src;
            if (!src) return;
            const a = document.createElement('a');
            a.href = src;
            a.download = (document.getElementById('lightboxTitle').innerText || 'sar_layer').replace(/[^a-zA-Z0-9_-]/g, '_') + '.png';
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
        }

        // 4. Ingestion Mode Switcher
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

        // 5. File Selection & Drag-and-Drop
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
                const fullStr = e.target.result;
                customFileB64 = fullStr.split(',')[1];
            };
            reader.readAsDataURL(file);
        }

        const dropzone = document.getElementById('dropzone');
        if (dropzone) {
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
        }

        function updateSceneDesc() {
            const idx = document.getElementById('sceneSelect').value;
            const scene = availableScenes[idx];
            if (scene) {
                document.getElementById('sceneDesc').innerText = scene.description;
            }
        }

        // Sliders Real-Time Output
        document.getElementById('thresholdRange').addEventListener('input', (e) => {
            document.getElementById('thresholdVal').innerText = `τ = ${parseFloat(e.target.value).toFixed(3)}`;
        });
        document.getElementById('triageRange').addEventListener('input', (e) => {
            const pct = 100 - parseInt(e.target.value);
            document.getElementById('triageVal').innerText = `Top ${pct}% Risk`;
        });

        let presetCacheData = null;

        // 6. Engine Execution (/api/predict with Vercel Cloud Fallback)
        async function runAnalysis() {
            const btn = document.getElementById('runBtn');
            btn.disabled = true;
            btn.innerHTML = `
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="spin-icon">
                    <circle cx="12" cy="12" r="10"></circle><path d="M12 6v6l4 2"></path>
                </svg>
                <span>Segmenting SAR Backscatter...</span>
            `;

            const modelType = document.querySelector('input[name="modelType"]:checked').value;
            const threshold = parseFloat(document.getElementById('thresholdRange').value);
            const triagePct = parseFloat(document.getElementById('triageRange').value);

            let payload = {
                model_type: modelType,
                threshold: threshold,
                triage_percentile: triagePct
            };

            const sceneIdx = document.getElementById('sceneSelect').value;
            const scene = availableScenes[sceneIdx];

            if (currentMode === 'preset') {
                if (!scene) {
                    alert('Please select a valid scene');
                    resetBtn(btn);
                    return;
                }
                payload.is_upload = false;
                payload.image_path = scene.image_path;
                payload.label_path = scene.label_path;
            } else {
                if (!customFileB64) {
                    alert('Please select or drag-and-drop a Sentinel-1 file (.tif or .npy) first!');
                    resetBtn(btn);
                    return;
                }
                payload.is_upload = true;
                payload.file_b64 = customFileB64;
                payload.file_name = customFileName;
            }

            try {
                let data = null;
                try {
                    const res = await fetch('/api/predict', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload)
                    });
                    if (res.ok) {
                        data = await res.json();
                    }
                } catch(apiErr) {
                    // API not available, will use presetCacheData below
                }

                // If running on Vercel static cloud demo without local python server
                if (!data && currentMode === 'preset' && presetCacheData) {
                    const sceneKey = scene.id || Object.keys(presetCacheData)[sceneIdx] || Object.keys(presetCacheData)[0];
                    data = presetCacheData[sceneKey];
                }

                if (!data) {
                    if (currentMode === 'upload') {
                        alert('Cloud Demo Notice: You are viewing the live Vercel cloud demo. To run live PyTorch deep ensemble inference on custom Sentinel-1 rasters, clone the repository from GitHub and run "python run_dashboard.py" locally!');
                    } else {
                        alert('Unable to load scene data. Please ensure local server is running or preset cache is accessible.');
                    }
                    resetBtn(btn);
                    return;
                }

                // Update KPIs
                document.getElementById('statArea').innerText = `${data.flood_area_km2} km²`;
                document.getElementById('statPercent').innerText = `${data.flood_percentage}% of scene coverage`;
                document.getElementById('statTriage').innerText = `${data.triage_area_km2} km²`;
                document.getElementById('statEntropy').innerText = data.mean_entropy;
                document.getElementById('statVar').innerText = data.max_epistemic_var;
                document.getElementById('maskHeaderTau').innerText = `τ = ${threshold.toFixed(3)}`;

                // Update Visualizer Images
                document.getElementById('imgSar').src = 'data:image/png;base64,' + data.images.sar_composite;
                document.getElementById('imgFlood').src = 'data:image/png;base64,' + data.images.flood_mask;
                document.getElementById('imgEntropy').src = 'data:image/png;base64,' + data.images.shannon_entropy;
                document.getElementById('imgVar').src = 'data:image/png;base64,' + data.images.epistemic_variance;
                document.getElementById('imgTriage').src = 'data:image/png;base64,' + data.images.triage_alert;

                // Ground Truth Evaluation
                const evalBanner = document.getElementById('evalBanner');
                if (data.images.ground_truth && data.eval_metrics) {
                    evalBanner.style.display = 'flex';
                    document.getElementById('gtHeaderLabel').innerText = 'MANUAL REFERENCE';
                    document.getElementById('imgGt').src = 'data:image/png;base64,' + data.images.ground_truth;
                    document.getElementById('valIoU').innerText = (data.eval_metrics.flood_iou * 100).toFixed(2) + '%';
                    document.getElementById('valF1').innerText = (data.eval_metrics.flood_f1 * 100).toFixed(2) + '%';
                    document.getElementById('valAcc').innerText = (data.eval_metrics.pixel_accuracy * 100).toFixed(2) + '%';
                    document.getElementById('valRecall').innerText = (data.eval_metrics.recall * 100).toFixed(2) + '%';
                } else {
                    evalBanner.style.display = 'none';
                    document.getElementById('gtHeaderLabel').innerText = 'OPERATIONAL (NO GT)';
                    document.getElementById('imgGt').src = 'data:image/png;base64,' + data.images.flood_mask;
                }
            } catch (e) {
                console.error(e);
            } finally {
                resetBtn(btn);
            }
        }

        function resetBtn(btn) {
            btn.disabled = false;
            btn.innerHTML = `
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>
                <span>Run Flood Segmentation</span>
            `;
        }

        // 7. Initialize Dashboard on Load
        async function initDashboard() {
            initThreeScene();
            init3DTilt();

            let liveOk = false;
            try {
                const res = await fetch('/api/scenes');
                if (res.ok) {
                    availableScenes = await res.json();
                    liveOk = true;
                }
            } catch(e) {
                liveOk = false;
            }

            // Fallback for Vercel cloud deployment
            if (!liveOk || !availableScenes.length) {
                try {
                    const cacheRes = await fetch('dashboard_preset_cache.json');
                    if (cacheRes.ok) {
                        const cacheJson = await cacheRes.json();
                        availableScenes = cacheJson.scenes;
                        presetCacheData = cacheJson.cache;
                    }
                } catch(e) {
                    console.warn("Could not load preset cache:", e);
                }
            }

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

            // Auto run initial inference
            runAnalysis();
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
    print(f"  3D Engine: Cinematic Three.js WebGL & Holographic HUD Layout  ")
    print(f"=================================================================")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
