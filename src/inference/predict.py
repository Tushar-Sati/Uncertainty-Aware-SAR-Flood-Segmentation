"""
Production Inference Script: Uncertainty-Aware Sentinel-1 Flood Segmentation.
CLI tool to segment SAR rasters and export flood masks, entropy fields, and triage alerts.
"""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

import sys
# Add repository root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models import build_model, DeepEnsemble
from src.data import load_sar_tensor, sar_to_false_color


def run_inference(
    input_path: str,
    output_dir: str,
    model_type: str = "ensemble",
    threshold: float = 0.45,
    checkpoints_dir: str = "checkpoints",
    device: str = "cpu"
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = Path(checkpoints_dir)

    print(f"--> Loading SAR raster: {input_path}")
    tensor, vv_db, vh_db = load_sar_tensor(input_path, device=device)
    h, w = vv_db.shape
    print(f"--> Input resolution: {w}x{h} pixels")

    # Load Model
    if model_type.lower() == "ensemble":
        ckpt_paths = [
            str(checkpoints_dir / "ensemble_seed_2026.pt"),
            str(checkpoints_dir / "ensemble_seed_2027.pt"),
            str(checkpoints_dir / "ensemble_seed_2028.pt")
        ]
        print(f"--> Loading 3-Seed Deep Ensemble from {checkpoints_dir}...")
        model = DeepEnsemble.from_checkpoints(ckpt_paths, device=device)
        results = model.predict(tensor, threshold=threshold)
    else:
        ckpt_path = str(checkpoints_dir / "baseline_unet.pt")
        print(f"--> Loading Reference U-Net baseline from {ckpt_path}...")
        single_model = build_model(ckpt_path, device=device)
        with torch.no_grad():
            logits = single_model(tensor)
            prob = torch.softmax(logits, dim=1)[:, 1].squeeze().cpu().numpy()
        eps = 1e-7
        p_clamped = np.clip(prob, eps, 1.0 - eps)
        entropy = -(p_clamped * np.log2(p_clamped) + (1.0 - p_clamped) * np.log2(1.0 - p_clamped))
        results = {
            "flood_probability": prob,
            "binary_flood_mask": (prob >= threshold).astype(np.uint8),
            "shannon_entropy": entropy.astype(np.float32),
            "epistemic_variance": np.zeros_like(prob, dtype=np.float32),
            "triage_mask": (entropy >= np.percentile(entropy, 90.0)).astype(np.uint8)
        }

    # Operational Calculations
    total_pixels = h * w
    flood_pixels = int(np.count_nonzero(results["binary_flood_mask"]))
    triage_pixels = int(np.count_nonzero(results["triage_mask"]))
    # Sentinel-1 IW pixel spacing is 10m x 10m = 100 m^2 = 0.0001 km^2
    flood_area_km2 = flood_pixels * 0.0001
    triage_area_km2 = triage_pixels * 0.0001

    summary = {
        "input_raster": str(input_path),
        "model_type": model_type,
        "operating_threshold": float(threshold),
        "image_dimensions": [h, w],
        "total_pixels": total_pixels,
        "flood_pixels": flood_pixels,
        "flood_percentage": float((flood_pixels / total_pixels) * 100.0),
        "flood_area_km2": float(flood_area_km2),
        "triage_flagged_pixels": triage_pixels,
        "triage_flagged_area_km2": float(triage_area_km2),
        "mean_predictive_entropy": float(np.mean(results["shannon_entropy"])),
        "max_epistemic_variance": float(np.max(results["epistemic_variance"]))
    }

    # Save outputs
    print("--> Exporting predictions and uncertainty visualizations...")
    np.save(output_dir / "flood_probability.npy", results["flood_probability"])
    np.save(output_dir / "binary_flood_mask.npy", results["binary_flood_mask"])
    np.save(output_dir / "shannon_entropy.npy", results["shannon_entropy"])

    with open(output_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    # Render Visual Quad-Panel Figure
    false_color = sar_to_false_color(vv_db, vh_db)
    fig, axes = plt.subplots(2, 2, figsize=(10, 10), dpi=200)

    axes[0, 0].imshow(false_color)
    axes[0, 0].set_title("(a) Dual-Pol SAR Composite (VV/VH/Ratio)", fontsize=11, fontweight="bold")
    axes[0, 0].axis("off")

    im_prob = axes[0, 1].imshow(results["flood_probability"], cmap="Blues", vmin=0.0, vmax=1.0)
    axes[0, 1].set_title(f"(b) Predicted Flood Probability (tau={threshold})", fontsize=11, fontweight="bold")
    axes[0, 1].axis("off")
    plt.colorbar(im_prob, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im_ent = axes[1, 0].imshow(results["shannon_entropy"], cmap="inferno", vmin=0.0, vmax=1.0)
    axes[1, 0].set_title("(c) Predictive Shannon Entropy H(p) [Bits]", fontsize=11, fontweight="bold")
    axes[1, 0].axis("off")
    plt.colorbar(im_ent, ax=axes[1, 0], fraction=0.046, pad=0.04)

    # Triage Alert Overlay
    triage_vis = np.zeros((h, w, 3), dtype=np.uint8)
    triage_vis[results["binary_flood_mask"] == 1] = [30, 144, 255]   # Blue: Inundated
    triage_vis[results["triage_mask"] == 1] = [255, 69, 0]          # Red-Orange: Triage Alert
    axes[1, 1].imshow(triage_vis)
    axes[1, 1].set_title("(d) Emergency Triage Mask (Top 10% Alert)", fontsize=11, fontweight="bold")
    axes[1, 1].axis("off")

    plt.tight_layout()
    fig_path = output_dir / "inference_quad_panel.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close()

    print(f"[Done] Inference complete! Results saved to: {output_dir}")
    print(f"       Inundated Area: {flood_area_km2:.2f} km^2 ({summary['flood_percentage']:.2f}%)")
    print(f"       Triage Inspection Area: {triage_area_km2:.2f} km^2")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Sentinel-1 SAR Flood Segmentation & Uncertainty Inference")
    parser.add_argument("--input", type=str, required=True, help="Path to input Sentinel-1 raster (.tif or .npy)")
    parser.add_argument("--output", type=str, default="inference_output", help="Directory to save outputs")
    parser.add_argument("--model", type=str, choices=["ensemble", "baseline"], default="ensemble", help="Model choice")
    parser.add_argument("--threshold", type=float, default=0.45, help="Classification threshold tau (0.0 - 1.0)")
    parser.add_argument("--checkpoints", type=str, default="checkpoints", help="Path to checkpoints folder")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    run_inference(
        input_path=args.input,
        output_dir=args.output,
        model_type=args.model,
        threshold=args.threshold,
        checkpoints_dir=args.checkpoints,
        device=args.device
    )


if __name__ == "__main__":
    main()
