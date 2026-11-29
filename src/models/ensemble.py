"""
Deep Ensemble Engine with Predictive Uncertainty Quantification.
Estimates Epistemic Disagreement and Shannon Predictive Entropy.
"""

from typing import List, Dict, Tuple, Optional
import torch
import torch.nn as nn
import numpy as np
from .unet import UNet, build_model


class DeepEnsemble(nn.Module):
    """
    Multi-Model Deep Ensemble for Sentinel-1 Flood Segmentation.
    Computes committee consensus and decomposes predictive uncertainty into:
    - Total Predictive Uncertainty: Shannon Entropy H(p_bar)
    - Multi-Model Epistemic Disagreement: Parameter Variance sigma^2_epistemic
    """
    def __init__(self, models: List[UNet]):
        super().__init__()
        self.models = nn.ModuleList(models)
        self.num_models = len(models)

    @classmethod
    def from_checkpoints(cls, checkpoint_paths: List[str], device: str = "cpu") -> "DeepEnsemble":
        """Instantiates Deep Ensemble from a list of checkpoint paths."""
        models = [build_model(ckpt, device=device) for ckpt in checkpoint_paths]
        ensemble = cls(models)
        ensemble.to(device)
        ensemble.eval()
        return ensemble

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass across all ensemble constituent models.
        Returns:
            mean_prob: [B, H, W] - Mean flood probability across seeds.
            entropy: [B, H, W] - Predictive Shannon Entropy in bits.
            epistemic_var: [B, H, W] - Inter-model probability variance.
        """
        probs = []
        for model in self.models:
            logits = model(x)
            prob = torch.softmax(logits, dim=1)[:, 1]  # Flood class probability
            probs.append(prob)

        # Stack to shape: [M, B, H, W]
        stacked = torch.stack(probs, dim=0)

        # 1. Committee Consensus Probability
        mean_prob = torch.mean(stacked, dim=0)

        # 2. Epistemic Uncertainty (Disagreement Variance)
        if self.num_models > 1:
            epistemic_var = torch.var(stacked, dim=0, unbiased=False)
        else:
            epistemic_var = torch.zeros_like(mean_prob)

        # 3. Total Predictive Uncertainty (Shannon Entropy)
        eps = 1e-7
        p_clamped = torch.clamp(mean_prob, eps, 1.0 - eps)
        entropy = -(p_clamped * torch.log2(p_clamped) + (1.0 - p_clamped) * torch.log2(1.0 - p_clamped))

        return mean_prob, entropy, epistemic_var

    def predict(
        self,
        x: torch.Tensor,
        threshold: float = 0.45,
        triage_percentile: float = 90.0
    ) -> Dict[str, np.ndarray]:
        """
        Executes end-to-end inference and computes operational emergency triage masks.
        Args:
            x: Input tensor [1, 2, H, W] or [2, H, W].
            threshold: Operating decision threshold tau (default: 0.450 for Deep Ensemble).
            triage_percentile: Top-k uncertainty percentile to flag (default: 90.0, top 10%).
        Returns:
            Dictionary with numpy arrays:
                - 'flood_probability': float32 [H, W]
                - 'binary_flood_mask': uint8 [H, W] (0=Land, 1=Water)
                - 'shannon_entropy': float32 [H, W] (0 to 1 bit)
                - 'epistemic_variance': float32 [H, W]
                - 'triage_mask': uint8 [H, W] (1=High-Uncertainty Ambiguity Zone)
        """
        if x.dim() == 3:
            x = x.unsqueeze(0)

        mean_prob, entropy, epistemic_var = self.forward(x)

        prob_np = mean_prob.squeeze().cpu().numpy().astype(np.float32)
        entropy_np = entropy.squeeze().cpu().numpy().astype(np.float32)
        var_np = epistemic_var.squeeze().cpu().numpy().astype(np.float32)

        binary_mask = (prob_np >= threshold).astype(np.uint8)

        # Emergency Triage Mask: Top (100 - triage_percentile)% most uncertain pixels
        cutoff = np.percentile(entropy_np, triage_percentile)
        triage_mask = (entropy_np >= cutoff).astype(np.uint8)

        return {
            "flood_probability": prob_np,
            "binary_flood_mask": binary_mask,
            "shannon_entropy": entropy_np,
            "epistemic_variance": var_np,
            "triage_mask": triage_mask
        }
