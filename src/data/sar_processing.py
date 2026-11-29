"""
Sentinel-1 SAR Radiometric Processing, Normalization, and Visualization Utilities.
Enforces the Option C SAR Scale Harmonization Rule (Linear -> Decibel Conversion).
"""

from typing import Tuple, Optional, Union
import numpy as np
import torch
from pathlib import Path


# Canonical Option C Tier 1 Normalization Statistics (Computed on 325 Fit Chips across 9 Global Events)
SAR_MEAN = np.array([-10.7878, -17.7164], dtype=np.float32)  # [VV_mean, VH_mean] in dB
SAR_STD  = np.array([4.1654, 4.9099], dtype=np.float32)     # [VV_std, VH_std] in dB


def linear_to_db(data: np.ndarray, min_val: float = 1e-5, max_val: float = 10.0) -> np.ndarray:
    """
    Converts raw linear power radar backscatter (sigma^0) to decibels (dB).
    Formula: dB = 10.0 * log10(clip(x, 1e-5, 10.0))
    """
    clipped = np.clip(data, min_val, max_val)
    return 10.0 * np.log10(clipped).astype(np.float32)


def is_linear_scale(data: np.ndarray) -> bool:
    """
    Auto-detects whether SAR input is in linear power (sigma^0 in [0, 1]) or decibels (dB in [-35, +5]).
    """
    valid = data[np.isfinite(data)]
    if len(valid) == 0:
        return False
    # If the 95th percentile is <= 1.0 and minimum >= 0.0, the raster is linear power
    return bool(np.percentile(valid, 95) <= 1.0 and np.min(valid) >= 0.0)


def normalize_sar(
    vv: np.ndarray,
    vh: np.ndarray,
    mean: np.ndarray = SAR_MEAN,
    std: np.ndarray = SAR_STD
) -> np.ndarray:
    """
    Standardizes 2-channel SAR raster (VV, VH) using project-calibrated mean and standard deviation.
    Args:
        vv: 2D array [H, W] in decibels (dB).
        vh: 2D array [H, W] in decibels (dB).
    Returns:
        Normalized array [2, H, W] suitable for U-Net input.
    """
    vv_norm = (vv - mean[0]) / std[0]
    vh_norm = (vh - mean[1]) / std[1]

    # Clean any lingering NaNs or Infs
    vv_norm = np.nan_to_num(vv_norm, nan=0.0, posinf=0.0, neginf=0.0)
    vh_norm = np.nan_to_num(vh_norm, nan=0.0, posinf=0.0, neginf=0.0)

    return np.stack([vv_norm, vh_norm], axis=0).astype(np.float32)


def sar_to_false_color(
    vv_db: np.ndarray,
    vh_db: np.ndarray,
    vv_range: Tuple[float, float] = (-25.0, 0.0),
    vh_range: Tuple[float, float] = (-30.0, -5.0)
) -> np.ndarray:
    """
    Creates an RGB false-color visualization composite from dual-polarization SAR backscatter:
    - Red Channel: VV backscatter amplitude
    - Green Channel: VH backscatter amplitude
    - Blue Channel: VV / VH Polarization Ratio Difference (VV_dB - VH_dB)
    Returns:
        RGB image [H, W, 3] in uint8 [0, 255].
    """
    def scale_channel(arr, vmin, vmax):
        norm = (arr - vmin) / (vmax - vmin)
        return np.clip(norm * 255.0, 0, 255).astype(np.uint8)

    r = scale_channel(vv_db, vv_range[0], vv_range[1])
    g = scale_channel(vh_db, vh_range[0], vh_range[1])

    # Ratio difference highlights water specular vs land depolarizing boundaries
    ratio_db = vv_db - vh_db
    b = scale_channel(ratio_db, 0.0, 15.0)

    return np.stack([r, g, b], axis=-1)


def load_sar_tensor(
    file_path: Union[str, Path],
    device: str = "cpu"
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """
    Loads a dual-polarization Sentinel-1 raster from GeoTIFF (.tif) or NumPy (.npy).
    Automatically detects linear power and converts to decibels.
    Returns:
        tensor: [1, 2, H, W] normalized PyTorch tensor ready for model inference.
        vv_db: [H, W] raw VV channel in decibels.
        vh_db: [H, W] raw VH channel in decibels.
    """
    file_path = Path(file_path)

    if file_path.suffix.lower() in [".tif", ".tiff"]:
        import rasterio
        with rasterio.open(file_path) as src:
            data = src.read().astype(np.float32)  # [Bands, H, W]
    elif file_path.suffix.lower() == ".npy":
        data = np.load(file_path).astype(np.float32)
        if data.ndim == 2:
            raise ValueError("Expected at least 2 channels (VV and VH), got 2D array.")
        if data.shape[-1] == 2 and data.shape[0] != 2:
            data = np.transpose(data, (2, 0, 1))
    else:
        raise ValueError(f"Unsupported SAR file format: {file_path.suffix}. Use .tif or .npy")

    if data.shape[0] < 2:
        raise ValueError(f"SAR image must contain at least 2 channels (VV, VH), found {data.shape[0]}")

    vv = data[0]
    vh = data[1]

    # Harmonize Scale: If input is linear power, convert to decibels
    if is_linear_scale(vv) or is_linear_scale(vh):
        vv = linear_to_db(vv)
        vh = linear_to_db(vh)

    # Standardize
    norm_arr = normalize_sar(vv, vh)
    tensor = torch.from_numpy(norm_arr).unsqueeze(0).to(device)

    return tensor, vv, vh
