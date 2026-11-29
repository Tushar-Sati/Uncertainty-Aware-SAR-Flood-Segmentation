"""
2-Channel U-Net Architecture for Dual-Polarization Sentinel-1 SAR Flood Segmentation.
Authentic 110-tensor convolutional neural network implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Double Convolution Block: (Conv3x3 -> BatchNorm -> ReLU) x 2."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class UNet(nn.Module):
    """
    2-Channel U-Net Architecture:
    - Input: [Batch, 2, Height, Width] (Dual-pol SAR: VV and VH in dB).
    - Output: [Batch, 2, Height, Width] (Logits for Class 0: Background, Class 1: Flood).
    - 4 Downsampling stages: 32 -> 64 -> 128 -> 256.
    - Bottleneck: 512 channels.
    - 4 Upsampling stages with skip connections: 256 -> 128 -> 64 -> 32.
    - 1x1 Convolution Head: 32 -> 2.
    """
    def __init__(self, in_channels: int = 2, out_channels: int = 2):
        super().__init__()
        self.enc1 = ConvBlock(in_channels, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.enc4 = ConvBlock(128, 256)
        self.center = ConvBlock(256, 512)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.dec4 = ConvBlock(512 + 256, 256)
        self.dec3 = ConvBlock(256 + 128, 128)
        self.dec2 = ConvBlock(128 + 64, 64)
        self.dec1 = ConvBlock(64 + 32, 32)

        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        center = self.center(self.pool(e4))

        # Decoder with Bilinear Upsampling and Skip Connections
        d4 = F.interpolate(center, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.head(d1)


def build_model(checkpoint_path: str = None, device: str = "cpu") -> UNet:
    """Builds and loads a U-Net model from a saved checkpoint."""
    model = UNet(in_channels=2, out_channels=2)
    if checkpoint_path is not None:
        state_dict = torch.load(checkpoint_path, map_location=device)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
