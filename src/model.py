"""Convolutional Autoencoder architecture, SSIM loss, and anomaly scoring."""

import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import MODEL_CONFIG_PATH, MODEL_PATH, THRESHOLD_PATH


def ssim_map(x: torch.Tensor, y: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute per-pixel Structural Similarity Index (SSIM) map in [0, 1]."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window_size // 2

    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=pad)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu_x2
    sigma_y2 = F.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu_y2
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu_xy

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    return (numerator / (denominator + 1e-8)).clamp(0.0, 1.0)


class BottleAutoencoder(nn.Module):
    """Convolutional Autoencoder with BatchNorm and bilinear upsampling for 128x128 RGB images."""

    def __init__(self, latent_channels: int = 16):
        super().__init__()
        self.latent_channels = latent_channels

        # Encoder: 128 -> 64 -> 32 -> 16 -> 8
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 96, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(96, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, latent_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(latent_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Decoder: 8 -> 16 -> 32 -> 64 -> 128 (Upsample + Conv avoids checkerboard artifacts)
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 96, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(96, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        return self.decoder(latent)


def reconstruction_loss(x: torch.Tensor, reconstructed: torch.Tensor) -> torch.Tensor:
    """Combined pixel MSE, L1, and structural dissimilarity (1 - SSIM) loss."""
    mse = F.mse_loss(reconstructed, x)
    l1 = F.l1_loss(reconstructed, x)
    dssim = 1.0 - ssim_map(x, reconstructed).mean()
    return mse + 0.2 * l1 + 0.5 * dssim


def compute_anomaly_maps(
    x: torch.Tensor,
    reconstructed: torch.Tensor,
    smooth_kernel: int = 9,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-sample anomaly scores, MSE values, and spatial anomaly heatmaps.

    The anomaly map combines local structural dissimilarity (1 - SSIM) and pixel MSE,
    smoothed spatially so localized defects stand out over single-pixel edge noise.
    """
    pad = smooth_kernel // 2
    mse_map = ((x - reconstructed) ** 2).mean(dim=1, keepdim=True)
    dssim_map = (1.0 - ssim_map(x, reconstructed)).mean(dim=1, keepdim=True)

    # Combine structural dissimilarity and scaled pixel error, then spatially smooth
    raw_map = 0.75 * dssim_map + 0.25 * (mse_map * 10.0).clamp(0.0, 1.0)
    smooth_map = F.avg_pool2d(raw_map, kernel_size=smooth_kernel, stride=1, padding=pad)

    scores = smooth_map.amax(dim=(1, 2, 3))
    mse_scores = mse_map.mean(dim=(1, 2, 3))
    return scores, mse_scores, smooth_map


def compute_margin_confidence(
    score: float,
    threshold: float,
    val_std: float,
) -> float:
    """Compute a bounded margin-based decision confidence percentage in [50.0, 99.9].

    Derived from the standardized distance |score - threshold| / val_std relative to the
    validation normal score spread. Scores right at the threshold yield ~50% confidence.
    """
    scale = max(float(val_std), 1e-4)
    z_margin = abs(float(score) - float(threshold)) / scale
    conf = 50.0 + 49.9 * math.tanh(0.55 * z_margin)
    return round(min(max(conf, 50.0), 99.9), 1)


def save_anomaly_visuals(
    input_tensor: torch.Tensor,
    reconstructed_tensor: torch.Tensor,
    anomaly_map: torch.Tensor,
    threshold: float,
    recon_out_path: Path,
    heatmap_out_path: Path,
) -> None:
    """Save reconstructed image and anomaly heatmap overlay PNGs for UI inspection."""
    orig_np = (
        input_tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0
    ).astype(np.uint8)
    rec_np = (
        reconstructed_tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0
    ).astype(np.uint8)

    amap = anomaly_map.squeeze().cpu().numpy()
    # Normalize relative to threshold so normal regions stay cool blue and defects turn red
    norm_scale = max(threshold * 1.35, 1e-5)
    amap_norm = np.clip(amap / norm_scale, 0.0, 1.0)
    amap_u8 = (amap_norm * 255.0).astype(np.uint8)

    heatmap_bgr = cv2.applyColorMap(amap_u8, cv2.COLORMAP_JET)
    orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
    overlay_bgr = cv2.addWeighted(orig_bgr, 0.58, heatmap_bgr, 0.42, 0)

    rec_bgr = cv2.cvtColor(rec_np, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(recon_out_path), cv2.resize(rec_bgr, (256, 256), interpolation=cv2.INTER_CUBIC))
    cv2.imwrite(str(heatmap_out_path), cv2.resize(overlay_bgr, (256, 256), interpolation=cv2.INTER_CUBIC))


def load_model_and_config(
    model_path: Path = MODEL_PATH,
    threshold_path: Path = THRESHOLD_PATH,
    config_path: Path = MODEL_CONFIG_PATH,
    device: Optional[torch.device] = None,
) -> Tuple[BottleAutoencoder, float, Dict]:
    """Load trained BottleAutoencoder weights, threshold, and calibration metadata."""
    dev = device or torch.device("cpu")
    config: Dict = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    latent_channels = int(config.get("latent_channels", 16))
    model = BottleAutoencoder(latent_channels=latent_channels).to(dev)
    state_dict = torch.load(str(model_path), map_location=dev, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    with open(threshold_path, "r", encoding="utf-8") as f:
        threshold = float(f.read().strip())

    return model, threshold, config
