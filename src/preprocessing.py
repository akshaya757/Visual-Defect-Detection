"""Unified image validation and preprocessing for training, evaluation, and inference."""

from pathlib import Path
from typing import Tuple, Union

import cv2
import numpy as np
import torch

from src.config import ALLOWED_EXTENSIONS, IMAGE_SIZE


def is_allowed_filename(filename: str) -> bool:
    """Return True if filename has an allowed image extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def load_rgb_image(image_path: Union[str, Path]) -> np.ndarray:
    """Load an image from disk and convert from BGR to RGB uint8."""
    path_str = str(image_path)
    image = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Unable to decode image file: {path_str}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preprocess_array(rgb_image: np.ndarray, size: Tuple[int, int] = IMAGE_SIZE) -> torch.Tensor:
    """Resize an RGB uint8/float image and convert to normalized (C, H, W) tensor in [0, 1]."""
    if rgb_image is None or rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3).")

    resized = cv2.resize(rgb_image, size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    chw = np.transpose(normalized, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw)).float()


def preprocess_image(
    image_path: Union[str, Path],
    add_batch_dim: bool = True,
) -> torch.Tensor:
    """Load and preprocess an image identically across train, eval, and Flask inference."""
    rgb = load_rgb_image(image_path)
    tensor = preprocess_array(rgb, size=IMAGE_SIZE)
    if add_batch_dim:
        return tensor.unsqueeze(0)
    return tensor
