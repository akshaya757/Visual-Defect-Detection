"""CLI prediction script using the unified preprocessing, model, and threshold."""

import argparse
from pathlib import Path
from typing import List

import torch

from src.config import TEST_DIR
from src.model import compute_anomaly_maps, compute_margin_confidence, load_model_and_config
from src.preprocessing import preprocess_image


def predict_images(image_paths: List[Path]) -> None:
    device = torch.device("cpu")
    model, threshold, config = load_model_and_config(device=device)
    val_std = float(config.get("val_score_std", 0.05))

    print(f"\nLoaded BottleAutoencoder | Threshold: {threshold:.6f}")
    print("-" * 65)

    for path in image_paths:
        tensor = preprocess_image(path, add_batch_dim=True).to(device)
        with torch.no_grad():
            recon = model(tensor)
            score_t, mse_t, _ = compute_anomaly_maps(tensor, recon)
            score = float(score_t.item())
            mse_val = float(mse_t.item())

        label = "DEFECTED" if score > threshold else "NORMAL"
        confidence = compute_margin_confidence(score, threshold, val_std)
        print(
            f"{path.name:12s} | Result: {label:8s} | "
            f"Score: {score:.6f} | MSE: {mse_val:.6f} | Confidence: {confidence:.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run visual defect detection on bottle images.")
    parser.add_argument(
        "images",
        nargs="*",
        help="Optional image paths. Defaults to one sample from each MVTec test category.",
    )
    args = parser.parse_args()

    if args.images:
        paths = [Path(p) for p in args.images]
    else:
        paths = [
            TEST_DIR / "good" / "000.png",
            TEST_DIR / "broken_large" / "000.png",
            TEST_DIR / "broken_small" / "000.png",
            TEST_DIR / "contamination" / "000.png",
        ]
    predict_images(paths)


if __name__ == "__main__":
    main()
