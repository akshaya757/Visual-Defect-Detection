"""End-to-end training pipeline for the MVTec Bottle Convolutional Autoencoder."""

import json
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import (
    MODEL_CONFIG_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_SEED,
    THRESHOLD_PATH,
    THRESHOLD_PERCENTILE,
    TRAIN_GOOD_DIR,
    TRAIN_SPLIT_RATIO,
    TRAINING_HISTORY_PATH,
)
from src.metrics import evaluate_on_test_set, save_evaluation_artifacts
from src.model import BottleAutoencoder, compute_anomaly_maps, reconstruction_loss
from src.preprocessing import preprocess_image


class MVTecBottleDataset(Dataset):
    """Dataset loader with deterministic preprocessing and optional train-only augmentation."""

    def __init__(self, image_paths: List[Path], augment: bool = False):
        self.samples = [preprocess_image(p, add_batch_dim=False) for p in image_paths]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        tensor = self.samples[idx]
        if self.augment:
            # Random 90-degree rotations and horizontal flips are valid for top-down bottles
            k = int(torch.randint(0, 4, (1,)).item())
            if k:
                tensor = torch.rot90(tensor, k, dims=(1, 2))
            if torch.rand(1).item() > 0.5:
                tensor = torch.flip(tensor, dims=(2,))
        return tensor


def train(epochs: int = 80, batch_size: int = 16, lr: float = 2e-3) -> None:
    """Train BottleAutoencoder on train/good, calibrate threshold on val/good, and evaluate on test."""
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    device = torch.device("cpu")

    all_good_paths = sorted(TRAIN_GOOD_DIR.glob("*.png"))
    if not all_good_paths:
        raise FileNotFoundError(f"No training images found in {TRAIN_GOOD_DIR}")

    # Deterministic 80/20 split of normal images (strictly no test images used here)
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    perm = torch.randperm(len(all_good_paths), generator=generator).tolist()
    train_count = int(TRAIN_SPLIT_RATIO * len(all_good_paths))
    train_paths = [all_good_paths[i] for i in perm[:train_count]]
    val_paths = [all_good_paths[i] for i in perm[train_count:]]

    print(f"Total normal images : {len(all_good_paths)}")
    print(f"Training split      : {len(train_paths)} (augmented)")
    print(f"Validation split    : {len(val_paths)} (clean)")

    train_loader = DataLoader(
        MVTecBottleDataset(train_paths, augment=True),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        MVTecBottleDataset(val_paths, augment=False),
        batch_size=batch_size,
        shuffle=False,
    )

    model = BottleAutoencoder(latent_channels=16).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_state = None
    train_losses: List[float] = []
    val_losses: List[float] = []

    print(f"\nStarting training for {epochs} epochs on {device}...\n", flush=True)
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_train = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            recon = model(batch)
            loss = reconstruction_loss(batch, recon)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_train += loss.item() * batch.size(0)
        scheduler.step()
        epoch_train_loss = running_train / len(train_paths)

        model.eval()
        running_val = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                recon = model(batch)
                running_val += reconstruction_loss(batch, recon).item() * batch.size(0)
        epoch_val_loss = running_val / len(val_paths)

        train_losses.append(round(epoch_train_loss, 6))
        val_losses.append(round(epoch_val_loss, 6))

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            elapsed = time.time() - start_time
            print(
                f"Epoch [{epoch:3d}/{epochs}] "
                f"Train Loss: {epoch_train_loss:.6f} | "
                f"Val Loss: {epoch_val_loss:.6f} | "
                f"Best Val: {best_val_loss:.6f} ({elapsed:.1f}s)",
                flush=True,
            )

    # Restore best validation checkpoint
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    torch.save(best_state, str(MODEL_PATH))

    # Calibrate anomaly threshold strictly on the clean validation split
    val_scores: List[float] = []
    val_mse_scores: List[float] = []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            recon = model(batch)
            scores_t, mse_t, _ = compute_anomaly_maps(batch, recon)
            val_scores.extend(scores_t.cpu().numpy().tolist())
            val_mse_scores.extend(mse_t.cpu().numpy().tolist())

    val_arr = np.array(val_scores, dtype=np.float64)
    threshold = float(np.percentile(val_arr, THRESHOLD_PERCENTILE))
    val_mean = float(np.mean(val_arr))
    val_std = float(np.std(val_arr))

    with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
        f.write(f"{threshold:.6f}")

    config_data = {
        "architecture": "BottleAutoencoder",
        "latent_channels": 16,
        "image_size": [128, 128],
        "epochs": epochs,
        "train_count": len(train_paths),
        "val_count": len(val_paths),
        "best_val_loss": round(best_val_loss, 6),
        "threshold": round(threshold, 6),
        "threshold_method": f"{int(THRESHOLD_PERCENTILE)}th percentile of validation normal scores",
        "val_score_mean": round(val_mean, 6),
        "val_score_std": round(val_std, 6),
        "val_score_min": round(float(np.min(val_arr)), 6),
        "val_score_max": round(float(np.max(val_arr)), 6),
        "val_mse_mean": round(float(np.mean(val_mse_scores)), 6),
    }
    with open(MODEL_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2)

    with open(TRAINING_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump({"train_loss": train_losses, "val_loss": val_losses}, f, indent=2)

    print("\nValidation Threshold Calibration")
    print("-" * 45)
    print(f"Validation mean score : {val_mean:.6f}")
    print(f"Validation std score  : {val_std:.6f}")
    print(f"Validation max score  : {np.max(val_arr):.6f}")
    print(f"Selected threshold    : {threshold:.6f} ({int(THRESHOLD_PERCENTILE)}th percentile)")

    # Final untouched test set evaluation
    metrics = evaluate_on_test_set(model, threshold, device=device)
    save_evaluation_artifacts(metrics)

    print("\nFinal Untouched Test Evaluation")
    print("=" * 45)
    print(f"Total test images : {metrics['total_test_images']}")
    print(f"Accuracy          : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision         : {metrics['precision'] * 100:.2f}%")
    print(f"Recall            : {metrics['recall'] * 100:.2f}%")
    print(f"F1-score          : {metrics['f1_score'] * 100:.2f}%")
    print(f"ROC-AUC           : {metrics['roc_auc']:.4f}")
    print(f"Confusion Matrix  : {metrics['confusion_matrix']}")


if __name__ == "__main__":
    train()
