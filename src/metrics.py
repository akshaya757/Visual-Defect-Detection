"""Model evaluation on the test dataset and Matplotlib visualization generation."""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

from src.config import (
    EVAL_METRICS_PATH,
    PLOTS_DIR,
    TEST_CATEGORIES,
    TEST_DIR,
    TRAINING_HISTORY_PATH,
)
from src.model import BottleAutoencoder, compute_anomaly_maps
from src.preprocessing import preprocess_image


def evaluate_on_test_set(
    model: BottleAutoencoder,
    threshold: float,
    test_dir: Path = TEST_DIR,
    device: torch.device = torch.device("cpu"),
) -> Dict:
    """Evaluate the trained model on the untouched MVTec Bottle test split."""
    model.eval()
    true_labels: List[int] = []
    pred_labels: List[int] = []
    scores: List[float] = []
    mse_scores: List[float] = []
    categories_list: List[str] = []
    per_category: Dict[str, Dict] = {}

    for category in TEST_CATEGORIES:
        cat_dir = test_dir / category
        image_paths = sorted(cat_dir.glob("*.png"))
        cat_scores: List[float] = []
        cat_preds: List[int] = []
        cat_true = 0 if category == "good" else 1

        for img_path in image_paths:
            tensor = preprocess_image(img_path, add_batch_dim=True).to(device)
            with torch.no_grad():
                recon = model(tensor)
                score_t, mse_t, _ = compute_anomaly_maps(tensor, recon)
                score = float(score_t.item())
                mse_val = float(mse_t.item())

            pred = 1 if score > threshold else 0
            true_labels.append(cat_true)
            pred_labels.append(pred)
            scores.append(score)
            mse_scores.append(mse_val)
            categories_list.append(category)

            cat_scores.append(score)
            cat_preds.append(pred)

        correct = sum(1 for p in cat_preds if p == cat_true)
        per_category[category] = {
            "count": len(image_paths),
            "true_class": "NORMAL" if cat_true == 0 else "DEFECTED",
            "correct": correct,
            "accuracy": round(correct / max(len(image_paths), 1), 4),
            "mean_score": round(float(np.mean(cat_scores)), 6),
            "min_score": round(float(np.min(cat_scores)), 6),
            "max_score": round(float(np.max(cat_scores)), 6),
        }

    accuracy = float(accuracy_score(true_labels, pred_labels))
    precision = float(precision_score(true_labels, pred_labels, zero_division=0))
    recall = float(recall_score(true_labels, pred_labels, zero_division=0))
    f1 = float(f1_score(true_labels, pred_labels, zero_division=0))
    cm = confusion_matrix(true_labels, pred_labels, labels=[0, 1])

    fpr, tpr, _ = roc_curve(true_labels, scores)
    roc_auc = float(auc(fpr, tpr))

    metrics = {
        "total_test_images": len(true_labels),
        "threshold": round(float(threshold), 6),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm.tolist(),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
        "per_category": per_category,
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
        "scores_by_category": {
            cat: [
                round(s, 6)
                for s, c in zip(scores, categories_list)
                if c == cat
            ]
            for cat in TEST_CATEGORIES
        },
    }
    return metrics


def save_evaluation_artifacts(
    metrics: Dict,
    history_path: Path = TRAINING_HISTORY_PATH,
    metrics_path: Path = EVAL_METRICS_PATH,
    plots_dir: Path = PLOTS_DIR,
) -> None:
    """Persist evaluation metrics JSON and render charts for the UI dashboard."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plt.rcParams.update({
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#f8fafc",
        "grid.color": "#334155",
        "font.size": 10,
    })

    # 1. Training & Validation Loss Curve
    if history_path.exists():
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        epochs = list(range(1, len(history["train_loss"]) + 1))
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
        ax.plot(epochs, history["train_loss"], label="Train Loss", color="#38bdf8", linewidth=2.2)
        ax.plot(epochs, history["val_loss"], label="Validation Loss", color="#f59e0b", linewidth=2.2)
        ax.set_title("Training vs Validation Reconstruction Loss", pad=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Combined Loss (MSE + L1 + DSSIM)")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")
        fig.tight_layout()
        fig.savefig(plots_dir / "training_loss.png", dpi=140)
        plt.close(fig)

    # 2. Confusion Matrix
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=140)
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: NORMAL", "Pred: DEFECTED"])
    ax.set_yticklabels(["Actual: NORMAL", "Actual: DEFECTED"])
    ax.set_title("Test Set Confusion Matrix (n=83)", pad=12, fontweight="bold")
    thresh_color = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "#0f172a" if cm[i, j] > thresh_color else "#f8fafc"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=16, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(plots_dir / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    # 3. Anomaly Score Distribution by Category
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
    cat_labels = ["Normal\n(good)", "Broken\nLarge", "Broken\nSmall", "Contam-\nination"]
    cat_colors = ["#22c55e", "#ef4444", "#f97316", "#eab308"]
    scores_list = [metrics["scores_by_category"][c] for c in TEST_CATEGORIES]
    bp = ax.boxplot(scores_list, tick_labels=cat_labels, patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], cat_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
        patch.set_edgecolor("#e2e8f0")
    for element in ["whiskers", "caps", "medians"]:
        for item in bp[element]:
            item.set_color("#e2e8f0")
    ax.axhline(
        metrics["threshold"],
        color="#38bdf8",
        linestyle="--",
        linewidth=2.0,
        label=f"Val Threshold ({metrics['threshold']:.4f})",
    )
    ax.set_title("Test Anomaly Score Distribution by Category", pad=12, fontweight="bold")
    ax.set_ylabel("Smoothed Anomaly Score")
    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")
    fig.tight_layout()
    fig.savefig(plots_dir / "score_distribution.png", dpi=140)
    plt.close(fig)

    # 4. ROC Curve
    fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=140)
    fpr = metrics["roc_curve"]["fpr"]
    tpr = metrics["roc_curve"]["tpr"]
    ax.plot(fpr, tpr, color="#38bdf8", linewidth=2.4, label=f"ROC Curve (AUC = {metrics['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.4, label="Random Baseline")
    ax.set_title("Receiver Operating Characteristic (ROC)", pad=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155")
    fig.tight_layout()
    fig.savefig(plots_dir / "roc_curve.png", dpi=140)
    plt.close(fig)
