"""CLI evaluation script for the trained BottleAutoencoder on the MVTec Bottle test set."""

import torch

from src.metrics import evaluate_on_test_set, save_evaluation_artifacts
from src.model import load_model_and_config


def main() -> None:
    device = torch.device("cpu")
    model, threshold, config = load_model_and_config(device=device)

    metrics = evaluate_on_test_set(model, threshold, device=device)
    save_evaluation_artifacts(metrics)

    print("\nVisual Defect Detection - Test Evaluation")
    print("=" * 55)
    print(f"Architecture       : {config.get('architecture', 'BottleAutoencoder')}")
    print(f"Calibration method : {config.get('threshold_method', 'Validation percentile')}")
    print(f"Threshold          : {threshold:.6f}")
    print(f"Total test images  : {metrics['total_test_images']}")
    print(f"Accuracy           : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision          : {metrics['precision'] * 100:.2f}%")
    print(f"Recall             : {metrics['recall'] * 100:.2f}%")
    print(f"F1-score           : {metrics['f1_score'] * 100:.2f}%")
    print(f"ROC-AUC            : {metrics['roc_auc']:.4f}")
    print(f"Confusion Matrix   : {metrics['confusion_matrix']}")
    print("\nPer-Category Breakdown:")
    print("-" * 55)
    for cat, stats in metrics["per_category"].items():
        print(
            f"{cat:15s} | n={stats['count']:2d} | "
            f"acc={stats['accuracy']*100:6.2f}% | "
            f"mean={stats['mean_score']:.4f} "
            f"[{stats['min_score']:.4f}, {stats['max_score']:.4f}]"
        )


if __name__ == "__main__":
    main()
