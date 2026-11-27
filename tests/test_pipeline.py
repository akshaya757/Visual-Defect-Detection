"""End-to-end automated verification suite for the Visual Defect Detection System."""

import io
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from app import app
from src.config import EVAL_METRICS_PATH, MODEL_PATH, TEST_DIR, THRESHOLD_PATH
from src.model import compute_anomaly_maps, load_model_and_config
from src.preprocessing import preprocess_image


def run_tests() -> None:
    print("1. Checking model artifacts...")
    assert MODEL_PATH.exists(), f"Missing model checkpoint: {MODEL_PATH}"
    assert THRESHOLD_PATH.exists(), f"Missing threshold file: {THRESHOLD_PATH}"
    assert EVAL_METRICS_PATH.exists(), f"Missing evaluation metrics: {EVAL_METRICS_PATH}"

    print("2. Checking model loading and preprocessing...")
    model, threshold, config = load_model_and_config()
    good_sample = TEST_DIR / "good" / "000.png"
    defect_sample = TEST_DIR / "broken_large" / "000.png"

    t_good = preprocess_image(good_sample, add_batch_dim=True)
    assert t_good.shape == (1, 3, 128, 128), f"Unexpected shape: {t_good.shape}"
    assert 0.0 <= float(t_good.min()) <= float(t_good.max()) <= 1.0

    with torch.no_grad():
        rec_good = model(t_good)
        score_good, _, _ = compute_anomaly_maps(t_good, rec_good)
        t_def = preprocess_image(defect_sample, add_batch_dim=True)
        rec_def = model(t_def)
        score_def, _, _ = compute_anomaly_maps(t_def, rec_def)

    assert rec_good.shape == (1, 3, 128, 128)
    print(
        f"   Sample scores -> good/000: {score_good.item():.4f}, "
        f"broken_large/000: {score_def.item():.4f}, threshold: {threshold:.4f}"
    )
    assert score_def.item() > score_good.item(), "Defective sample should score higher than normal sample"

    print("3. Checking Flask routes and API responses...")
    client = app.test_client()

    resp = client.get("/")
    assert resp.status_code == 200, f"GET / failed: {resp.status_code}"
    assert b"Visual Defect Detection System" in resp.data

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["model_loaded"] is True

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    metrics_json = metrics_resp.get_json()
    assert metrics_json["evaluation"]["total_test_images"] == 83

    print("4. Testing normal image upload...")
    with open(good_sample, "rb") as f:
        r_good = client.post(
            "/api/inspect",
            data={"image": (f, "normal_test.png")},
            content_type="multipart/form-data",
        )
    assert r_good.status_code == 200, r_good.get_data(as_text=True)
    d_good = r_good.get_json()
    assert d_good["result"] == "NORMAL", f"Expected NORMAL, got {d_good}"
    assert d_good["confidence"] >= 50.0

    print("5. Testing defective image upload...")
    with open(defect_sample, "rb") as f:
        r_def = client.post(
            "/api/inspect",
            data={"image": (f, "defect_test.png")},
            content_type="multipart/form-data",
        )
    assert r_def.status_code == 200, r_def.get_data(as_text=True)
    d_def = r_def.get_json()
    assert d_def["result"] == "DEFECTED", f"Expected DEFECTED, got {d_def}"

    print("6. Testing invalid image upload handling...")
    r_bad_ext = client.post(
        "/api/inspect",
        data={"image": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert r_bad_ext.status_code == 400

    r_corrupt = client.post(
        "/api/inspect",
        data={"image": (io.BytesIO(b"not_a_real_png"), "fake.png")},
        content_type="multipart/form-data",
    )
    assert r_corrupt.status_code == 400

    r_empty = client.post("/api/inspect", data={}, content_type="multipart/form-data")
    assert r_empty.status_code == 400

    print("7. Checking generated evaluation plots...")
    for plot_name in [
        "training_loss.png",
        "confusion_matrix.png",
        "score_distribution.png",
        "roc_curve.png",
    ]:
        plot_path = PROJECT_ROOT / "static" / "plots" / plot_name
        assert plot_path.exists() and plot_path.stat().st_size > 0, f"Missing plot: {plot_path}"

    print("\nALL END-TO-END CHECKS PASSED!")


if __name__ == "__main__":
    run_tests()
