"""Flask web application for the Visual Defect Detection System."""

import json
import uuid
from pathlib import Path
from typing import Dict, Tuple

import torch
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from src.config import (
    EVAL_METRICS_PATH,
    IMAGE_SIZE,
    MAX_UPLOAD_BYTES,
    MODEL_CONFIG_PATH,
    MODEL_PATH,
    PLOTS_DIR,
    THRESHOLD_PATH,
    UPLOADS_DIR,
)
from src.history import load_inspection_stats, record_inspection
from src.model import (
    compute_anomaly_maps,
    compute_margin_confidence,
    load_model_and_config,
    save_anomaly_visuals,
)
from src.preprocessing import is_allowed_filename, preprocess_image

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOADS_DIR)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Load trained model, threshold, and calibration config once at application startup
DEVICE = torch.device("cpu")
MODEL, THRESHOLD, MODEL_CONFIG = load_model_and_config(
    model_path=MODEL_PATH,
    threshold_path=THRESHOLD_PATH,
    config_path=MODEL_CONFIG_PATH,
    device=DEVICE,
)
VAL_SCORE_STD = float(MODEL_CONFIG.get("val_score_std", 0.05))


def _load_evaluation_metrics() -> Dict:
    if EVAL_METRICS_PATH.exists():
        with open(EVAL_METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _cleanup_old_uploads(keep_latest: int = 90) -> None:
    """Keep the uploads directory bounded without breaking recent inspection images."""
    files = sorted(
        (p for p in UPLOADS_DIR.iterdir() if p.is_file() and p.name != ".gitkeep"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_file in files[keep_latest:]:
        try:
            old_file.unlink()
        except OSError:
            pass


def _run_inspection(file_storage) -> Tuple[Dict, int]:
    """Validate uploaded image, run Autoencoder inference, save visuals, and record history."""
    if not file_storage or not file_storage.filename:
        return {"error": "No image file selected. Please choose a JPG, JPEG, or PNG image."}, 400

    original_name = file_storage.filename
    if not is_allowed_filename(original_name):
        return {"error": "Unsupported file format. Only PNG, JPG, and JPEG images are allowed."}, 400

    safe_name = secure_filename(original_name) or "upload.png"
    uid = uuid.uuid4().hex[:10]
    upload_filename = f"{uid}_{safe_name}"
    upload_path = UPLOADS_DIR / upload_filename
    recon_filename = f"{uid}_recon.png"
    heatmap_filename = f"{uid}_heatmap.png"

    try:
        file_storage.save(str(upload_path))
        if upload_path.stat().st_size == 0:
            upload_path.unlink(missing_ok=True)
            return {"error": "Uploaded file is empty."}, 400

        tensor = preprocess_image(upload_path, add_batch_dim=True).to(DEVICE)
        with torch.no_grad():
            reconstructed = MODEL(tensor)
            score_t, mse_t, smooth_map = compute_anomaly_maps(tensor, reconstructed)
            score = float(score_t.item())
            mse_score = float(mse_t.item())

        save_anomaly_visuals(
            tensor,
            reconstructed,
            smooth_map,
            THRESHOLD,
            UPLOADS_DIR / recon_filename,
            UPLOADS_DIR / heatmap_filename,
        )
    except ValueError:
        upload_path.unlink(missing_ok=True)
        return {"error": "The uploaded file could not be decoded as a valid image."}, 400
    except Exception:
        upload_path.unlink(missing_ok=True)
        return {"error": "Unexpected error while processing the image."}, 500

    label = "DEFECTED" if score > THRESHOLD else "NORMAL"
    confidence = compute_margin_confidence(score, THRESHOLD, VAL_SCORE_STD)

    stats = record_inspection(
        filename=upload_filename,
        original_name=original_name,
        label=label,
        score=score,
        mse_score=mse_score,
        threshold=THRESHOLD,
        confidence=confidence,
    )
    _cleanup_old_uploads()

    return {
        "result": label,
        "is_defected": label == "DEFECTED",
        "score": round(score, 6),
        "mse_score": round(mse_score, 6),
        "threshold": round(THRESHOLD, 6),
        "confidence": confidence,
        "val_score_mean": MODEL_CONFIG.get("val_score_mean"),
        "val_score_std": MODEL_CONFIG.get("val_score_std"),
        "filename": upload_filename,
        "original_name": original_name,
        "image_url": f"/uploads/{upload_filename}",
        "recon_url": f"/uploads/{recon_filename}",
        "heatmap_url": f"/uploads/{heatmap_filename}",
        "stats": stats,
    }, 200


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    max_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
    return jsonify({"error": f"File exceeds the {max_mb} MB upload limit."}), 413


@app.route("/")
def home():
    metrics = _load_evaluation_metrics()
    stats = load_inspection_stats()
    model_status = {
        "status": "Active & Ready",
        "architecture": MODEL_CONFIG.get("architecture", "BottleAutoencoder"),
        "device": str(DEVICE).upper(),
        "input_size": f"{IMAGE_SIZE[0]} x {IMAGE_SIZE[1]} RGB",
        "threshold": round(THRESHOLD, 6),
        "threshold_method": MODEL_CONFIG.get("threshold_method", "95th percentile (val)"),
        "latent_channels": MODEL_CONFIG.get("latent_channels", 16),
    }
    return render_template(
        "index.html",
        metrics=metrics,
        stats=stats,
        model_status=model_status,
        model_config=MODEL_CONFIG,
    )


@app.route("/api/inspect", methods=["POST"])
def api_inspect():
    if "image" not in request.files:
        return jsonify({"error": "No image field included in request."}), 400
    payload, status_code = _run_inspection(request.files["image"])
    return jsonify(payload), status_code


@app.route("/analyze", methods=["POST"])
def analyze():
    """Progressive HTML fallback endpoint for form submissions."""
    if "image" not in request.files:
        return render_template(
            "index.html",
            metrics=_load_evaluation_metrics(),
            stats=load_inspection_stats(),
            model_status={"status": "Active & Ready", "threshold": round(THRESHOLD, 6)},
            model_config=MODEL_CONFIG,
            error_message="No image uploaded.",
        ), 400
    payload, status_code = _run_inspection(request.files["image"])
    if status_code != 200:
        return render_template(
            "index.html",
            metrics=_load_evaluation_metrics(),
            stats=load_inspection_stats(),
            model_status={"status": "Active & Ready", "threshold": round(THRESHOLD, 6)},
            model_config=MODEL_CONFIG,
            error_message=payload.get("error", "Upload failed."),
        ), status_code

    return render_template(
        "index.html",
        metrics=_load_evaluation_metrics(),
        stats=payload["stats"],
        model_status={
            "status": "Active & Ready",
            "architecture": MODEL_CONFIG.get("architecture", "BottleAutoencoder"),
            "device": str(DEVICE).upper(),
            "input_size": f"{IMAGE_SIZE[0]} x {IMAGE_SIZE[1]} RGB",
            "threshold": round(THRESHOLD, 6),
        },
        model_config=MODEL_CONFIG,
        initial_result=payload,
    )


@app.route("/api/stats", methods=["GET"])
def api_stats():
    return jsonify(load_inspection_stats())


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    return jsonify({
        "evaluation": _load_evaluation_metrics(),
        "config": MODEL_CONFIG,
    })


@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify({
        "status": "ok",
        "model_loaded": MODEL is not None,
        "threshold": round(THRESHOLD, 6),
        "device": str(DEVICE),
    })


@app.route("/uploads/<path:filename>")
def uploaded_file(filename: str):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
