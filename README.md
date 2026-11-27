# Visual Defect Detection System for Manufacturing Quality Control

An end-to-end AI-powered surface inspection system built with **PyTorch**, **OpenCV**, **Scikit-learn**, and **Flask** on the **MVTec Anomaly Detection (Bottle)** dataset.

## Overview

In manufacturing quality control, defective samples are rare and visually diverse. This project trains a **Convolutional Autoencoder (`BottleAutoencoder`)** exclusively on defect-free (`good`) product images to learn normal visual structure. During inspection, defects such as large breakages, small cracks, and surface contamination cannot be accurately reconstructed and produce elevated structural and pixel reconstruction errors.

## Key Features

- **Unified Preprocessing Pipeline (`src/preprocessing.py`)**: Identical BGR-to-RGB conversion, `128x128` area resizing, `[0, 1]` normalization, and `(1, 3, 128, 128)` tensor layout across training, validation, evaluation, CLI prediction, and Flask inference.
- **Improved Convolutional Autoencoder (`src/model.py`)**: 4-stage strided encoder with BatchNorm and LeakyReLU, compact `8x8x16` spatial bottleneck, and bilinear upsampling decoder (eliminating checkerboard artifacts).
- **Structural + Pixel Anomaly Scoring**: Combines Structural Dissimilarity (`1 - SSIM`) and pixel MSE into a `9x9` spatially smoothed anomaly map, localizing defects while suppressing single-pixel edge noise.
- **Leak-Free Threshold Calibration**: Splits `train/good` (209 images) into 167 training and 42 validation images (`seed=42`). Calibrates the anomaly threshold strictly on clean validation scores (`95th percentile = 0.528987`) without touching the test set.
- **Industrial Web Dashboard (`app.py`, `templates/index.html`)**:
  - Live cumulative inspection counters (persisted in `models/inspection_history.json`)
  - Drag-and-drop & browse upload studio with JPG/JPEG/PNG and 10 MB validation
  - Side-by-side **Uploaded Image**, **Autoencoder Reconstruction**, and **Defect Localization Heatmap**
  - Threshold gauge bar and scientifically grounded margin confidence (`|score - threshold| / val_std`)
  - Evaluation dashboard with Confusion Matrix, Per-Category Breakdown, Loss Curve, Score Distribution, and ROC Curve

## Project Structure

```text
Visual-Defect-Detection/
├── app.py                        # Flask web server & REST API
├── train_model.py                # Training, validation calibration & test evaluation
├── evaluate_model.py             # Test set evaluation & Matplotlib chart generation
├── predict.py                    # CLI inference script
├── requirements.txt              # Verified Python dependencies
├── README.md                     # Setup and usage guide
├── src/
│   ├── config.py                 # Paths, constants, and validation limits
│   ├── preprocessing.py          # Unified image validation and preprocessing
│   ├── model.py                  # BottleAutoencoder, SSIM/MSE scoring & heatmaps
│   ├── metrics.py                # Evaluation metrics and dark-navy charts
│   └── history.py                # Persistent inspection count & log storage
├── models/
│   ├── bottle_autoencoder.pth    # Best validation checkpoint
│   ├── threshold.txt             # Calibrated validation threshold
│   ├── model_config.json         # Architecture & validation calibration metadata
│   ├── training_history.json     # Per-epoch train/validation loss
│   ├── evaluation_metrics.json   # Untouched test set evaluation metrics
│   └── inspection_history.json   # Live inspection history
├── static/
│   ├── css/styles.css            # Dark navy & white industrial dashboard styles
│   ├── js/app.js                 # Drag-and-drop upload, preview & live API UI
│   └── plots/                    # Generated training & evaluation charts
├── templates/
│   └── index.html                # Single-page inspection & performance dashboard
├── tests/
│   └── test_pipeline.py          # End-to-end model, Flask & upload tests
├── uploads/                      # Uploaded images and generated heatmaps
├── backup_original/              # Backup of original scripts, models & templates
└── dataset/                      # MVTec Anomaly Detection dataset (untouched)
```

## Setup & Installation

The existing `.venv` already contains all required dependencies. To set up a fresh environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the Project (Command Line & PyCharm)

### 1. Start the Web Application (One Command)
```powershell
.\.venv\Scripts\python.exe app.py
```
Then open **http://127.0.0.1:5000** in your browser.

> **In PyCharm:** Select the `.venv` Python interpreter, right-click `app.py`, and click **Run 'app'**.

### 2. Run End-to-End Verification Tests
```powershell
.\.venv\Scripts\python.exe tests/test_pipeline.py
```

### 3. Evaluate Saved Model & Regenerate Charts
```powershell
.\.venv\Scripts\python.exe evaluate_model.py
```

### 4. Run CLI Prediction on Sample or Custom Images
```powershell
.\.venv\Scripts\python.exe predict.py
.\.venv\Scripts\python.exe predict.py path\to\bottle_image.png
```

### 5. Retrain Model from Scratch
```powershell
.\.venv\Scripts\python.exe train_model.py
```

## Evaluation Results (Untouched MVTec Bottle Test Set, n=83)

| Metric | Previous Baseline | Improved System |
| --- | --- | --- |
| **Accuracy** | 69.88% | **91.57%** |
| **Precision** | 75.00% | **95.16%** |
| **Recall** | 90.48% | **93.65%** |
| **F1-Score** | 82.01% | **94.40%** |
| **ROC-AUC** | — | **0.9698** |
| **Confusion Matrix** | `[[1, 19], [6, 57]]` | **`[[17, 3], [4, 59]]`** |

### Per-Category Performance (`threshold = 0.528987`)
- **`good` (n=20)**: 85.0% accuracy (17/20 normal)
- **`broken_large` (n=20)**: 100.0% accuracy (20/20 defected)
- **`broken_small` (n=22)**: 95.45% accuracy (21/22 defected)
- **`contamination` (n=21)**: 85.71% accuracy (18/21 defected)

### Known Limitations
- Images are resized to `128x128` for fast CPU inference; extremely faint or sub-millimeter contamination spots can be smoothed out at this resolution (accounting for 3 of the 4 false negatives in `contamination`).
- Setting the threshold strictly from the 95th percentile of 42 clean validation images targets ~5% normal false alarms (`3/20` normal test images fell slightly above `0.528987`).
