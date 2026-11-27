"""Persistent inspection history storage for live dashboard statistics."""

import json
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Dict, List

from src.config import INSPECTION_HISTORY_PATH, MAX_INSPECTION_HISTORY

_lock = Lock()


def _default_state() -> Dict:
    return {
        "total_inspected": 0,
        "normal_count": 0,
        "defected_count": 0,
        "recent": [],
    }


def load_inspection_stats(path: Path = INSPECTION_HISTORY_PATH) -> Dict:
    """Read cumulative inspection counts and recent inspection records."""
    with _lock:
        if not path.exists():
            return _default_state()
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {
                "total_inspected": int(data.get("total_inspected", 0)),
                "normal_count": int(data.get("normal_count", 0)),
                "defected_count": int(data.get("defected_count", 0)),
                "recent": list(data.get("recent", [])),
            }
        except (OSError, ValueError, TypeError):
            return _default_state()


def record_inspection(
    filename: str,
    original_name: str,
    label: str,
    score: float,
    mse_score: float,
    threshold: float,
    confidence: float,
    path: Path = INSPECTION_HISTORY_PATH,
) -> Dict:
    """Persist a single inspection result and update cumulative dashboard counts."""
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError, TypeError):
                data = _default_state()
        else:
            data = _default_state()

        data["total_inspected"] = int(data.get("total_inspected", 0)) + 1
        if label == "NORMAL":
            data["normal_count"] = int(data.get("normal_count", 0)) + 1
        else:
            data["defected_count"] = int(data.get("defected_count", 0)) + 1

        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filename": filename,
            "original_name": original_name,
            "label": label,
            "score": round(float(score), 6),
            "mse_score": round(float(mse_score), 6),
            "threshold": round(float(threshold), 6),
            "confidence": round(float(confidence), 1),
        }
        recent: List[Dict] = list(data.get("recent", []))
        recent.insert(0, entry)
        data["recent"] = recent[:MAX_INSPECTION_HISTORY]

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return data
