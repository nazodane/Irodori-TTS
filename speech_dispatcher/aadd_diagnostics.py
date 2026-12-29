
"""AADD-based audio degradation diagnostics.

This module is intentionally separate from the existing audio quality score.
It reports degradation evidence without changing candidate ranking.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_detector = None


def get_aadd_detector():
    """Load AADD once and reuse the model."""
    global _detector

    if _detector is None:
        try:
            from aadd import Detector
        except ImportError as exc:
            raise RuntimeError(
                "AADD is not installed. Run: "
                'pip install "aadd @ git+https://github.com/gertelrina/aadd"'
            ) from exc

        _detector = Detector("v3")

    return _detector


def _to_json_value(value: Any) -> Any:
    """Convert NumPy/PyTorch scalar values into JSON-compatible values."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, RuntimeError):
            pass

    if isinstance(value, dict):
        return {str(k): _to_json_value(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_to_json_value(v) for v in value]

    return value


def diagnose_audio_aadd(
    audio_path: str | Path,
    *,
    detector=None,
) -> dict[str, Any]:
    """Run AADD on one audio file.

    Returns degradation classes and segment-level labels.
    Does not modify the audio or the existing quality score.
    """
    path = Path(audio_path)

    if not path.is_file():
        return {
            "available": False,
            "error": f"Audio file not found: {path}",
        }

    try:
        model = detector or get_aadd_detector()
        result = model.predict_file(str(path))

        detected = _to_json_value(result.detected)
        segment_labels = _to_json_value(result.segment_labels())

        frame_probs = result.frame_probs
        frame_count = int(frame_probs.shape[0])
        class_count = int(frame_probs.shape[1])

        return {
            "available": True,
            "model": "AADD-v3",
            "audio_file": str(path),
            "detected": detected,
            "degradation_count": int(result.degradation_count),
            "degraded_fraction": float(result.degraded_fraction),
            "segment_labels": segment_labels,
            "frame_resolution_ms": 20,
            "frame_count": frame_count,
            "class_count": class_count,
        }

    except Exception as exc:
        logger.exception("AADD analysis failed for %s", path)
        return {
            "available": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def save_aadd_report(
    report: dict[str, Any],
    output_path: str | Path,
) -> None:
    """Save an AADD diagnostic report as JSON."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as f:
        json.dump(
            _to_json_value(report),
            f,
            ensure_ascii=False,
            indent=2,
        )

