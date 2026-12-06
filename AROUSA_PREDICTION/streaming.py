"""Baseline persistence and causal context-window preparation for the live demo."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .load_signals import (
    CONTEXT_SAMPLES,
    RestingBaseline,
    STRIDE_SECONDS,
    _load_recording,
    _signal_names,
    _video_windows,
    calculate_resting_baseline,
    preprocess_continuous_signals,
)

BASELINE_FORMAT_VERSION = 2


@dataclass(frozen=True)
class VideoTrial:
    """One marker-bounded trial and its normalized model windows."""

    order: int
    start_marker: int
    end_marker: int
    start_seconds: float
    end_seconds: float
    windows: np.ndarray


def save_baseline(path: str | Path, baseline: RestingBaseline) -> Path:
    """Persist baseline statistics as readable JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "preprocessing_version": BASELINE_FORMAT_VERSION,
        "sampling_rate_hz": baseline.sampling_rate,
        "signal_names": list(baseline.signal_names),
        "mean": baseline.mean.tolist(),
        "std": baseline.std.tolist(),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_baseline(path: str | Path) -> RestingBaseline:
    """Load and validate persisted baseline statistics."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("preprocessing_version") != BASELINE_FORMAT_VERSION:
        raise ValueError(
            f"Baseline file uses an incompatible preprocessing method: {path}. "
            "Recalculate it from the eyes-closed recording."
        )
    try:
        sampling_rate = float(payload["sampling_rate_hz"])
        signal_names = tuple(payload["signal_names"])
        mean = np.asarray(payload["mean"], dtype=np.float64)
        std = np.asarray(payload["std"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid resting baseline file: {path}") from error
    if (
        not np.isfinite(sampling_rate)
        or sampling_rate <= 0
        or len(signal_names) != 3
        or mean.shape != (3,)
        or std.shape != (3,)
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError(f"Invalid resting baseline values in: {path}")
    return RestingBaseline(
        sampling_rate=sampling_rate,
        signal_names=signal_names,
        mean=mean,
        std=std,
    )


def prepare_video_trials(
    video_path: str | Path, baseline: RestingBaseline
) -> list[VideoTrial]:
    """Prepare marker-paired trials using the same timing and normalization as training."""
    sampling_rate, signals, channels, events = _load_recording(video_path)
    signal_names = _signal_names(channels)
    if tuple(signal_names) != baseline.signal_names:
        raise ValueError(
            "Video channel names do not match the saved resting baseline."
        )
    if not np.isclose(sampling_rate, baseline.sampling_rate):
        raise ValueError(
            "Video and resting recordings have different sampling rates."
        )
    if len(events) % 2:
        raise ValueError("The video recording has an unmatched marker event.")

    raw_values = signals[signal_names].to_numpy(dtype=np.float64).T
    filtered_values = preprocess_continuous_signals(raw_values, sampling_rate)
    duration_seconds = len(signals) / sampling_rate
    trials = []
    for order, index in enumerate(range(0, len(events), 2)):
        start_seconds, start_marker = events[index]
        marker_end_seconds, end_marker = events[index + 1]
        if marker_end_seconds <= start_seconds:
            raise ValueError(
                f"Marker {end_marker} at {marker_end_seconds:.3f}s does not follow "
                f"marker {start_marker} at {start_seconds:.3f}s."
            )
        adjusted_start = max(0.0, start_seconds)
        adjusted_end = min(duration_seconds, marker_end_seconds)
        if adjusted_end - adjusted_start < STRIDE_SECONDS:
            continue
        windows = _video_windows(
            filtered_values,
            adjusted_start,
            adjusted_end,
            sampling_rate,
            baseline.mean,
            baseline.std,
        )
        if windows.shape[1:] != (3, CONTEXT_SAMPLES):
            raise ValueError("Prepared model windows have an unexpected shape.")
        if len(windows):
            trials.append(
                VideoTrial(
                    order=order,
                    start_marker=start_marker,
                    end_marker=end_marker,
                    start_seconds=adjusted_start,
                    end_seconds=adjusted_end,
                    windows=windows,
                )
            )
    return trials


__all__ = [
    "RestingBaseline",
    "VideoTrial",
    "calculate_resting_baseline",
    "load_baseline",
    "prepare_video_trials",
    "save_baseline",
]
