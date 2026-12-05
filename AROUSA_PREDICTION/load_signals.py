"""Load labeled ECG, respiration, and GSR video sequences from the HABS data."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from fractions import Fraction
import logging
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from .bdf_loader import load_bdf

LOGGER = logging.getLogger(__name__)
TARGET_FS = 250
WINDOW_SECONDS = 2
WINDOW_SAMPLES = TARGET_FS * WINDOW_SECONDS
CLASS_NAMES = ("Low", "Medium", "High")
RECORDING_PATTERN = re.compile(
    r"(?P<participant>P\d+)_day-(?P<day>\d+)_task-"
    r"(?P<task>emotion-video|resting-state)_multimodal\.bdf$"
)


@dataclass(frozen=True)
class VideoSequence:
    """One labeled video and its (time, ECG/respiration/GSR, samples) windows."""

    signals: np.ndarray
    participant_id: str
    day: int
    order: int
    start_marker: int
    end_marker: int
    rating_arousal: float
    label: int
    split: str


@dataclass(frozen=True)
class RestingBaseline:
    """Per-channel resting-state statistics used to normalize model inputs."""

    sampling_rate: float
    signal_names: tuple[str, str, str]
    mean: np.ndarray
    std: np.ndarray


def _arousal_class(value: object) -> tuple[float, int] | None:
    rating = pd.to_numeric(value, errors="coerce")
    if pd.isna(rating):
        return None

    rating = float(rating)
    if not 1 <= rating <= 9:
        raise ValueError(f"Arousal rating must be in [1, 9], got {rating}.")
    if rating <= 3:
        return rating, 0
    if rating <= 7:
        return rating, 1
    return rating, 2


def _marker_code(value: object) -> int | None:
    marker = pd.to_numeric(value, errors="coerce")
    if pd.isna(marker):
        return None
    numeric = float(marker)
    if not numeric.is_integer():
        return None
    return int(numeric)


def _recordings(data_dir: Path) -> dict[tuple[str, int, str], Path]:
    recordings: dict[tuple[str, int, str], Path] = {}
    base = data_dir / "PREPROCESSED"
    if not base.is_dir():
        return recordings
    for path in sorted(base.glob("P*/P*_day-*_task-*_multimodal.bdf")):
        match = RECORDING_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        key = (
            match.group("participant"),
            int(match.group("day")),
            match.group("task"),
        )
        recordings[key] = path
    return recordings


def _signal_names(channels: pd.DataFrame) -> list[str]:
    modality = channels["modality"].fillna("").astype(str).str.strip().str.casefold()
    mne_type = channels["mne_type"].fillna("").astype(str).str.strip().str.casefold()
    selected = {
        "ECG": channels.loc[mne_type.eq("ecg"), "bdf_label"].tolist(),
        "Resp": channels.loc[
            mne_type.eq("resp") | modality.eq("respiration"), "bdf_label"
        ].tolist(),
        "GSR": channels.loc[modality.eq("gsr"), "bdf_label"].tolist(),
    }
    for name, candidates in selected.items():
        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one {name} channel; found {candidates}."
            )
    return [selected["ECG"][0], selected["Resp"][0], selected["GSR"][0]]


def _annotation_events(raw) -> list[tuple[float, int]]:
    events: list[tuple[float, int]] = []
    for onset, description in zip(
        raw.annotations.onset, raw.annotations.description, strict=True
    ):
        marker = _marker_code(description)
        if marker is not None:
            events.append((float(onset - raw.first_time), marker))
    if not events:
        raise ValueError("No numeric marker annotations found in the BDF.")
    return events


def _load_recording(path: Path) -> tuple[float, pd.DataFrame, pd.DataFrame, list[tuple[float, int]]]:
    raw, signals, channels = load_bdf(path)
    try:
        sampling_rate = float(raw.info["sfreq"])
        events = _annotation_events(raw)
    finally:
        raw.close()
    return sampling_rate, signals, channels, events


def calculate_resting_baseline(path: str | Path) -> RestingBaseline:
    """Calculate the training-compatible baseline from an eyes-closed recording."""
    sampling_rate, signals, channels, events = _load_recording(path)
    signal_names = _signal_names(channels)
    starts = [time_s for time_s, code in events if code == 10004]
    ends = [time_s for time_s, code in events if code == 10005]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError(
            "Expected exactly one resting-state start marker 10004 and end marker 10005."
        )
    if ends[0] <= starts[0]:
        raise ValueError("Resting-state marker 10005 must follow marker 10004.")

    baseline = signals.loc[
        signals["time_s"].ge(starts[0]) & signals["time_s"].lt(ends[0]),
        signal_names,
    ].to_numpy(dtype=np.float64).T
    if baseline.shape[1] == 0:
        raise ValueError("No resting-state samples fall between markers 10004 and 10005.")

    if baseline.shape[1] > int(10 * sampling_rate):
        baseline = baseline[:, int(5 * sampling_rate) :]
    mean = baseline.mean(axis=1)
    std = baseline.std(axis=1) + 1e-6
    return RestingBaseline(
        sampling_rate=sampling_rate,
        signal_names=tuple(signal_names),
        mean=mean,
        std=std,
    )


def _resting_baseline(path: Path) -> tuple[float, np.ndarray, np.ndarray]:
    baseline = calculate_resting_baseline(path)
    return baseline.sampling_rate, baseline.mean, baseline.std


def _labeled_video_events(
    events: list[tuple[float, int]],
    participant_labels: pd.DataFrame,
    participant_id: str,
    day: int,
    recording_duration_s: float,
) -> list[tuple[int, int, int, float, float, int, float]]:
    labels_by_markers: dict[tuple[int, int], deque[tuple[float, int]]] = defaultdict(deque)
    missing_ratings = 0
    invalid_markers = 0
    for row in participant_labels.itertuples(index=False):
        start_marker = _marker_code(row.start_marker)
        end_marker = _marker_code(row.end_marker)
        classified = _arousal_class(row.rating_arousal)
        if classified is None:
            missing_ratings += 1
            continue
        if start_marker is None or end_marker is None:
            invalid_markers += 1
            continue
        rating, label = classified
        labels_by_markers[(start_marker, end_marker)].append((rating, label))

    if missing_ratings:
        LOGGER.info(
            "%s day %d: excluding %d trials without an arousal rating.",
            participant_id,
            day,
            missing_ratings,
        )
    if invalid_markers:
        LOGGER.warning(
            "%s day %d: excluding %d trials with invalid marker codes.",
            participant_id,
            day,
            invalid_markers,
        )

    if len(events) % 2:
        raise ValueError("The emotion-video recording has an unmatched marker event.")

    intervals: list[tuple[int, int, int, float, float, int, float]] = []
    for pair_order, index in enumerate(range(0, len(events), 2)):
        start_s, start_marker = events[index]
        end_s, end_marker = events[index + 1]
        if end_s <= start_s:
            raise ValueError(
                f"Marker {end_marker} at {end_s:.3f}s does not follow "
                f"marker {start_marker} at {start_s:.3f}s."
            )
        matching_labels = labels_by_markers.get((start_marker, end_marker))
        if not matching_labels:
            continue

        rating, label = matching_labels.popleft()
        adjusted_start = start_s if pair_order == 0 else max(0.0, start_s - 1.0)
        adjusted_end = min(recording_duration_s, end_s + 5.0)
        if adjusted_end - adjusted_start < WINDOW_SECONDS:
            LOGGER.warning(
                "%s day %d marker pair %d/%d is shorter than one model window; skipping.",
                participant_id,
                day,
                start_marker,
                end_marker,
            )
            continue
        intervals.append(
            (
                pair_order,
                start_marker,
                end_marker,
                adjusted_start,
                adjusted_end,
                label,
                rating,
            )
        )

    unmatched = [key for key, rows in labels_by_markers.items() if rows]
    if unmatched:
        unmatched_count = sum(len(labels_by_markers[key]) for key in unmatched)
        LOGGER.warning(
            "%s day %d: excluding %d labeled trial(s) whose marker pairs are "
            "absent from the recording: %s.",
            participant_id,
            day,
            unmatched_count,
            unmatched,
        )
    for previous, current in zip(intervals, intervals[1:]):
        if current[2] < previous[3]:
            raise ValueError(
                "Adjusted video windows overlap; inspect marker timing before training."
            )
    return intervals


def _video_windows(
    values: np.ndarray,
    start_s: float,
    end_s: float,
    sampling_rate: float,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    start_idx = max(0, min(int(np.ceil(start_s * sampling_rate)), values.shape[1]))
    end_idx = max(start_idx, min(int(np.ceil(end_s * sampling_rate)), values.shape[1]))
    segment = values[:, start_idx:end_idx]
    if segment.shape[1] == 0:
        return np.empty((0, 3, WINDOW_SAMPLES), dtype=np.float32)

    normalized = (segment - mean[:, None]) / std[:, None]
    ratio = Fraction(TARGET_FS / sampling_rate).limit_denominator(1000)
    resampled = resample_poly(normalized, ratio.numerator, ratio.denominator, axis=1)
    window_count = resampled.shape[1] // WINDOW_SAMPLES
    if window_count == 0:
        return np.empty((0, 3, WINDOW_SAMPLES), dtype=np.float32)
    resampled = resampled[:, : window_count * WINDOW_SAMPLES]
    return (
        resampled.reshape(3, window_count, WINDOW_SAMPLES)
        .transpose(1, 0, 2)
        .astype(np.float32, copy=False)
    )


def load_video_sequences(data_dir: Path) -> list[VideoSequence]:
    """Load each labeled video as a normalized sequence of non-overlapping 2s windows."""
    data_dir = Path(data_dir)
    labels_path = data_dir / "labels_train.csv"
    if not labels_path.is_file():
        repository_labels = (
            Path(__file__).resolve().parents[1] / "data" / "labels_train.csv"
        )
        if not repository_labels.is_file():
            raise FileNotFoundError(f"Training labels not found: {labels_path}")
        labels_path = repository_labels
        LOGGER.info("Using repository label table for local sample data: %s", labels_path)
    labels = pd.read_csv(labels_path, na_values=["TESTSUBJECT"])
    required = {
        "participant_id",
        "day",
        "start_marker",
        "end_marker",
        "rating_arousal",
    }
    missing_columns = required.difference(labels.columns)
    if missing_columns:
        raise ValueError(f"labels_train.csv is missing columns: {sorted(missing_columns)}")

    labels["day"] = pd.to_numeric(labels["day"], errors="coerce")
    labels["rating_arousal"] = pd.to_numeric(labels["rating_arousal"], errors="coerce")
    labels = labels.loc[labels["participant_id"].notna()]
    recordings = _recordings(data_dir)
    video_keys = sorted(
        (participant, day)
        for participant, day, task in recordings
        if task == "emotion-video"
    )
    if not video_keys:
        raise FileNotFoundError(
            f"No emotion-video BDFs found under {data_dir / 'PREPROCESSED'}."
        )

    sequences: list[VideoSequence] = []
    for participant_id, day in video_keys:
        emotion_path = recordings[(participant_id, day, "emotion-video")]
        rest_path = recordings.get((participant_id, day, "resting-state"))
        if rest_path is None:
            LOGGER.warning(
                "%s day %d: no matching resting-state BDF; skipping this recording.",
                participant_id,
                day,
            )
            continue

        participant_labels = labels.loc[
            labels["participant_id"].astype(str).eq(participant_id)
            & labels["day"].eq(day)
        ]
        if participant_labels.empty:
            LOGGER.warning(
                "%s day %d: no matching training-label rows; skipping this recording.",
                participant_id,
                day,
            )
            continue

        rest_fs, mean, std = _resting_baseline(rest_path)
        video_fs, signals, channels, events = _load_recording(emotion_path)
        if not np.isclose(rest_fs, video_fs):
            raise ValueError(
                f"{participant_id} day {day}: resting and video sampling rates differ "
                f"({rest_fs:g} vs {video_fs:g} Hz)."
            )
        signal_names = _signal_names(channels)
        recording_duration_s = len(signals) / video_fs
        intervals = _labeled_video_events(
            events,
            participant_labels,
            participant_id,
            day,
            recording_duration_s,
        )
        values = signals[signal_names].to_numpy(dtype=np.float64).T
        group_sequences: list[VideoSequence] = []
        for interval in intervals:
            order, start_marker, end_marker, start_s, end_s, label, rating = interval
            windows = _video_windows(values, start_s, end_s, video_fs, mean, std)
            if len(windows) == 0:
                LOGGER.warning(
                    "%s day %d marker pair %d/%d has no complete 2s window; skipping.",
                    participant_id,
                    day,
                    start_marker,
                    end_marker,
                )
                continue
            group_sequences.append(
                VideoSequence(
                    signals=windows,
                    participant_id=participant_id,
                    day=day,
                    order=order,
                    start_marker=start_marker,
                    end_marker=end_marker,
                    rating_arousal=rating,
                    label=label,
                    split="train",
                )
            )

        if len(group_sequences) > 1:
            train_count = min(
                max(int(0.70 * len(group_sequences)), 1), len(group_sequences) - 1
            )
            group_sequences = [
                replace(sequence, split="train" if index < train_count else "test")
                for index, sequence in enumerate(group_sequences)
            ]
        LOGGER.info(
            "%s day %d: loaded %d video sequence(s) from %s at %.0f Hz.",
            participant_id,
            day,
            len(group_sequences),
            emotion_path.name,
            video_fs,
        )
        sequences.extend(group_sequences)

    train_count = sum(sequence.split == "train" for sequence in sequences)
    test_count = sum(sequence.split == "test" for sequence in sequences)
    if train_count == 0 or test_count == 0:
        raise ValueError(
            "Need at least one training and one held-out video. Each participant/day "
            "with multiple videos is split chronologically 70/30."
        )
    LOGGER.info(
        "Prepared %d videos (%d train, %d test) across %d participant/day recording(s).",
        len(sequences),
        train_count,
        test_count,
        len(video_keys),
    )
    return sequences
