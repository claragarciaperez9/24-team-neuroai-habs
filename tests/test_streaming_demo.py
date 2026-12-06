import numpy as np
import pandas as pd
import pytest
import torch

from AROUSA_PREDICTION.load_signals import (
    CONTEXT_SAMPLES,
    RestingBaseline,
    _video_windows,
    preprocess_continuous_signals,
)
from AROUSA_PREDICTION.model import RealTimeArousalNet, predict_video, predict_window
from AROUSA_PREDICTION.streaming import (
    load_baseline,
    prepare_video_trials,
    save_baseline,
)


def test_incremental_predictions_match_cumulative_video_prediction():
    torch.manual_seed(7)
    model = RealTimeArousalNet().eval()
    windows = np.random.default_rng(7).normal(size=(3, 3, 500)).astype(np.float32)

    hidden_state = None
    for end in range(1, len(windows) + 1):
        _, probabilities, hidden_state = predict_window(
            model, windows[end - 1], hidden_state
        )
        _, cumulative_probabilities = predict_video(model, windows[:end])
        torch.testing.assert_close(probabilities, cumulative_probabilities)


def test_saved_baseline_round_trips(tmp_path):
    baseline = RestingBaseline(
        sampling_rate=1000.0,
        signal_names=("ECG", "Resp", "GSR"),
        mean=np.array([1.0, 2.0, 3.0]),
        std=np.array([0.1, 0.2, 0.3]),
    )
    path = save_baseline(tmp_path / "nested" / "baseline.json", baseline)

    restored = load_baseline(path)

    assert restored.sampling_rate == baseline.sampling_rate
    assert restored.signal_names == baseline.signal_names
    np.testing.assert_array_equal(restored.mean, baseline.mean)
    np.testing.assert_array_equal(restored.std, baseline.std)


def test_saved_baseline_rejects_old_preprocessing(tmp_path):
    path = tmp_path / "old-baseline.json"
    path.write_text(
        '{"sampling_rate_hz": 250, "signal_names": ["ECG", "Resp", "GSR"], '
        '"mean": [0, 0, 0], "std": [1, 1, 1]}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Recalculate"):
        load_baseline(path)


def test_video_trials_use_filtered_six_second_context_windows(monkeypatch):
    sampling_rate = 250.0
    sample_count = 10 * int(sampling_rate)
    time_axis = np.arange(sample_count) / sampling_rate
    raw_values = np.stack(
        (
            np.sin(2 * np.pi * 2 * time_axis) + time_axis,
            np.sin(2 * np.pi * 0.25 * time_axis),
            np.sin(2 * np.pi * 0.1 * time_axis) + 0.1 * time_axis,
        )
    )
    signals = pd.DataFrame(
        {
            "time_s": time_axis,
            "ECG": raw_values[0],
            "Resp": raw_values[1],
            "GSR": raw_values[2],
        }
    )
    channels = pd.DataFrame(
        {
            "bdf_label": ["ECG", "Resp", "GSR"],
            "modality": ["ECG", "RESPIRATION", "GSR"],
            "mne_type": ["ecg", "resp", "misc"],
        }
    )
    events = [(0.0, 100), (8.0, 101)]
    monkeypatch.setattr(
        "AROUSA_PREDICTION.streaming._load_recording",
        lambda _: (sampling_rate, signals, channels, events),
    )
    baseline = RestingBaseline(
        sampling_rate=sampling_rate,
        signal_names=("ECG", "Resp", "GSR"),
        mean=np.zeros(3),
        std=np.ones(3),
    )

    trials = prepare_video_trials("unused.bdf", baseline)

    filtered_values = preprocess_continuous_signals(raw_values, sampling_rate)
    expected = _video_windows(
        filtered_values, 0.0, 8.0, sampling_rate, baseline.mean, baseline.std
    )
    raw_windows = _video_windows(
        raw_values, 0.0, 8.0, sampling_rate, baseline.mean, baseline.std
    )
    assert len(trials) == 1
    assert trials[0].windows.shape == (4, 3, CONTEXT_SAMPLES)
    np.testing.assert_allclose(trials[0].windows, expected)
    assert not np.allclose(trials[0].windows, raw_windows)
