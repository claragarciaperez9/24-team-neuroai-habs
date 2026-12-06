import logging

import numpy as np
import pandas as pd
import pytest

from AROUSA_PREDICTION.load_signals import (
    CONTEXT_SAMPLES,
    TARGET_FS,
    VideoSequence,
    _subject_level_split,
    _labeled_video_events,
    _recordings,
    _video_windows,
)


def _video(participant_id, day, order):
    return VideoSequence(
        signals=np.empty((1, 3, 2500), dtype=np.float32),
        participant_id=participant_id,
        day=day,
        order=order,
        start_marker=order * 2,
        end_marker=order * 2 + 1,
        rating_arousal=5.0,
        label=1,
        split="train",
    )


def test_video_windows_left_pad_to_ten_second_context():
    values = np.ones((3, 8 * TARGET_FS))

    windows = _video_windows(
        values,
        start_s=0,
        end_s=8,
        sampling_rate=TARGET_FS,
        mean=np.zeros(3),
        std=np.ones(3),
    )

    assert CONTEXT_SAMPLES == 10 * TARGET_FS
    assert windows.shape == (4, 3, 10 * TARGET_FS)
    np.testing.assert_array_equal(windows[0, :, : 8 * TARGET_FS], 0)
    np.testing.assert_array_equal(windows[0, :, 8 * TARGET_FS :], 1)


def test_recordings_only_includes_preprocessed(tmp_path):
    preprocessed = (
        tmp_path
        / "PREPROCESSED"
        / "P001"
        / "P001_day-1_task-emotion-video_multimodal.bdf"
    )
    curated = (
        tmp_path
        / "CURATED"
        / "P001"
        / "P001_day-1_task-emotion-video_multimodal.bdf"
    )
    preprocessed.parent.mkdir(parents=True)
    curated.parent.mkdir(parents=True)
    preprocessed.touch()
    curated.touch()

    recordings = _recordings(tmp_path)

    assert recordings == {("P001", 1, "emotion-video"): preprocessed}


def test_missing_labeled_markers_are_warned_and_skipped(caplog):
    labels = pd.DataFrame(
        [
            {"start_marker": 10614, "end_marker": 10615, "rating_arousal": 5.0},
            {"start_marker": 11216, "end_marker": 11217, "rating_arousal": 6.0},
        ]
    )
    events = [(1.0, 10614), (4.0, 10615)]

    with caplog.at_level(logging.WARNING):
        intervals = _labeled_video_events(
            events, labels, participant_id="P193", day=2, recording_duration_s=20.0
        )

    assert len(intervals) == 1
    assert intervals[0][1:3] == (10614, 10615)
    assert "P193 day 2" in caplog.text
    assert "11216, 11217" in caplog.text


def test_subject_level_split_keeps_all_videos_for_each_participant_together():
    sequences = [
        _video(participant, day, order)
        for participant in ("P001", "P002", "P003", "P004")
        for day in (1, 2)
        for order in range(2)
    ]

    split_sequences = _subject_level_split(sequences, test_size=0.25, seed=42)
    split_by_participant = {}
    for sequence in split_sequences:
        split_by_participant.setdefault(sequence.participant_id, set()).add(
            sequence.split
        )

    assert all(len(splits) == 1 for splits in split_by_participant.values())
    assert {next(iter(splits)) for splits in split_by_participant.values()} == {
        "train",
        "test",
    }


def test_subject_level_split_requires_multiple_participants():
    with pytest.raises(ValueError, match="at least 2 distinct participants"):
        _subject_level_split([_video("P001", 1, 0)])
