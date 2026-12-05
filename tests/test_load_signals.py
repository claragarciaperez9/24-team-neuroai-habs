import logging

import numpy as np
import pandas as pd

from AROUSA_PREDICTION.load_signals import (
    VideoSequence,
    _chronological_split,
    _labeled_video_events,
    _recordings,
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


def test_chronological_split_keeps_each_recording_ordered_and_separate():
    sequences = [
        _video("P001", 1, order)
        for order in reversed(range(10))
    ] + [_video("P001", 2, 0), _video("P002", 1, 0)]

    split_sequences = _chronological_split(sequences)
    split_by_group = {}
    for sequence in split_sequences:
        split_by_group.setdefault((sequence.participant_id, sequence.day), []).append(
            sequence
        )

    first_recording = sorted(split_by_group[("P001", 1)], key=lambda item: item.order)
    assert [sequence.split for sequence in first_recording] == [
        "train",
        "train",
        "train",
        "train",
        "train",
        "train",
        "train",
        "test",
        "test",
        "test",
    ]
    assert {
        sequence.split for sequence in split_by_group[("P001", 2)]
    } == {"train"}
    assert {
        sequence.split for sequence in split_by_group[("P002", 1)]
    } == {"train"}
