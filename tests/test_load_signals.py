import logging

import pandas as pd

from AROUSA_PREDICTION.load_signals import _labeled_video_events, _recordings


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
