from AROUSA_PREDICTION.train import _prefix_video_metric_summaries


def test_prefix_metrics_use_only_videos_with_available_windows():
    summaries = _prefix_video_metric_summaries(
        targets=[0, 1, 2],
        predictions_by_video=[[0, 0, 0], [1, 1, 1], [2]],
    )

    assert [summary["elapsed_seconds"] for summary in summaries] == [2, 4, 6]
    assert [summary["videos_evaluated"] for summary in summaries] == [3, 2, 2]
    assert [summary["accuracy"] for summary in summaries] == [1.0, 1.0, 1.0]
