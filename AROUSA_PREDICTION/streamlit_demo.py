"""Streamlit dashboard for two-second CNN-GRU arousal prediction replay."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time

import pandas as pd
import streamlit as st
import torch

from AROUSA_PREDICTION.load_signals import (
    CLASS_NAMES,
    CONTEXT_SECONDS,
    STRIDE_SECONDS,
    _recordings,
)
from AROUSA_PREDICTION.model import load_model, predict_window
from AROUSA_PREDICTION.streaming import (
    calculate_resting_baseline,
    load_baseline,
    prepare_video_trials,
    save_baseline,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_BASELINE_DIR = ROOT / "results" / "demo_baselines"


def _checkpoint_candidates() -> list[Path]:
    candidates = sorted(
        ROOT.glob("results/**/arousal_cnn_gru.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    compatible = []
    for path in candidates:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("context_seconds") == CONTEXT_SECONDS
            and checkpoint.get("stride_seconds") == STRIDE_SECONDS
        ):
            compatible.append(path)
    return compatible


def _recording_options(data_dir: Path, participant_id: str):
    recordings = _recordings(data_dir)
    days = sorted({
        day
        for participant, day, task in recordings
        if participant == participant_id and task == "resting-state"
        and (participant_id, day, "emotion-video") in recordings
    })
    return recordings, days


def main() -> None:
    st.set_page_config(page_title="Live Arousal Demo", page_icon="📈", layout="wide")
    st.title("Live arousal prediction")
    st.caption(
        f"Causal {CONTEXT_SECONDS}-second ECG, respiration, and skin-conductance "
        f"context, updated every {STRIDE_SECONDS} seconds, through the trained CNN-GRU."
    )
    st.warning(
        "Research demo only — not for clinical decisions. The current live source "
        "is prerecorded BDF data, not a connected sensor."
    )

    data_dir = Path(
        st.sidebar.text_input("Dataset folder", str(DEFAULT_DATA_DIR))
    ).expanduser()
    participant_id = st.sidebar.text_input("Participant", "P009").strip()
    recordings, days = _recording_options(data_dir, participant_id)
    if not days:
        st.error(
            f"No matching resting/video recordings found for {participant_id} "
            f"under {data_dir}."
        )
        return

    day = st.sidebar.selectbox("Recording day", days)
    rest_path = recordings[(participant_id, day, "resting-state")]
    video_path = recordings[(participant_id, day, "emotion-video")]
    st.write(f"**Resting baseline:** `{rest_path.name}`")
    st.write(f"**Replay recording:** `{video_path.name}`")

    baseline_path = DEFAULT_BASELINE_DIR / f"{participant_id}_day-{day}.json"
    baseline_path_key = f"baseline_path_{participant_id}_{day}"
    baseline_ready_key = f"baseline_ready_{participant_id}_{day}"
    st.sidebar.text_input(
        "Baseline statistics file", str(baseline_path), key=baseline_path_key
    )
    if st.button("Calculate and save eyes-closed baseline"):
        baseline = calculate_resting_baseline(rest_path)
        saved_path = save_baseline(
            st.session_state[baseline_path_key], baseline
        )
        st.session_state[baseline_ready_key] = str(saved_path)
        st.session_state.pop("prepared_trials", None)
        st.session_state.pop("prepared_video", None)
        st.success(f"Saved baseline statistics to {saved_path}")
        st.dataframe(
            pd.DataFrame(
                {
                    "Signal": baseline.signal_names,
                    "Mean": baseline.mean,
                    "Standard deviation": baseline.std,
                }
            ),
            hide_index=True,
        )
    if st.button("Use saved baseline"):
        load_baseline(st.session_state[baseline_path_key])
        st.session_state[baseline_ready_key] = st.session_state[baseline_path_key]
        st.session_state.pop("prepared_trials", None)
        st.session_state.pop("prepared_video", None)
        st.success(
            f"Loaded baseline statistics from {st.session_state[baseline_path_key]}"
        )

    ready_baseline = st.session_state.get(baseline_ready_key)
    if not ready_baseline or not Path(ready_baseline).is_file():
        st.info("Calculate the eyes-closed baseline before starting a recording.")
        return

    checkpoints = _checkpoint_candidates()
    if not checkpoints:
        st.error(
            f"No compatible {CONTEXT_SECONDS}s-context checkpoint found under "
            "results/. Existing checkpoints may use the old 2-second model; retrain "
            "with the current AROUSA_PREDICTION.train pipeline first."
        )
        return
    checkpoint_path = st.sidebar.selectbox(
        "CNN-GRU checkpoint", checkpoints, format_func=lambda path: str(path.relative_to(ROOT))
    )
    metrics_path = checkpoint_path.parent / "metrics.json"
    if metrics_path.is_file():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        held_out = metrics.get("held_out_video_metrics_last_window", {})
        class_report = metrics.get("held_out_video_classification_report", {})
        low_recall = class_report.get("Low", {}).get("recall")
        high_recall = class_report.get("High", {}).get("recall")
        if low_recall is not None and high_recall is not None:
            st.warning(
                f"Selected checkpoint held-out balanced accuracy: "
                f"{held_out.get('balanced_accuracy', float('nan')):.1%}; Low recall: "
                f"{low_recall:.1%}; High recall: {high_recall:.1%}. "
                "Treat these demo probabilities cautiously."
            )
    if st.button("Load video recording"):
        baseline = load_baseline(ready_baseline)
        trials = prepare_video_trials(video_path, baseline)
        st.session_state["prepared_trials"] = trials
        st.session_state["prepared_video"] = str(video_path)
        st.success(f"Prepared {len(trials)} marker-bounded trials.")

    trials = st.session_state.get("prepared_trials", [])
    if st.session_state.get("prepared_video") != str(video_path):
        trials = []
    if not trials:
        st.info("Load the video recording to choose a trial for live replay.")
        return

    trial_index = st.selectbox(
        "Trial",
        range(len(trials)),
        format_func=lambda index: (
            f"Markers {trials[index].start_marker}–{trials[index].end_marker} "
            f"({len(trials[index].windows) * 2}s)"
        ),
    )
    trial = trials[trial_index]
    if st.button("Start two-second prediction replay", type="primary"):
        model = load_model(checkpoint_path, device="cpu")
        status = st.empty()
        probability_chart = st.empty()
        probability_cards = st.empty()
        current_prediction = st.empty()
        rows = []
        hidden_state = None
        started = datetime.now().astimezone()
        status.info(f"Replay started at {started:%H:%M:%S}. Waiting for first 2-second window…")
        for window_index, window in enumerate(trial.windows):
            time.sleep(STRIDE_SECONDS)
            predicted_index, probabilities, hidden_state = predict_window(
                model, window, hidden_state, device="cpu"
            )
            elapsed_seconds = (window_index + 1) * STRIDE_SECONDS
            row = {
                "Elapsed seconds": elapsed_seconds,
                **{
                    class_name: float(probabilities[class_index].item())
                    for class_index, class_name in enumerate(CLASS_NAMES)
                },
            }
            rows.append(row)
            probability_chart.line_chart(
                pd.DataFrame(rows).set_index("Elapsed seconds")
            )
            with probability_cards.container():
                columns = st.columns(len(CLASS_NAMES))
                for class_index, class_name in enumerate(CLASS_NAMES):
                    columns[class_index].metric(
                        f"{class_name} probability",
                        f"{probabilities[class_index].item():.1%}",
                    )
            current_prediction.metric(
                "Predicted arousal class",
                CLASS_NAMES[predicted_index],
                delta=f"At {elapsed_seconds}s",
                help="Class with the highest softmax probability.",
            )
            status.success(
                f"Window {window_index + 1}/{len(trial.windows)} processed "
                f"({elapsed_seconds}s elapsed)."
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True)


if __name__ == "__main__":
    main()
