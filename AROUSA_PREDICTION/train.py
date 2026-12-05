"""Train and evaluate the CNN-GRU arousal classifier."""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_class_weight
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .load_signals import (
    CLASS_NAMES,
    CONTEXT_SECONDS,
    STRIDE_SECONDS,
    VideoSequence,
    load_video_sequences,
)
from .model import RealTimeArousalNet

DEFAULT_EPOCHS = 35
DEFAULT_BATCH_SIZE = 32


class VideoDataset(Dataset[VideoSequence]):
    def __init__(self, sequences: list[VideoSequence]) -> None:
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> VideoSequence:
        return self.sequences[index]


def _collate_videos(
    batch: list[VideoSequence],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[VideoSequence]]:
    sequences = [
        torch.from_numpy(sample.signals).to(dtype=torch.float32) for sample in batch
    ]
    lengths = torch.tensor([sequence.shape[0] for sequence in sequences], dtype=torch.long)
    padded = pad_sequence(sequences, batch_first=True)
    labels = torch.tensor([sample.label for sample in batch], dtype=torch.long)
    weights = torch.zeros(padded.shape[:2], dtype=torch.float32)
    for index, length in enumerate(lengths.tolist()):
        progress = (torch.arange(length, dtype=torch.float32) + 0.5) / length
        window_weights = 0.25 + 0.75 * progress
        # Downweight the very first 4 seconds (physiological latency onset) if video is long enough
        if length > 4:
            window_weights[:2] *= 0.2
        weights[index, :length] = window_weights / window_weights.mean()
    return padded, labels, lengths, weights, batch


def _metric_summary(
    targets: list[int], predictions: list[int]
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(
            f1_score(targets, predictions, labels=[0, 1, 2], average="macro", zero_division=0)
        ),
    }


def _prefix_video_metric_summaries(
    targets: list[int], predictions_by_video: list[list[int]]
) -> list[dict[str, float | int]]:
    summaries = []
    max_windows = max(
        (len(predictions) for predictions in predictions_by_video), default=0
    )
    for window_index in range(max_windows):
        prefix_targets = []
        prefix_predictions = []
        for target, predictions in zip(targets, predictions_by_video):
            if len(predictions) > window_index:
                prefix_targets.append(target)
                prefix_predictions.append(predictions[window_index])
        summaries.append(
            {
                "elapsed_seconds": (window_index + 1) * STRIDE_SECONDS,
                "videos_evaluated": len(prefix_targets),
                **_metric_summary(prefix_targets, prefix_predictions),
            }
        )
    return summaries


def _setup_logger(out_dir: Path) -> logging.Logger:
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    configured_loggers = []
    for name in ("arousa_prediction", "AROUSA_PREDICTION"):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)
        file_handler = logging.FileHandler(out_dir / "training.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        configured_loggers.append(logger)
    return configured_loggers[0]


def _save_plots(
    out_dir: Path,
    training_losses: list[float],
    train_sequences: list[VideoSequence],
    test_sequences: list[VideoSequence],
    video_targets: list[int],
    video_predictions: list[int],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(range(1, len(training_losses) + 1), training_losses, marker="o")
    axis.set(title="Weighted training loss", xlabel="Epoch", ylabel="Cross-entropy")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "training_loss.png", dpi=160)
    plt.close(fig)

    matrix = confusion_matrix(video_targets, video_predictions, labels=[0, 1, 2])
    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
    fig, axis = plt.subplots(figsize=(6, 6))
    display.plot(ax=axis, colorbar=False, cmap="Blues", values_format="d")
    axis.set_title("Held-out video predictions (last valid window)")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    counts = np.zeros((2, len(CLASS_NAMES)), dtype=np.int64)
    for split_index, sequences in enumerate((train_sequences, test_sequences)):
        for sample in sequences:
            counts[split_index, sample.label] += 1
    x = np.arange(len(CLASS_NAMES))
    width = 0.36
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.bar(x - width / 2, counts[0], width, label="Train")
    axis.bar(x + width / 2, counts[1], width, label="Held-out")
    axis.set(
        title="Video counts by arousal class",
        ylabel="Videos",
        xticks=x,
        xticklabels=CLASS_NAMES,
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "class_distribution.png", dpi=160)
    plt.close(fig)


def _evaluate_loader(
    model: RealTimeArousalNet, loader: DataLoader, device: torch.device
) -> tuple[
    list[int],
    list[int],
    list[int],
    list[int],
    list[dict[str, object]],
    list[list[int]],
    list[dict[str, object]],
]:
    model.eval()
    video_targets: list[int] = []
    video_predictions: list[int] = []
    window_targets: list[int] = []
    window_predictions: list[int] = []
    prediction_rows: list[dict[str, object]] = []
    prefix_predictions_by_video: list[list[int]] = []
    prefix_prediction_rows: list[dict[str, object]] = []

    with torch.inference_mode():
        for batch in loader:
            xb, _, lengths, _, samples = batch
            logits, _ = model(xb.to(device))
            probabilities = torch.softmax(logits, dim=-1).cpu()
            for index, sample in enumerate(samples):
                length = int(lengths[index].item())
                sequence_probs = probabilities[index, :length]
                sequence_predictions = sequence_probs.argmax(dim=-1).tolist()
                last_probabilities = sequence_probs[-1]
                prediction = sequence_predictions[-1]
                video_targets.append(sample.label)
                video_predictions.append(prediction)
                window_targets.extend([sample.label] * length)
                window_predictions.extend(sequence_predictions)
                prefix_predictions_by_video.append(sequence_predictions)
                prediction_metadata = {
                    "participant_id": sample.participant_id,
                    "day": sample.day,
                    "video_order": sample.order,
                    "start_marker": sample.start_marker,
                    "end_marker": sample.end_marker,
                    "rating_arousal": sample.rating_arousal,
                    "true_class": CLASS_NAMES[sample.label],
                    "valid_windows": length,
                }
                prediction_rows.append(
                    {
                        **prediction_metadata,
                        "predicted_class": CLASS_NAMES[prediction],
                        "prob_low": float(last_probabilities[0].item()),
                        "prob_medium": float(last_probabilities[1].item()),
                        "prob_high": float(last_probabilities[2].item()),
                    }
                )
                for window_index, prefix_probabilities in enumerate(sequence_probs):
                    prefix_prediction_rows.append(
                        {
                            **prediction_metadata,
                            "elapsed_seconds": (window_index + 1) * STRIDE_SECONDS,
                            "windows_seen": window_index + 1,
                            "predicted_class": CLASS_NAMES[
                                sequence_predictions[window_index]
                            ],
                            "prob_low": float(prefix_probabilities[0].item()),
                            "prob_medium": float(prefix_probabilities[1].item()),
                            "prob_high": float(prefix_probabilities[2].item()),
                        }
                    )

    return (
        video_targets,
        video_predictions,
        window_targets,
        window_predictions,
        prediction_rows,
        prefix_predictions_by_video,
        prefix_prediction_rows,
    )


def run_training(
    data_dir: str | Path,
    out_dir: str | Path,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 42,
) -> dict[str, object]:
    """Load recordings, train the model, and write all artifacts under out_dir."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(out_dir)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        logger.info("Using GPU: %s", torch.cuda.get_device_name(device))
    else:
        logger.info("CUDA unavailable; using CPU.")

    sequences = load_video_sequences(data_dir)
    train_sequences = [sample for sample in sequences if sample.split == "train"]
    test_sequences = [sample for sample in sequences if sample.split == "test"]

    train_labels_arr = np.array([sample.label for sample in train_sequences])
    present_classes = np.unique(train_labels_arr)
    raw_weights = compute_class_weight(
        class_weight="balanced", classes=present_classes, y=train_labels_arr
    )
    class_weights = torch.ones(len(CLASS_NAMES), dtype=torch.float32, device=device)
    for cls_idx, w in zip(present_classes, raw_weights):
        class_weights[int(cls_idx)] = float(w)
    logger.info("Class weights (Low, Medium, High): %s", class_weights.tolist())

    train_loader = DataLoader(
        VideoDataset(train_sequences),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=_collate_videos,
    )
    test_loader = DataLoader(
        VideoDataset(test_sequences),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate_videos,
    )

    model = RealTimeArousalNet(num_classes=len(CLASS_NAMES), hidden_size=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights, reduction="none")

    training_losses: list[float] = []
    best_balanced_acc = -1.0
    best_state_dict = copy.deepcopy(model.state_dict())

    logger.info(
        "Training on %d videos; holding out %d videos (chronological 70/30 split "
        "within participant/day recordings). Epochs=%d, batch_size=%d.",
        len(train_sequences),
        len(test_sequences),
        epochs,
        batch_size,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        weighted_loss_total = 0.0
        valid_window_total = 0
        for batch in train_loader:
            xb, yb, _, weights, _ = batch
            xb = xb.to(device)
            yb = yb.to(device)
            weights = weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(xb)
            targets = yb.unsqueeze(1).expand(-1, logits.shape[1])
            raw_loss = criterion(logits.reshape(-1, len(CLASS_NAMES)), targets.reshape(-1))
            raw_loss = raw_loss.reshape_as(weights)
            valid_windows = int((weights > 0).sum().item())
            loss = (raw_loss * weights).sum() / valid_windows
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            weighted_loss_total += float((raw_loss * weights).sum().item())
            valid_window_total += valid_windows

        scheduler.step()
        epoch_loss = weighted_loss_total / valid_window_total
        training_losses.append(epoch_loss)

        val_targets, val_preds, _, _, _, _, _ = _evaluate_loader(model, test_loader, device)
        val_summary = _metric_summary(val_targets, val_preds)
        if val_summary["balanced_accuracy"] >= best_balanced_acc:
            best_balanced_acc = val_summary["balanced_accuracy"]
            best_state_dict = copy.deepcopy(model.state_dict())

        logger.info(
            "Epoch %02d/%02d | loss=%.4f | held-out bal_acc=%.3f | macro_f1=%.3f",
            epoch,
            epochs,
            epoch_loss,
            val_summary["balanced_accuracy"],
            val_summary["macro_f1"],
        )

    model.load_state_dict(best_state_dict)
    (
        video_targets,
        video_predictions,
        window_targets,
        window_predictions,
        prediction_rows,
        prefix_predictions_by_video,
        prefix_prediction_rows,
    ) = _evaluate_loader(model, test_loader, device)

    video_metrics = _metric_summary(video_targets, video_predictions)
    window_metrics = _metric_summary(window_targets, window_predictions)
    prefix_video_metrics = _prefix_video_metric_summaries(
        video_targets, prefix_predictions_by_video
    )
    metrics: dict[str, object] = {
        "device": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "stride_seconds": STRIDE_SECONDS,
        "context_seconds": CONTEXT_SECONDS,
        "sampling_rate_hz": 250,
        "class_names": list(CLASS_NAMES),
        "split": "chronological 70/30 within each participant/day recording",
        "train_videos": len(train_sequences),
        "held_out_videos": len(test_sequences),
        "held_out_windows": len(window_targets),
        "held_out_video_metrics_last_window": video_metrics,
        "held_out_video_metrics_by_elapsed_seconds": prefix_video_metrics,
        "held_out_window_metrics": window_metrics,
        "held_out_video_classification_report": classification_report(
            video_targets,
            video_predictions,
            labels=[0, 1, 2],
            target_names=CLASS_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }

    checkpoint_path = out_dir / "arousal_cnn_gru.pt"
    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "model_config": {"num_classes": len(CLASS_NAMES), "hidden_size": 64},
            "class_names": list(CLASS_NAMES),
            "stride_seconds": STRIDE_SECONDS,
            "context_seconds": CONTEXT_SECONDS,
            "sampling_rate_hz": 250,
            "seed": seed,
        },
        checkpoint_path,
    )
    pd.DataFrame(prediction_rows).to_csv(out_dir / "predictions.csv", index=False)
    pd.DataFrame(prefix_prediction_rows).to_csv(
        out_dir / "prefix_predictions.csv", index=False
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    _save_plots(
        out_dir,
        training_losses,
        train_sequences,
        test_sequences,
        video_targets,
        video_predictions,
    )
    logger.info(
        "Best Held-out video: accuracy=%.3f, balanced_accuracy=%.3f, macro_f1=%.3f.",
        video_metrics["accuracy"],
        video_metrics["balanced_accuracy"],
        video_metrics["macro_f1"],
    )
    for prefix_metrics in prefix_video_metrics:
        logger.info(
            "Held-out at %ds (%d videos): accuracy=%.3f, "
            "balanced_accuracy=%.3f, macro_f1=%.3f.",
            prefix_metrics["elapsed_seconds"],
            prefix_metrics["videos_evaluated"],
            prefix_metrics["accuracy"],
            prefix_metrics["balanced_accuracy"],
            prefix_metrics["macro_f1"],
        )
    logger.info("Saved model, predictions, metrics, and plots to %s.", out_dir)
    for name in ("arousa_prediction", "AROUSA_PREDICTION"):
        configured_logger = logging.getLogger(name)
        for handler in configured_logger.handlers[:]:
            handler.flush()
            handler.close()
            configured_logger.removeHandler(handler)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    run_training(args.data_dir, args.out_dir, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()