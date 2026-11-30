"""HABS entry point for training and evaluating the arousal CNN-GRU."""

from pathlib import Path

from AROUSA_PREDICTION.train import run_training


def process(data_dir: Path, out_dir: Path) -> None:
    """Train on labeled recordings and write the model and evaluation to out_dir."""
    run_training(data_dir, out_dir)
