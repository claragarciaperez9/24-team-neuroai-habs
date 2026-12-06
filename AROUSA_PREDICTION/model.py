"""CNN-GRU model and inference helpers for arousal prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class MultiModalBranchCNN(nn.Module):
    """Encode one 6-second causal [ECG, respiration, GSR] window into 96 features."""

    def __init__(self) -> None:
        super().__init__()
        # ECG branch: preserves temporal sub-segments so heart rate (beat density) is not lost
        self.ecg_conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=15, stride=4, padding=7),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )
        self.ecg_pool_avg = nn.AdaptiveAvgPool1d(4)
        self.ecg_pool_max = nn.AdaptiveMaxPool1d(4)
        self.ecg_proj = nn.Linear(32 * 8, 48)

        # Respiration branch: captures about 1-2 full respiratory cycles inside 6s
        self.resp_net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=51, stride=8, padding=25),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv1d(16, 24, kernel_size=15, stride=2, padding=7),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(2),
            nn.Flatten(),
        )

        # GSR branch: captures phasic SCR rise and recovery across 6s
        self.gsr_net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=101, stride=10, padding=50),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv1d(16, 24, kernel_size=25, stride=2, padding=12),
            nn.GroupNorm(4, 24),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(2),
            nn.Flatten(),
        )

        # 48 (ECG) + 48 (Resp) + 48 (GSR) = 144 features
        self.fusion = nn.Sequential(
            nn.Linear(144, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.3),
        )

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        ecg_feat = self.ecg_conv(windows[:, 0:1, :])
        ecg_pooled = torch.cat(
            (
                self.ecg_pool_avg(ecg_feat).flatten(1),
                self.ecg_pool_max(ecg_feat).flatten(1),
            ),
            dim=1,
        )
        ecg = self.ecg_proj(ecg_pooled)
        respiration = self.resp_net(windows[:, 1:2, :])
        gsr = self.gsr_net(windows[:, 2:3, :])
        return self.fusion(torch.cat((ecg, respiration, gsr), dim=1))


class RealTimeArousalNet(nn.Module):
    """Classify a video sequence, producing one low/medium/high logit per 2s step."""

    def __init__(self, num_classes: int = 3, hidden_size: int = 64) -> None:
        super().__init__()
        self.encoder = MultiModalBranchCNN()
        self.gru = nn.GRU(
            input_size=96,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(
        self, x_seq: torch.Tensor, h_prev: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x_seq.ndim != 4 or x_seq.shape[2] != 3:
            raise ValueError("Expected input shaped (batch, time, 3, samples).")
        batch_size, time_steps, channels, samples = x_seq.shape
        encoded = self.encoder(x_seq.reshape(batch_size * time_steps, channels, samples))
        encoded = encoded.reshape(batch_size, time_steps, -1)
        gru_output, h_next = self.gru(encoded, h_prev)
        return self.head(self.dropout(gru_output)), h_next


def load_model(
    checkpoint_path: str | Path, device: torch.device | str | None = None
) -> RealTimeArousalNet:
    """Load a training checkpoint for prediction."""
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(checkpoint_path, map_location=target_device)
    config = checkpoint.get("model_config", {})
    model = RealTimeArousalNet(
        num_classes=int(config.get("num_classes", 3)),
        hidden_size=int(config.get("hidden_size", 64)),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(target_device).eval()


@torch.inference_mode()
def predict_video(
    model: RealTimeArousalNet,
    windows: np.ndarray | torch.Tensor,
    device: torch.device | str | None = None,
) -> tuple[int, torch.Tensor]:
    """Predict the last window from a normalized 250Hz (time, 3, samples) video."""
    target_device = torch.device(device or next(model.parameters()).device)
    sequence = torch.as_tensor(windows, dtype=torch.float32)
    if sequence.ndim != 3 or sequence.shape[1] != 3 or sequence.shape[0] == 0:
        raise ValueError("Expected a non-empty video shaped (time, 3, samples).")

    was_training = model.training
    try:
        model.to(target_device)
        model.eval()
        logits, _ = model(sequence.unsqueeze(0).to(target_device))
        probabilities = torch.softmax(logits[0, -1], dim=-1).cpu()
    finally:
        if was_training:
            model.train()
    return int(probabilities.argmax().item()), probabilities


@torch.inference_mode()
def predict_window(
    model: RealTimeArousalNet,
    window: np.ndarray | torch.Tensor,
    hidden_state: torch.Tensor | None = None,
    device: torch.device | str | None = None,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Predict one normalized 6s (ECG, respiration, GSR) context window, carrying GRU state."""
    target_device = torch.device(device or next(model.parameters()).device)
    sample = torch.as_tensor(window, dtype=torch.float32)
    if sample.ndim != 2 or sample.shape[0] != 3 or sample.shape[1] == 0:
        raise ValueError("Expected one non-empty window shaped (3, samples).")

    was_training = model.training
    try:
        model.to(target_device)
        model.eval()
        logits, next_hidden_state = model(
            sample.unsqueeze(0).unsqueeze(0).to(target_device),
            hidden_state,
        )
        probabilities = torch.softmax(logits[0, -1], dim=-1).cpu()
        next_hidden_state = next_hidden_state.detach()
    finally:
        if was_training:
            model.train()
    return int(probabilities.argmax().item()), probabilities, next_hidden_state

