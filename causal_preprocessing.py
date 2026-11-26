"""Simple causal EEG preprocessing for real-time arousal predictions.

The artifact recording is used once to learn ICA.  It removes heart-related
components when an ECG channel is available.  `SOSFilter` keeps the end state
of each block, so filtering can be called again on the next real-time block.
"""

from pathlib import Path
import sys

import mne
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

# The example loader also tells us which BDF channels are EEG.
sys.path.insert(0, str(Path(__file__).resolve().parent / "starting_notebooks"))
from bdf_loader import load_bdf  # pyright: ignore[reportMissingImports]  # noqa: E402

TO_VOLTS = {"V": 1.0, "mV": 1e-3, "uV": 1e-6, "µV": 1e-6, "μV": 1e-6, "nV": 1e-9}


class SOSFilter:
    """Causal 1--40 Hz SOS filter with state between blocks."""

    def __init__(self, sfreq: float, n_channels: int):
        nyquist = sfreq / 2.0
        # SOS (second-order sections) are numerically safer than one large filter.
        # [1, 40] Hz keeps the EEG bands normally used for arousal prediction.
        self.sos = butter(4, [1.0 / nyquist, 40.0 / nyquist], btype="bandpass", output="sos")
        initial = sosfilt_zi(self.sos)[:, np.newaxis, :]
        self.zi = np.repeat(initial, n_channels, axis=1)

    def apply(self, data: np.ndarray) -> np.ndarray:
        """Filter data shaped (channels, samples) and update the block state."""
        filtered, self.zi = sosfilt(self.sos, data, axis=-1, zi=self.zi)
        return filtered


def load_eeg(bdf: Path) -> mne.io.Raw:
    """Load one BDF and return a Raw object containing only EEG channels."""
    raw, signals, channels = load_bdf(bdf)

    eeg = channels.loc[channels.mne_type == "eeg"]
    values = np.vstack([signals[row.bdf_label].to_numpy() * TO_VOLTS[row.header_unit]
        for row in eeg.itertuples()])

    info = mne.create_info(eeg.bdf_label.tolist(), raw.info["sfreq"], ch_types="eeg")
    return mne.io.RawArray(values, info, verbose="ERROR")


class EEGPreprocessor:
    """Fit ICA once on an artifact block, then clean EEG blocks quickly."""

    def __init__(self, artifact_bdf: Path, n_components: int = 20):
        self.channels: list[str] = []
        self.ica = None
        self.filter = None
        self.n_components = n_components
        self.fit(artifact_bdf)

    def fit(self, artifact_bdf: Path) -> None:
        """Learn artifact components from the separate artifact BDF."""
        raw = load_eeg(artifact_bdf)
        self.channels = raw.ch_names
        sfreq = float(raw.info["sfreq"])
        self.sfreq = sfreq

        # Filter the artifact once before learning which components are artifacts.
        raw.filter(l_freq=1.0, h_freq=40.0, method="fir", fir_design="firwin", verbose="ERROR")
        raw.notch_filter(freqs=50.0, verbose="ERROR")

        components = min(self.n_components, len(self.channels) - 1)
        self.ica = mne.preprocessing.ICA(
            n_components=components,
            method="fastica",
            max_iter="auto",
            rng=42,
        )
        self.ica.fit(raw, decim=4, verbose="ERROR")

        # Reload the full metadata only to find an ECG marker for automatic exclusion.
        full_raw, _, metadata = load_bdf(artifact_bdf)
        ecg_names = metadata.loc[metadata.mne_type == "ecg", "bdf_label"].tolist()
        exclude = []
        if ecg_names:
            try:
                ecg_raw = full_raw.copy()
                bad_idx, _ = self.ica.find_bads_ecg(
                    ecg_raw, ch_name=ecg_names[0], threshold="auto", verbose="ERROR"
                )
                exclude.extend(bad_idx)
            except (TypeError, ValueError, RuntimeError):
                pass
        self.ica.exclude = sorted(set(exclude))

        self.filter = SOSFilter(sfreq, len(self.channels))

    def apply(self, block: np.ndarray) -> np.ndarray:
        """Clean one EEG block shaped (channels, samples) for real-time use."""
        if block.shape[0] != len(self.channels):
            raise ValueError("Block channel count does not match the artifact recording")

        # Preserve the current block state for causal filtering.
        filtered = self.filter.apply(np.asarray(block, dtype=np.float64))

        # MNE needs a short Raw object for ICA apply in each real-time block.
        # The stored sample rate is the same rate used while fitting ICA.
        info = mne.create_info(self.channels, self.sfreq, ch_types="eeg")
        raw = mne.io.RawArray(filtered, info, verbose="ERROR")
        if self.ica.exclude:
            self.ica.apply(raw, exclude=self.ica.exclude, verbose="ERROR")
        data = raw.get_data()
        return data


def _artifact_for(participant_dir: Path) -> Path:
    return next(participant_dir.glob("*_task-artefact_*.bdf"))


def _recordings_for(participant_dir: Path) -> list[Path]:
    return sorted(participant_dir.glob("*_task-resting-state_*.bdf"))


def test_sample(sample_dir: Path, participants: tuple[str]) -> None:
    """Fit P001/P002 where available and clean their resting-state recording."""
    found = False
    for participant in participants:
        folder = sample_dir / "CURATED" / participant
        if not folder.is_dir():
            print(f"{participant}: not present in sample data")
            continue

        artifacts = list(folder.glob("*_task-artefact_*.bdf"))
        resting = _recordings_for(folder)
        if not artifacts or not resting:
            print(f"{participant}: missing artifact or resting-state BDF")
            continue

        found = True
        processor = EEGPreprocessor(artifacts[0])
        raw = load_eeg(resting[0])

        # Process a short, realistic block rather than the full recording.
        data = raw.get_data()
        block = data[:, : min(data.shape[1], 1000)]
        clean = processor.apply(block)
        if not np.all(np.isfinite(clean)):
            raise RuntimeError(f"{participant}: cleaned block contains NaN or infinity")

        print(f"{participant}: {len(processor.channels)} EEG channels, "
              f"{clean.shape[1]} samples cleaned, "
              f"ICA excluded {len(processor.ica.exclude)} component(s)")

    if not found:
        raise RuntimeError("No P001 or P002 sample recordings with artifact blocks found")


if __name__ == "__main__":
    test_sample(Path(sys.argv[1] if len(sys.argv) > 1 else "sample"), ("P001", "P009"))
