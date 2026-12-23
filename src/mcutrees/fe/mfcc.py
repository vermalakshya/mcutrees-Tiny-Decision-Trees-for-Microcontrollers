"""Speech features: the MFCCs of TensorLab's audio examples, one row per recording (time frames x coefficients).

TensorLab computes them with torchaudio.transforms.MFCC. This is the same calculation in numpy, so that mcutrees does not
need PyTorch: power spectrum with a Hann window -> triangular mel filters -> dB, at most 80 below the loudest -> cosine
transform. The clip is first cut or filled with zeros to its nominal length and divided by its largest sample.
"""

import numpy as np

from ..errors import DataError

TOP_DB = 80.0           # torchaudio's defaults
FLOOR = 1e-10


class MfccExtractor:
    """Same interface as TimeSeriesExtractor."""

    def __init__(self, preset: dict) -> None:
        rate = preset["sampling_rate"]
        self.settings = preset
        self.clip_samples = rate * preset["audio_duration_ms"] // 1000
        self.window = rate * preset["frame_length_ms"] // 1000
        self.step = rate * preset["frame_step_ms"] // 1000
        self.frames = 1 + (self.clip_samples - self.window) // self.step
        self.hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.window) / self.window)
        self.mel = _mel_filters(self.window // 2 + 1, preset["n_mels"], rate)
        self.dct = _cosines(preset["n_mels"], preset["n_mfcc"])

    def set_channels(self, channels: int) -> None:
        if channels != 1:
            raise DataError(f"MFCC features need mono recordings, but these have {channels} channels")

    def raw_frame(self, signal: np.ndarray, row: int) -> np.ndarray:
        """The raw samples [1, samples] of the only feature row of a recording."""
        return self._clip(signal)[None]

    def samples(self, column: np.ndarray) -> np.ndarray:
        """[1, samples]: the part of a signal column that the feature row is made from."""
        return column[None, :self.clip_samples]

    def _clip(self, signal: np.ndarray) -> np.ndarray:
        """[samples, 1] -> exactly one clip of samples."""
        x = np.asarray(signal, dtype=np.float64)[:self.clip_samples, 0]
        return np.pad(x, (0, self.clip_samples - len(x)))

    def features(self, signal: np.ndarray) -> np.ndarray:
        """[samples, 1] -> [1, frames * coefficients]: all coefficients of the first time frame, then the next frame."""
        x = self._clip(signal)
        x = x / max(np.abs(x).max(), 1e-30)
        cut = np.lib.stride_tricks.sliding_window_view(x, self.window)[::self.step]
        power = np.abs(np.fft.rfft(cut * self.hann, axis=1))**2
        db = 10 * np.log10(np.maximum(power @ self.mel, FLOOR))
        return (np.maximum(db, db.max() - TOP_DB) @ self.dct).reshape(1, -1)

    def grid(self) -> tuple[int, int, int]:
        """How a feature row is laid out: [channels][time steps][values per time step]."""
        return 1, self.frames, self.settings["n_mfcc"]

    def sdk_settings(self, n_outputs: int) -> dict:
        """The defines TensorLab writes for its audio models."""
        s = self.settings
        return {"AUDIO_MFCC": None, "AUDIO_sampling_rate": s["sampling_rate"], "AUDIO_DURATION_MS": s["audio_duration_ms"],
                "AUDIO_NUM_SAMPLES": self.clip_samples, "AUDIO_NUM_CLASSES": n_outputs, "AUDIO_N_MFCC": s["n_mfcc"], "AUDIO_N_MELS": s["n_mels"],
                "AUDIO_FRAME_LENGTH_MS": s["frame_length_ms"], "AUDIO_FRAME_STEP_MS": s["frame_step_ms"],
                "FE_STACKING_CHANNELS": 1, "FE_STACKING_FRAME_WIDTH": s["n_mfcc"], "FE_HL": self.frames, "FE_NN_OUT_SIZE": n_outputs}


def _mel_filters(bins: int, mels: int, rate: int) -> np.ndarray:
    """[frequency bins, mels] triangles that are evenly spaced on the mel scale (HTK formula)."""
    top = 2595 * np.log10(1 + (rate // 2) / 700)
    corner = 700 * (10**(np.linspace(0, top, mels + 2) / 2595) - 1)
    away = corner[None, :] - np.linspace(0, rate // 2, bins)[:, None]
    width = np.diff(corner)
    return np.maximum(0, np.minimum(-away[:, :-2] / width[:-1], away[:, 2:] / width[1:]))


def _cosines(mels: int, coefficients: int) -> np.ndarray:
    """[mels, coefficients] orthonormal DCT-II."""
    table = np.cos(np.pi / mels * (np.arange(mels)[:, None] + 0.5) * np.arange(coefficients)) * np.sqrt(2 / mels)
    table[:, 0] /= np.sqrt(2)
    return table
