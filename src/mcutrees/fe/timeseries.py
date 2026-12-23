#################################################################################
# Copyright (c) 2023-2026, Texas Instruments
# All Rights Reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#################################################################################
"""TensorLab's time series features (adapted from its timeseries_dataset.py): only the steps that the presets use, with the
same results. One frame is a block of frame_size samples; every step below works on all frames of a signal column at once."""

from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# TensorLab's values when a preset does not set them
DEFAULTS: dict[str, Any] = {
    "variables": 1, "data_proc_transforms": [], "feat_ext_transform": [], "sampling_rate": 1, "new_sr": 1, "frame_size": None,
    "stride_size": 0.01, "scale": None, "num_frame_concat": 1, "min_bin": 1, "feature_size_per_frame": None, "normalize_bin": 0,
    "dc_remove": True, "log_base": 10, "log_mul": 20, "log_threshold": 1e-100, "window_count": 1, "fft_size": 1, "chunk_size": 1,
}
# the SDK library's names for the steps that need a setting there
SDK_STEPS = {"WINDOWING": "FE_WIN", "RAW_FE": "FE_RAW", "PIR_FE": "FE_PIR", "FFT_FE": "FE_FFT", "DC_REMOVE": "FE_DC_REM",
             "NORMALIZE": "FE_NORMALIZE", "BINNING": "FE_BIN", "LOG_DB": "FE_LOG", "CONCAT": "FE_CONCAT"}


class TimeSeriesExtractor:
    """A preset's settings are the attributes of this class."""

    def __init__(self, preset: dict) -> None:
        for name, value in {**DEFAULTS, **preset}.items():
            setattr(self, name, value)
        self.steps = {*self.data_proc_transforms, *self.feat_ext_transform}

    def set_channels(self, channels: int) -> None:
        """The preset's steps run on every signal column."""
        self.variables = channels

    def features(self, signal: np.ndarray) -> np.ndarray:
        """[samples, channels] -> [rows, features]. Raises ValueError for a recording too short for one row."""
        x = self._windows(signal) if self.data_proc_transforms else signal
        if self.scale:
            x = x / float(self.scale)
        if self.feat_ext_transform:
            rows = self._newest_frames(len(x))
            x = np.stack([self._frame_features(column) for column in x.T], axis=1)      # [frames, channels, values]
            x = np.stack([x[rows - back] for back in range(self.num_frame_concat - 1, -1, -1)], axis=2)
        else:
            x = x.transpose(0, 2, 1)
        if not len(x):
            raise ValueError("too short for one frame")
        return x.reshape(len(x), -1)

    def raw_frame(self, signal: np.ndarray, row: int) -> np.ndarray:
        """The raw samples [channels, frame_size] of the newest frame of one feature row."""
        if self.data_proc_transforms:
            return self._windows(signal)[row].T
        start = self._newest_frames(len(signal))[row] * self.frame_size
        return signal[start:start + self.frame_size].T

    def samples(self, column: np.ndarray) -> np.ndarray:
        """[rows, samples]: the part of one signal column that each feature row is made from."""
        if self.data_proc_transforms:
            return self._windows(column[:, None])[:, :, 0]
        return sliding_window_view(column, self.num_frame_concat * self.frame_size)[::self.frame_size]

    @property
    def stride(self) -> int:
        """Samples from one window to the next."""
        return int(self.frame_size * self.stride_size) or self.frame_size

    def after_windows(self, column: np.ndarray) -> np.ndarray:
        """One signal column at the steps of the windows, from the first sample after the first window on."""
        return self._downsampled(column)[self.frame_size:]

    def _downsampled(self, x: np.ndarray) -> np.ndarray:
        return x[::int(self.sampling_rate // self.new_sr)] if "Downsample" in self.steps else x

    def _newest_frames(self, samples: int) -> np.ndarray:
        """The newest frame of every feature row: a row is num_frame_concat frames in a row."""
        frames = samples // self.frame_size
        if frames < self.num_frame_concat:
            raise ValueError(f"{samples} samples give {frames} frames of {self.frame_size}, the preset needs {self.num_frame_concat}")
        return np.arange(self.num_frame_concat - 1, frames)

    def _windows(self, x: np.ndarray) -> np.ndarray:
        """Overlapping windows of the (downsampled) signal: [windows, frame_size, channels]."""
        return sliding_window_view(self._downsampled(x), self.frame_size, axis=0)[::self.stride].transpose(0, 2, 1)

    def _frame_features(self, column: np.ndarray) -> np.ndarray:
        """[samples] -> [frames, values]."""
        size, steps = self.frame_size, self.steps
        x = column[:len(column) // size * size].reshape(-1, size)
        if "WINDOWING" in steps:
            x = x * np.hanning(size)
        if "RAW_FE" in steps and self.dc_remove:
            x = x - x.sum(axis=1, keepdims=True) / size
        if "FFT_FE" in steps:
            x = np.fft.fft(x, axis=1)
        if "NORMALIZE" in steps:
            x = x / size
        if "FFT_POS_HALF" in steps:
            x = x[:, :size // 2 + self.min_bin]
        if "ABS" in steps:
            x = np.abs(x)
        if "PIR_FE" in steps:
            x = np.stack([self._pir(frame) for frame in x])
        if "DC_REMOVE" in steps:
            x = x[:, 1:]
        if "BINNING" in steps:
            width, first = self._bin_size(), self.min_bin + np.arange(self.feature_size_per_frame) * self._bin_size()
            x = np.stack([x[:, at:at + width].sum(axis=1) for at in first], axis=1) / (width if self.normalize_bin else 1)
        if "LOG_DB" in steps:
            base = 1.0 if self.log_base == "e" else np.log(float(self.log_base))
            x = self.log_mul * np.log(float(self.log_threshold) + x) / base
        return x

    def _bin_size(self) -> int:
        return self.frame_size // 2 // self.feature_size_per_frame

    def _pir(self, frame: np.ndarray) -> np.ndarray:
        """TensorLab's motion-sensor features: window_count overlapping windows, 25 values each: 16 FFT bins, 4 kurtosis values,
        zero crossings, slope changes, the 2 strongest frequencies and the spectral entropy."""
        from scipy.stats import entropy, kurtosis            # only this preset needs scipy
        step, bins = int(self.frame_size * self.stride_size), self.fft_size // 2 + 1
        size = len(frame) + 7 - self.window_count * step
        cut = sliding_window_view(np.pad(frame, (4, 3)), size)[::step][:self.window_count]
        repeated = np.tile(cut, self.fft_size // size + 1)[:, :self.fft_size]
        fft = np.abs(np.fft.fft(repeated, axis=1))[:, 1:bins].reshape(len(cut), 16, -1).mean(axis=-1)
        chunks = cut[:, :size // self.chunk_size * self.chunk_size].astype(np.float32).reshape(len(cut), -1, self.chunk_size)
        kurt = [[0.0 if np.std(c) < 1e-12 else kurtosis(c, fisher=True, bias=False) for c in row] for row in chunks]
        changes = lambda x: (np.diff(np.sign(x), axis=1) != 0).sum(axis=1) / x.shape[1]
        spectrum = np.abs(np.fft.fft(cut, n=self.fft_size, axis=1))[:, :bins]
        strongest = np.linspace(0, float(self.sampling_rate) / 2, bins)[np.argsort(spectrum[:, 1:], axis=1)[:, -2:] + 1]
        power = spectrum**2
        flat = entropy(power / power.sum(axis=1, keepdims=True), axis=1)
        return np.column_stack([fft, kurt, changes(cut), changes(np.diff(cut, axis=1)), strongest, flat])

    def grid(self) -> tuple[int, int, int]:
        """How a feature row is laid out, for --share: [channels][time steps][values per time step]. One time step = nothing to share."""
        if "PIR_FE" in self.steps:
            return self.variables, self.window_count, 25
        if "RAW_FE" in self.steps or not self.feat_ext_transform:
            return self.variables, self.feature_size_per_frame, 1
        return self.variables, self.num_frame_concat, self.feature_size_per_frame

    def sdk_settings(self, n_outputs: int) -> dict[str, Any]:
        """The #define lines of the SDK's feature_extract library: names and values, None for a plain flag."""
        steps, width = self.steps, self.frame_size
        settings: dict[str, Any] = {define: None for step, define in SDK_STEPS.items() if step in steps}
        extra: dict[str, Any] = {}
        if "FFT_FE" in steps:
            width = self.frame_size // 2 + self.min_bin
            extra.update(FE_FFT_STAGES=int(np.log2(self.frame_size)), FE_MIN_FFT_BIN=self.min_bin)
        if "DC_REMOVE" in steps:
            width -= 1
        if "BINNING" in steps:
            width = self.feature_size_per_frame
            extra.update(FE_FFT_BIN_SIZE=self._bin_size(), FE_BIN_NORMALIZE=1 if self.normalize_bin else 0)
        if "LOG_DB" in steps:
            extra.update(FE_LOG_MUL=self.log_mul, FE_LOG_BASE=2.71828183 if self.log_base == "e" else self.log_base,
                         FE_LOG_TOL=float(self.log_threshold))
        if "CONCAT" in steps:
            extra.update(FE_NUM_FRAME_CONCAT=self.num_frame_concat)
        settings.update(FE_VARIABLES=self.variables, FE_FRAME_SIZE=self.frame_size, FE_HL=1, FE_FEATURE_SIZE_PER_FRAME=width,
                        FE_STACKING_CHANNELS=self.variables,
                        FE_STACKING_FRAME_WIDTH=width * self.num_frame_concat if "CONCAT" in steps else self.frame_size)
        if self.scale or not self.feat_ext_transform:
            extra["FE_SCALE"] = self.scale if self.feat_ext_transform else 1
        return {**settings, "FE_NN_OUT_SIZE": n_outputs, "FE_OFFSET": 0, **extra}
