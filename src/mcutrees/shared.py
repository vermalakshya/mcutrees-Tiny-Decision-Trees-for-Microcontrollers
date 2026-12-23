"""Models whose trees are shared over time (run.py --share). docs/shared_trees.md explains them.

A tree looks at a short piece of the recording, the window. The same trees run on the window at every position and all their
scores are added up. The feature vector is the normal one, read as [channel][time][value]; for example 8 FFT frames of 16
bins for 3 channels are [3][8][16].

The trees do not see the float features but 16-bit whole numbers: feature * 2**e (the fraction is dropped) - centre. A
question is "number a > t" or "number a - number b > t", which fits in 4 bytes (6 if a time step has more than 254 numbers).
All of it is exact, so the generated C gives exactly these scores.
"""

from dataclasses import dataclass

import numpy as np

from .ir import Forest

LIMIT = 16383           # the whole numbers are -LIMIT..LIMIT, so that a difference of two still fits in 16 bits
NO_PAIR = 255           # "second number" of a question about a single number
NO_PAIR_WIDE = 65535    # the same for wide windows, whose questions hold 2-byte instead of 1-byte numbers
WIDE = 1024             # most numbers in a wide window: they are on the stack, 2 bytes each
CHUNK = 4096            # rows handled at once, to keep the memory small


@dataclass(frozen=True)
class Window:
    grid: tuple[int, int, int]       # the feature vector: channels, time steps, values per time step
    length: int                      # time steps from the first to the last one a tree can see
    stride: int                      # time steps from one position to the next
    spacing: int                     # 1 = every time step of the window, 2 = every second one, ...

    @staticmethod
    def make(grid, length: int) -> "Window":
        """Positions a third of the window apart. A window with too many numbers for 1-byte indices is thinned out.
        If even one time step has too many, the window is wide."""
        channels, steps, values = grid
        most = NO_PAIR - 1 if channels * values < NO_PAIR else WIDE
        if channels * values > most:
            raise ValueError(f"shared trees can look at {WIDE} numbers per time step, this preset gives {channels * values}")
        length = min(length, steps)
        spacing = 1
        while len(range(0, length, spacing)) * channels * values > most:
            spacing += 1
        return Window(tuple(grid), length, max(1, -(-length // 3)), spacing)

    @property
    def positions(self) -> int:
        return (self.grid[1] - self.length) // self.stride + 1

    @property
    def times(self) -> int:
        """Time steps a tree sees at one position."""
        return len(range(0, self.length, self.spacing))

    @property
    def size(self) -> int:
        """Numbers a tree can ask about at one position, [channel][time][value]."""
        return self.grid[0] * self.times * self.grid[2]

    @property
    def wide(self) -> bool:
        return self.size >= NO_PAIR

    def index(self) -> np.ndarray:
        """[positions, size]: where each number of the window is in the feature vector."""
        channels, steps, values = self.grid
        c, t, v = np.meshgrid(np.arange(channels), np.arange(self.times) * self.spacing, np.arange(values), indexing="ij")
        first = (c * steps + t) * values + v
        return first.ravel()[None, :] + (np.arange(self.positions) * self.stride * values)[:, None]


@dataclass(frozen=True)
class SharedForest(Forest):
    """Forest.trees ask about window numbers (features 0 .. size-1) and differences of two of them (size + i: pairs[i])."""
    window: Window
    scale: np.ndarray      # float32 powers of two: one per channel, or one per channel and value
    centre: np.ndarray     # int32, same shape
    pairs: np.ndarray      # int [n, 2]

    def numbers(self, X: np.ndarray) -> np.ndarray:
        """What the trees see: int [rows * positions, size + pairs]."""
        return numbers(X, self.window, self.scale, self.centre, self.pairs)

    def scores(self, X: np.ndarray) -> np.ndarray:
        base = self.base.astype(np.int64)
        out = np.tile(base, (len(X), 1))
        for start in range(0, len(X), CHUNK):
            part = super().scores(self.numbers(X[start:start + CHUNK])) - base
            out[start:start + CHUNK] += part.reshape(-1, self.window.positions, self.n_scores).sum(axis=1)
        return out

    @property
    def passes(self) -> int:
        return self.window.positions


def fit_scale(X: np.ndarray, grid) -> tuple[np.ndarray, np.ndarray]:
    """(scale, centre) that spread the features of some training rows over the 16-bit range, with room for twice the usual values.
    One pair per channel; one per channel and value if the values of a time step have very different sizes."""
    channels, _, values = grid
    cells = np.asarray(X, np.float64).reshape(len(X), *grid)

    def fit(axes):
        low, high = np.quantile(cells, [0.001, 0.999], axis=axes)
        middle, half = (low + high) / 2, np.maximum((high - low) / 2, 1e-9)
        exponent = np.floor(np.log2(LIMIT / (2 * half)))
        exponent = np.minimum(exponent, np.floor(np.log2(2.0**23 / np.maximum(np.abs(middle), 1e-9))))     # float32 has 24 bits
        return np.clip(exponent, -40, 40), middle

    exponent, middle = fit((0, 2, 3))
    fine, fine_middle = fit((0, 2))
    if values > 1 and (fine - exponent[:, None]).max() > 5:
        exponent, middle = fine, fine_middle
    return (2.0**exponent).astype(np.float32), np.trunc(middle * 2.0**exponent).astype(np.int32)


def numbers(X: np.ndarray, window: Window, scale: np.ndarray, centre: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    channels, steps, values = window.grid
    fit = (channels, 1, -1)
    middle = centre.reshape(fit)
    x = np.asarray(X, np.float32).reshape(len(X), channels, steps, values).astype(np.float64) * scale.reshape(fit)
    whole = (np.trunc(np.clip(x, middle - LIMIT, middle + LIMIT)).astype(np.int32) - middle).reshape(len(X), -1)
    seen = whole[:, window.index()].reshape(-1, window.size)
    return np.concatenate([seen, seen[:, pairs[:, 0]] - seen[:, pairs[:, 1]]], axis=1).astype(np.int16)
