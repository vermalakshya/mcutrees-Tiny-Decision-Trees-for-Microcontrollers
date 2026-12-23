"""What one kind of problem has to say about itself. Everything else (features, search, C code, memory, timing, the frame of the
report) is shared by all of them.

A new kind of problem is one new file with a subclass of Task, listed in tasks/__init__.py.
"""

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..errors import ConfigError
from ..ir import Forest
from ..train import Algorithm

EXTENSIONS = (".csv", ".txt", ".wav", ".npy")


def recordings_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)


class Task:
    name: str                              # `task:` in an experiment file
    algorithms: dict[str, Algorithm]       # what model.algorithm can list

    def configured(self, cfg: dict) -> "Task":
        """This task with its own settings from the experiment, for tasks that have any."""
        if any(value is not None for value in cfg["forecast"].values()):
            raise ConfigError("forecast: is only for task: forecasting")
        return self

    # ---- data
    folder: str                            # the folder of a dataset that holds its recordings ...
    layout: str                            # ... and how they are arranged in it

    def recordings(self, base: Path) -> dict[str, list[Path]]:
        """The recordings by class. A random split takes its share from every class. Without classes: one entry named ""."""
        raise NotImplementedError

    def columns(self, recording: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The columns of a recording: (signals, target or None)."""
        return recording, None

    def targets(self, name: str, classes: list[str], target: np.ndarray | None, extractor, rows: int) -> np.ndarray:
        """What the model has to answer for each of the feature rows of (a piece of) the recording `name`. It can be shorter than
        `rows`: the last rows of a recording are left out when they have no target."""
        raise NotImplementedError

    def check(self, y: np.ndarray, classes: list[str]) -> None:
        """Refuse training targets that nothing can be learned from."""
        raise NotImplementedError

    # ---- training
    def fit(self, algorithm: Algorithm, params: dict, X: np.ndarray, y: np.ndarray, seed: int) -> Forest:
        return algorithm.fit(params, X, y, seed)

    # ---- quality
    metrics: tuple[str, ...]               # in the report
    headline: dict[str, str]               # metric -> its column title where algorithms are compared, the main ones first
    tune_metrics: tuple[str, ...]          # allowed as tune.metric
    default_metric: str
    default_tolerance: float

    def outputs(self, forest: Forest, X: np.ndarray):
        """The answers of a model, in the form score() and plot_data() take."""
        return forest.predict(X)

    def score(self, y: np.ndarray, outputs) -> dict:
        """Every metric for one set of rows."""
        raise NotImplementedError

    def rank(self, score: float) -> float:
        """A score as a number that is higher for a better model."""
        raise NotImplementedError

    def good_enough(self, best: float, tolerance: float) -> float:
        """The lowest rank that counts as being as good as the best one."""
        raise NotImplementedError

    def rule(self, metric: str, tolerance: float) -> str:
        """In words, which model pick() chooses."""
        raise NotImplementedError

    def pick(self, rows: list[dict], size: Callable[[dict], float], tolerance: float) -> dict | None:
        """The smallest row whose "score" is good enough; None if no row has a score."""
        ranked = [(self.rank(row["score"]), row) for row in rows if not math.isnan(row["score"])]
        if not ranked:
            return None
        least = self.good_enough(max(rank for rank, _ in ranked), tolerance)
        return min((pair for pair in ranked if pair[0] >= least), key=lambda pair: (size(pair[1]), -pair[0]))[1]

    # ---- report
    plot_file: str
    plot_title: str

    def describe(self, classes: list[str]) -> str:
        """What the model answers."""
        raise NotImplementedError

    def details(self, result: dict) -> list[str]:
        """More lines for the quality section of an algorithm."""
        return []

    def plot_data(self, y: np.ndarray, outputs, classes: list[str]):
        """What draw() needs."""
        raise NotImplementedError

    def draw(self, left, right, algorithm: str, data) -> None:
        """The two plots of one algorithm, on matplotlib axes."""
        raise NotImplementedError

    # ---- test vector
    answer: str                            # what predict() returns, in one word
    answer_type: str                       # its C type ...
    answer_format: str                     # ... and how to print it

    def strata(self, y: np.ndarray, classes: list[str]) -> tuple[np.ndarray, list[str]]:
        """(group number of every row, group names). Every group gives a few test vectors."""
        raise NotImplementedError

    def is_right(self, y: np.ndarray, answers: np.ndarray) -> np.ndarray:
        """Which rows the model gets right. Only those become test vectors, if there are enough."""
        return np.ones(len(y), dtype=bool)

    # ---- the options --compress and --share
    def use_mode(self, cfg: dict, grid: tuple[int, int, int], compress: bool, share: bool) -> str | None:
        """Turn the experiment into its --compress and/or --share version. Returns why that is not possible, or None."""
        return f"{'--compress' if compress else '--share'} is not available for {self.name}"
