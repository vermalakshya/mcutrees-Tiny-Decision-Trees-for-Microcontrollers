"""Forecasting: the next values of one signal, from a window of past samples.

    <dataset>/files/<recording>.csv      one column per signal (TensorLab's layout)

A feature row is a window of raw samples and its target is the signal in the `horizon` steps right after the window, as in
TensorLab. When the signal is one of the inputs, the trees learn how far it moves away from its newest sample, which the C code
adds back: trees cannot answer outside the range they were trained on, and this way that range is the one of the change.
Every report also shows how good it is to simply repeat the newest sample ("last value"). A model has to beat that.
"""

from dataclasses import replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..errors import ConfigError, DataError
from ..report import fmt, table
from ..train import Algorithm, joint_boosting
from .regression import Regression


class Forecasting(Regression):
    name = "forecasting"
    algorithms = {**Regression.algorithms, "gradient_boosting": Algorithm(
        "gradient_boosting", joint_boosting.fit, joint_boosting.DEFAULTS, Regression.algorithms["gradient_boosting"].space)}

    def __init__(self, target: int = 0, horizon: int = 1, newest: int | None = None) -> None:
        self.target, self.horizon = target, horizon
        self.newest = newest             # the feature that is the newest sample of the target; None: the target is not an input

    def configured(self, cfg):
        target, horizon = cfg["forecast"]["target"], cfg["forecast"]["horizon"]
        horizon = 1 if horizon is None else horizon
        for key, value, least in (("target", target, 0), ("horizon", horizon, 1)):
            if not isinstance(value, int) or isinstance(value, bool) or value < least:
                raise ConfigError(f"forecast.{key} must be a whole number of at least {least}"
                                  + (" (the column to predict, the first one is 0)" if key == "target" else " (steps ahead)"))
        if not isinstance(cfg["features"], dict):
            raise ConfigError("features: forecasting uses raw windows, {frame_size, stride_size}, as in TensorLab")
        channels, size = cfg.get("channels"), cfg["features"].get("frame_size")
        inputs = channels if isinstance(channels, list) else range(target + 1 if channels is None else channels)
        is_input = target in inputs and isinstance(size, int)            # a wrong frame_size is reported by fe/
        return Forecasting(target, horizon, (list(inputs).index(target) + 1) * size - 1 if is_input else None)

    # ---- data
    def columns(self, recording):
        if recording.shape[1] <= self.target:
            raise DataError(f"forecast.target is column {self.target}, but there are only {recording.shape[1]} signal columns "
                            "(the first is 0)")
        return recording, recording[:, self.target]

    def targets(self, name, classes, target, extractor, rows):
        future = extractor.after_windows(target)
        if len(future) < self.horizon:
            raise ValueError(f"too short for one frame and {self.horizon} more steps")
        return sliding_window_view(future, self.horizon)[::extractor.stride]

    # ---- training
    def fit(self, algorithm, params, X, y, seed):
        if self.newest is not None:
            y = y - X[:, [self.newest]]
        return replace(algorithm.fit(params, X, y, seed), kind="forecast", newest=self.newest)

    # ---- quality
    metrics = ("rmse", "last_value_rmse", "mae", "smape", "r2")
    headline = {"rmse": "test RMSE", "last_value_rmse": "RMSE of the last value", "smape": "test SMAPE (%)", "r2": "test R2"}

    def outputs(self, forest, X):
        """(the forecasts, the newest sample of every row)."""
        return forest.predict(X), np.full(len(X), np.nan) if self.newest is None else X[:, self.newest]

    def score(self, y, outputs):
        answers, newest = outputs
        by_step = lambda error: np.sqrt(np.mean(error**2, axis=0)).tolist()
        last, size = newest[:, None] - y, np.abs(y) + np.abs(answers)
        smape = np.divide(2 * np.abs(answers - y), size, out=np.zeros_like(y), where=size > 0)
        return dict(super().score(y, answers), last_value_rmse=float(np.sqrt(np.mean(last**2))), smape=float(100 * smape.mean()),
                    steps=by_step(answers - y), last_value_steps=by_step(last))

    # ---- report
    plot_title = "The furthest step: predicted against true values, and the errors"

    def describe(self, classes):
        return (f"target: column {self.target}, the {self.horizon} step(s) after the window"
                + ("" if self.newest is None else "; the trees predict the change from the newest sample")
                + "; last value = repeating the newest sample as the forecast")

    def details(self, result):
        rows = zip(result["test"]["steps"], result["test"]["last_value_steps"])
        return ["Test RMSE by steps ahead:", ""] + table(["step", "model", "last value"], [[k, fmt(a), fmt(b)] for k, (a, b) in enumerate(rows, 1)])

    def plot_data(self, y, outputs, classes):
        return y[:, -1], outputs[0][:, -1]

    # ---- test vector
    def strata(self, y, classes):
        return super().strata(y[:, -1], classes)
