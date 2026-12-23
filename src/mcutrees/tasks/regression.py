"""Regression: one number per feature row.

    <dataset>/files/<recording>.csv      one column per signal, the target in the last column (TensorLab's layout)

The target of a feature row is the mean of the target column over the samples the row is made from, as in TensorLab.
"""

from pathlib import Path

import numpy as np
from sklearn import metrics as M
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from ..errors import DataError
from ..train import Algorithm, standard
from .base import Task, recordings_in

LEAF = {"low": 1, "high": 50, "log": True}
RANGES = 4               # the test vectors come from this many ranges of the target, with about the same number of rows


class Regression(Task):
    name = "regression"
    algorithms = {a.name: a for a in (
        Algorithm("decision_tree", standard.decision_tree_regressor, DecisionTreeRegressor().get_params(),
                  {"max_depth": [3, 12], "min_samples_leaf": LEAF}),
        Algorithm("random_forest", standard.random_forest_regressor, RandomForestRegressor().get_params(),
                  {"n_estimators": [5, 40], "max_depth": [4, 10], "min_samples_leaf": {**LEAF, "high": 30},
                   "max_features": {"choice": ["sqrt", 0.3, 1.0]}}),
        Algorithm("gradient_boosting", standard.gradient_boosting_regressor, HistGradientBoostingRegressor().get_params(),
                  {"max_iter": [20, 150], "max_depth": [2, 6], "max_leaf_nodes": {"low": 4, "high": 31, "log": True},
                   "learning_rate": {"low": 0.05, "high": 0.5, "log": True}, "min_samples_leaf": LEAF}))}

    # ---- data
    folder, layout = "files", "files/<recording>.csv"

    def recordings(self, base: Path) -> dict[str, list[Path]]:
        return {"": recordings_in(base)}

    def columns(self, recording):
        if recording.shape[1] < 2:
            raise DataError("regression needs at least one signal column, and the target in the last column")
        return recording[:, :-1], recording[:, -1]

    def targets(self, name, classes, target, extractor, rows):
        return extractor.samples(target).mean(axis=1)

    def check(self, y, classes):
        if len(np.unique(y)) < 2:
            raise DataError("the target has the same value in every row of the train split")

    # ---- quality: a lower error is better, and the tolerance is a share of the lowest error
    metrics = ("r2", "rmse", "mae")
    headline = {"r2": "test R2", "rmse": "test RMSE", "mae": "test MAE"}
    tune_metrics, default_metric, default_tolerance = ("rmse", "mae"), "rmse", 0.02

    def score(self, y, outputs):
        error = outputs - y
        return dict(rows=int(len(y)), r2=float(M.r2_score(y, outputs)) if len(y) > 1 else float("nan"),
                    rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(np.abs(error))))

    def rank(self, score):
        return -score

    def good_enough(self, best, tolerance):
        return best * (1 + tolerance)

    def rule(self, metric, tolerance):
        return f"the smallest one whose val {metric} is at most {100 * tolerance:g}% above the lowest"

    # ---- report
    plot_file, plot_title = "predictions.png", "Predicted against true values, and the errors"

    def describe(self, classes):
        return "target: the last column of the files, averaged over the samples of a row"

    def plot_data(self, y, outputs, classes):
        return y, outputs

    def draw(self, left, right, algorithm, data):
        y, answers = data
        ends = [min(y.min(), answers.min()), max(y.max(), answers.max())]
        left.scatter(y, answers, s=4, alpha=0.3)
        left.plot(ends, ends, "k:", lw=1)
        left.set(xlabel="true value", ylabel="predicted value", title=f"{algorithm}: test split")
        right.hist(answers - y, bins=50)
        right.axvline(0, color="k", ls=":", lw=1)
        right.set(xlabel="predicted - true", ylabel="test rows", title=f"{algorithm}: error")

    # ---- test vector
    answer, answer_type, answer_format = "value", "float", "%.9g"

    def strata(self, y, classes):
        limits = np.quantile(y, np.linspace(0, 1, RANGES + 1)[1:-1])
        return np.searchsorted(limits, y), [f"Target range {k + 1} of {RANGES}" for k in range(RANGES)]
