"""The scikit-learn models for classification and regression: decision tree, random forest and histogram gradient boosting."""

from typing import Any

import numpy as np
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..ir import Forest
from .common import round_half_away, tree_from_arrays

CLASS_SHIFTS, VALUE_SHIFTS = (0, 24), (-60, 60)        # allowed powers of two; a target can be of any size


def decision_tree(X: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int) -> Forest:
    model = DecisionTreeClassifier(**{"random_state": seed, **params}).fit(X, y)
    return _from_class_trees([model], X.shape[1])


def random_forest(X: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int) -> Forest:
    model = RandomForestClassifier(**{"n_jobs": -1, "random_state": seed, **params}).fit(X, y)
    return _from_class_trees(model.estimators_, X.shape[1])


def _from_class_trees(models: list[DecisionTreeClassifier], n_features: int) -> Forest:
    """Each leaf holds the class probabilities as uint8."""
    trees = []
    for t in (m.tree_ for m in models):
        p = t.value[:, 0, :]
        probabilities = round_half_away(p / p.sum(axis=1, keepdims=True) * 255)
        trees.append(tree_from_arrays(t.feature, t.threshold, t.children_left, t.children_right, probabilities, -1))
    n_classes = p.shape[1]
    return Forest("rf", n_features, n_classes, tuple(trees), np.zeros(n_classes, np.int32), 0)


def gradient_boosting(X: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int) -> Forest:
    """One regression tree per class per round."""
    model = HistGradientBoostingClassifier(**{"early_stopping": False, "random_state": seed, **params}).fit(X, y)
    return _from_boosting(model, "gbt", X.shape[1], len(model.classes_), CLASS_SHIFTS)


def decision_tree_regressor(X: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int) -> Forest:
    model = DecisionTreeRegressor(**{"random_state": seed, **params}).fit(X, _column(y))
    return _from_value_trees([model], X.shape[1], y)


def random_forest_regressor(X: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int) -> Forest:
    model = RandomForestRegressor(**{"n_jobs": -1, "random_state": seed, **params}).fit(X, _column(y))
    return _from_value_trees(model.estimators_, X.shape[1], y)


def gradient_boosting_regressor(X: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int) -> Forest:
    model = HistGradientBoostingRegressor(**{"early_stopping": False, "random_state": seed, **params}).fit(X, y)
    return _from_boosting(model, "value", X.shape[1], 0, VALUE_SHIFTS)


def _column(y: np.ndarray) -> np.ndarray:
    """One target per row as a plain vector, the way scikit-learn wants it."""
    return y[:, 0] if y.ndim == 2 and y.shape[1] == 1 else y


def _from_value_trees(models: list[DecisionTreeRegressor], n_features: int, y: np.ndarray) -> Forest:
    """The average of the trees as a sum. The leaves hold the distance to the mean of the target, which needs fewer bits."""
    mean = np.atleast_1d(y.mean(axis=0))
    nodes = [(-1, t.feature, t.threshold, t.children_left, t.children_right, (t.value[:, :, 0] - mean) / len(models))
             for t in (m.tree_ for m in models)]
    return scaled_forest("value", n_features, 0, nodes, mean, VALUE_SHIFTS)


def _from_boosting(model, kind: str, n_features: int, n_classes: int, shifts: tuple[int, int]) -> Forest:
    nodes = [(out, n["feature_idx"], n["num_threshold"], np.where(n["is_leaf"] == 1, -1, n["left"].astype(np.int64)), n["right"],
              n["value"][:, None])
             for iteration in model._predictors for out, n in enumerate(p.nodes for p in iteration)]
    base = np.asarray(model._baseline_prediction, dtype=np.float64).reshape(-1)
    return scaled_forest(kind, n_features, n_classes, nodes, base, shifts)


def scaled_forest(kind: str, n_features: int, n_classes: int, nodes: list[tuple], base: np.ndarray,
                  shifts: tuple[int, int]) -> Forest:
    """Integer leaves with one shared power-of-two scale: as fine as 16-bit leaves and the int32 sum of all trees allow.
    nodes: (score it adds to or -1 for all of them, feature, threshold, left, right, value [nodes, scores it adds to]) of every
    tree; left is -1 on leaves."""
    largest = [np.abs(value[left < 0]).max(axis=0) for _, _, _, left, _, value in nodes]
    total = np.abs(base)
    for (out, *_), value in zip(nodes, largest):
        total[slice(None) if out < 0 else slice(out, out + 1)] += value
    room = min(32767.0 / max(float(np.max(largest)), 1e-12), (2**31 - 1024) / max(float(total.max()), 1e-12))
    shift = int(np.clip(np.floor(np.log2(room)), *shifts))
    trees = tuple(tree_from_arrays(feature, threshold, left, right, round_half_away(value * 2.0**shift), out if len(base) > 1 else 0)
                  for out, feature, threshold, left, right, value in nodes)
    return Forest(kind, n_features, n_classes, trees, round_half_away(base * 2.0**shift).astype(np.int32), shift)
