"""Gradient boosting for forecasts: every tree predicts all future steps at once.

scikit-learn's boosting has one output, so a forecast of 10 steps would need 10 models. Here a round grows one tree whose leaves
hold a value for every step: about the same accuracy in a third of the flash for 10 steps.
"""

from typing import Any

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from ..ir import Forest
from .standard import VALUE_SHIFTS, scaled_forest

ROWS = 10_000           # rows, drawn anew for every tree: keeps big datasets fast
# They mean the same as in scikit-learn's HistGradientBoostingRegressor
DEFAULTS = {"max_iter": 60, "max_depth": 5, "max_leaf_nodes": 16, "learning_rate": 0.2, "min_samples_leaf": 10, "max_features": 1.0}


def fit(X: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int) -> Forest:
    p = {**DEFAULTS, **params}
    rounds, rate = p.pop("max_iter"), p.pop("learning_rate")
    rng, base, nodes = np.random.default_rng(seed), y.mean(axis=0), []
    rest = y - base
    for number in range(rounds):
        rows = rng.choice(len(X), ROWS, replace=False) if len(X) > ROWS else slice(None)
        tree = DecisionTreeRegressor(random_state=seed + number, **p).fit(X[rows], rest[rows])
        rest -= rate * tree.predict(X).reshape(rest.shape)
        t = tree.tree_
        nodes.append((-1, t.feature, t.threshold, t.children_left, t.children_right, rate * t.value[:, :, 0]))
    return scaled_forest("value", X.shape[1], 0, nodes, base, VALUE_SHIFTS)
