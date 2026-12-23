"""Compressed gradient boosting for 3 or more classes (run.py --compress). docs/multiclass_compression.md explains it.

Normal boosting grows one tree per class in every round. Here a round grows ONE tree and each leaf holds a score for every
class. Those leaves are then stored small, in one of two ways (parameter leaf_patterns):
  0             : every score is a 4-bit number times a power of two that belongs to the tree. The rounding happens while
                  boosting, so later trees correct it.
  16, 32 or 64  : similar leaves share one row of a small score table, and a leaf only stores its row number. The table is
                  refitted afterwards.
The result is an ordinary Forest with vector leaves; the "packed" kernel writes it compactly without changing a value.
"""

import warnings
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from ..ir import Forest, probability
from .common import BINS, FOUR_BIT, round_half_away, sample_rows, small_scores, tree_from_bins

ROWS = 10_000           # rows (drawn anew each time) that choose the splits of one tree and refit the table: keeps big datasets fast
# The parameters; other than leaf_patterns they mean the same as in scikit-learn's HistGradientBoostingClassifier.
# max_features "auto" = a tenth of the features, at least 16, drawn anew for every split.
DEFAULTS = {"max_iter": 60, "max_depth": 5, "max_leaf_nodes": 16, "learning_rate": 0.3, "min_samples_leaf": 5,
            "l2_regularization": 1.0, "max_features": "auto", "leaf_patterns": 0}


def fit(X: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int) -> Forest:
    p = {**DEFAULTS, **params}
    K, patterns = int(y.max()) + 1, p["leaf_patterns"]
    if K < 3:
        raise ValueError("compressed boosting needs 3 or more classes")
    if patterns != 0 and not 2 <= patterns <= 256:
        raise ValueError("leaf_patterns must be 0 (4-bit leaves) or 2 to 256 (rows of the shared score table)")
    if p["max_features"] == "auto":
        p["max_features"] = min(X.shape[1], max(16, X.shape[1] // 10))
    rng = np.random.default_rng(seed)
    points = np.linspace(0, 1, BINS + 1)[1:-1]
    edges = [np.unique(np.quantile(column, points).astype(np.float32)) for column in X[sample_rows(y, ROWS, rng)].T]
    binned = np.stack([np.searchsorted(e, column, side="left") for e, column in zip(edges, X.T)], axis=1).astype(np.float32)
    target = np.eye(K, dtype=np.float32)[y]
    base = np.log(target.mean(axis=0))
    score = np.tile(base, (len(y), 1))
    trees, at = [], []                                       # (fitted tree, leaf scores / step, log2 step); the leaf of every row
    for _ in range(p["max_iter"]):
        prob = probability(score)
        gradient, hessian = prob - target, np.maximum(prob * (1 - prob), 1e-6)
        rows = sample_rows(y, ROWS, rng)
        tree = DecisionTreeRegressor(max_depth=p["max_depth"], max_leaf_nodes=p["max_leaf_nodes"],
                                     min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
                                     random_state=int(rng.integers(2**31))).fit(binned[rows], -gradient[rows]).tree_
        if trees and tree.node_count == 1:                   # nothing left to learn
            break
        leaf = np.searchsorted(np.flatnonzero(tree.children_left < 0), tree.apply(binned))
        count = np.bincount(leaf)
        total = lambda v: np.stack([np.bincount(leaf, v[:, k]) for k in range(K)], axis=1)
        values = -p["learning_rate"] * total(gradient) / (total(hessian) + p["l2_regularization"])
        q, exponent = small_scores(values - values.mean(axis=1, keepdims=True), count, FOUR_BIT)      # adding a constant to every class changes nothing
        score += (q * 2.0**exponent)[leaf]
        trees.append((tree, q, exponent))
        at.append(leaf)
    if patterns:
        leaves, base, shift = _share(trees, at, y, patterns, seed, rng)
    else:
        shift = -min(exponent for *_, exponent in trees)
        leaves = [q.astype(np.int64) << (exponent + shift) for _, q, exponent in trees]
    return Forest("gbt", X.shape[1], K, tuple(tree_from_bins(t, v, edges, -1) for (t, _, _), v in zip(trees, leaves)),
                  round_half_away(base * 2.0**shift).astype(np.int32), shift)


def _share(trees, at, y, patterns: int, seed: int, rng) -> tuple[list[np.ndarray], np.ndarray, int]:
    """Group similar leaves, then refit one score row per group. Returns the leaf scores of every tree, the base and the shift."""
    values = np.concatenate([q * 2.0**exponent for _, q, exponent in trees])
    count = np.concatenate([np.bincount(leaf) for leaf in at])
    groups = min(patterns, len(np.unique(values, axis=0)))
    group = KMeans(groups, n_init=2, random_state=seed).fit(values, sample_weight=np.sqrt(count)).labels_
    start = np.cumsum([0] + [len(q) for _, q, _ in trees])
    rows = sample_rows(y, ROWS, rng)
    hits = np.zeros((len(rows), groups))                     # how often each row of the data lands in each group
    for first, leaf in zip(start, at):
        hits[np.arange(len(rows)), group[first + leaf[rows]]] += 1
    scale = 8.0 / len(trees)                                 # keeps the inputs of the regression near 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # close enough is fine: the table is rounded to int8 anyway
        model = LogisticRegression(C=30.0, max_iter=150).fit(hits * scale, y[rows])
    table = (model.coef_ - model.coef_.mean(axis=0)).T * scale
    shift = int(np.floor(np.log2(127 / np.abs(table).max())))
    table = round_half_away(table * 2.0**shift).astype(np.int64)
    return [table[group[a:b]] for a, b in zip(start, start[1:])], model.intercept_, shift
