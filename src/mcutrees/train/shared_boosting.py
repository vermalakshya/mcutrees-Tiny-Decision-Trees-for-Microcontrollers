"""Gradient boosting with trees that are shared over time (run.py --share). docs/shared_trees.md explains it.

Every tree looks at a short window of the recording. The same tree is used at every position of the window and its scores
are added up, so the leaf scores are fitted to that sum: a leaf that is reached three times counts three times.
  --share            : one tree per class in every round, one 8-bit score in each leaf
  --compress --share : one tree per round, a 4-bit score for every class in each leaf (as in compressed_boosting.py)
All trees are complete (every path asks max_depth questions), so a question needs no pointer to the next one: 4 bytes
(6 if a time step has more than 254 numbers).
"""

from typing import Any

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from ..ir import probability
from ..shared import CHUNK, SharedForest, Window, fit_scale, numbers
from .common import BINS, FOUR_BIT, round_half_away, small_scores, tree_from_bins

VIEWS = 20_000          # windows (a row at one position, drawn anew each time) that choose the questions of one tree
PAIRS = 64              # differences of two numbers that are offered as questions, drawn once per model
EIGHT_BIT = 127
# The parameters. grid = [channels, time steps, values per time step] comes from the feature preset; window = time steps a tree
# sees; the others mean the same as in compressed_boosting.py.
DEFAULTS = {"grid": None, "window": 1, "max_iter": 40, "max_depth": 4, "learning_rate": 0.3, "min_samples_leaf": 20,
            "l2_regularization": 1.0, "max_features": 0.5}


def fit(X: np.ndarray, y: np.ndarray, params: dict[str, Any], seed: int, compress: bool = False) -> SharedForest:
    p = {**DEFAULTS, **params}
    if not p["grid"] or np.prod(p["grid"]) != X.shape[1]:
        raise ValueError(f"grid {p['grid']} does not describe {X.shape[1]} features")
    if not 1 <= p["max_depth"] <= 8 or p["window"] < 1:
        raise ValueError("shared trees need max_depth 1 to 8 and window of at least 1")
    window, rng = Window.make(p["grid"], p["window"]), np.random.default_rng(seed)
    K = int(y.max()) + 1
    outs = 1 if K == 2 else K                                # two classes: one score, positive = class 1
    per_round = [-1] if compress and outs > 1 else range(outs)      # what each tree of a round adds to: one score, or -1 = all
    a = rng.integers(0, window.size, PAIRS if window.size > 1 else 0)
    pairs = np.stack([a, (a + rng.integers(1, max(window.size, 2), len(a))) % window.size], axis=1)
    some = X[np.sort(rng.choice(len(X), min(len(X), 4000), replace=False))]
    scale, centre = fit_scale(some, window.grid)
    see = lambda rows: numbers(rows, window, scale, centre, pairs)
    edges, binned = _bin(X, see, some, window.positions, rng)

    target = np.eye(K, dtype=np.float32)[y] if outs > 1 else (y == 1).astype(np.float32)[:, None]
    mean = target.mean(axis=0)
    base = np.log(mean) if outs > 1 else np.log(mean / (1 - mean))
    score = np.tile(base, (len(y), 1))
    grown = []                                               # (fitted tree, class it adds to or -1, leaf scores / step, log2 step)
    for _ in range(p["max_iter"]):
        prob = probability(score)
        gradient, hessian = (prob - target).astype(np.float32), np.maximum(prob * (1 - prob), 1e-6).astype(np.float32)
        step, useful = np.zeros_like(score), False
        for out in per_round:
            g, h = (gradient, hessian) if out < 0 else (gradient[:, [out]], hessian[:, [out]])
            tree, leaf_of = _grow(binned, g, p, window.positions, rng)
            useful |= tree.node_count > 1
            hits = np.bincount((leaf_of.reshape(len(y), -1) + np.arange(len(y))[:, None] * tree.node_count).ravel(),
                               minlength=len(y) * tree.node_count).reshape(len(y), -1)
            ids = np.flatnonzero(tree.children_left < 0)
            hits = hits[:, ids].astype(np.float32)           # how often each row reaches each leaf
            values = _leaf_scores(hits, g, h, p["l2_regularization"]) * p["learning_rate"]
            if out < 0:
                values -= values.mean(axis=1, keepdims=True)  # adding a constant to every class changes nothing
            q, exponent = small_scores(values, hits.sum(axis=0), FOUR_BIT if out < 0 else EIGHT_BIT)
            step[:, slice(None) if out < 0 else [out]] += hits @ (q * 2.0**exponent)
            grown.append((tree, out, q, exponent))
        if not useful and len(grown) > len(per_round):          # nothing left to learn
            break
        score += step
    shift = max(0, -min(exponent for *_, exponent in grown))
    trees = tuple(tree_from_bins(t, q.astype(np.int64) << (exponent + shift), edges, out) for t, out, q, exponent in grown)
    return SharedForest("gbt", X.shape[1], K, trees, round_half_away(base * 2.0**shift).astype(np.int32), shift,
                        window=window, scale=scale, centre=centre, pairs=pairs)


def _bin(X, see, some, positions: int, rng) -> tuple[list[np.ndarray], np.ndarray]:
    """Split points of every number, and the bin (uint8) of every number of every window: "number > edges[b]" is "bin > b"."""
    sample = see(some)
    sample = sample[np.sort(rng.choice(len(sample), min(len(sample), 20_000), replace=False))]
    points, every = np.linspace(0, 1, BINS + 1)[1:-1], np.arange(-32768, 32768)
    edges = [np.unique(np.floor(np.quantile(column, points)).astype(np.int64)) for column in sample.T]
    table = np.stack([np.searchsorted(e, every, side="left") for e in edges]).astype(np.uint8)
    out = np.empty((len(X) * positions, len(edges)), dtype=np.uint8)
    for start in range(0, len(X), CHUNK):
        part = see(X[start:start + CHUNK])
        out[start * positions:start * positions + len(part)] = table[np.arange(len(edges)), part.astype(np.int64) + 32768]
    return edges, out


def _grow(binned: np.ndarray, gradient: np.ndarray, p: dict, positions: int, rng):
    """One tree on the errors of random windows; then the node every window ends in."""
    rows = rng.choice(len(binned), min(len(binned), VIEWS), replace=False)
    tree = DecisionTreeRegressor(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
                                 random_state=int(rng.integers(2**31))).fit(binned[rows], -gradient[rows // positions]).tree_
    leaf = tree.children_left < 0
    feature, bin_ = np.where(leaf, 0, tree.feature), np.where(leaf, 255, np.floor(tree.threshold)).astype(np.uint8)
    here = np.arange(tree.node_count)
    children = np.stack([np.where(leaf, here, tree.children_left), np.where(leaf, here, tree.children_right)], axis=1).ravel()
    node, flat, start = np.zeros(len(binned), dtype=np.int64), binned.ravel(), np.arange(len(binned)) * binned.shape[1]
    for _ in range(tree.max_depth):
        node = children[2 * node + (flat[start + feature[node]] > bin_[node])]
    return tree, node


def _leaf_scores(hits, gradient, hessian, l2: float) -> np.ndarray:
    """[leaves, outputs]: the Newton step for all leaves of the tree together, because a row can reach several of them."""
    keep = l2 * np.eye(hits.shape[1])
    return np.stack([np.linalg.solve((hits.T @ (hits * h[:, None])).astype(np.float64) + keep, -(hits.T @ g).astype(np.float64))
                     for g, h in zip(gradient.T, hessian.T)], axis=1)
