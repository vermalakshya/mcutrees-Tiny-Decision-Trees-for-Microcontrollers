"""What the trainers share: leaf rounding, float32 thresholds, and fitted scikit-learn trees -> model trees."""

import numpy as np

from ..ir import Tree


BINS = 128              # split points tried per feature by compressed and shared boosting
FOUR_BIT = 7            # a 4-bit leaf score is -7..7
MIN_EXPONENT = -12      # finest leaf step, 2**-12


def round_half_away(v: np.ndarray) -> np.ndarray:
    return np.sign(v) * np.floor(np.abs(v) + 0.5)


def snap_thresholds(t64: np.ndarray) -> np.ndarray:
    """float32 T with (x <= t64) == (x <= T) for every float32 x. Also turns -0.0 into 0.0: the C compares bit patterns."""
    t32 = t64.astype(np.float32)
    high = t32 > t64
    t32[high] = np.nextafter(t32[high], np.float32(-np.inf))
    t32[t32 == 0.0] = 0.0
    return t32


def tree_from_arrays(feature, threshold, left, right, value, out: int) -> Tree:
    """Arrays from a fitted library tree; `leaf` rows are those without children."""
    left, right, feature = (np.asarray(a, np.int64) for a in (left, right, feature))   # scikit-learn stores some as unsigned
    leaf = left < 0
    return Tree(
        feature=np.where(leaf, -1, feature).astype(np.int32),
        threshold=snap_thresholds(np.where(leaf, 0.0, threshold)),
        left=np.where(leaf, -1, left).astype(np.int32),
        right=np.where(leaf, -1, right).astype(np.int32),
        value=np.where(leaf[:, None], value, 0).astype(np.int32),
        out=out,
    )


def tree_from_bins(t, leaf_scores: np.ndarray, edges: list[np.ndarray], out: int) -> Tree:
    """A tree fitted on bin numbers: "bin > b" is the same as "feature > edges[b]". One row of leaf_scores per leaf, in node order."""
    leaf = t.children_left < 0
    threshold = np.zeros(t.node_count)
    threshold[~leaf] = [edges[f][int(b)] for f, b in zip(t.feature[~leaf], t.threshold[~leaf])]
    value = np.zeros((t.node_count, leaf_scores.shape[1]), dtype=np.int64)
    value[leaf] = leaf_scores
    return tree_from_arrays(t.feature, threshold, t.children_left, t.children_right, value, out)


def sample_rows(y: np.ndarray, most: int, rng: np.random.Generator) -> np.ndarray:
    """At most `most` random rows (a few more if a class would be missing)."""
    if len(y) <= most:
        return np.arange(len(y))
    return np.union1d(rng.choice(len(y), most, replace=False), np.unique(y, return_index=True)[1])


def small_scores(values: np.ndarray, count: np.ndarray, most: int) -> tuple[np.ndarray, int]:
    """(whole numbers -most..most, exponent) with values ~ numbers * 2**exponent: the step with the least error over the training rows."""
    largest = max(float(np.abs(values).max()), 1e-9)
    top = int(np.ceil(np.log2(largest / most)))
    options = []
    for exponent in sorted({max(top - i, MIN_EXPONENT) for i in range(3)}, reverse=True):
        q = np.clip(np.round(values / 2.0**exponent), -most, most)
        options.append((float((count[:, None] * (values - q * 2.0**exponent)**2).sum()), q, exponent))
    return min(options, key=lambda o: o[0])[1:]
