"""Tree ensemble in a device-ready, integer-exact form: what every trainer produces and the C generator reads.

Split rule: go RIGHT when x[feature] > threshold, else left. Features are float32.
Leaf arithmetic is integer, so tree order never changes a result and the generated C gives exactly the scores of
`Forest.scores`:
  gbt: integer leaves scaled by 2**leaf_shift; each tree adds to one score (one score per class, or one if binary)
  rf : uint8 class probabilities; each tree adds to every score (a decision tree is a forest of one tree)
  value: regression. Integer leaves scaled by 2**leaf_shift that all add to one score; the answer is score / 2**leaf_shift
  forecast: the same with one score per future step; the answers are score / 2**leaf_shift + x[newest]
Classification answers the class with the largest score (ties go to the lowest index), or score > 0 when there is a single score.
"""

from dataclasses import dataclass, field

import numpy as np


def probability(scores: np.ndarray) -> np.ndarray:
    """Boosting scores -> probabilities: softmax, or with a single score the sigmoid (the probability of class 1)."""
    if scores.shape[1] == 1:
        return 1 / (1 + np.exp(-scores))
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class Tree:
    feature: np.ndarray      # int32 [n]; -1 on leaves
    threshold: np.ndarray    # float32 [n]; 0 on leaves
    left: np.ndarray         # int32 [n]; -1 on leaves
    right: np.ndarray        # int32 [n]; -1 on leaves
    value: np.ndarray        # int32 [n, w]; meaningful on leaves
    out: int                 # w == 1: the score this tree adds to; w == n_scores: -1

    @property
    def depth(self) -> int:
        deepest, stack = 0, [(0, 0)]
        while stack:
            node, level = stack.pop()
            if self.feature[node] < 0:
                deepest = max(deepest, level)
            else:
                stack += [(int(self.left[node]), level + 1), (int(self.right[node]), level + 1)]
        return deepest

    def leaf_values(self, X: np.ndarray) -> np.ndarray:
        """The leaf row each sample ends in, [n_samples, width]."""
        rows = np.arange(len(X))
        node = np.zeros(len(X), dtype=np.int64)
        while True:
            feature = self.feature[node]
            live = feature >= 0
            if not live.any():
                return self.value[node]
            i, cur = rows[live], node[live]
            node[live] = np.where(X[i, feature[live]] > self.threshold[cur], self.right[cur], self.left[cur])


@dataclass(frozen=True)
class Forest:
    kind: str                # "gbt" | "rf" | "value" | "forecast"
    n_features: int
    n_classes: int           # 0: the answer is a number
    trees: tuple[Tree, ...]
    base: np.ndarray         # int32 [n_scores], initial accumulator
    leaf_shift: int
    newest: int | None = field(default=None, kw_only=True)    # forecast: the feature that is added to every answer, if any

    @property
    def n_scores(self) -> int:
        return len(self.base)

    @property
    def n_splits(self) -> int:
        return sum(int((t.feature >= 0).sum()) for t in self.trees)

    @property
    def max_depth(self) -> int:
        return max(t.depth for t in self.trees)

    def scores(self, X: np.ndarray) -> np.ndarray:
        """Integer scores [n_samples, n_scores], the same arithmetic as the generated C."""
        out = np.tile(self.base.astype(np.int64), (len(X), 1))
        for tree in self.trees:
            values = tree.leaf_values(X)
            if tree.out < 0:
                out += values
            else:
                out[:, tree.out] += values[:, 0]
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        """What the generated predict() returns: the class index, the float32 value or the float32 forecast [n_samples, steps]."""
        s = self.scores(X)
        if self.kind == "forecast":
            change = s.astype(np.float32) * np.float32(2.0**-self.leaf_shift)
            return change if self.newest is None else X[:, [self.newest]].astype(np.float32) + change
        if self.kind == "value":
            return s[:, 0].astype(np.float32) * np.float32(2.0**-self.leaf_shift)
        return (s[:, 0] > 0).astype(np.int64) if s.shape[1] == 1 else s.argmax(axis=1)

    def proba(self, X: np.ndarray) -> np.ndarray:
        """Class probabilities [n_samples, n_classes] from the integer scores the device computes.
        rf: the average of the leaves' uint8 probabilities. gbt: softmax (sigmoid if binary) of the scaled scores."""
        s = self.scores(X).astype(np.float64)
        if self.kind == "rf":
            return s / np.maximum(s.sum(axis=1, keepdims=True), 1.0)
        p = probability(s / 2.0**self.leaf_shift)
        return p if p.shape[1] > 1 else np.column_stack([1.0 - p, p])

    passes = 1               # how often the trees run for one answer; more than once for a SharedForest

    def validate(self) -> None:
        """Refuse a model whose scores could overflow int32 on the device."""
        most = np.abs(self.base.astype(np.int64))
        for t in self.trees:
            most[slice(None) if t.out < 0 else slice(t.out, t.out + 1)] += self.passes * np.abs(t.value.astype(np.int64)).max(axis=0)
        if most.max() > 2**31 - 1:
            raise ValueError("invalid model: the score accumulator can overflow int32")
