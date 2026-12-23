"""test_vector.c in tensorlab's format, for checking the models together with the SDK's feature_extract library.

One file for the whole experiment. Each set has the raw samples of the newest frame (raw_input_test), the feature row the
models see (model_test_input; the earlier frames of it are the history the library starts from) and, per algorithm, that
model's own output for the row: golden_output_<algorithm> (the integer scores of <prefix>_scores()) and
golden_class_<algorithm> or, for regression and forecasting, golden_value_<algorithm> (what <prefix>_predict() returns).
"""

import textwrap
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..data import Data, read_signal
from ..ir import Forest
from ..shared import SharedForest
from ..tasks import Task

PER_GROUP = 2           # test rows of every class or, for regression, of every range of the target


def margins(forest: Forest, X: np.ndarray) -> np.ndarray:
    """How far each row is from flipping a split on its way through the trees: the smallest |x - threshold| relative to
    max(1, |threshold|). The answer for a row close to a threshold could change with the rounding of the device's FFT."""
    if isinstance(forest, SharedForest):                 # its trees read whole numbers, at every position; t + 0.5 is between two of them
        trees = tuple(replace(t, threshold=t.threshold + 0.5) for t in forest.trees)
        inner = Forest(forest.kind, 0, forest.n_classes, trees, forest.base, forest.leaf_shift)
        return margins(inner, forest.numbers(X)).reshape(len(X), -1).min(axis=1)
    out = np.full(len(X), np.inf)
    for tree in forest.trees:
        node = np.zeros(len(X), dtype=np.int64)
        while len(live := np.flatnonzero(tree.feature[node] >= 0)):
            feature, threshold = tree.feature[node[live]], tree.threshold[node[live]]
            value = X[live, feature]
            out[live] = np.minimum(out[live], np.abs(value - threshold) / np.maximum(1.0, np.abs(threshold)))
            node[live] = np.where(value > threshold, tree.right[node[live]], tree.left[node[live]])
    return out


def pick_rows(task: Task, forests: list[Forest], X: np.ndarray, y: np.ndarray, group: np.ndarray, n_groups: int,
              seed: int) -> list[tuple[int, int]]:
    """(group, row) pairs, PER_GROUP random rows of every group. Tensorlab picks them at random; here every model must get a
    row right (task.is_right) and be well away from a split threshold, when the group has enough such rows."""
    rng, chosen = np.random.default_rng(seed), []
    right_by_model = [task.is_right(y, forest.predict(X)) for forest in forests]
    for k in range(n_groups):
        rows = np.flatnonzero(group == k)
        if len(rows) > 500:
            rows = rng.choice(rows, 500, replace=False)
        if not len(rows):
            continue
        m = np.min([margins(forest, X[rows]) for forest in forests], axis=0)
        right = np.sum([hits[rows] for hits in right_by_model], axis=0)         # how many models get the row right
        good = rows[(right == len(forests)) & (m >= 1e-3)]
        pool = good if len(good) >= PER_GROUP else rows[np.lexsort((-m, -right))][:PER_GROUP]
        chosen += [(k, int(r)) for r in sorted(rng.choice(pool, min(PER_GROUP, len(pool)), replace=False))]
    return chosen


def _array(ctype: str, name: str, values: np.ndarray, fmt: str) -> str:
    cells = [fmt % v for v in values.ravel()]
    rows = textwrap.wrap(", ".join(cells) + ",", 118, initial_indent="    ", subsequent_indent="    ", break_on_hyphens=False)
    return f"const {ctype} {name}[{len(cells)}] = {{\n" + "\n".join(rows) + "\n};"


def test_vector(task: Task, forests: dict[str, Forest], extractor, data: Data, root: str, seed: int) -> str:
    """forests: {algorithm: model}. Set 0 is active; the others are commented out, to be swapped in one at a time."""
    X, y, recordings = data.X["test"], data.y["test"], data.groups["test"]
    group, group_names = task.strata(y, data.classes)
    picks = pick_rows(task, list(forests.values()), X, y, group, len(group_names), seed)
    names = ", ".join(f"{i} = {c}" for i, c in enumerate(data.classes)).replace("*/", "* /")
    out = ['#include <stdint.h>', '',
           "// " + "/" * 100,
           "// 1. Please uncomment one (and only one) of the below sets at a time. (Remove /* and */ only)",
           "// 2. Do not uncomment random lines from random sets. It will not serve your purpose",
           "// 3. Each set: raw_input_test = the raw samples of the newest frame ([channel][sample]), model_test_input = the",
           "//    feature row the models see (the earlier frames of it are the history), then for each algorithm its own",
           f"//    integer scores (golden_output_...) and {task.answer} (golden_{task.answer}_...).",
           "//    Rows were chosen at random, away from a split threshold and, for classes, among those every model gets right.",
           *([f"// Classes: {names}"] if names else []),
           "// " + "/" * 100]
    for number, (k, row) in enumerate(picks):
        name = recordings[row]
        within = int((recordings[:row] == name).sum())
        signals, _ = task.columns(read_signal(Path(root) / task.folder / name))
        raw = extractor.raw_frame(data.signal(signals, "test"), within)
        label = f"{group_names[k]} (test row {row}, row {within} of {name})"
        out += ["", ("// SET 0" if number == 0 else "/*\n// SET %d" % number),
                f"// {label}: ADC Data", _array("float", "raw_input_test", raw, "%.9g"),
                f"// {label}: Extracted Features", _array("float", "model_test_input", X[row], "%.9g")]
        for algorithm, forest in forests.items():
            expected, answer = forest.scores(X[row:row + 1])[0], forest.predict(X[row:row + 1])[0]
            golden = f"golden_{task.answer}_{algorithm}"
            out += [f"// {label}: Expected Model Output ({algorithm})",
                    _array("int32_t", f"golden_output_{algorithm}", expected, "%d"),
                    _array(task.answer_type, golden, answer, task.answer_format) if np.ndim(answer) else
                    f"const {task.answer_type} {golden} = {task.answer_format % answer};"]
        if number:
            out.append("*/")
    return "\n".join(out) + "\n"
