"""Classification: one of several classes per feature row.

    <dataset>/classes/<class>/<recording>.csv      one column per signal (TensorLab's layout)

Class indices follow the sorted folder names. Probabilities come from the model's integer arithmetic: rf = the average of the
leaves' class probabilities, gbt = softmax (sigmoid if binary) of the scaled scores.
"""

from functools import partial
from pathlib import Path

import numpy as np
from sklearn import metrics as M
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from ..errors import DataError
from ..report import fmt, table
from ..train import Algorithm, compressed_boosting, shared_boosting, standard
from .base import Task, recordings_in

LEAF = {"low": 1, "high": 50, "log": True}
BOOSTING = {"max_iter": [10, 60], "max_depth": [2, 6], "max_leaf_nodes": {"low": 4, "high": 31, "log": True},
            "learning_rate": {"low": 0.05, "high": 0.5, "log": True},
            "min_samples_leaf": LEAF}                    # scikit-learn's fixed 20 can leave a small dataset with no splits at all
SHARED = {"max_iter": None, "max_depth": [2, 5], "learning_rate": {"low": 0.1, "high": 0.5, "log": True},
          "min_samples_leaf": {"low": 5, "high": 200, "log": True}}      # max_iter depends on the option, see below
LEAF_PATTERNS = {"choice": [0, 16, 32, 64]}
# what the options of run.py train in place of gradient_boosting; (--compress, --share) -> algorithm
MODES = {
    (True, False): Algorithm("compressed_boosting", compressed_boosting.fit, compressed_boosting.DEFAULTS,
                             {**BOOSTING, "max_iter": [5, 100], "leaf_patterns": LEAF_PATTERNS}, "packed"),     # a round is 1 tree
    (False, True): Algorithm("shared_boosting", shared_boosting.fit, shared_boosting.DEFAULTS,
                             {**SHARED, "max_iter": [3, 30]}, "shared"),                                        # 1 tree per class
    (True, True): Algorithm("compressed_shared_boosting", partial(shared_boosting.fit, compress=True), shared_boosting.DEFAULTS,
                            {**SHARED, "max_iter": [5, 100]}, "shared"),                                        # 1 tree
}


def windows(grid: tuple[int, int, int]) -> list[int]:
    """The window lengths (in time steps) that --share tries for features laid out as [channels][time steps][values]."""
    _, steps, values = grid
    return [w for w in (1, 2, 3) if w <= steps] if values > 1 and steps <= 16 else sorted({max(1, steps // k) for k in (8, 4, 2)})


class Classification(Task):
    name = "classification"
    algorithms = {a.name: a for a in (
        Algorithm("decision_tree", standard.decision_tree, DecisionTreeClassifier().get_params(),
                  {"max_depth": [2, 8], "min_samples_leaf": LEAF}),
        Algorithm("random_forest", standard.random_forest, RandomForestClassifier().get_params(),
                  {"n_estimators": [5, 40], "max_depth": [3, 8], "min_samples_leaf": {**LEAF, "high": 30}}),
        Algorithm("gradient_boosting", standard.gradient_boosting, HistGradientBoostingClassifier().get_params(), BOOSTING))}

    # ---- data
    folder, layout = "classes", "classes/<class>/<recording>.csv"

    def recordings(self, base: Path) -> dict[str, list[Path]]:
        classes = sorted(d.name for d in base.iterdir() if d.is_dir())
        if len(classes) < 2:
            raise DataError(f"{base}: classification needs at least two class folders")
        return {name: recordings_in(base / name) for name in classes}

    def targets(self, name, classes, target, extractor, rows):
        return np.full(rows, classes.index(name.split("/")[0]))

    def check(self, y, classes):
        if len(np.unique(y)) != len(classes):
            raise DataError("a class has no rows in the train split")

    # ---- quality: higher is better, and the tolerance is a difference
    metrics = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "mcc", "roc_auc_macro", "pr_auc_macro")
    headline = {"accuracy": "test accuracy", "f1_macro": "test F1 (macro)", "mcc": "test MCC", "roc_auc_macro": "test ROC AUC",
                "pr_auc_macro": "test PR AUC"}
    tune_metrics, default_metric, default_tolerance = metrics, "f1_macro", 0.003

    def outputs(self, forest, X):
        return forest.proba(X), forest.predict(X)

    def score(self, y, outputs):
        """The macro averages cover the classes that occur in these rows."""
        proba, answers = outputs
        labels = list(range(proba.shape[1]))
        p, r, f, support = M.precision_recall_fscore_support(y, answers, labels=labels, zero_division=0)
        present = support > 0
        per_class = []
        for k in labels:
            hit = (y == k)
            both = 0 < hit.sum() < len(hit)                     # a curve needs positives and negatives
            per_class.append(dict(precision=float(p[k]), recall=float(r[k]), f1=float(f[k]), support=int(support[k]),
                                  roc_auc=float(M.roc_auc_score(hit, proba[:, k])) if both else float("nan"),
                                  pr_auc=float(M.average_precision_score(hit, proba[:, k])) if both else float("nan")))

        def mean(key: str) -> float:                            # over the classes in which it is defined
            values = [c[key] for c in per_class if not np.isnan(c[key])]
            return float(np.mean(values)) if values else float("nan")

        return dict(
            rows=int(len(y)), accuracy=float((answers == y).mean()),
            precision_macro=float(p[present].mean()), recall_macro=float(r[present].mean()), f1_macro=float(f[present].mean()),
            mcc=float(M.matthews_corrcoef(y, answers)) if present.sum() > 1 else float("nan"),      # undefined for one class
            roc_auc_macro=mean("roc_auc"), pr_auc_macro=mean("pr_auc"),
            per_class=per_class, confusion=M.confusion_matrix(y, answers, labels=labels).tolist())

    def rank(self, score):
        return round(score, 6)

    def good_enough(self, best, tolerance):
        return round(best - tolerance, 6)

    def rule(self, metric, tolerance):
        return f"the smallest one within {tolerance:g} of the highest val {metric}"

    # ---- report
    plot_file, plot_title = "curves.png", "ROC and precision-recall"

    def describe(self, classes):
        return f"classes: {', '.join(classes)}"

    def details(self, result):
        classes, test = result["classes"], result["test"]
        out = table(["class (test split)", "precision", "recall", "F1", "support", "ROC AUC", "PR AUC"],
                    [[c, *(fmt(p[k]) for k in ("precision", "recall", "f1")), p["support"], fmt(p["roc_auc"]), fmt(p["pr_auc"])]
                     for c, p in zip(classes, test["per_class"])])
        out += ["", "### Confusion matrix (test split; rows = true class, columns = predicted)", ""]
        return out + table(["true \\ predicted", *classes], [[c, *row] for c, row in zip(classes, test["confusion"])])

    def plot_data(self, y, outputs, classes):
        """ROC and precision-recall points of every class against the rest."""
        points = {}
        for k, name in enumerate(classes):
            hit = y == k
            if 0 < hit.sum() < len(hit):
                fpr, tpr, _ = M.roc_curve(hit, outputs[0][:, k])
                precision, recall, _ = M.precision_recall_curve(hit, outputs[0][:, k])
                points[name] = dict(fpr=fpr, tpr=tpr, precision=precision, recall=recall)
        return points

    def draw(self, left, right, algorithm, data):
        for name, c in data.items():
            left.plot(c["fpr"], c["tpr"], label=name)
            right.plot(c["recall"], c["precision"], label=name)
        left.plot([0, 1], [0, 1], "k:", lw=1)
        left.set(xlabel="false positive rate", ylabel="true positive rate", title=f"{algorithm}: ROC (one class against the rest)")
        right.set(xlabel="recall", ylabel="precision", title=f"{algorithm}: precision-recall")
        left.legend(fontsize=8)
        right.legend(fontsize=8)

    # ---- test vector
    answer, answer_type, answer_format = "class", "int32_t", "%d"

    def strata(self, y, classes):
        return y, [f"Class: {name}" for name in classes]

    def is_right(self, y, answers):
        return answers == y

    # ---- the options --compress and --share
    def use_mode(self, cfg, grid, compress, share):
        job = next((j for j in cfg["jobs"] if j["algorithm"].name == "gradient_boosting"), None)
        if job is None:
            return f"{'--share' if share else '--compress'} is for gradient_boosting, which this experiment does not list"
        if share and grid[1] < 2:
            return f"--share needs features with several time steps, and {cfg['features']} has one"
        classes = Path(cfg["dataset"]) / self.folder
        if not share and classes.is_dir() and sum(p.is_dir() for p in classes.iterdir()) == 2:
            return "only 2 classes, which already share one set of trees"
        algorithm = MODES[compress, share]
        own = {"window": {"choice": windows(grid)}} if share else {"leaf_patterns": LEAF_PATTERNS}
        space = {**(job["space"] or algorithm.space), **own, **job["space"]}
        cfg["jobs"] = [dict(algorithm=algorithm, params=job["params"],
                            space={k: v for k, v in space.items() if k not in job["params"]})]
        cfg["output"]["name"] += "_compressed" * compress + "_shared" * share
        return None
