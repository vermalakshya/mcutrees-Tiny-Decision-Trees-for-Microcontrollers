"""Random search for the parameters of one model, scored on the val split.

Every experiment is tuned unless it says `tune: false`. Each algorithm has a default search space (tasks/); an experiment can
replace it:

    tune:
      trials: 50                 # random parameter sets to try
      metric: f1_macro           # one of the task's tune_metrics
      space:
        max_depth: [3, 8]                                   # two integers: a whole number in this range, ends included
        learning_rate: [0.05, 0.5]                          # otherwise: a number in this range
        min_samples_leaf: {low: 1, high: 50, log: true}     # spread evenly on a log scale
        criterion: {choice: [gini, entropy]}                # one of these

Parameters written under model.params are fixed and are never searched. The test split is not used here.
"""

import math
import time
from collections.abc import Callable

import numpy as np

from . import progress
from .errors import ConfigError
from .tasks import Task
from .train import Algorithm


def make_space(algorithm: Algorithm, fixed: dict, given: dict | None) -> dict:
    """The space to search: the experiment's own, or the default one without the parameters that are fixed."""
    if not given:
        return {k: v for k, v in algorithm.space.items() if k not in fixed}
    algorithm.check_names(given, "tune.space")
    both = sorted(set(given) & set(fixed))
    if both:
        raise ConfigError(f"{both} are in both model.params and tune.space; keep each in one place")
    return given


def _draw(name: str, spec, rng: np.random.Generator):
    where = f"tune.space.{name}"
    if isinstance(spec, dict) and set(spec) == {"choice"} and isinstance(spec["choice"], list) and spec["choice"]:
        return spec["choice"][int(rng.integers(len(spec["choice"])))]
    if isinstance(spec, dict) and set(spec) <= {"low", "high", "log"} and {"low", "high"} <= set(spec):
        low, high, log = spec["low"], spec["high"], bool(spec.get("log", False))
    elif isinstance(spec, list) and len(spec) == 2:
        low, high, log = spec[0], spec[1], False
    else:
        raise ConfigError(f"{where} must be [low, high], {{low, high, log}} or {{choice: [...]}}")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (low, high)) or low > high:
        raise ConfigError(f"{where}: low and high must be numbers with low <= high")
    if log and low <= 0:
        raise ConfigError(f"{where}: a log range needs low > 0")
    whole = isinstance(low, int) and isinstance(high, int)
    if log:
        v = math.exp(rng.uniform(math.log(low), math.log(high)))
        return int(min(max(round(v), low), high)) if whole else float(f"{v:.4g}")
    return int(rng.integers(low, high + 1)) if whole else float(f"{rng.uniform(low, high):.4g}")


def search(task: Task, algorithm: Algorithm, fixed: dict, space: dict, settings: dict, seed: int,
           validate: Callable[[dict], tuple[dict, dict]]) -> tuple[list[dict], dict, dict]:
    """(every trial, the best parameters including the fixed ones, the best trial's validation scores). validate(params)
    gives the validation scores and the size of one parameter set. task.pick chooses the best one."""
    metric, trials, rng = settings["metric"], settings["trials"], np.random.default_rng(seed)
    seen, rows, scores, shown = set(), [], {}, time.time()
    for number in range(1, trials + 1):
        for _ in range(50):                                # a small space can run out of new combinations
            chosen = {k: _draw(k, v, rng) for k, v in space.items()}
            key = repr(sorted(chosen.items()))
            if key not in seen:
                break
        else:
            break
        seen.add(key)
        scores[number], size = validate({**fixed, **chosen})
        rows.append(dict(trial=number, params=chosen, score=scores[number][metric], **size))
        if number % 10 == 0 or number == trials or time.time() - shown >= 30:
            best = max((r["score"] for r in rows if not math.isnan(r["score"])), key=task.rank, default=math.nan)
            progress.step(f"{algorithm.name}: trial {number} of {trials}, best {metric} so far {best:.4f}")
            shown = time.time()
    best = task.pick(rows, lambda r: r.get("bytes", r["splits"]), settings["tolerance"]) or rows[0]
    return rows, {**fixed, **best["params"]}, scores[best["trial"]]
