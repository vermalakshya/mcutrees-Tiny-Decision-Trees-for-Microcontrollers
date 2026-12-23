"""One experiment file -> the best model -> C files and a full report.

    python run.py experiments/<name>.yaml [more.yaml ...] [--no-tune] [--trials N] [--compress] [--share]

What a run does:
  1. read the dataset and split it by recording (train / val / test),
  2. tune the parameters by random search. Each trial is trained on train and scored on val
     (`tune: false` or --no-tune: no search, the parameters in the file are used),
  3. fit the final model on train,
  4. score the test split once and write, to <output.dir>/<output.name>/: a folder per algorithm with its model files,
     and one test vector and one report for all of them.

--compress (3 or more classes) trains the small multi-class version of gradient boosting instead of the listed algorithms and
writes to <output.dir>/<output.name>_compressed/, so the results of a normal run stay. See docs/multiclass_compression.md.
--share (features with several time steps) trains gradient boosting whose trees are reused at every time step and writes to
<output.name>_shared/. See docs/shared_trees.md. --compress --share does both and writes to <output.name>_compressed_shared/.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import codegen, config, data, fe, measure, progress, report, tune
from .codegen.test_vector import test_vector
from .errors import McuTreesError
from .tasks import Task
from .train import Algorithm


@dataclass(frozen=True)
class Run:
    """What the algorithms of one experiment have in common."""
    task: Task
    cfg: dict
    extractor: fe.TimeSeriesExtractor | fe.MfccExtractor
    data: data.Data

    def fit(self, algorithm: Algorithm, params: dict):
        return self.task.fit(algorithm, params, self.data.X["train"], self.data.y["train"], self.cfg["split"]["seed"])

    def validate(self, algorithm: Algorithm, params: dict) -> tuple[dict, dict]:
        """Train on train. Returns the scores on val, and the size: splits, and bytes for the layouts whose leaves differ in size."""
        forest = self.fit(algorithm, params)
        scores = self.task.score(self.data.y["val"], self.task.outputs(forest, self.data.X["val"]))
        size = {"splits": forest.n_splits}
        if algorithm.kernel != "compact":
            size["bytes"] = codegen.generate(forest, "m", algorithm.kernel, ()).table_bytes
        return scores, size


def run(path: str, no_tune: bool = False, trials: int | None = None, compress: bool = False, share: bool = False) -> str | None:
    """Run one experiment. Returns None, or why there was nothing to do for it."""
    progress.start()
    cfg = config.load(path)
    task, name, split, tuning = cfg["task"], cfg["name"], cfg["split"], cfg["tune"]
    tuning.update(search=tuning["search"] and not no_tune, trials=trials or tuning["trials"])
    extractor = fe.make(cfg["features"])
    reason = task.use_mode(cfg, extractor.grid(), compress, share) if compress or share else None
    if reason:
        progress.step(f"{name}: skipped, {reason}")
        return reason
    progress.step(f"{name}: reading {cfg['dataset']} and extracting features ({cfg['features']})")
    d = data.load(task, cfg["dataset"], extractor, {s: split[s] for s in data.SPLITS}, split["seed"], cfg.get("channels"),
                  split["type"])
    if share:
        cfg["jobs"][0]["params"]["grid"] = list(extractor.grid())        # the channel count is known now
    progress.step("data ready: " + ", ".join(f"{s} {len(d.y[s])} rows ({d.files[s]} recordings)" for s in data.SPLITS))

    r, folder, trained = Run(task, cfg, extractor, d), Path(cfg["output"]["dir"]) / cfg["output"]["name"], []
    for job in cfg["jobs"]:
        algorithm = job["algorithm"].name
        try:
            trained.append(_train_one(r, job, folder / algorithm, f"{name}_{algorithm}".lower()))
        except McuTreesError as error:
            raise type(error)(f"{algorithm}: {error}") from None
    _write_common(r, trained, folder)
    progress.step(f"{name}: finished, results in {folder}")


def _train_one(r: Run, job: dict, out: Path, prefix: str) -> dict:
    """Tune (unless switched off), fit the final model and score the test split once. Writes the files of this algorithm's
    folder; gives back what the report and the test vector need."""
    task, cfg, d, tuning, device = r.task, r.cfg, r.data, r.cfg["tune"], r.cfg["device"]
    algorithm, name, params = job["algorithm"], job["algorithm"].name, job["params"]
    warnings, trials = list(d.warnings), []
    space = tune.make_space(algorithm, params, job["space"]) if tuning["search"] else {}
    progress.step(f"{name}: " + (f"tuning, {tuning['trials']} random trials" if space else "validating the fixed parameters"))
    if space:
        trials, params, val = tune.search(task, algorithm, params, space, tuning, cfg["split"]["seed"], lambda p: r.validate(algorithm, p))
    else:
        val = r.validate(algorithm, params)[0]

    forest = r.fit(algorithm, params)
    outputs = task.outputs(forest, d.X["test"])
    test = task.score(d.y["test"], outputs)
    code = codegen.generate(forest, prefix, algorithm.kernel, tuple(d.classes))
    if code.table_bytes > device["flash_bytes"]:
        warnings.append(f"{name}: the model tables ({code.table_bytes} bytes) do not fit the {device['device']} flash")
    code.write(out)
    memory = measure.footprint(out, prefix, device, forest.n_features, code.table_bytes)
    speed, times = measure.timing(out, prefix, task.answer_type, forest.n_scores if forest.kind == "forecast" else None, d.X["test"])
    if "note" in memory:
        warnings.append(memory["note"])
    if "skipped" in speed:
        warnings.append("inference timing skipped: " + speed["skipped"])
    (out / "user_input_config.h").write_text(fe.sdk_config(r.extractor, len(d.classes) or forest.n_scores), encoding="utf-8", newline="\n")

    result = dict(name=cfg["name"], task=task.name, algorithm=name, params=params, features=cfg["features"],
                  channels=d.channels, n_features=forest.n_features, classes=d.classes, kernel=algorithm.kernel, n_trees=len(forest.trees),
                  splits=forest.n_splits, max_depth=forest.max_depth, table_bytes=code.table_bytes,
                  train=dict(rows=len(d.y["train"]), recordings=d.files["train"]), val=dict(val, recordings=d.files["val"]),
                  test=dict(test, recordings=d.files["test"]),
                  metric=tuning["metric"] if tuning["search"] else None, tolerance=tuning["tolerance"] if tuning["search"] else None,
                  trials=trials, memory=memory, speed=speed, warnings=warnings)
    _write_params(result, tuning["metric"], out / "best_params.yaml")
    progress.step(f"{name}: done, test " + ", ".join(f"{metric} {test[metric]:.4f}" for metric in list(task.headline)[:2])
                  + f", flash {memory['flash']} B")
    return dict(report=result, forest=forest, plot=task.plot_data(d.y["test"], outputs, d.classes), times=times)


def _write_params(r: dict, metric: str, path: Path) -> None:
    """The parameters of this model (the ones with the best validation score, when they were searched)."""
    info = {"algorithm": r["algorithm"], "params": r["params"],
            "chosen_by": f"random search, {len(r['trials'])} trials" if r["trials"] else "fixed in the experiment",
            "kernel": r["kernel"], "validation": {"metric": metric, "score": round(r["val"][metric], 4)}}
    if r["trials"]:
        info["tolerance"] = r["tolerance"]
    path.write_text(yaml.safe_dump(info, sort_keys=False), encoding="utf-8")


def _write_common(r: Run, trained: list[dict], out: Path) -> None:
    """What the experiment has one of: the test vector, the report with every algorithm and its plots."""
    task, name, tuning = r.task, r.cfg["name"], r.cfg["tune"]
    results, metric = [t["report"] for t in trained], tuning["metric"]
    by_algorithm = lambda key: {t["report"]["algorithm"]: t[key] for t in trained if t[key] is not None}
    vector = test_vector(task, by_algorithm("forest"), r.extractor, r.data, r.cfg["dataset"], r.cfg["split"]["seed"])
    (out / "test_vector.c").write_text(vector, encoding="utf-8", newline="\n")
    text, best = report.markdown(task, name, results, metric, tuning["tolerance"] if tuning["search"] else 0.0)
    (out / "report.md").write_text(text, encoding="utf-8")
    (out / "report.json").write_text(json.dumps(dict(name=name, selection_metric=metric, best=best, algorithms=results), indent=1),
                                     encoding="utf-8")
    report.plot_quality(task, by_algorithm("plot"), out / task.plot_file, name)
    if by_algorithm("times"):
        report.plot_times(by_algorithm("times"), out / "inference_time.png", name)


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="run.py", description="Train tree models and write them as C. See README.md.")
    parser.add_argument("paths", nargs="+", metavar="experiment.yaml")
    parser.add_argument("--no-tune", action="store_true", help="use the parameters in the file as they are")
    parser.add_argument("--trials", type=int, help="random parameter sets to try")
    parser.add_argument("--compress", action="store_true", help="smaller gradient boosting for 3 or more classes")
    parser.add_argument("--share", action="store_true", help="gradient boosting with trees shared over time")
    options = vars(parser.parse_args(arguments))
    failed = 0
    for path in options.pop("paths"):
        try:
            run(path, **options)
        except (McuTreesError, FileNotFoundError, yaml.YAMLError) as error:
            failed += 1
            print(f"{path}: error: {error}", file=sys.stderr)
    return 1 if failed else 0
