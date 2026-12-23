"""Read an experiment file: fill in the defaults and refuse what is wrong. experiments/_template.yaml explains every option."""

import re
from pathlib import Path

import yaml

from . import data
from .errors import ConfigError, closest
from .tasks import TASKS

DEVICES = Path(__file__).parent / "hw"
DEFAULT_DEVICE = "am13e2_m33"
REQUIRED = ("name", "dataset", "features", "model")
OPTIONAL = ("task", "device", "channels", "forecast", "split", "tune", "output")
SECTIONS = {        # the keys of every section and their defaults; None: depends on the task or the name
    "model": {"algorithm": None, "params": None},
    "split": {"train": 0.6, "val": 0.3, "test": 0.1, "seed": 0, "type": "amongst_files"},
    "tune": {"trials": 50, "metric": None, "tolerance": None, "space": None},
    "output": {"dir": "out", "name": None},
    "forecast": {"target": None, "horizon": None},
}


def _check_keys(table, known, where: str = "") -> None:
    """Refuse unknown keys, naming the closest known one."""
    if not isinstance(table, dict):
        raise ConfigError(f"{where or 'the experiment'} must be a mapping")
    for key in table:
        if key not in known:
            raise ConfigError(f"unknown key '{where + '.' if where else ''}{key}'{closest(key, known) or f'; allowed: {sorted(known)}'}")


def _one_of(value, allowed, where: str) -> None:
    if value not in allowed:
        raise ConfigError(f"{where} must be one of {list(allowed)}")


def _whole(value, least: int, where: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < least:
        raise ConfigError(f"{where} must be a whole number of at least {least}")


def load(path: str) -> dict:
    """The experiment file with defaults filled in. Every problem is a ConfigError that names the field."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    _check_keys(cfg, REQUIRED + OPTIONAL)
    for key in REQUIRED:
        if key not in cfg:
            raise ConfigError(f"missing '{key}'")
    _one_of(cfg.setdefault("task", "classification"), TASKS, "task")
    task = cfg["task"] = TASKS[cfg["task"]]
    cfg["device"] = _device(str(cfg.get("device", DEFAULT_DEVICE)))
    search = cfg.get("tune") is not False
    for section, defaults in SECTIONS.items():
        given = {} if cfg.get(section) in (None, True, False) else cfg[section]
        _check_keys(given, defaults, section)
        cfg[section] = {**defaults, **given}
    model, split, tuning, output = (cfg[section] for section in ("model", "split", "tune", "output"))
    tuning["search"] = search

    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", str(cfg["name"])):
        raise ConfigError("name must start with a letter and use letters, digits and _ only (it is the C prefix)")
    channels = cfg.get("channels")
    if isinstance(channels, list):
        if not channels or len(set(map(str, channels))) != len(channels):
            raise ConfigError("channels must list at least one column number, without repeats")
        for column in channels:
            _whole(column, 0, "channels as a list holds column numbers; each")
    elif channels is not None:
        _whole(channels, 1, "channels (the first n signal columns; leave it out to use all)")
    cfg["task"] = task.configured(cfg)
    output["name"] = str(output["name"] or cfg["name"])
    if not str(output["dir"]).strip():
        raise ConfigError("output.dir must not be empty")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\- ]*", output["name"]):
        raise ConfigError("output.name is the folder name: letters, digits, space and _ . - only")

    _one_of(split["type"], ("amongst_files", "within_files"), "split.type")
    fractions = [split[s] for s in data.SPLITS]
    if any(f <= 0 for f in fractions) or abs(sum(fractions) - 1) > 1e-6:
        raise ConfigError("split.train + split.val + split.test must be positive and add up to 1")

    tuning["metric"] = tuning["metric"] or task.default_metric
    _one_of(tuning["metric"], task.tune_metrics, "tune.metric")
    _whole(tuning["trials"], 1, "tune.trials")
    tolerance = tuning["tolerance"] = task.default_tolerance if tuning["tolerance"] is None else tuning["tolerance"]
    if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool) or tolerance < 0:
        raise ConfigError("tune.tolerance must be a non-negative number")

    many = isinstance(model["algorithm"], list)
    names = model["algorithm"] if many else [model["algorithm"]]
    if not names or len(set(map(str, names))) != len(names) or any(a not in task.algorithms for a in names):
        raise ConfigError(f"model.algorithm must be one of {sorted(task.algorithms)}, or a list of them without repeats")
    params = _per_algorithm(model["params"], names, many, "model.params")
    spaces = _per_algorithm(tuning["space"], names, many, "tune.space")
    cfg["jobs"] = [dict(algorithm=task.algorithms[a], params=params[a], space=spaces[a]) for a in names]
    return cfg


def _device(name: str) -> dict:
    """hw/<name>.yaml: the memory of the device and the compiler that measures the model. The C code does not depend on it."""
    known = sorted(p.stem for p in DEVICES.glob("*.yaml"))
    _one_of(name, known, "device")
    return yaml.safe_load((DEVICES / f"{name}.yaml").read_text(encoding="utf-8"))


def _per_algorithm(value, names: list[str], many: bool, where: str) -> dict:
    """{algorithm: mapping}. With one algorithm the mapping is written directly; with several it is keyed by algorithm."""
    value = value or {}
    if not isinstance(value, dict):
        raise ConfigError(f"{where} must be a mapping")
    if not many:
        return {names[0]: dict(value)}
    odd = [k for k in value if k not in names]
    if odd:
        raise ConfigError(f"{where} is keyed by algorithm when several are listed, for example {where}: "
                          f"{{{names[0]}: {{...}}}}; '{odd[0]}' is not one of {names}")
    return {a: dict(value.get(a) or {}) for a in names}
