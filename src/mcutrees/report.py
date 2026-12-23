"""The report of an experiment: text and plots. The metrics and what else depends on the kind of problem are in tasks/.

How the numbers are made:
- Every row is a window of one recording. Windows of a recording overlap, so rows are never split at random: data.py puts whole
  recordings, or whole pieces of them, in one split.
- A model is trained on train and validated on val. The test split is scored once, by the final model.
- The model is the one that goes to the device, so scores come from its integer arithmetic.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np


def fmt(v, digits=4) -> str:
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}"


def table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def _algorithm_section(task, r: dict) -> list[str]:
    """The results of one algorithm."""
    m, s = r["memory"], r["speed"]
    out = ["", f"## {r['algorithm']}", "",
           f"- parameters: `{json.dumps(r['params'])}` ({'chosen by random search' if r['trials'] else 'fixed in the experiment'})",
           f"- model: {r['n_trees']} trees, depth {r['max_depth']}, {r['splits']} splits, kernel {r['kernel']}, "
           f"model tables {r['table_bytes']} bytes", ""]
    if r["trials"]:
        ranked = sorted(r["trials"], key=lambda x: (float("inf") if np.isnan(x["score"]) else -task.rank(x["score"]), x["splits"]))
        chosen = lambda x: all(r["params"].get(k) == v for k, v in x["params"].items())
        out += [f"### Tuning ({len(ranked)} trials)", ""]
        out += table(["rank", "trial", f"val {r['metric']}", "splits", "parameters"],
                     [[i + 1, f"{x['trial']} (chosen)" if chosen(x) else x["trial"], fmt(x["score"]), x["splits"],
                       f"`{json.dumps(x['params'])}`"] for i, x in enumerate(ranked)]) + [""]
    out += ["### Quality", ""]
    out += table(["metric", "val", "test"], [[k, fmt(r["val"][k]), fmt(r["test"][k])] for k in task.metrics]) + [""]
    out += task.details(r)
    out += ["", "### Memory footprint", ""]
    out += table(["", "size", "of the device"],
                 [["flash (code + model tables)", f"{m['flash']} B", f"{100 * m['flash'] / m['flash_limit']:.1f}% of {m['flash_limit'] // 1024} KB"],
                  ["static RAM (.data + .bss)", f"{m['ram_static']} B", ""],
                  ["stack, worst case", "n/a" if m["stack"] is None else f"{m['stack']} B", ""],
                  ["feature vector the application passes in", f"{m['feature_vector']} B", ""],
                  ["RAM in total", f"{total_ram(m)} B", f"{100 * total_ram(m) / m['ram_limit']:.1f}% of {m['ram_limit'] // 1024} KB"]])
    out += ["", "### Inference time (this PC)", ""]
    if "skipped" in s:
        return out + [f"Skipped: {s['skipped']}."]
    return out + table([f"{s['rows']} test rows, {s['compiler']}", "ns per inference", "x median"],
                       [[label, f"{s[key]:.0f}", f"{s[key] / s['p50']:.2f}"] for label, key in
                        (("fastest row", "min"), ("median", "p50"), ("mean", "mean"), ("90th percentile", "p90"),
                         ("99th percentile", "p99"), ("slowest row", "max"))])


def markdown(task, name: str, results: list[dict], metric: str, tolerance: float) -> tuple[str, str | None]:
    """(the report of a whole experiment, the best algorithm): how the algorithms compare, then a section for each.
    task.pick chooses the best by its validation score. The test split is never used to choose."""
    rows = [dict(algorithm=r["algorithm"], score=r["val"][metric], test=r["test"], flash=r["memory"]["flash"], ram=total_ram(r["memory"]),
                 p50=r["speed"].get("p50"), p99=r["speed"].get("p99")) for r in results]
    best = task.pick(rows, lambda row: row["flash"], tolerance)
    first, many, picked = results[0], len(results) > 1, task.rule(metric, tolerance)
    mark = lambda row: " (best)" if many and row is best else ""
    out = [f"# {name}: " + (f"{len(results)} algorithms compared" if many else first["algorithm"]), "",
           f"- features: `{first['features']}`, {first['channels']} channel(s), {first['n_features']} features per row; "
           f"{task.describe(first['classes'])}",
           "- " + "; ".join(f"{s}: {first[s]['rows']} rows from {first[s]['recordings']} recordings" for s in ("train", "val", "test")),
           "- every model is trained on train and validated on val; the test split is scored once, by the final model, and never used to choose",
           "- scores come from the integer model that goes to the device"]
    out += [f"- tuning: random search; the chosen model is {picked}"] if first["trials"] else []
    out += [f"- **the best algorithm is {picked}**"] if many else []
    out += ["", "## Quality", ""]
    out += table(["algorithm", f"val {metric}", *task.headline.values()],
                 [[row["algorithm"] + mark(row), fmt(row["score"]), *(fmt(row["test"][k]) for k in task.headline)] for row in rows])
    out += ["", f"![{task.plot_title}]({task.plot_file})"]
    out += ["", "## Cost on the device and speed", ""]
    out += table(["algorithm", "flash", "RAM (static + stack + feature vector)", "inference median (ns, this PC)", "p99 (ns)", "p99 / median"],
                 [[row["algorithm"] + mark(row), f"{row['flash']} B", f"{row['ram']} B", fmt(row["p50"], 0), fmt(row["p99"], 0),
                   fmt(row["p50"] and row["p99"] / row["p50"], 2)] for row in rows])
    out += ["", "- Memory: built with the compiler of the device. The stack is an upper bound: predict + scores + the largest helper. "
            "Only the model is counted: the feature extraction and your application come on top.",
            "- Time: the generated C on this PC, model only. Every test row keeps the fastest of several timings, so interruptions by the "
            "operating system drop out. The spread comes from rows following tree paths of different length; with --share every row takes the "
            "same number of steps. On the device the scale will be different; nothing here was run on the chip."]
    out += ["", "![Inference time](inference_time.png)"] if first["speed"].get("p50") else []
    out += [""] + [f"warning: {w}" for w in sorted({w for r in results for w in r["warnings"]})]
    for r in results:
        out += _algorithm_section(task, r)
    return "\n".join(out) + "\n", best and best["algorithm"]


def total_ram(m: dict) -> int:
    return m["ram_static"] + (m["stack"] or 0) + m["feature_vector"]


def plot_times(times: dict, path: Path, title: str) -> None:
    """One histogram per algorithm, each with its own time scale."""
    def draw(axes, algorithm, ns):
        ax, median = axes[0], np.median(ns)
        ax.hist(ns, bins=30)
        ax.axvline(median, color="k", ls=":", lw=1, label=f"median {median:.0f} ns")
        ax.set(xlabel="ns per inference (this PC, model only)", ylabel="test rows", title=algorithm)
        ax.legend()
    _figure(times, draw, (6.5, 3.2), 1, f"{title}: inference time", path)


def plot_quality(task, content: dict, path: Path, title: str) -> None:
    """The two plots of the task for the test split: one row of plots per algorithm."""
    _figure(content, lambda axes, algorithm, data: task.draw(*axes, algorithm, data), (11, 4.3), 2, f"{title}: test split", path)


def _figure(content: dict, draw: Callable, size: tuple[float, float], columns: int, title: str, path: Path) -> None:
    """draw(axes, algorithm, data) fills one row of plots per algorithm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, rows = plt.subplots(len(content), columns, figsize=(size[0], size[1] * len(content)), squeeze=False)
    for axes, (algorithm, data) in zip(rows, content.items()):
        draw(axes, algorithm, data)
        for ax in axes:
            ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
