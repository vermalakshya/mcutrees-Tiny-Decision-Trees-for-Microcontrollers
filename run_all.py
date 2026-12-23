"""Run every experiment in experiments/, one after another, and collect the results in one table, out/summary.md.

    python run_all.py [name ...] [--no-tune] [--trials N] [--compress] [--share]

With names (experiment file names, ".yaml" optional) only those are run; their folders are overwritten. The options are those of
run.py. Files whose name starts with "_" are skipped. An experiment that fails does not stop the others. The table is rewritten
after every experiment and always covers all of them; it is read from the report.json of each. With --compress, --share or both,
the folders and the summary get "_compressed", "_shared" or "_compressed_shared" in their name, so the normal results stay.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mcutrees.experiment import run  # noqa: E402

HEADER = ["experiment", "algorithm", "test accuracy or R2", "metric", "validation", "test", "flash (bytes)", "status"]


def rows_of(path: Path, suffix: str, problem: str | None) -> list[list[str]]:
    """The summary rows of one experiment: one per algorithm, or why it has none."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    output = {"dir": "out", "name": cfg["name"], **(cfg.get("output") or {})}
    file = ROOT / output["dir"] / f"{output['name']}{suffix}" / "report.json"
    if problem or not file.is_file():
        return [[path.stem, *["-"] * 6, problem or "no results"]]
    report = json.loads(file.read_text(encoding="utf-8"))
    metric, rows = report["selection_metric"], []
    for r in report["algorithms"]:
        val = r["val"] if "val" in r else r["cv"]["pooled"]            # reports from before 23 Dec 2026 have "cv"
        overall = r["test"]["accuracy"] if "accuracy" in r["test"] else r["test"]["r2"]
        rows.append([path.stem, r["algorithm"] + (" (best)" if r["algorithm"] == report["best"] else ""), f"{overall:.4f}", metric,
                     f"{val[metric]:.4f}", f"{r['test'][metric]:.4f}", str(r["memory"]["flash"]), "ok"])
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all experiments. See README.md.")
    parser.add_argument("names", nargs="*", help="only these experiments")
    parser.add_argument("--no-tune", action="store_true")
    parser.add_argument("--trials", type=int)
    parser.add_argument("--compress", action="store_true")
    parser.add_argument("--share", action="store_true")
    options = vars(parser.parse_args())
    names = {Path(name).stem for name in options.pop("names")}
    suffix = "_compressed" * options["compress"] + "_shared" * options["share"]
    paths = sorted(p for p in (ROOT / "experiments").glob("*.yaml") if not p.name.startswith("_"))
    unknown = sorted(names - {p.stem for p in paths})
    if unknown:
        parser.error(f"no such experiment in experiments/: {', '.join(unknown)}")
    chosen, problems, failed = [p for p in paths if p.stem in names or not names], {}, []
    for number, path in enumerate(chosen, 1):
        print(f"\n[{number}/{len(chosen)}] {path.stem}", flush=True)
        try:
            reason = run(str(path), **options)
            problems[path] = reason and f"skipped: {reason}"
        except Exception as error:                           # whatever it is, the other experiments still run
            failed.append(path.stem)
            problems[path] = "FAILED: " + (str(error) or type(error).__name__).splitlines()[0].replace("|", "/")[:200]
            print(problems[path], flush=True)
        lines = ["| " + " | ".join(row) + " |" for row in [HEADER, ["---"] * len(HEADER)]
                 + [row for p in paths for row in rows_of(p, suffix, problems.get(p))]]
        (ROOT / "out").mkdir(exist_ok=True)
        (ROOT / "out" / f"summary{suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{len(chosen) - len(failed)} of {len(chosen)} experiments finished; table: out/summary{suffix}.md"
          + (f"\nfailed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
