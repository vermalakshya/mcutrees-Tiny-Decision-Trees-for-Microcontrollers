"""What the generated model costs: its memory on the device and its inference time on this PC.

Both are measured on the C that run.py writes, so they describe the model that ships:
- footprint: the compiler of the device (hw/<device>.yaml) builds the model; its size tool gives flash and static RAM and
  -fstack-usage gives the stack. Without that compiler only the size of the model tables can be given.
- timing: the same C is built for this PC with timing.c and every test row is timed.
Neither includes the feature extraction or the application around the model.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

MAX_ROWS, PASSES = 2000, 7       # of the timing


def _call(*command) -> str:
    """Run a program and give back what it prints. RuntimeError with the first line of its message if it fails."""
    done = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=900)
    if done.returncode:
        raise RuntimeError(f"{Path(command[0]).stem} failed: {(done.stderr or done.stdout or 'no message').strip().splitlines()[0][:200]}")
    return done.stdout


def footprint(source: Path, prefix: str, device: dict, n_features: int, table_bytes: int) -> dict:
    """Flash, static RAM and stack of <prefix>_model.c on the device, in bytes."""
    info = dict(feature_vector=4 * n_features, flash_limit=device["flash_bytes"], ram_limit=device["ram_bytes"])
    try:
        return dict(info, source=Path(device["compiler"]).stem, **_build_for_device(source, prefix, device))
    except RuntimeError as why:
        return dict(info, source="estimate", flash=table_bytes, ram_static=0, stack=None,
                    note=f"{why}; only the size of the model tables is given, the code is not counted")


def _build_for_device(source: Path, prefix: str, device: dict) -> dict:
    compiler, size_tool = shutil.which(device["compiler"]), shutil.which(device["size_tool"])
    if not compiler or not size_tool:
        raise RuntimeError(f"the compiler for {device['device']} was not found (compiler: and size_tool: in its file in hw/)")
    with tempfile.TemporaryDirectory() as tmp:
        obj = Path(tmp) / "m.o"
        _call(compiler, *device["compile_flags"], "-fstack-usage", "-c", source / f"{prefix}_model.c", "-I", source, "-o", obj)
        text, data, bss = map(int, _call(size_tool, obj).strip().splitlines()[-1].split()[:3])
        usage = [line.split("\t") for line in obj.with_suffix(".su").read_text(encoding="utf-8").splitlines()]
    frames = {where.split(":")[-1]: int(size) for where, size, *_ in usage}
    outer = [frames.pop(f"{prefix}_{name}") for name in ("predict", "scores")]
    return dict(flash=text + data, ram_static=data + bss, stack=sum(outer) + max(frames.values(), default=0))


def timing(source: Path, prefix: str, answer_type: str, horizon: int | None, X: np.ndarray) -> tuple[dict, np.ndarray | None]:
    """(statistics, per-row times in ns). Every test row (at most MAX_ROWS, spread evenly) goes through the generated
    predict(). A row is called many times in a row (enough for one timing to last about 100 us); the whole set is timed
    PASSES times and each row keeps its fastest time, which removes the interruptions of the operating system."""
    compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if compiler is None:
        return {"skipped": "no C compiler (gcc, clang or cc) was found on this PC"}, None
    picked = np.unique(np.linspace(0, len(X) - 1, min(len(X), MAX_ROWS)).astype(int))
    names = dict(PREDICT=f"{prefix}_predict", N_FEATURES=X.shape[1], ANSWER=answer_type, **({"HORIZON": horizon} if horizon else {}))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            program, rows = Path(tmp) / "timing.exe", Path(tmp) / "rows.bin"
            np.ascontiguousarray(X[picked], dtype=np.float32).tofile(rows)
            _call(compiler, "-O2", "-ffast-math", "-o", program, Path(__file__).with_name("timing.c"), source / f"{prefix}_model.c",
                  "-I", source, "-include", f"{prefix}_model.h", *(f"-D{name}={value}" for name, value in names.items()))
            reps, *times = _call(program, rows, len(picked), PASSES).split()
    except RuntimeError as why:
        return {"skipped": str(why)}, None
    ns = np.array([float(t) for t in times])
    p50, p90, p99 = (float(p) for p in np.percentile(ns, [50, 90, 99]))
    return dict(compiler=f"{Path(compiler).stem} -O2", rows=len(ns), reps=int(reps), passes=PASSES, min=float(ns.min()), p50=p50,
                mean=float(ns.mean()), p90=p90, p99=p99, max=float(ns.max())), ns
