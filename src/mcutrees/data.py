"""Read a dataset in tensorlab's layout, split it by recording and turn every recording into feature rows.

One file is one recording. Where the files are, and what a row's target is, depends on the task (tasks/):
    <recording>.csv, .txt      one column per signal (header optional)
    <recording>.wav            sound: 16-bit WAV, one column per channel
    <recording>.npy            numpy array; the first column is time and is skipped, as TensorLab does
    <dataset>/annotations/instances_{train,val,test}_list.txt     optional: the files of each split, relative to the folder
                                                                  that holds the recordings
Without annotation lists the recordings (of every class) are split at random, so windows of one recording never end up in
two splits.
"""

import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import progress
from .errors import DataError
from .tasks import Task

SPLITS = ("train", "val", "test")


@dataclass
class Data:
    classes: list[str]                                          # empty unless the task is classification
    columns: slice | list[int]                                  # the signal columns that are used
    X: dict[str, np.ndarray] = field(default_factory=dict)      # split -> [rows, features] float32
    y: dict[str, np.ndarray] = field(default_factory=dict)      # split -> target of every row: class index, value or the next values
    groups: dict[str, np.ndarray] = field(default_factory=dict)  # split -> recording (class/file or file) of every row
    files: dict[str, int] = field(default_factory=dict)         # split -> number of recordings used
    channels: int = 0                                           # how many signal columns are used
    cut: dict[str, float] | None = None                         # within_files: the share of every recording that each split gets
    warnings: list[str] = field(default_factory=list)

    def part(self, column: np.ndarray, split: str) -> np.ndarray:
        """What one split uses of a recording: all of its samples or (within_files) the split's piece of them."""
        if self.cut is None:
            return column
        train, val = (int(self.cut[s] * len(column)) for s in ("train", "val"))
        start, end = {"train": (0, train), "val": (train, train + val), "test": (train + val, None)}[split]
        return column[start:end]

    def signal(self, signals: np.ndarray, split: str) -> np.ndarray:
        """The part for one split, of the columns that are used."""
        return self.part(signals[:, self.columns], split)


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def read_signal(path: Path) -> np.ndarray:
    """[samples, signal columns]. A header row and columns named like 'time' are skipped."""
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as sound:
                if sound.getsampwidth() != 2:
                    raise DataError(f"{path.name}: only 16-bit WAV files are supported")
                return np.frombuffer(sound.readframes(sound.getnframes()), "<i2").reshape(-1, sound.getnchannels()).astype(np.float64)
        except (wave.Error, EOFError) as error:
            raise DataError(f"{path.name}: {error}") from None
    if path.suffix.lower() == ".npy":
        data = np.load(path)
        if data.ndim != 2 or data.shape[1] < 2:
            raise DataError(f"{path.name}: expected an array [samples, time + signal columns], got {data.shape}")
        return data[:, 1:].astype(np.float64)
    with path.open(encoding="utf-8-sig") as fp:
        first = [c.strip() for c in fp.readline().split(",")]
    keep = [i for i, cell in enumerate(first) if "time" not in cell.lower()]
    header = bool(keep) and not _is_number(first[keep[0]])
    try:
        return np.loadtxt(path, delimiter=",", skiprows=int(header), usecols=keep, ndmin=2, encoding="utf-8-sig")
    except ValueError as error:
        raise DataError(f"{path.name}: {error}") from None


def _files_by_split(root: Path, base: Path, recordings: dict[str, list[Path]], fractions: dict[str, float],
                    seed: int) -> dict[str, list[Path]]:
    lists = {}
    for split in SPLITS:
        found = sorted((root / "annotations").glob(f"*{split}*_list.txt"))
        if found:
            lines = found[0].read_text(encoding="utf-8-sig").splitlines()
            lists[split] = [base / line.strip() for line in lines if line.strip()]
    if lists:
        if len(lists) != len(SPLITS):
            raise DataError(f"annotations/ must list all of {SPLITS}, or none")
        return lists
    rng = np.random.default_rng(seed)
    out: dict[str, list[Path]] = {s: [] for s in SPLITS}
    for files in recordings.values():
        files = [files[i] for i in rng.permutation(len(files))]
        n_test, n_val = (round(len(files) * fractions[s]) for s in ("test", "val"))
        if len(files) >= 3:                                  # every split gets at least one recording
            n_test, n_val = max(n_test, 1), max(n_val, 1)
        out["test"] += files[:n_test]
        out["val"] += files[n_test:n_test + n_val]
        out["train"] += files[n_test + n_val:]
    return out


def load(task: Task, path: str, extractor, fractions: dict[str, float], seed: int, channels: int | list[int] | None,
         split_type: str) -> Data:
    """extractor.features(signal) gives the feature rows of one recording.

    channels=None uses every signal column (all recordings must have the same number), n the first n, a list those columns.
    split_type: "amongst_files" gives whole recordings to a split, "within_files" cuts every recording in train, val and test."""
    root, base = Path(path), Path(path) / task.folder
    if not base.is_dir():
        raise DataError(f"{root}: expected a folder with {task.layout} inside")
    recordings = task.recordings(base)
    if isinstance(channels, list):
        columns, needed = channels, max(channels) + 1
    else:
        columns, needed = slice(channels), channels
    data = Data([name for name in recordings if name], columns)
    if split_type == "within_files":
        data.cut = fractions
        jobs = [(file, SPLITS) for files in recordings.values() for file in files]
    else:
        jobs = [(file, (split,)) for split, files in _files_by_split(root, base, recordings, fractions, seed).items() for file in files]
    found: dict[str, list[tuple]] = {s: [] for s in SPLITS}  # (recording, feature rows, targets) of every recording used
    widest, shown = 0, time.time()
    for done, (file, splits) in enumerate(jobs, 1):
        name = file.relative_to(base).as_posix()
        if time.time() - shown >= 10:                        # large datasets take minutes: say how far it is
            progress.step(f"reading recordings: {done} of {len(jobs)}")
            shown = time.time()
        if not file.is_file():
            raise DataError(f"listed recording not found: {file}")
        signals, target = task.columns(read_signal(file))
        width = signals.shape[1]
        if not data.channels:                                # the first recording
            needed = needed or width
            data.channels = len(channels) if isinstance(channels, list) else needed
            extractor.set_channels(data.channels)
        if width < needed or (width > needed and not channels):
            raise DataError(f"{name} has {width} signal columns, but " + (f"channels: {channels} needs {needed}" if channels else
                            f"the first recording has {needed}; all recordings need the same number"))
        widest = max(widest, width)
        for split in splits:
            try:
                rows = extractor.features(data.signal(signals, split)).astype(np.float32)
                y = task.targets(name, data.classes, None if target is None else data.part(target, split), extractor, len(rows))
                found[split].append((name, rows[:len(y)], y))
            except ValueError as error:
                data.warnings.append(f"skipped {name}{f' ({split})' if data.cut else ''}: {error}")
    for split, used in found.items():
        if not used:
            why = f" ({len(data.warnings)} skipped, for example {data.warnings[-1]})" if data.warnings else ""
            raise DataError(f"no usable recordings in the {split} split{why}")
        names, rows, targets = zip(*used)
        data.X[split], data.y[split], data.files[split] = np.concatenate(rows), np.concatenate(targets), len(used)
        data.groups[split] = np.repeat(names, [len(x) for x in rows])
        if not (np.isfinite(data.X[split]).all() and np.isfinite(data.y[split]).all()):
            raise DataError(f"{split}: the features or targets contain NaN or infinity")
    if isinstance(channels, int) and widest > channels:
        data.warnings.append(f"the recordings have {widest} signal columns; only the first {data.channels} are used (channels: {data.channels})")
    task.check(data.y["train"], data.classes)
    return data
