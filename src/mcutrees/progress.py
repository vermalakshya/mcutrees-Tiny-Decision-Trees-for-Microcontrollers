"""What a run is doing, on the screen: the minutes and seconds since it started and one line of text."""

import time

_started = time.time()


def start() -> None:
    """Start the clock of one experiment."""
    global _started
    _started = time.time()


def step(message: str) -> None:
    minutes, seconds = divmod(int(time.time() - _started), 60)
    print(f"[{minutes:3d}:{seconds:02d}] {message}", flush=True)
