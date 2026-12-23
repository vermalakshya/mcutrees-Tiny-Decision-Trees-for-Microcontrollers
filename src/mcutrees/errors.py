"""Errors with a plain message. The command line prints them without a traceback."""

import difflib
from collections.abc import Iterable


class McuTreesError(Exception):
    pass


class ConfigError(McuTreesError):
    """The experiment file is wrong."""


class DataError(McuTreesError):
    """The dataset is wrong."""


class Unsupported(McuTreesError):
    """A kernel cannot hold this model."""


def closest(name: str, known: Iterable[str]) -> str:
    """" (did you mean x?)" for a mistyped name, or nothing."""
    match = difflib.get_close_matches(str(name), known, 1)
    return f" (did you mean {match[0]}?)" if match else ""
