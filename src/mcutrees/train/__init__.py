"""An algorithm is a function (X, y, params, seed) -> Forest with the parameters it knows. The tasks list the ones they offer."""

from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

import numpy as np

from ..errors import ConfigError, closest
from ..ir import Forest


class Algorithm(NamedTuple):
    name: str
    trainer: Callable[..., Forest]
    known: Iterable[str]                         # the parameters it accepts
    space: dict[str, Any]                        # the default search space, see tune.py
    kernel: str = "compact"                      # its C layout

    def check_names(self, names: Iterable[str], where: str) -> None:
        for name in names:
            if name not in self.known:
                raise ConfigError(f"{where}.{name} is not a parameter of {self.name}{closest(name, self.known)}")

    def fit(self, params: dict[str, Any], X: np.ndarray, y: np.ndarray, seed: int) -> Forest:
        """Train with exactly these parameters."""
        self.check_names(params, "model.params")
        try:
            return self.trainer(X, y, params, seed)
        except (TypeError, ValueError) as error:         # scikit-learn's message names the bad value
            raise ConfigError(f"model.params: {str(error).strip().splitlines()[0]}") from None
