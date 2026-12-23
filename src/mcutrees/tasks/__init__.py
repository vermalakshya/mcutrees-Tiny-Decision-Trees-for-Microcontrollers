"""The kinds of problems mcutrees solves: `task:` in an experiment file."""

from .base import Task
from .classification import Classification
from .forecasting import Forecasting
from .regression import Regression

TASKS: dict[str, Task] = {task.name: task for task in (Classification(), Regression(), Forecasting())}
