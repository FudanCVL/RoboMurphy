"""Registry of all 101 RoboMurphy tasks (26 Easy, 25 Medium, 25 Hard, 25 Pro) x (trap, normal) = 202 configs."""

from __future__ import annotations

from robomurphy.tasks.base import MurphyTask, TaskSpec
from robomurphy.tasks.easy import EASY_TASKS
from robomurphy.tasks.hard import HARD_TASKS
from robomurphy.tasks.medium import MEDIUM_TASKS
from robomurphy.tasks.pro import PRO_TASKS

ALL_TASKS: dict[str, type[MurphyTask]] = {
    **EASY_TASKS,
    **MEDIUM_TASKS,
    **HARD_TASKS,
    **PRO_TASKS,
}

TASK_IDS: tuple[str, ...] = tuple(ALL_TASKS.keys())


def make_task(task_id: str, mode: str = "trap", seed: int = 0) -> MurphyTask:
    if task_id not in ALL_TASKS:
        raise KeyError(f"Unknown task_id {task_id!r}; expected one of {TASK_IDS}")
    return ALL_TASKS[task_id](mode=mode, seed=seed)


def get_spec(task_id: str) -> TaskSpec:
    return ALL_TASKS[task_id].spec
