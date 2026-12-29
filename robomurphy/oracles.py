"""Unified registry of 14-DoF continuous-control demonstration oracles for all 101 RoboMurphy tasks."""

from __future__ import annotations

from typing import Callable

from robomurphy.oracles_easy import EASY_ORACLES
from robomurphy.oracles_hard import HARD_ORACLES
from robomurphy.oracles_medium import MEDIUM_ORACLES
from robomurphy.oracles_pro import PRO_ORACLES

ALL_ORACLES: dict[str, Callable] = {
    **EASY_ORACLES,
    **MEDIUM_ORACLES,
    **HARD_ORACLES,
    **PRO_ORACLES,
}
