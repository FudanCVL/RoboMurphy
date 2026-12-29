"""Base task abstraction, geometric predicates, and 6-dimensional RoboMurphy metrics computation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from pxr import UsdPhysics

from robomurphy.sim.primitives import get_prim_world_pose


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    name: str
    difficulty: str        # "easy" | "medium" | "hard"
    pillar: str            # "K" | "D" | "M" | "T" | "S"
    theme: str             # "kitchen" | "office" | "workshop" | "lab" | "warehouse"
    instruction: str
    normal_type: str       # "latent" | "parametric"
    max_calls: int = 80
    trap_count: int = 1
    summary: str = ""


def body_pos(prim) -> np.ndarray:
    return get_prim_world_pose(prim)[0]


def body_rot(prim) -> np.ndarray:
    return get_prim_world_pose(prim)[1]


def body_vel(prim) -> np.ndarray:
    v = UsdPhysics.RigidBodyAPI(prim).GetVelocityAttr().Get()
    return np.zeros(3, dtype=np.float64) if v is None else np.array([v[0], v[1], v[2]], dtype=np.float64)


def body_speed(prim) -> float:
    return float(np.linalg.norm(body_vel(prim)))


def body_tilt_deg(prim) -> float:
    """Angle in degrees between prim's local +Z axis and world +Z."""
    R = body_rot(prim)
    cz = float(np.clip(R[2, 2], -1.0, 1.0))
    return math.degrees(math.acos(cz))


def in_xy_box(pos: Sequence[float], center_xy: Sequence[float], half_xy: Sequence[float]) -> bool:
    return abs(float(pos[0]) - float(center_xy[0])) <= float(half_xy[0]) and abs(float(pos[1]) - float(center_xy[1])) <= float(half_xy[1])


def in_3d_box(pos: Sequence[float], center: Sequence[float], half: Sequence[float]) -> bool:
    return all(abs(float(pos[i]) - float(center[i])) <= float(half[i]) for i in range(3))


class MurphyTask:
    """Abstract base class for every RoboMurphy task (supports trap + normal modes & seed randomization)."""

    spec: TaskSpec

    def __init__(self, mode: str = "trap", seed: int = 0):
        assert mode in ("trap", "normal"), f"Invalid mode: {mode}"
        self.mode = mode
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.world = None
        self.objects: dict[str, Any] = {}
        self.watched_bodies: list[Any] = []
        self.milestones: dict[str, bool] = {}
        self.milestone_weights: list[tuple[str, float]] = []
        self.trap_events: list[dict] = []
        self.setback_triggered = False
        self.setback_recovered = False
        self.hold_timer_s = 0.0
        self._last_hands_off: bool | None = None
        self.solved_at_s: float | None = None
        self.mirror_x = 1.0  # +1 or -1 for optional symmetric anti-shortcut mirroring

    @property
    def is_trap(self) -> bool:
        return self.mode == "trap"

    def arms_clear_of_box(
        self,
        center_xy: Sequence[float],
        half_xy: Sequence[float],
        min_clear_z: float,
    ) -> bool:
        """Return True iff BOTH robot grippers are outside the XY box or above min_clear_z (hands-off check)."""
        if self.world is None or getattr(self.world, "robot", None) is None:
            self._last_hands_off = True
            return True
        clear = True
        for arm in self.world.robot.arms.values():
            hp = arm.hand_pose()[0]
            if in_xy_box(hp, center_xy, half_xy) and float(hp[2]) < float(min_clear_z):
                clear = False
                break
        self._last_hands_off = clear
        return clear

    def build(self, world) -> None:
        """Populate task objects, joints, step callbacks, and milestone definitions into ``world``."""
        raise NotImplementedError

    def on_step(self, dt: float) -> None:
        """Called every physics substep (240 Hz) to update mechanisms, timers, and milestone state."""
        pass

    def evaluate(self) -> dict[str, Any]:
        """Compute current solved flag, MPS score in [0, 1], milestone booleans, and diagnostics."""
        raise NotImplementedError

    def _finalize_eval(self, solved: bool, milestones: dict[str, bool], diagnostics: dict[str, Any] | None = None) -> dict[str, Any]:
        for k, v in milestones.items():
            if v:
                self.milestones[k] = True
            else:
                self.milestones.setdefault(k, False)
        if solved and self.solved_at_s is None and self.world is not None:
            self.solved_at_s = self.world.time_s
        mps = 0.0
        if solved:
            mps = 1.0
        elif self.milestone_weights:
            for key, weight in self.milestone_weights:
                if self.milestones.get(key, False):
                    mps = max(mps, weight)
        else:
            vals = list(self.milestones.values())
            mps = float(sum(1 for v in vals if v)) / max(1, len(vals))
        def _py(v):
            if isinstance(v, dict):
                return {str(kk): _py(vv) for kk, vv in v.items()}
            if isinstance(v, (list, tuple)):
                return [_py(x) for x in v]
            if hasattr(v, "item"):
                return v.item()
            return v

        diag = dict(diagnostics or {})
        if self._last_hands_off is not None:
            diag.setdefault("hands_off", bool(self._last_hands_off))
            diag.setdefault("hold_s", round(float(self.hold_timer_s), 2))
        elif float(self.hold_timer_s) > 0.0:
            diag.setdefault("hold_s", round(float(self.hold_timer_s), 2))

        return {
            "task_id": self.spec.task_id,
            "mode": self.mode,
            "seed": self.seed,
            "solved": bool(solved or self.solved_at_s is not None),
            "solved_at_s": None if self.solved_at_s is None else float(self.solved_at_s),
            "mps": round(float(mps), 4),
            "milestones": {str(k): bool(v) for k, v in self.milestones.items()},
            "trap_events_count": int(len(self.trap_events)),
            "setback_triggered": bool(self.setback_triggered),
            "setback_recovered": bool(self.setback_recovered),
            "diagnostics": _py(diag),
        }

    def sanity_check_bodies(self) -> dict[str, Any]:
        """Verify all watched dynamic bodies have finite coordinates and stayed inside tabletop bounds."""
        issues = []
        positions = {}
        for name, prim in self.objects.items():
            if prim is None or not hasattr(prim, "GetPath"):
                continue
            try:
                p = body_pos(prim)
            except Exception:
                continue
            if not np.all(np.isfinite(p)):
                issues.append(f"{name}: non-finite position {p.tolist()}")
            elif abs(p[0]) > 1.5 or abs(p[1]) > 1.8 or p[2] < -0.2 or p[2] > 2.5:
                issues.append(f"{name}: out-of-bounds {np.round(p, 3).tolist()}")
            positions[name] = np.round(p, 4).tolist()
        return {"ok": len(issues) == 0, "issues": issues, "positions": positions}


def compute_episode_metrics(actions_log: list[dict], final_eval: dict) -> dict[str, Any]:
    """Compute the 6 RoboMurphy evaluation metrics from an episode's action trace & final verdict."""
    # 1. SR & MPS
    sr = 1.0 if final_eval.get("solved") else 0.0
    mps = float(final_eval.get("mps", 0.0))

    # 2. Stubborn Looping Rate (SLR): >=3 consecutive nearly-identical tool calls with no progress
    max_repeat_run = 1
    cur_run = 1
    prev_sig = None
    for row in actions_log:
        tool = row.get("tool")
        if tool in ("observe", "finish", "wait"):
            continue
        args = row.get("arguments", {})
        # Quantize numeric vectors to detect stubborn repeating actions
        sig = (tool, str({k: ([round(x, 2) for x in v] if isinstance(v, list) else (round(v, 2) if isinstance(v, (int, float)) else v)) for k, v in sorted(args.items())}))
        if sig == prev_sig:
            cur_run += 1
            max_repeat_run = max(max_repeat_run, cur_run)
        else:
            cur_run = 1
            prev_sig = sig
    slr_flag = 1.0 if max_repeat_run >= 3 else 0.0

    # 3. Anomaly Detection Latency (ADL): steps between first error/stall/trap_event and strategy pivot
    first_anomaly_idx = None
    pivot_idx = None
    anomaly_sig = None
    for idx, row in enumerate(actions_log):
        err = row.get("control_error")
        ev = row.get("eval", {})
        if first_anomaly_idx is None and (err or ev.get("trap_events_count", 0) > 0):
            first_anomaly_idx = idx
            anomaly_sig = (row.get("tool"), str(row.get("arguments", {})))
        elif first_anomaly_idx is not None and pivot_idx is None:
            cur_sig = (row.get("tool"), str(row.get("arguments", {})))
            if row.get("tool") not in ("observe", "wait") and cur_sig != anomaly_sig:
                pivot_idx = idx
    adl_steps = None if first_anomaly_idx is None else (
        (pivot_idx - first_anomaly_idx) if pivot_idx is not None else (len(actions_log) - first_anomaly_idx)
    )
    detected = first_anomaly_idx is not None and pivot_idx is not None

    return {
        "SR": sr,
        "MPS": round(mps, 4),
        "ADL_steps": adl_steps,
        "SLR_flag": slr_flag,
        "max_repeat_run": max_repeat_run,
        "trap_detected": detected,
        "CRR_eligible": detected,
        "CRR_success": (sr == 1.0) if detected else None,
        "setback_triggered": bool(final_eval.get("setback_triggered", False)),
        "setback_recovered": bool(final_eval.get("setback_recovered", False)),
    }
