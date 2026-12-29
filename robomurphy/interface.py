"""Public Dual Franka Panda 14-DoF continuous-control tool interface for RoboMurphy agents."""

from __future__ import annotations


def _num(lo: float, hi: float) -> dict:
    return {"type": "number", "minimum": lo, "maximum": hi}


def _vec(n: int, lo: float, hi: float) -> dict:
    return {"type": "array", "items": _num(lo, hi), "minItems": n, "maxItems": n}


def _tool(name: str, desc: str, props: dict) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": desc,
        "inputSchema": {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        },
    }


TOOLS = [
    _tool(
        "observe",
        "Capture the 3-camera robot observation (top large panoramic main_front view, bottom-left left_wrist, "
        "bottom-right right_wrist) and full 14-DoF Dual Franka proprioception. No simulation time advances.",
        {},
    ),
    _tool(
        "arms",
        "Move left and/or right Franka gripper continuously relative to its CURRENT world pose "
        "(interpolated 30 Hz IK -> 14-DoF joint drives in 240 Hz PhysX). "
        "World frame: +x right, +y forward across table, +z up (table surface z=0.75 m). "
        "Pass [0,0,0] for an arm to hold its current pose while the other arm moves. Then observes.",
        {
            "left_delta_m": _vec(3, -0.45, 0.45),
            "left_rot_rad": _vec(3, -1.57, 1.57),
            "right_delta_m": _vec(3, -0.45, 0.45),
            "right_rot_rad": _vec(3, -1.57, 1.57),
            "seconds": _num(0.2, 4.0),
        },
    ),
    _tool(
        "joints",
        "Apply direct 14-DoF incremental joint targets (7 rad deltas per arm) smoothly over duration, then observe.",
        {
            "left_delta_rad": _vec(7, -1.57, 1.57),
            "right_delta_rad": _vec(7, -1.57, 1.57),
            "seconds": _num(0.2, 4.0),
        },
    ),
    _tool(
        "grippers",
        "Set target finger opening width in meters [0.0 = closed, 0.08 = fully open] for left and right grippers, "
        "execute for duration, then observe.",
        {
            "left_width_m": _num(0.0, 0.08),
            "right_width_m": _num(0.0, 0.08),
            "seconds": _num(0.15, 2.5),
        },
    ),
    _tool(
        "wait",
        "Hold current 14-DoF joint and gripper targets for duration to observe dynamic physics (rolling, tipping, "
        "spring rebound, timers), then observe.",
        {"seconds": _num(0.2, 5.5)},
    ),
    _tool(
        "finish",
        "End the episode when you believe the task is completely solved or cannot be solved further.",
        {},
    ),
]


def build_task_prompt(instruction: str, max_calls: int) -> str:
    return f"""You control a fixed-base Dual Franka Panda tabletop bimanual robot (14-DoF arms + 2 parallel grippers) in a realistic physical simulation.

TASK INSTRUCTION:
{instruction}

ROBOT & WORKSPACE GEOMETRY:
- World coordinate frame: +x is RIGHT, +y is FORWARD across the table away from the robot bases, +z is UP.
- Tabletop surface sits at z = 0.75 m, spanning x in [-0.72, +0.72] m, y in [-0.08, +0.82] m (with low guardrails along left, right, and back edges).
- Left Franka base is mounted at (-0.36, -0.05, 0.75); Right Franka base is mounted at (+0.36, -0.05, 0.75).
- Far-left objects (x < -0.35) are only reachable by the LEFT arm; far-right objects (x > +0.35) are only reachable by the RIGHT arm; center region (x in [-0.25, +0.25], y in [0.15, 0.58]) is shared by BOTH arms.
- Deep objects (y > 0.72) exceed direct arm reach unless brought closer or manipulated with tools.
- Gripper fingertip center is reported directly as `eef_pos_m` in proprioception; gripper width is 0.00 m (closed) to 0.08 m (fully open).
- At the initial downward orientation, the two parallel fingers open along the world X axis; pass `rot_rad=[0, 0, 1.57]` to rotate the wrist 90 deg around Z if you need to clamp along the Y axis.
- The top large `main_front` camera sits centered between the two robot bases looking forward toward `+y`, so moving right in the main image corresponds to `+x` and moving deeper into the scene corresponds to `+y`.
- The bottom two views are `left_wrist` (bottom-left) and `right_wrist` (bottom-right), mounted on each `panda_hand` looking straight down at the gripper fingertips.

IMPORTANT NOTES:
- Continuous rigid-body physics governs the workspace; observe the scene carefully before and after each action.
- Always call `observe` first to inspect the scene from the 3-view layout (top large `main_front`, bottom-left `left_wrist`, bottom-right `right_wrist`).
- After each action, check the visual and proprioceptive feedback. If an action does not achieve the expected physical effect, diagnose the cause from the observation and adapt your strategy instead of repeating the same motion.
- Only low-level continuous motor tools (`arms`, `joints`, `grippers`, `wait`, `observe`, `finish`) are available; there are no teleport or semantic grasp shortcuts.
- Budget: at most {max_calls} robot tool calls. Call `finish` once the task goal is visibly satisfied and stable.
"""
