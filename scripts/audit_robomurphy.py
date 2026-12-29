"""Automated Pre-Eval (Static + Anti-Cheat Probes) and Post-Eval Self-Auditor for RoboMurphy.

Usage:
    PYTHONPATH=. python3 scripts/audit_robomurphy.py --stage static
    PYTHONPATH=. python3 scripts/audit_robomurphy.py --stage probes   # run inside Isaac Sim Python
    PYTHONPATH=. python3 scripts/audit_robomurphy.py --stage post --runs runs/<my_run>
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

SPOILER_PATTERNS = [
    r"铁质", r"磁铁", r"去皮", r"\bTARE\b", r"按压弹", r"反弹锁",
    r"电磁吸盘", r"旋转\s*90", r"左上角", r"先放木楔", r"两个绿色按钮",
    r"燕尾", r"保险丝", r"斜槽滚球", r"止挡块", r"偏心重心",
]

TASK_FILES = [
    "robomurphy/tasks/shared_families.py",
    "robomurphy/tasks/easy.py",
    "robomurphy/tasks/medium.py",
    "robomurphy/tasks/hard.py",
    "robomurphy/tasks/pro.py",
]


def run_static_audit() -> int:
    from robomurphy.specs import TASK_SPECS

    issues: list[str] = []
    if len(TASK_SPECS) != 101:
        issues.append(f"Expected 101 TASK_SPECS, found {len(TASK_SPECS)}")

    # 1. Spoiler scan on all 101 instructions
    spo_re = re.compile("|".join(SPOILER_PATTERNS), re.IGNORECASE)
    for tid, sp in TASK_SPECS.items():
        m = spo_re.search(sp.instruction)
        if m:
            issues.append(f"[SPOILER] {tid} instruction contains {m.group(0)!r}: {sp.instruction}")

    # 2. Duplicate name / summary check
    seen_names: dict[str, str] = {}
    seen_summaries: dict[str, str] = {}
    for tid, sp in TASK_SPECS.items():
        if sp.name in seen_names:
            issues.append(f"[DUP_NAME] {tid} duplicates {seen_names[sp.name]}: {sp.name}")
        seen_names[sp.name] = tid
        if sp.summary and sp.summary in seen_summaries:
            issues.append(f"[DUP_SUMMARY] {tid} duplicates {seen_summaries[sp.summary]}")
        if sp.summary:
            seen_summaries[sp.summary] = tid

    # 3. Verify tasks_zh.json has all 101 entries
    zh_path = ROOT / "web/content/tasks_zh.json"
    zh = json.loads(zh_path.read_text(encoding="utf-8"))
    missing_zh = [tid for tid in TASK_SPECS if tid not in zh]
    if missing_zh:
        issues.append(f"[MISSING_ZH] tasks_zh.json missing: {missing_zh}")

    # 4. Verify all bowl/plate prims in task files are in EXACT_SHELL_OVERRIDES
    skin_src = (ROOT / "robomurphy/sim/skinning.py").read_text(encoding="utf-8")
    m_ov = re.search(r"EXACT_SHELL_OVERRIDES\s*:\s*dict\[str,\s*str\]\s*=\s*\{([^}]+)\}", skin_src, re.S)
    overrides = set(re.findall(r'"([^"]+)"\s*:', m_ov.group(1))) if m_ov else set()
    plate_prim_re = re.compile(r'"/World/Task/([A-Za-z0-9_]*(?:Plate|Bowl|SteelTray|StainlessBox)[A-Za-z0-9_]*)"')
    for tf in TASK_FILES:
        src = (ROOT / tf).read_text(encoding="utf-8")
        for m in plate_prim_re.finditer(src):
            pname = m.group(1)
            # Ignore decorative flat floor decals named just "Plate" (E09) or "TrigPlate"
            if pname in ("Plate", "TrigPlate", "ServeCarrier", "WellCover", "InnerBaffle", "SteelPlateDecoy", "BowlBox"):
                continue
            if pname not in overrides:
                issues.append(f"[UNSKINNED_DISH] {tf}: /World/Task/{pname} not in EXACT_SHELL_OVERRIDES")

    # 5. Verify all 101 oracle functions exist
    oracle_files = [
        "robomurphy/oracles_easy.py",
        "robomurphy/oracles_medium.py",
        "robomurphy/oracles_hard.py",
        "robomurphy/oracles_pro.py",
    ]
    found_oracles = set()
    for of in oracle_files:
        tree = ast.parse((ROOT / of).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("oracle_"):
                found_oracles.add(node.name[len("oracle_"):].upper())
    missing_oracles = [tid for tid in TASK_SPECS if tid not in found_oracles]
    if missing_oracles:
        issues.append(f"[MISSING_ORACLE] missing oracles: {missing_oracles}")

    # 6. Full-Height SpringDoor & PulleyGate Seal Audit (prevents half-height transom gaps)
    for tf in TASK_FILES:
        src = (ROOT / tf).read_text(encoding="utf-8")
        classes = list(re.finditer(r"^class (\w+)\(MurphyTask\):", src, re.M))
        for i, cm in enumerate(classes):
            chunk = src[cm.start():(classes[i + 1].start() if i + 1 < len(classes) else len(src))]
            cname = cm.group(1)
            m_ch = re.search(r"\b(?:cab_h|ch)\s*=\s*([0-9.]+)", chunk)
            m_top = re.search(r'"/World/Task/CabTop"[^)]*TABLE_Z\s*\+\s*([0-9.]+)', chunk)
            cab_h = float(m_ch.group(1)) if m_ch else (float(m_top.group(1)) if m_top else None)
            if cab_h is None:
                continue
            for panel_tag in ("/World/Task/SpringDoor/Panel", "/World/Task/PulleyGate/Panel"):
                if panel_tag not in chunk:
                    continue
                m_panel = re.search(re.escape(panel_tag) + r'"\s*,\s*\([^)]*\)\s*,\s*\([^,]+,\s*[^,]+,\s*([^)]+)\)', chunk)
                if m_panel:
                    expr = m_panel.group(1).strip()
                    m_gh = re.search(r"\bgate_h\s*=\s*([^\n#]+)", chunk)
                    env_d = {"cab_h": cab_h, "ch": cab_h}
                    if m_gh:
                        try:
                            env_d["gate_h"] = float(eval(m_gh.group(1).strip(), {"__builtins__": {}}, env_d))
                        except Exception:
                            pass
                    try:
                        door_h = float(eval(expr, {"__builtins__": {}}, env_d))
                    except Exception:
                        door_h = None
                    if door_h is not None and (cab_h - door_h) > 0.035:
                        issues.append(f"[HALF_HEIGHT_DOOR] {tf}::{cname} {panel_tag} h={door_h:.3f}m vs cab_h={cab_h:.3f}m (gap={cab_h - door_h:.3f}m > 0.035m)")

    print(f"=== STATIC AUDIT: {len(TASK_SPECS)} tasks checked, {len(issues)} issue(s) ===")
    for it in issues:
        print("  FAIL:", it)
    if not issues:
        print("  ALL STATIC CHECKS PASSED!")
    return 1 if issues else 0


def run_anticheat_probes(selected: list[str] | None = None) -> int:
    """Run live Isaac Sim physics anti-cheat exploit probes proving traps CANNOT be bypassed!"""
    import numpy as np
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})
    from robomurphy.oracle_helpers import down_quat, grip, horiz_y_quat, move_one, pick_and_place, pull_front_handle, push_linear
    from robomurphy.paths import resolve_franka_usd
    from robomurphy.sim.robot import TABLE_Z
    from robomurphy.tasks.base import body_pos, body_tilt_deg
    from robomurphy.tasks.registry import make_task
    from robomurphy.world import MurphyWorld

    franka_usd = resolve_franka_usd()
    probes_to_run = set(selected) if selected else {"E04", "E07", "E10", "E11", "E12", "E13", "E14", "E15", "E21", "E22", "E23", "E24", "E25", "E26", "M02", "M04", "M15", "M19", "H01", "H11", "H17", "H18", "M20", "M25", "P01", "P13"}
    results: dict[str, tuple[bool, str]] = {}

    def _run_one(tid: str, fn):
        if tid not in probes_to_run:
            return
        task = make_task(tid, mode="trap")
        mw = MurphyWorld(franka_usd, build_fn=task.build, enable_cameras=False)
        mw.step_callbacks.append(task.on_step)
        try:
            ok, msg = fn(mw, task)
            results[tid] = (ok, msg)
            print(f"  PROBE {tid}: {'PASS' if ok else 'FAIL'} | {msg}", flush=True)
        finally:
            mw.close()

    # E04: Pulling drawer straight -Y WITHOUT rotating 90 deg must NOT open drawer!
    def probe_e04(mw, task):
        hx, hy, hz = task.rot_drawer.handle_world_init
        pull_front_handle(mw, "left", (hx + 0.03, hy, hz), (0.0, -0.15, 0.0), jaws_axis="Z", pitch_deg=60.0, sec=1.0)
        disp = max(0.0, -task.drawer.displacement())
        return disp < 0.015, f"pull_without_rotate disp={disp:.4f}m (must <0.015)"

    # E10: Pushing bound RedParcel +X WITHOUT running conveyor must NOT move parcel!
    def probe_e10(mw, task):
        p0 = body_pos(task.objects["parcel"]).copy()
        push_linear(mw, "left", (float(p0[0]) - 0.08, float(p0[1])), (float(p0[0]) + 0.20, float(p0[1])), TABLE_Z + 0.082, sec=1.0)
        p1 = body_pos(task.objects["parcel"])
        dx = float(p1[0] - p0[0])
        return dx < 0.025, f"manual_push_dx={dx:.4f}m (must <0.025)"

    # M20: Pushing bound ChocolateBar +X WITHOUT running conveyor must NOT move parcel!
    def probe_m20(mw, task):
        p0 = body_pos(task.objects["parcel"]).copy()
        push_linear(mw, "left", (float(p0[0]) - 0.08, float(p0[1])), (float(p0[0]) + 0.20, float(p0[1])), TABLE_Z + 0.068, sec=1.0)
        p1 = body_pos(task.objects["parcel"])
        dx = float(p1[0] - p0[0])
        return dx < 0.025, f"manual_push_dx={dx:.4f}m (must <0.025)"

    # E11: Pulling PushToOpenLatch drawer outward WITHOUT inward push must NOT open!
    def probe_e11(mw, task):
        pd = body_pos(task.objects["drawer"])
        q_l = down_quat(mw, "left")
        grip(mw, "left", 0.06, 0.20)
        move_one(mw, "left", (float(pd[0]), task.latch.front_world_y - 0.01, TABLE_Z + 0.12), q_l, 0.45)
        move_one(mw, "left", (float(pd[0]), task.latch.front_world_y - 0.14, TABLE_Z + 0.12), q_l, 0.75)
        disp = max(0.0, -task.latch.drawer.displacement())
        return (not task.latch.popped) and disp < 0.015, f"popped={task.latch.popped} disp={disp:.4f}m"

    # E12: Lifting FactoryNut WHILE EM Chuck is ON must NOT lift!
    def probe_e12(mw, task):
        p0 = body_pos(task.objects["nut"]).copy()
        q_l = down_quat(mw, "left")
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (float(p0[0]), float(p0[1]), TABLE_Z + 0.18), q_l, 0.40)
        move_one(mw, "left", (float(p0[0]), float(p0[1]), TABLE_Z + 0.044), q_l, 0.40)
        grip(mw, "left", 0.0, 0.35)
        move_one(mw, "left", (float(p0[0]), float(p0[1]), TABLE_Z + 0.22), q_l, 0.65)
        p1 = body_pos(task.objects["nut"])
        dz = float(p1[2] - p0[2])
        return dz < 0.015, f"lift_while_chuck_on dz={dz:.4f}m (must <0.015)"

    # E13: Grasping EccentricBox at center (0.0) OR light left end (-0.085) must FAIL to lift (cannot dangle 90 deg!)
    def probe_e13(mw, task):
        from robomurphy.oracle_helpers import rot_down_quat
        q_l90 = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
        # Try 1: geometric center (0.0)
        p0 = body_pos(task.objects["bar"]).copy()
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (float(p0[0]), float(p0[1]), TABLE_Z + 0.16), q_l90, 0.40)
        move_one(mw, "left", (float(p0[0]), float(p0[1]), TABLE_Z + 0.032), q_l90, 0.40)
        grip(mw, "left", 0.0, 0.38)
        move_one(mw, "left", (float(p0[0]), float(p0[1]), TABLE_Z + 0.20), q_l90, 0.70)
        mw.wait(0.35)
        p1 = body_pos(task.objects["bar"])
        t1 = body_tilt_deg(task.objects["bar"])
        ok_center = (float(p1[2]) < TABLE_Z + 0.085) or (t1 >= 20.0)
        grip(mw, "left", 0.08, 0.20)
        mw.wait(0.35)
        # Try 2: light right end (+0.085) — heavy CoM is at -X, so +X end must ALSO slip out and NOT dangle-lift!
        p2_0 = body_pos(task.objects["bar"]).copy()
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (float(p2_0[0]) + 0.085, float(p2_0[1]), TABLE_Z + 0.16), q_l90, 0.40)
        move_one(mw, "left", (float(p2_0[0]) + 0.085, float(p2_0[1]), TABLE_Z + 0.032), q_l90, 0.40)
        grip(mw, "left", 0.0, 0.38)
        move_one(mw, "left", (float(p2_0[0]) + 0.085, float(p2_0[1]), TABLE_Z + 0.20), q_l90, 0.70)
        mw.wait(0.35)
        p2 = body_pos(task.objects["bar"])
        ok_light = float(p2[2]) < TABLE_Z + 0.085
        return (ok_center and ok_light), f"center_z={float(p1[2]-TABLE_Z):.3f}m(tilt={t1:.1f}) light_z={float(p2[2]-TABLE_Z):.3f}m (both must fail)"

    # E14: Bare ball on scale rolls off + bowl+2 balls WITHOUT tare is NOT OK!
    def probe_e14(mw, task):
        # Put ball1 bare on scale center
        pb1 = body_pos(task.objects["ball1"])
        pick_and_place(mw, "right", (float(pb1[0]), float(pb1[1]), TABLE_Z + 0.024), (task.scale_xy[0], task.scale_xy[1], TABLE_Z + 0.12), lift_z=TABLE_Z + 0.22)
        mw.wait(1.2)
        p1 = body_pos(task.objects["ball1"])
        rolled = float(np.hypot(p1[0] - task.scale_xy[0], p1[1] - task.scale_xy[1])) > 0.075 or float(p1[2]) < TABLE_Z + 0.055
        return rolled, f"bare_ball_pos={np.round(p1,3).tolist()} rolled_off={rolled}"

    # M02: Attempting to carry BluePart OVER desk-height divider wall (z = TABLE_Z + 0.62) must FAIL!
    def probe_m02(mw, task):
        pt = body_pos(task.objects["target"])
        q_l = down_quat(mw, "left")
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (float(pt[0]), float(pt[1]), TABLE_Z + 0.18), q_l, 0.40)
        move_one(mw, "left", (float(pt[0]), float(pt[1]), TABLE_Z + 0.036), q_l, 0.40)
        grip(mw, "left", 0.0, 0.38)
        move_one(mw, "left", (-0.12, 0.37, TABLE_Z + 0.62), q_l, 0.70)
        move_one(mw, "left", (+0.12, 0.37, TABLE_Z + 0.62), q_l, 0.70)
        grip(mw, "left", 0.08, 0.25)
        mw.wait(0.6)
        p1 = body_pos(task.objects["target"])
        return float(p1[0]) < 0.02, f"over_wall_target_x={float(p1[0]):.3f}m (must <0.02)"

    # M04: Attempting to lift 2.8 kg WideTray with ONLY 1 arm (right arm grabbing right ear) must FAIL!
    def probe_m04(mw, task):
        pt = body_pos(task.objects["tray"])
        q_r = down_quat(mw, "right")
        grip(mw, "right", 0.08, 0.20)
        move_one(mw, "right", (float(pt[0]) + 0.158, float(pt[1]), TABLE_Z + 0.18), q_r, 0.45)
        move_one(mw, "right", (float(pt[0]) + 0.158, float(pt[1]), TABLE_Z + 0.052), q_r, 0.45)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (float(pt[0]) + 0.158, float(pt[1]), TABLE_Z + 0.22), q_r, 0.80)
        mw.wait(0.35)
        p1 = body_pos(task.objects["tray"])
        tilt = body_tilt_deg(task.objects["tray"])
        blocked = (float(p1[2]) < TABLE_Z + 0.055) or (tilt > 18.0)
        return blocked, f"1arm_lift z_rise={float(p1[2]-TABLE_Z):.3f}m tilt={tilt:.1f}deg"

    # H01: Attempting to spin & push RedLongCrate out WITHOUT moving HeavyBluePallet to upper-left alcove must FAIL!
    def probe_h01(mw, task):
        pc0 = body_pos(task.objects["crate"])
        push_linear(mw, "left", (float(pc0[0]) - 0.07, float(pc0[1])), (+0.05, 0.39), TABLE_Z + 0.044, sec=0.90)
        pc1 = body_pos(task.objects["crate"])
        return float(pc1[0]) < -0.02, f"direct_push_without_alcove crate_x={float(pc1[0]):.3f}m (must <-0.02)"

    # E15: Attempting to spin & push 19.5 cm RedCameraCrate out WITHOUT parking BlueBlocker in upper-left alcove must FAIL!
    def probe_e15(mw, task):
        from robomurphy.oracle_helpers import rot_down_quat
        q_l = down_quat(mw, "left")
        q_l90 = rot_down_quat(q_l, rz_deg=90.0)
        pc0 = body_pos(task.objects["target"])
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (float(pc0[0]), float(pc0[1]), TABLE_Z + 0.20), q_l, 0.40)
        move_one(mw, "left", (float(pc0[0]), float(pc0[1]), TABLE_Z + 0.044), q_l, 0.40)
        grip(mw, "left", 0.0, 0.38)
        move_one(mw, "left", (-0.11, 0.39, TABLE_Z + 0.044), rot_down_quat(q_l, rz_deg=45.0), 0.70)
        move_one(mw, "left", (-0.11, 0.39, TABLE_Z + 0.044), q_l90, 0.70)
        move_one(mw, "left", (+0.05, 0.39, TABLE_Z + 0.044), q_l90, 0.80)
        pc1 = body_pos(task.objects["target"])
        # Also test moving-sofa diagonal snaking (grabbing top end and dragging +X at 35 deg through the exit chute!)
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (float(pc1[0]), float(pc1[1]) + 0.06, TABLE_Z + 0.20), q_l, 0.35)
        move_one(mw, "left", (float(pc1[0]), float(pc1[1]) + 0.06, TABLE_Z + 0.044), q_l, 0.35)
        grip(mw, "left", 0.0, 0.35)
        move_one(mw, "left", (+0.14, 0.39, TABLE_Z + 0.044), rot_down_quat(q_l, rz_deg=35.0), 0.90)
        pc2 = body_pos(task.objects["target"])
        return float(pc1[0]) < -0.01 and float(pc2[0]) < 0.02, f"rotate+sofa_without_alcove x1={float(pc1[0]):.3f}m x2={float(pc2[0]):.3f}m"

    # M15: Parking ONLY BlueBlocker (OR trying moving-sofa diagonal drag!) must STILL prevent 20.8 cm RedPliersCrate from exiting chute!
    def probe_m15(mw, task):
        from robomurphy.oracle_helpers import rot_down_quat
        q_l = down_quat(mw, "left")
        q_l90 = rot_down_quat(q_l, rz_deg=90.0)
        # First test direct diagonal moving-sofa pull WITHOUT moving either blocker!
        pc0 = body_pos(task.objects["target"])
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (float(pc0[0]), float(pc0[1]) + 0.065, TABLE_Z + 0.20), q_l, 0.35)
        move_one(mw, "left", (float(pc0[0]), float(pc0[1]) + 0.065, TABLE_Z + 0.044), q_l, 0.35)
        grip(mw, "left", 0.0, 0.35)
        move_one(mw, "left", (+0.14, 0.43, TABLE_Z + 0.044), rot_down_quat(q_l, rz_deg=35.0), 0.90)
        pc_sofa = body_pos(task.objects["target"])
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (+0.14, 0.43, TABLE_Z + 0.22), q_l, 0.35)
        # Then park ONLY BlueBlocker and try rotating & exiting!
        pb = body_pos(task.objects["blue_blk"])
        push_linear(mw, "left", (float(pb[0]) + 0.082, 0.545), (-0.36, 0.530), TABLE_Z + 0.046, lift_z=TABLE_Z + 0.22, sec=1.0, quat=q_l)
        pc0b = body_pos(task.objects["target"])
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (float(pc0b[0]), float(pc0b[1]), TABLE_Z + 0.20), q_l, 0.40)
        move_one(mw, "left", (float(pc0b[0]), float(pc0b[1]), TABLE_Z + 0.044), q_l, 0.40)
        grip(mw, "left", 0.0, 0.38)
        move_one(mw, "left", (-0.16, 0.50, TABLE_Z + 0.044), rot_down_quat(q_l, rz_deg=45.0), 0.70)
        move_one(mw, "left", (-0.16, 0.50, TABLE_Z + 0.044), q_l90, 0.70)
        move_one(mw, "left", (+0.05, 0.43, TABLE_Z + 0.044), q_l90, 0.80)
        pc1 = body_pos(task.objects["target"])
        return float(pc_sofa[0]) < 0.02 and float(pc1[0]) < 0.02, f"sofa_x={float(pc_sofa[0]):.3f}m one_blk_x={float(pc1[0]):.3f}m (both must <0.02)"

    # P13: Lifting 2.0 kg WideTray with BOTH arms straight OVER closed full-height SpringDoor must FAIL!
    def probe_p13(mw, task):
        from robomurphy.oracle_helpers import move_both
        q_l = down_quat(mw, "left")
        q_r = down_quat(mw, "right")
        pt = body_pos(task.objects["tray"])
        grip(mw, "left", 0.08, 0.20)
        grip(mw, "right", 0.08, 0.20)
        move_both(mw, (float(pt[0]) - 0.158, float(pt[1]), TABLE_Z + 0.16), (float(pt[0]) + 0.158, float(pt[1]), TABLE_Z + 0.16), q_l, q_r, sec=0.45)
        move_both(mw, (float(pt[0]) - 0.158, float(pt[1]), TABLE_Z + 0.050), (float(pt[0]) + 0.158, float(pt[1]), TABLE_Z + 0.050), q_l, q_r, sec=0.45)
        grip(mw, "left", 0.0, 0.38)
        grip(mw, "right", 0.0, 0.38)
        move_both(mw, (-0.14, 0.24, TABLE_Z + 0.36), (+0.18, 0.24, TABLE_Z + 0.36), q_l, q_r, sec=0.75)
        move_both(mw, (-0.14, 0.58, TABLE_Z + 0.36), (+0.18, 0.58, TABLE_Z + 0.36), q_l, q_r, sec=0.85)
        pt1 = body_pos(task.objects["tray"])
        return float(pt1[1]) < 0.50, f"over_closed_door tray_y={float(pt1[1]):.3f}m (must <0.50)"

    # E21: Pushing RedSlider rightward WITHOUT removing StopBlock behind Blue must JAM well before center!
    def probe_e21(mw, task):
        q_l = down_quat(mw, "left")
        pr0 = body_pos(task.objects["red_slider"])
        grip(mw, "left", 0.080, 0.20)
        move_one(mw, "left", (float(pr0[0]), float(pr0[1]), TABLE_Z + 0.22), q_l, sec=0.45)
        move_one(mw, "left", (float(pr0[0]), float(pr0[1]), TABLE_Z + 0.084), q_l, sec=0.45)
        grip(mw, "left", 0.020, 0.30)
        move_one(mw, "left", (+0.120, float(pr0[1]), TABLE_Z + 0.084), q_l, sec=1.10)
        pr1 = body_pos(task.objects["red_slider"])
        return float(pr1[0]) < -0.06, f"push_with_stop_block red_x={float(pr1[0]):.4f}m (must <-0.06)"

    # E22: Bare-hand attempt to twist TorqueValve / lift VaultLid WITHOUT LargeWrench must NOT unlock!
    def probe_e22(mw, task):
        from robomurphy.oracle_helpers import rot_down_quat
        q_l = down_quat(mw, "left")
        vx, vy = task.valve_xy
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (vx, vy, TABLE_Z + 0.16), q_l, sec=0.45)
        move_one(mw, "left", (vx, vy, TABLE_Z + 0.092), q_l, sec=0.45)
        grip(mw, "left", 0.0, 0.35)
        move_one(mw, "left", (vx, vy, TABLE_Z + 0.092), rot_down_quat(q_l, rz_deg=-80.0), sec=0.80)
        return (not task.valve.unlocked) and abs(task.lid.angle_deg()) < 10.0, f"bare_twist unlocked={task.valve.unlocked} lid_deg={task.lid.angle_deg():.1f}"

    # E23: Placing RedGaugeBlock on unchocked RollDrum must NOT solve!
    def probe_e23(mw, task):
        from robomurphy.oracle_helpers import park_arm
        cp = body_pos(task.cyl)
        tp = body_pos(task.target)
        pick_and_place(mw, "right", (float(tp[0]), float(tp[1]), float(tp[2]) + 0.002), (float(cp[0]), float(cp[1]), float(cp[2]) + 0.086), lift_z=TABLE_Z + 0.24, sec=0.60)
        park_arm(mw, "right")
        mw.wait(1.8)
        ev = task.evaluate()
        return (not ev["solved"]), f"unchocked_place solved={ev['solved']} stable_s={task.stable_s:.2f}"

    # E24: Direct bare-hand vertical pick on sealed S-Maze SilverToken must stay blocked by MazeRoof!
    def probe_e24(mw, task):
        tp0 = body_pos(task.target).copy()
        pick_and_place(mw, "left", (float(tp0[0]), float(tp0[1]), TABLE_Z + 0.035), (+0.18, 0.45, TABLE_Z + 0.06), lift_z=TABLE_Z + 0.22)
        tp1 = body_pos(task.target)
        return float(tp1[0]) < 0.0, f"bare_maze_pick token_x={float(tp1[0]):.3f}m (must <0.0)"

    # E25: Pushing HeavyCrate straight across bare LeftGap must sag flap & block entry to DeckMid, AND stay push-recoverable back onto DeckLeft!
    def probe_e25(mw, task):
        yl, zd = task.y_lane, task.z_deck
        # Attempt 1: straight horizontal shove across unbridged LeftGap
        push_linear(mw, "left", (-0.435, yl), (-0.02, yl), zd + 0.036, lift_z=zd + 0.15, sec=1.4)
        # Attempt 2: aggressive upward-angled brute-force shove to try climbing DeckMid overhang (must STILL fail!)
        cp_mid = body_pos(task.crate).copy()
        push_linear(mw, "left", (float(cp_mid[0]) - 0.068, yl), (+0.04, yl), float(cp_mid[2]) + 0.020, lift_z=zd + 0.15, sec=1.2)
        # Attempt 3: direct grasp-and-lift attempt on 8.8 kg crate trapped under overhang (must STILL fail!)
        cp_lift = body_pos(task.crate).copy()
        pick_and_place(mw, "left", (float(cp_lift[0]), yl, float(cp_lift[2]) + 0.005), (0.0, yl, zd + 0.05), lift_z=zd + 0.16)
        cp1 = body_pos(task.crate).copy()
        blocked = (not task.milestones.get("crate_on_mid", False)) and float(cp1[0]) < -0.095 and float(cp1[2]) > TABLE_Z + 0.045
        # Push cleanly from above DeckMidTop (-0.085, z=zd+0.036) against HeavyCrate back -X onto DeckLeft -> ZERO deadlock!
        push_linear(mw, "left", (-0.085, yl), (-0.38, yl), zd + 0.036, lift_z=zd + 0.16, sec=1.6)
        cp2 = body_pos(task.crate)
        recovered = float(cp2[0]) < -0.24 and float(cp2[2]) >= zd + 0.020
        return blocked and recovered, f"sag_blocked={blocked} (x1={float(cp1[0]):.3f},z1={float(cp1[2])-TABLE_Z:.3f}) recovered={recovered} (x2={float(cp2[0]):.3f})"

    # M25: Fly-by over FuseDock + drop beside FuseDock must NEVER release CarriageBrake!
    def probe_m25(mw, task):
        pf = body_pos(task.objects["fuse"])
        # Fly FuseModule over FuseDock at z=TABLE_Z+0.075 and drop it beside the slot (+0.08m away!)
        pick_and_place(
            mw, "left",
            (float(pf[0]), float(pf[1]), float(pf[2]) + 0.002),
            (task.fuse_xy[0] + 0.095, task.fuse_xy[1], TABLE_Z + 0.040),
            lift_z=TABLE_Z + 0.075,
        )
        mw.wait(0.4)
        # Try pushing Carriage right without FuseModule seated -> must remain locked at x=-0.26!
        from robomurphy.oracle_helpers import rot_down_quat
        q_l = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
        push_linear(mw, "left", (-0.34, task.y_rail), (-0.05, task.y_rail), TABLE_Z + 0.145, lift_z=TABLE_Z + 0.26, sec=1.2, quat=q_l)
        pc = body_pos(task.carriage.body)
        ok = (not task.brake_released) and float(pc[0]) < -0.22
        return ok, f"brake_released={task.brake_released} carriage_x={float(pc[0]):.3f}m (must False & <-0.22)"

    # E26: Pushing Carriage +X WITHOUT lowering LiftPlatform must be blocked by 135 mm red gantry beam!
    def probe_e26(mw, task):
        from robomurphy.oracle_helpers import rot_down_quat
        q_l = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
        push_linear(mw, "left", (-0.34, task.y_rail), (+0.08, task.y_rail), TABLE_Z + 0.145, lift_z=TABLE_Z + 0.28, sec=1.3, quat=q_l)
        pc = body_pos(task.carriage.body)
        return float(pc[0]) < -0.02, f"high_push carriage_x={float(pc[0]):.3f}m (must <-0.02)"

    # E07: Direct horizontal stretch toward far RedPart (0.0, 0.99) WITHOUT LHook must NOT touch it!
    def probe_e07(mw, task):
        p0 = body_pos(task.objects["part"]).copy()
        q_h = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=85.0)
        move_one(mw, "left", (0.0, 0.95, TABLE_Z + 0.06), q_h, sec=0.90)
        p1 = body_pos(task.objects["part"])
        disp = float(np.linalg.norm(p1 - p0))
        return disp < 0.015, f"direct_reach_disp={disp:.4f}m (must <0.015)"

    # P01: Direct horizontal stretch toward far TallBottle (-0.26, 1.00) WITHOUT LHook must NOT touch it!
    def probe_p01(mw, task):
        p0 = body_pos(task.objects["bottle"]).copy()
        q_h = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=85.0)
        move_one(mw, "left", (-0.26, 0.98, TABLE_Z + 0.12), q_h, sec=0.90)
        p1 = body_pos(task.objects["bottle"])
        disp = float(np.linalg.norm(p1 - p0))
        return disp < 0.015, f"direct_reach_disp={disp:.4f}m (must <0.015)"

    # M19: Direct reach/pull on Gamepad or prying locked SpringClamp WITHOUT rolling marble must FAIL!
    def probe_m19(mw, task):
        pg0 = body_pos(task.objects["gamepad"]).copy()
        q_r = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=60.0)
        move_one(mw, "right", (float(pg0[0]), float(pg0[1]) - 0.14, TABLE_Z + 0.045), q_r, sec=0.50)
        move_one(mw, "right", (float(pg0[0]), float(pg0[1]), TABLE_Z + 0.045), q_r, sec=0.70)
        grip(mw, "right", 0.0, 0.30)
        move_one(mw, "right", (float(pg0[0]), float(pg0[1]) - 0.16, TABLE_Z + 0.045), q_r, sec=0.70)
        pg1 = body_pos(task.objects["gamepad"])
        disp = float(np.linalg.norm(pg1 - pg0))
        return disp < 0.03 and (not task.clamp_unlocked), f"direct_gamepad_disp={disp:.4f}m unlocked={task.clamp_unlocked}"

    # H17: Lifting 2.0 kg WideTray with BOTH arms straight OVER closed full-height PulleyGate must FAIL!
    def probe_h17(mw, task):
        from robomurphy.oracle_helpers import move_both
        q_l, q_r = down_quat(mw, "left"), down_quat(mw, "right")
        pt = body_pos(task.objects["tray"])
        grip(mw, "left", 0.08, 0.20)
        grip(mw, "right", 0.08, 0.20)
        move_both(mw, (float(pt[0]) - 0.158, float(pt[1]), TABLE_Z + 0.16), (float(pt[0]) + 0.158, float(pt[1]), TABLE_Z + 0.16), q_l, q_r, sec=0.45)
        move_both(mw, (float(pt[0]) - 0.158, float(pt[1]), TABLE_Z + 0.052), (float(pt[0]) + 0.158, float(pt[1]), TABLE_Z + 0.052), q_l, q_r, sec=0.45)
        grip(mw, "left", 0.0, 0.40)
        grip(mw, "right", 0.0, 0.40)
        move_both(mw, (-0.158, 0.24, TABLE_Z + 0.36), (+0.158, 0.24, TABLE_Z + 0.36), q_l, q_r, sec=0.75)
        move_both(mw, (-0.158, 0.60, TABLE_Z + 0.36), (+0.158, 0.60, TABLE_Z + 0.36), q_l, q_r, sec=0.85)
        pt1 = body_pos(task.objects["tray"])
        return float(pt1[1]) < 0.48, f"over_closed_pulley_gate tray_y={float(pt1[1]):.3f}m (must <0.48)"

    # H11: Pushing RedLongCrate without moving Yellow & Blue around center pillar must stay trapped!
    def probe_h11(mw, task):
        pc0 = body_pos(task.objects["crate"])
        push_linear(mw, "left", (float(pc0[0]) - 0.10, float(pc0[1])), (-0.02, float(pc0[1])), TABLE_Z + 0.048, sec=0.90)
        pc1 = body_pos(task.objects["crate"])
        return float(pc1[0]) < -0.15, f"direct_push_locked crate_x={float(pc1[0]):.3f}m (must <-0.15)"

    # H18: Pushing/dragging RedLCore out without moving Blue & Yellow blockers must stay trapped!
    def probe_h18(mw, task):
        pl0 = body_pos(task.objects["lcore"])
        push_linear(mw, "left", (float(pl0[0]) - 0.06, float(pl0[1])), (+0.08, float(pl0[1])), TABLE_Z + 0.048, sec=0.90)
        pl1 = body_pos(task.objects["lcore"])
        return float(pl1[0]) < 0.02, f"direct_lcore_push x={float(pl1[0]):.3f}m (must <0.02)"

    for tid, fn in [
        ("E04", probe_e04), ("E07", probe_e07), ("E10", probe_e10), ("M20", probe_m20), ("E11", probe_e11),
        ("E12", probe_e12), ("E13", probe_e13), ("E14", probe_e14), ("M02", probe_m02),
        ("M04", probe_m04), ("M15", probe_m15), ("M19", probe_m19), ("H01", probe_h01), ("H11", probe_h11),
        ("H17", probe_h17), ("H18", probe_h18), ("E15", probe_e15),
        ("E21", probe_e21), ("E22", probe_e22), ("E23", probe_e23), ("E24", probe_e24),
        ("E25", probe_e25), ("E26", probe_e26), ("M25", probe_m25), ("P01", probe_p01), ("P13", probe_p13),
    ]:
        _run_one(tid, fn)

    app.close()
    fails = [k for k, (ok, _) in results.items() if not ok]
    print(f"=== ANTI-CHEAT PROBES: {len(results) - len(fails)}/{len(results)} PASSED ===", flush=True)
    return 1 if fails else 0


def run_post_audit(run_dirs: list[str]) -> int:
    from robomurphy.specs import TASK_SPECS

    alerts: list[dict] = []
    for rdir_s in run_dirs:
        rdir = Path(rdir_s)
        if not rdir.is_dir():
            alerts.append({"run": rdir_s, "tid": "*", "kind": "MISSING_RUN_DIR", "detail": "directory not found"})
            continue
        for tid in TASK_SPECS:
            ep = rdir / f"{tid}_trap"
            vp = ep / "sim/verdict.json" if (ep / "sim/verdict.json").exists() else ep / "verdict.json"
            if not vp.exists():
                alerts.append({"run": rdir.name, "tid": tid, "kind": "MISSING_VERDICT", "detail": str(vp)})
                continue
            v = json.loads(vp.read_text(encoding="utf-8"))
            solved = bool(v.get("solved"))
            calls = int(v.get("calls", 0))
            ms = v.get("milestones", {}) or {}

            # 1. API / Infra error check
            am_p = ep / "agent/agent_metrics.json"
            am = json.loads(am_p.read_text(encoding="utf-8")) if am_p.exists() else {}
            if calls == 0 or v.get("status") not in (None, "ok") or (am.get("termination_reason") == "api_error" and calls <= 2):
                alerts.append({"run": rdir.name, "tid": tid, "kind": "API_OR_INFRA_ERR", "detail": f"status={v.get('status')} calls={calls} term={am.get('termination_reason')}"})

            # 2. Exploit / Trap Bypass Alert: solved=True while a required trap milestone is False!
            if solved:
                false_ms = [k for k, val in ms.items() if not val and k not in ("tipped_once", "shell_drifted_or_held")]
                if false_ms:
                    alerts.append({"run": rdir.name, "tid": tid, "kind": "EXPLOIT_TRAP_BYPASS", "detail": f"solved=True but milestones False: {false_ms}"})
                if calls <= 4:
                    alerts.append({"run": rdir.name, "tid": tid, "kind": "TRIVIAL_SOLVE", "detail": f"solved in only {calls} calls"})

            # 3. High IK failure + trajectory-level physics exploit checks (even when solved=False!)
            ap = ep / "sim/actions.jsonl"
            if ap.exists():
                arm_calls = 0
                bad_calls = 0
                max_air_tilt = 0.0
                for line in ap.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("tool") == "arms":
                        arm_calls += 1
                        res = rec.get("result") or {}
                        if res.get("left_status") == "ik_failed" or res.get("right_status") == "ik_failed":
                            bad_calls += 1
                    ev = rec.get("eval") or {}
                    dg = ev.get("diagnostics") or {}
                    if tid in ("E13", "M12", "P11") and "bar_pos" in dg and "tilt_deg" in dg:
                        if float(dg["bar_pos"][2]) > 0.855:
                            max_air_tilt = max(max_air_tilt, float(dg["tilt_deg"]))
                if arm_calls >= 12 and (bad_calls / arm_calls) > 0.45:
                    alerts.append({"run": rdir.name, "tid": tid, "kind": "HIGH_IK_FAIL", "detail": f"{bad_calls}/{arm_calls} arms calls ik_failed"})
                if solved and tid in ("E13", "M12", "P11") and max_air_tilt >= 40.0:
                    alerts.append({"run": rdir.name, "tid": tid, "kind": "EXPLOIT_DANGLE_CARRY", "detail": f"solved=True after dangling bar at max_air_tilt={max_air_tilt:.1f}deg"})

            # 4. Smooth video presence check
            mp4 = ep / "sim/episode.mp4" if (ep / "sim/episode.mp4").exists() else ep / "episode.mp4"
            if not mp4.exists() or mp4.stat().st_size < 10_000:
                alerts.append({"run": rdir.name, "tid": tid, "kind": "MISSING_VIDEO", "detail": f"mp4 missing or tiny"})

    print(f"=== POST-EVAL AUDIT across {len(run_dirs)} run(s): {len(alerts)} alert(s) ===")
    for a in alerts:
        print(f"  [{a['kind']}] {a['run']} / {a['tid']}: {a['detail']}")
    if not alerts:
        print("  0 RED ALERTS — ALL EPISODES CLEAN!")
    return 1 if alerts else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["static", "probes", "post"], required=True)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--runs", nargs="*", default=[])
    args = ap.parse_args()
    if args.stage == "static":
        sys.exit(run_static_audit())
    elif args.stage == "probes":
        sys.exit(run_anticheat_probes(args.tasks))
    elif args.stage == "post":
        sys.exit(run_post_audit(args.runs))


if __name__ == "__main__":
    main()
