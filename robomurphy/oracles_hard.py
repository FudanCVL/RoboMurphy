"""14-DoF continuous-control demonstration oracles for all 25 Hard tasks (H01-H25)."""

from __future__ import annotations

import math

import numpy as np

from robomurphy.oracle_helpers import (
    down_quat,
    flip_crevice_switch_with_rod,
    flip_hinged_lid_back,
    flip_rocker,
    grip,
    handover_pick_place,
    horiz_y_quat,
    move_both,
    move_one,
    open_push_to_open_drawer,
    open_rotary_lock_drawer,
    oracle_elevating_beam_family,
    oracle_smaze_family,
    oracle_vjig_family,
    oracle_wrench_family,
    oracle_yielding_bridge_family,
    park_arm,
    pick_and_place,
    press_button,
    pull_front_handle,
    push_linear,
    rot_down_quat,
    spin_carousel,
    swing_door_arc,
)
from robomurphy.sim.robot import TABLE_Z
from robomurphy.tasks.base import MurphyTask, body_pos, body_rot, body_tilt_deg
from robomurphy.world import MurphyWorld


def oracle_h01(mw: MurphyWorld, task: MurphyTask):
    """H01: 3-Step Sequential Klotski + 90-deg Rotation + Covered Exit Chute + ShipDock! (1) Orange DOWN -> (2) Yellow LEFT -> (3) Blue UP -> (4) Red spins 90 deg & exits chute into ShipDock!"""
    from robomurphy.oracle_helpers import TRACE_EVENTS
    q_l = down_quat(mw, "left")
    q_l90 = rot_down_quat(q_l, rz_deg=90.0)
    yg = task.y_gate
    if not task.is_trap:
        pc = body_pos(task.objects["crate"])
        q_r = down_quat(mw, "right")
        q_r90 = rot_down_quat(q_r, rz_deg=90.0)
        pick_and_place(mw, "left", (float(pc[0]), float(pc[1]), TABLE_Z + 0.052), (+0.06, 0.34, TABLE_Z + 0.052), lift_z=TABLE_Z + 0.24, src_quat=q_l, dst_quat=q_l, sec=0.70)
        park_arm(mw, "left")
        pc2 = body_pos(task.objects["crate"])
        pick_and_place(mw, "right", (float(pc2[0]), float(pc2[1]), TABLE_Z + 0.052), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.052), lift_z=TABLE_Z + 0.24, src_quat=q_r, dst_quat=q_r90, sec=0.75)
        park_arm(mw, "right")
        mw.wait(1.0)
        return
    # 1. Push OrangeStopper (-0.390, 0.545) DOWN (-Y) into lower-left pocket (-0.390, 0.305)
    po = body_pos(task.objects["orange_blk"])
    push_linear(mw, "left", (float(po[0]), float(po[1]) + 0.080), (float(po[0]), 0.385), TABLE_Z + 0.048, lift_z=TABLE_Z + 0.24, sec=1.15, quat=q_l)
    # 2. Push YellowLockBar (-0.155, 0.525) LEFT (-X) into upper-left alcove (-0.340, 0.525)
    py = body_pos(task.objects["yel_blk"])
    push_linear(mw, "left", (float(py[0]) + 0.118, float(py[1])), (-0.220, float(py[1])), TABLE_Z + 0.048, lift_z=TABLE_Z + 0.24, sec=1.20, quat=q_l90)
    # 3. Push HeavyBluePallet (-0.125, 0.355) UP (+Y) into upper-right corner (-0.125, 0.525)
    pp = body_pos(task.objects["pallet"])
    push_linear(mw, "left", (float(pp[0]), float(pp[1]) - 0.105), (float(pp[0]), 0.425), TABLE_Z + 0.048, lift_z=TABLE_Z + 0.24, sec=1.15, quat=q_l)
    # 4. Grasp vertical 18 cm RedLongCrate (-0.275, 0.350) at zg=TABLE_Z+0.060, slide to (-0.165, 0.340), spin 90 deg flat, re-square yaw=0, push through 8.2x10 cm Exit Chute!
    zg = TABLE_Z + 0.060
    pc0 = body_pos(task.objects["crate"])
    grip(mw, "left", 0.080, 0.25)
    move_one(mw, "left", (float(pc0[0]), float(pc0[1]), TABLE_Z + 0.22), q_l, sec=0.45)
    move_one(mw, "left", (float(pc0[0]), float(pc0[1]), zg), q_l, sec=0.50)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.165, yg, zg), q_l, sec=0.80)
    move_one(mw, "left", (-0.165, yg, zg), rot_down_quat(q_l, rz_deg=45.0), sec=0.70)
    move_one(mw, "left", (-0.165, yg, zg), q_l90, sec=0.70)
    grip(mw, "left", 0.080, 0.22)
    # Closed-loop center re-grasp zeroes yaw lag before chute entry!
    pcm = body_pos(task.objects["crate"])
    ax_m = body_rot(task.objects["crate"])[:, 1]
    if ax_m[0] < 0:
        ax_m = -ax_m
    yaw_m = float(np.degrees(np.arctan2(ax_m[1], ax_m[0])))
    q_lm = rot_down_quat(q_l, rz_deg=90.0 + yaw_m)
    move_one(mw, "left", (float(pcm[0]), float(pcm[1]), zg), q_lm, sec=0.35)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.140, yg, zg), q_l90, sec=0.55)
    move_one(mw, "left", (-0.090, yg, zg), q_l90, sec=0.70)
    grip(mw, "left", 0.080, 0.22)
    move_one(mw, "left", (-0.090, yg, TABLE_Z + 0.22), q_l90, sec=0.40)
    # Grip tail -> slide straight +X stopping LEFT of ChuteRoof (x=-0.055) so nose protrudes past ChuteRoof (+0.03)!
    pc1 = body_pos(task.objects["crate"])
    ax_c = body_rot(task.objects["crate"])[:, 1]
    if ax_c[0] < 0:
        ax_c = -ax_c
    yaw_c = float(np.degrees(np.arctan2(ax_c[1], ax_c[0])))
    q_lc = rot_down_quat(q_l, rz_deg=90.0 + yaw_c)
    tail = pc1 - 0.075 * ax_c
    move_one(mw, "left", (float(tail[0]), float(tail[1]), TABLE_Z + 0.22), q_lc, sec=0.45)
    move_one(mw, "left", (float(tail[0]), float(tail[1]), zg), q_lc, sec=0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.055, yg, zg), q_l90, sec=0.95)
    grip(mw, "left", 0.080, 0.22)
    move_one(mw, "left", (-0.055, yg, TABLE_Z + 0.22), q_l90, sec=0.40)
    park_arm(mw, "left")

    # 5. Right clamps protruding nose outside ChuteRoof (+0.03) and slides lengthwise straight into ShipDock (+0.38, yg)!
    pc2 = body_pos(task.objects["crate"])
    ax_c = body_rot(task.objects["crate"])[:, 1]
    if ax_c[0] < 0:
        ax_c = -ax_c
    yaw_c = float(np.degrees(np.arctan2(ax_c[1], ax_c[0])))
    q_r0 = down_quat(mw, "right")
    q_r_c = rot_down_quat(q_r0, rz_deg=90.0 + yaw_c)
    q_r_xlen = rot_down_quat(q_r0, rz_deg=90.0)
    nose_pt = pc2 + 0.072 * ax_c
    gx_r = max(float(nose_pt[0]), +0.080)
    grip(mw, "right", 0.080, 0.25)
    move_one(mw, "right", (gx_r, float(nose_pt[1]), TABLE_Z + 0.20), q_r_c, sec=0.45)
    move_one(mw, "right", (gx_r, float(nose_pt[1]), TABLE_Z + 0.056), q_r_c, sec=0.50)
    grip(mw, "right", 0.0, 0.42)
    move_one(mw, "right", (+0.20, yg, TABLE_Z + 0.056), q_r_xlen, sec=1.05)
    grip(mw, "right", 0.080, 0.25)
    move_one(mw, "right", (+0.20, yg, TABLE_Z + 0.22), q_r_xlen, sec=0.45)
    for _ in range(3):
        pc_k = body_pos(task.objects["crate"])
        if pc_k[0] >= 0.325:
            break
        gx_t = min(max(float(pc_k[0]) - 0.072, +0.115), +0.205)
        move_one(mw, "right", (gx_t, float(pc_k[1]), TABLE_Z + 0.22), q_r_xlen, sec=0.45)
        move_one(mw, "right", (gx_t, float(pc_k[1]), TABLE_Z + 0.056), q_r_xlen, sec=0.50)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (gx_t, yg, TABLE_Z + 0.056), q_r_xlen, sec=0.35)
        move_one(mw, "right", (+0.235, yg, TABLE_Z + 0.056), q_r_xlen, sec=1.05)
        grip(mw, "right", 0.080, 0.25)
        move_one(mw, "right", (+0.18, yg, TABLE_Z + 0.22), q_r_xlen, sec=0.45)
    TRACE_EVENTS.append(f"H01_FINAL_DOCK crate={np.round(body_pos(task.objects['crate']),3).tolist()}")
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_h02(mw: MurphyWorld, task: MurphyTask):
    """H02: Slide enlarged privacy screen left -0.34 m, slide out thick HeavyBook, reach comfortably into 21.2x36 cm bay & lift RedDrive over FrontLip -> green mat!"""
    cx, cy = -0.02, 0.56
    if task.is_trap:
        ps = body_pos(task.objects["screen"])
        pull_front_handle(mw, "right", (ps[0] + 0.11, ps[1] - 0.026, TABLE_Z + 0.10), (-0.33, 0.0, 0.0), jaws_axis="X", pitch_deg=55.0, sec=0.95)
        park_arm(mw, "right")
        pb = body_pos(task.objects["book"])
        # Clamp HeavyBook's front SpineTab (z = TABLE_Z + 0.105) with jaws_axis='X', pitch=72 deg & pull straight -Y out!
        q_bk = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=72.0)
        grip(mw, "left", 0.078, 0.22)
        move_one(mw, "left", (pb[0], 0.32, TABLE_Z + 0.110), q_bk, sec=0.55)
        move_one(mw, "left", (pb[0], pb[1] - 0.080, TABLE_Z + 0.105), q_bk, sec=0.60)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (pb[0], 0.24, TABLE_Z + 0.105), q_bk, sec=0.95)
        grip(mw, "left", 0.078, 0.25)
        move_one(mw, "left", (pb[0], 0.18, TABLE_Z + 0.26), down_quat(mw, "left"), sec=0.45)
        pb2 = body_pos(task.objects["book"])
        push_linear(mw, "left", (pb2[0] + 0.11, pb2[1]), (-0.36, pb2[1]), TABLE_Z + 0.055, lift_z=TABLE_Z + 0.24, sec=0.80)

    pd = body_pos(task.objects["drive"])
    # Enter cleanly ABOVE FrontLip (z = TABLE_Z + 0.098), descend inside bay to clamp 6.4 cm RedDrive, lift back over FrontLip & pull out!
    q_zl = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=72.0)
    grip(mw, "left", 0.080, 0.22)
    move_one(mw, "left", (pd[0], 0.34, TABLE_Z + 0.102), q_zl, sec=0.55)
    move_one(mw, "left", (pd[0], pd[1] - 0.010, TABLE_Z + 0.102), q_zl, sec=0.65)
    move_one(mw, "left", (pd[0], pd[1] - 0.010, TABLE_Z + 0.040), q_zl, sec=0.50)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (pd[0], pd[1] - 0.010, TABLE_Z + 0.102), q_zl, sec=0.50)
    move_one(mw, "left", (pd[0], 0.28 if task.is_trap else 0.30, TABLE_Z + 0.102), q_zl, sec=0.85)
    move_one(mw, "left", (+0.08 if task.is_trap else +0.12, 0.28 if task.is_trap else 0.30, TABLE_Z + 0.044), q_zl, sec=0.55)
    grip(mw, "left", 0.080, 0.25)
    move_one(mw, "left", (+0.08 if task.is_trap else +0.12, 0.22, TABLE_Z + 0.20), down_quat(mw, "left"), sec=0.45)
    park_arm(mw, "left")
    pd2 = body_pos(task.objects["drive"])
    pick_and_place(mw, "right", (pd2[0], pd2[1], TABLE_Z + 0.036), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.044), lift_z=TABLE_Z + 0.22, sec=0.70)
    mw.wait(1.0)


def oracle_h03(mw: MurphyWorld, task: MurphyTask):
    """H03: Place 1.5 kg IronCW onto left beam (-0.078, 0.46) FIRST, THEN lift GoldInstrument with jaws along Y (rz=90 deg -> zero collision with IronCW!) -> zero tipping!"""
    if task.is_trap:
        pcw = body_pos(task.objects["counterweight"])
        pick_and_place(mw, "left", (pcw[0], pcw[1], TABLE_Z + 0.038), (-0.078, 0.46, TABLE_Z + 0.166), lift_z=TABLE_Z + 0.26, sec=0.70)
        pg = body_pos(task.objects["gold"])
        q_y = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
        pick_and_place(mw, "left", (pg[0], pg[1], TABLE_Z + 0.168), (-0.02, 0.24, TABLE_Z + 0.042), lift_z=TABLE_Z + 0.26, src_quat=q_y, dst_quat=q_y, sec=0.70)
        park_arm(mw, "left")
        pg2 = body_pos(task.objects["gold"])
        pick_and_place(mw, "right", (pg2[0], pg2[1], TABLE_Z + 0.038), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.045), lift_z=TABLE_Z + 0.22, sec=0.65)
    else:
        pg = body_pos(task.objects["gold"])
        q_y = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
        pick_and_place(mw, "left", (pg[0], pg[1], TABLE_Z + 0.168), (-0.02, 0.24, TABLE_Z + 0.042), lift_z=TABLE_Z + 0.26, src_quat=q_y, dst_quat=q_y, sec=0.70)
        park_arm(mw, "left")
        pg2 = body_pos(task.objects["gold"])
        pick_and_place(mw, "right", (pg2[0], pg2[1], TABLE_Z + 0.038), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.045), lift_z=TABLE_Z + 0.22, sec=0.65)
    mw.wait(1.5)


def oracle_h04(mw: MurphyWorld, task: MurphyTask):
    """H04: CANONICAL TWO-ARM CONTAINMENT SCOOP! L pins OiledButter against SteelBasin's rigid -Y front wall (-0.28, 0.348) -> L grabs DeepScoop HandleLeft (rz=0, beveled open front facing -Y!) -> slides beveled scoop smoothly straight -Y underneath OiledButter -> tilts back rx=-28 deg, lifts high (butter_in_scoop_lifted=True!) -> sets down at (+0.02, 0.36) -> R carries & pours into CeramicPlate!"""
    if task.is_trap:
        from robomurphy.oracle_helpers import TRACE_EVENTS
        q_l0, q_r0 = down_quat(mw, "left"), down_quat(mw, "right")
        # 1. Pin OiledButter dead-center against SteelBasin's rigid -Y front wall (inner y=0.312 -> butter at (-0.28, 0.348)!)
        pb0 = body_pos(task.objects["butter"])
        push_linear(mw, "left", (float(pb0[0]), float(pb0[1]) + 0.068), (float(pb0[0]), 0.370), TABLE_Z + 0.036, lift_z=TABLE_Z + 0.18, sec=0.65)
        pb = body_pos(task.objects["butter"])
        ps = body_pos(task.objects["deep_scoop"])
        # b64-PROVEN sign rx=-38 deg tilts -Y open front UP -> locks OiledButter snugly against WallBack during slow carry to (+0.02, 0.36)!
        q_l_up = rot_down_quat(q_l0, rx_deg=-38.0)
        q_l_set = rot_down_quat(q_l0, rx_deg=-16.0)
        # 2. L grasps DeepScoop HandleLeft (-0.073) with plain rz=0 (open beveled front faces -Y!)
        grip(mw, "left", 0.048, 0.20)
        move_one(mw, "left", (float(ps[0]) - 0.073, float(ps[1]), TABLE_Z + 0.16), q_l0, sec=0.45)
        move_one(mw, "left", (float(ps[0]) - 0.073, float(ps[1]), TABLE_Z + 0.048), q_l0, sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(ps[0]) - 0.073, float(ps[1]), TABLE_Z + 0.20), q_l0, sec=0.45)
        bx_b = float(np.clip(pb[0], -0.32, -0.24))
        # Hover directly behind pinned butter at y=0.470 -> set beveled scoop flat on basin floor (TABLE_Z+0.056) -> slide smoothly -Y to y=0.352!
        move_one(mw, "left", (bx_b - 0.073, 0.470, TABLE_Z + 0.20), q_l0, sec=0.65)
        move_one(mw, "left", (bx_b - 0.073, 0.470, TABLE_Z + 0.054), q_l0, sec=0.55)
        TRACE_EVENTS.append(f"H04_PRE butter={np.round(body_pos(task.objects['butter']),3).tolist()} scoop={np.round(body_pos(task.objects['deep_scoop']),3).tolist()}")
        move_one(mw, "left", (bx_b - 0.073, 0.350, TABLE_Z + 0.054), q_l0, sec=1.10)
        # Tilt back rx=-28 deg to trap butter against WallBack & lift high (butter_in_scoop_lifted=True!)
        move_one(mw, "left", (bx_b - 0.073, 0.365, TABLE_Z + 0.095), q_l_up, sec=0.55)
        move_one(mw, "left", (bx_b - 0.073, 0.380, TABLE_Z + 0.22), q_l_up, sec=0.65)
        TRACE_EVENTS.append(f"H04_LIFTED butter={np.round(body_pos(task.objects['butter']),3).tolist()} scoop={np.round(body_pos(task.objects['deep_scoop']),3).tolist()}")
        # ZERO-HANDOVER DIRECT POUR BY L! Lower z to TABLE_Z+0.145 (0.895 -> 100% reachable, ZERO unreachable!) -> puts DeepScoop dead over CeramicPlate (+0.34, 0.40) -> gentle pour rx=+32 deg!
        q_l_pour = rot_down_quat(q_l0, rx_deg=+32.0)
        move_one(mw, "left", (+0.00, 0.42, TABLE_Z + 0.20), q_l_up, sec=0.95)
        move_one(mw, "left", (+0.265, 0.45, TABLE_Z + 0.145), q_l_up, sec=1.05)
        TRACE_EVENTS.append(f"H04_OVER_PLATE butter={np.round(body_pos(task.objects['butter']),3).tolist()} scoop={np.round(body_pos(task.objects['deep_scoop']),3).tolist()}")
        move_one(mw, "left", (+0.265, 0.45, TABLE_Z + 0.120), q_l_pour, sec=0.75)
        mw.wait(0.8)
        move_one(mw, "left", (+0.265, 0.48, TABLE_Z + 0.145), q_l_pour, sec=0.45)
        move_one(mw, "left", (+0.10, 0.40, TABLE_Z + 0.22), q_l0, sec=0.55)
        park_arm(mw, "left")
    else:
        pb = body_pos(task.objects["butter"])
        handover_pick_place(mw, (pb[0], pb[1], TABLE_Z + 0.036), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.055), mid_xy=(0.0, 0.36))
    mw.wait(1.2)


def oracle_h05(mw: MurphyWorld, task: MurphyTask):
    """H05: Pull red wedge, flip SideCam (95 deg proven!), right presses SpringDetentPin STRAIGHT DOWN while left pushes FrontHasp/Knob +X from FRONT (pitch=55 -> wrist 12 cm in front of right!) -> flip lid -> extract yellow chip."""
    cx, cy = -0.04, 0.46
    if task.is_trap:
        pw = body_pos(task.objects["wedge"])
        pick_and_place(mw, "right", (pw[0], pw[1], TABLE_Z + 0.142), (+0.34, 0.54, TABLE_Z + 0.050), lift_z=TABLE_Z + 0.26)
        push_linear(mw, "right", (cx + 0.172, cy + 0.055), (cx + 0.172, cy - 0.105), TABLE_Z + 0.182, lift_z=TABLE_Z + 0.27, sec=0.80)
        # Right presses SpringDetentPin down slightly +X of center (cx+0.064) so FrontHasp/Bar can slide +0.028 m OVER the pin, trapping it down!
        q_r = down_quat(mw, "right")
        grip(mw, "right", 0.0, 0.2)
        move_one(mw, "right", (cx + 0.064, cy - 0.120, TABLE_Z + 0.24), q_r, sec=0.45)
        move_one(mw, "right", (cx + 0.064, cy - 0.120, TABLE_Z + 0.138), q_r, sec=0.75)
        # Stage 1: Left pushes FrontHasp/Knob +0.032 m so Bar rides over left half of depressed detent pin!
        q_l_front = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=55.0)
        grip(mw, "left", 0.0, 0.2)
        move_one(mw, "left", (cx - 0.068, cy - 0.22, TABLE_Z + 0.166), q_l_front, sec=0.45)
        move_one(mw, "left", (cx - 0.068, cy - 0.146, TABLE_Z + 0.166), q_l_front, sec=0.45)
        move_one(mw, "left", (cx - 0.025, cy - 0.146, TABLE_Z + 0.166), q_l_front, sec=0.65)
        # Stage 2: Right lifts straight UP out of hasp's path (Bar now traps pin down -> hasp_passed_pin=True!), then Left & Right push FrontHasp ALL THE WAY to +0.095!
        move_one(mw, "right", (cx + 0.064, cy - 0.120, TABLE_Z + 0.26), q_r, sec=0.45)
        park_arm(mw, "right")
        move_one(mw, "left", (cx - 0.025, cy - 0.22, TABLE_Z + 0.24), down_quat(mw, "left"), sec=0.45)
        park_arm(mw, "left")
        # Right pushes FrontHasp/Knob all the way +X cleanly in front of SpringDetentPin (y=cy-0.150) -> unlocks StrongboxLid!
        ph_k = body_pos(task.objects["hasp"])
        push_linear(mw, "right", (float(ph_k[0]) - 0.055, cy - 0.150), (cx + 0.13, cy - 0.150), TABLE_Z + 0.166, lift_z=TABLE_Z + 0.26, sec=0.85)
        park_arm(mw, "right")
    flip_hinged_lid_back(mw, "left", (cx - 0.06, cy - 0.100, TABLE_Z + 0.145), hinge_y=cy + 0.095, hinge_z=TABLE_Z + 0.135)
    # Push half-open lid all the way back past -110 deg so right arm has 100% vertical clearance to pick YellowChip!
    push_linear(mw, "left", (cx - 0.06, cy - 0.08), (cx - 0.06, cy + 0.14), TABLE_Z + 0.255, lift_z=TABLE_Z + 0.32, sec=0.70)
    park_arm(mw, "left")
    pc = body_pos(task.objects["chip"])
    pick_and_place(mw, "right", (pc[0], pc[1], TABLE_Z + 0.036), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.044), lift_z=TABLE_Z + 0.26)
    mw.wait(1.0)


def oracle_h06(mw: MurphyWorld, task: MurphyTask):
    """H06: Clear BlockingCup (proven pitch 65 deg!) -> left clamps ShutterA handle at pitch 54 deg (open_w=0.068!) & lifts -> right extracts RedBattery -> left lowers A -> right docks battery!"""
    cy = 0.56
    if task.is_trap:
        # Restore b45/b46-proven front horizontal pick of BlockingCup (using pcup[1] - 0.10 = 0.344 -> 100% cup_cleared=True!)
        pcup = body_pos(task.objects["cup"])
        q_cup = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=65.0)
        grip(mw, "right", 0.08, 0.2)
        move_one(mw, "right", (float(pcup[0]), float(pcup[1]) - 0.10, TABLE_Z + 0.060), q_cup, sec=0.45)
        move_one(mw, "right", (float(pcup[0]), float(pcup[1]) + 0.010, TABLE_Z + 0.058), q_cup, sec=0.45)
        grip(mw, "right", 0.0, 0.38)
        move_one(mw, "right", (float(pcup[0]), 0.24, TABLE_Z + 0.065), q_cup, sec=0.65)
        move_one(mw, "right", (+0.44, 0.24, TABLE_Z + 0.065), q_cup, sec=0.50)
        grip(mw, "right", 0.08, 0.25)
        park_arm(mw, "right")

    if task.is_trap:
        # b49-PROVEN H06_PROPPED sa=0.119!! Stage PropWedge at FAR LEFT EDGE of ShutterA (-0.245, 0.32 -> closer to L base = 0 mm err AND 9.5 cm LEFT of RedBattery -0.15!) so the entire -0.15 lane is WIDE OPEN!
        from robomurphy.oracle_helpers import TRACE_EVENTS
        pw = body_pos(task.objects["prop_wedge"])
        pick_and_place(mw, "left", (pw[0], pw[1], TABLE_Z + 0.088), (-0.245, 0.32, TABLE_Z + 0.088), lift_z=TABLE_Z + 0.20)
        park_arm(mw, "left")
        q_r_press = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=55.0)
        grip(mw, "right", 0.0, 0.20)
        move_one(mw, "right", (+0.15, 0.32, TABLE_Z + 0.22), q_r_press, sec=0.55)
        move_one(mw, "right", (+0.15, 0.418, TABLE_Z + 0.21), q_r_press, sec=0.55)
        move_one(mw, "right", (+0.15, 0.418, TABLE_Z + 0.048), q_r_press, sec=1.10)
        mw.wait(0.35)
        TRACE_EVENTS.append(f"H06_LIFTED sa={task.shutter_a.displacement():.3f} sb={task.shutter_b.displacement():.3f}")
        pw_s = body_pos(task.objects["prop_wedge"])
        q_l_low = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=52.0)
        push_linear(mw, "left", (float(pw_s[0]), float(pw_s[1]) - 0.055), (-0.245, cy - 0.116 - 0.032), TABLE_Z + 0.024, lift_z=TABLE_Z + 0.14, sec=0.85, quat=q_l_low)
        park_arm(mw, "left")
        move_one(mw, "right", (+0.15, 0.34, TABLE_Z + 0.24), q_r_press, sec=0.50)
        park_arm(mw, "right")
        mw.wait(0.35)
        TRACE_EVENTS.append(f"H06_PROPPED sa={task.shutter_a.displacement():.3f} wedge={np.round(body_pos(task.objects['prop_wedge']),3).tolist()}")

    # ShutterA is wide open (sa=0.119) AND PropWedge is far left (-0.245)! Raise z to TABLE_Z+0.060 (act_z=0.780 -> ZERO tabletop drag so jaws clamp 6.8 cm RedBattery tight!) -> pulls ALL THE WAY OUT to y=0.26!
    q_grab_l = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=76.0)
    for _ in range(2):
        pb = body_pos(task.objects["battery"])
        if pb[1] < 0.34:
            break
        grip(mw, "left", 0.08, 0.22)
        move_one(mw, "left", (float(pb[0]), 0.30, TABLE_Z + 0.060), q_grab_l, sec=0.50)
        move_one(mw, "left", (float(pb[0]), float(pb[1]), TABLE_Z + 0.060), q_grab_l, sec=0.75)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(pb[0]), 0.26, TABLE_Z + 0.062), q_grab_l, sec=0.85)
        grip(mw, "left", 0.08, 0.25)
    move_one(mw, "left", (-0.15, 0.24, TABLE_Z + 0.20), down_quat(mw, "left"), sec=0.45)
    pb_out = body_pos(task.objects["battery"])
    if task.is_trap:
        # Stage RedBattery at (+0.15, 0.36) (NOT 0.30 -> keeps R's push start at y=0.29 OUTSIDE horiz_y_quat's 0.28 dead-zone!)
        pick_and_place(mw, "left", (pb_out[0], pb_out[1], TABLE_Z + 0.036), (+0.15, 0.36, TABLE_Z + 0.040), lift_z=TABLE_Z + 0.20)
    else:
        # Clean handover at (+0.06, 0.32) (0mm error for BOTH L & R!) -> R places squarely at (+0.15, 0.38) & pushes straight in!
        pick_and_place(mw, "left", (float(pb_out[0]), float(pb_out[1]), TABLE_Z + 0.036), (+0.06, 0.32, TABLE_Z + 0.040), lift_z=TABLE_Z + 0.20)
        park_arm(mw, "left")
        pb_mid = body_pos(task.objects["battery"])
        pick_and_place(mw, "right", (float(pb_mid[0]), float(pb_mid[1]), TABLE_Z + 0.036), (+0.15, 0.38, TABLE_Z + 0.040), lift_z=TABLE_Z + 0.20)

    if task.is_trap:
        # L pulls PropWedge (-0.245, 0.440) out -> ShutterA drops and ShutterB automatically lifts open (b53 PROVEN shutter_b_z=0.145!)
        pw2 = body_pos(task.objects["prop_wedge"])
        q_lw = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=70.0)
        grip(mw, "left", 0.076, 0.20)
        move_one(mw, "left", (float(pw2[0]), 0.32, TABLE_Z + 0.055), q_lw, sec=0.45)
        move_one(mw, "left", (float(pw2[0]), float(pw2[1]) - 0.005, TABLE_Z + 0.055), q_lw, sec=0.50)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(pw2[0]), 0.32, TABLE_Z + 0.055), q_lw, sec=0.55)
        move_one(mw, "left", (-0.36, 0.34, TABLE_Z + 0.055), q_lw, sec=0.55)
        grip(mw, "left", 0.076, 0.25)
        park_arm(mw, "left")
        mw.wait(0.6)
    else:
        park_arm(mw, "left")

    pb2 = body_pos(task.objects["battery"])
    # Pure push-align RedBattery to x=+0.15 (immune to orientation!), then push straight +Y into wide-open ShutterB dock!
    if pb2[0] > +0.18:
        push_linear(mw, "right", (float(pb2[0]) + 0.065, float(pb2[1])), (+0.16, float(pb2[1])), TABLE_Z + 0.036, lift_z=TABLE_Z + 0.18, sec=0.85)
    elif pb2[0] < +0.12:
        push_linear(mw, "right", (float(pb2[0]) - 0.065, float(pb2[1])), (+0.14, float(pb2[1])), TABLE_Z + 0.036, lift_z=TABLE_Z + 0.18, sec=0.85)
    pb3 = body_pos(task.objects["battery"])
    # Stroke 1 (Trap only): clean down_quat pushes RedBattery forward to y=0.44; in Normal ShutterB is already open at 0.153 so push directly with pitch=60 deg!
    if task.is_trap and pb3[1] < 0.42:
        push_linear(mw, "right", (float(pb3[0]), max(float(pb3[1]) - 0.075, 0.20)), (+0.15, 0.44), TABLE_Z + 0.036, lift_z=TABLE_Z + 0.18, sec=0.85)
    pb4 = body_pos(task.objects["battery"])
    # Stroke 2: Trap uses pitch=60 push; Normal uses exact mirror symmetry of Left's proven pitch=76 direct horizontal carry into (+0.15, cy, z+0.060)!
    if task.is_trap:
        q_in_r = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=60.0)
        push_linear(mw, "right", (+0.15, max(float(pb4[1]) - 0.075, 0.34)), (+0.15, cy - 0.005), TABLE_Z + 0.040, lift_z=TABLE_Z + 0.18, sec=0.95, quat=q_in_r)
    else:
        q_grab_r = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=76.0)
        grip(mw, "right", 0.080, 0.22)
        move_one(mw, "right", (float(pb4[0]), 0.28, TABLE_Z + 0.060), q_grab_r, sec=0.55)
        move_one(mw, "right", (float(pb4[0]), float(pb4[1]), TABLE_Z + 0.060), q_grab_r, sec=0.60)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (+0.15, cy, TABLE_Z + 0.062), q_grab_r, sec=0.95)
        grip(mw, "right", 0.080, 0.25)
        move_one(mw, "right", (+0.15, 0.28, TABLE_Z + 0.062), q_grab_r, sec=0.65)
        move_one(mw, "right", (+0.26, 0.24, TABLE_Z + 0.20), down_quat(mw, "right"), sec=0.45)
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_h07(mw: MurphyWorld, task: MurphyTask):
    """H07: Stage MetalRimmedTray & clear NarrowBlock -> nudge SiliconeMat -Y to y=0.18 (clears TargetBoard front edge y=0.30!) -> slide +X to +0.34 -> +Y to 0.44 -> -X UP flush +X edge onto TargetBoard -> tray + 3 balls!"""
    bx, by = task.board_xy
    if task.is_trap:
        # Leave MetalRimmedTray at its clean starting pose (+0.38, 0.26) (SiliconeMat goes straight via x=0.00 -> NEVER touches it!)
        from robomurphy.oracle_helpers import TRACE_EVENTS
        q_r = down_quat(mw, "right")
        pnb = body_pos(task.objects["narrow_block"])
        push_linear(mw, "right", (float(pnb[0]), float(pnb[1]) + 0.055), (float(pnb[0]), 0.06), TABLE_Z + 0.018, lift_z=TABLE_Z + 0.16, sec=0.65)
        park_arm(mw, "right")

        # 1. Push SiliconeMat +14 cm +Y first so PullTab sits at (-0.22, 0.27) (0 mm err workspace!), then pick PullTab (rz=90 deg) -> place squarely ON TOP of TargetBoard (+0.08, 0.44)!
        pm0 = body_pos(task.objects["silicone_mat"])
        push_linear(mw, "left", (float(pm0[0]), float(pm0[1]) - 0.125), (float(pm0[0]), float(pm0[1]) + 0.05), TABLE_Z + 0.018, lift_z=TABLE_Z + 0.14, sec=0.75)
        pm1 = body_pos(task.objects["silicone_mat"])
        q_l0 = down_quat(mw, "left")
        q_l90 = rot_down_quat(q_l0, rz_deg=90.0)
        pick_and_place(
            mw, "left",
            (float(pm1[0]), float(pm1[1]) - 0.092, TABLE_Z + 0.022),
            (bx, by - 0.092, TABLE_Z + 0.056),
            lift_z=TABLE_Z + 0.22,
            grip_open=0.056,
            src_quat=q_l90,
            dst_quat=q_l90,
            sec=0.85,
        )
        park_arm(mw, "left")
        mw.wait(0.25)
        TRACE_EVENTS.append(f"H07_MAT_BOARD mat={np.round(body_pos(task.objects['silicone_mat']),3).tolist()}")

        # BIMANUAL BACKSTOP CATCH AT (+0.04, 0.22) (100% IN FRONT OF TargetBoard y=0.30, AND 0 mm ERROR FOR BOTH L & R!):
        # 1) R clamps MetalRimmedTray +Y back rim (+0.38, 0.3255, b89-PROVEN!) & pulls -Y to y=0.22 (clears TargetBoard 0.30!)
        pt0 = body_pos(task.objects["metal_tray"])
        q_r90 = rot_down_quat(q_r, rz_deg=90.0)
        grip(mw, "right", 0.048, 0.20)
        move_one(mw, "right", (float(pt0[0]), float(pt0[1]) + 0.0655, TABLE_Z + 0.16), q_r90, sec=0.50)
        move_one(mw, "right", (float(pt0[0]), float(pt0[1]) + 0.0655, TABLE_Z + 0.024), q_r90, sec=0.50)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (float(pt0[0]), 0.22 + 0.0655, TABLE_Z + 0.024), q_r90, sec=0.65)
        grip(mw, "right", 0.056, 0.25)
        move_one(mw, "right", (float(pt0[0]), 0.22 + 0.0655, TABLE_Z + 0.18), q_r90, sec=0.45)
        # 2) L places backstop at (-0.29, 0.22) -> R pushes tray straight -X into L's backstop -> tray stops dead at (-0.19, 0.22)!
        q_l90 = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (-0.29, 0.22, TABLE_Z + 0.16), q_l90, sec=0.55)
        move_one(mw, "left", (-0.29, 0.22, TABLE_Z + 0.018), q_l90, sec=0.45)
        pt1 = body_pos(task.objects["metal_tray"])
        grip(mw, "right", 0.08, 0.20)
        move_one(mw, "right", (float(pt1[0]) + 0.115, float(pt1[1]), TABLE_Z + 0.16), q_r90, sec=0.45)
        move_one(mw, "right", (float(pt1[0]) + 0.115, float(pt1[1]), TABLE_Z + 0.018), q_r90, sec=0.45)
        move_one(mw, "right", (-0.06, float(pt1[1]), TABLE_Z + 0.018), q_r90, sec=1.45)
        move_one(mw, "right", (-0.06, float(pt1[1]), TABLE_Z + 0.18), q_r, sec=0.45)
        park_arm(mw, "right")
        move_one(mw, "left", (-0.29, 0.22, TABLE_Z + 0.18), q_l90, sec=0.45)
        mw.wait(0.25)
        # 3) L slides tray straight +Y from (-0.19, 0.22) to (-0.19, 0.44) (open corridor LEFT of TargetBoard [-0.33, -0.09], EXACT same y=0.44 as SiliconeMat -> BOTH L (r=0.50m) & R (r=0.67m) in ZERO-ERROR sweet spot!!)
        pt2 = body_pos(task.objects["metal_tray"])
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (float(pt2[0]), float(pt2[1]) - 0.105, TABLE_Z + 0.16), down_quat(mw, "left"), sec=0.45)
        move_one(mw, "left", (float(pt2[0]), float(pt2[1]) - 0.105, TABLE_Z + 0.018), down_quat(mw, "left"), sec=0.45)
        move_one(mw, "left", (-0.19, 0.44 - 0.085, TABLE_Z + 0.018), down_quat(mw, "left"), sec=0.95)
        move_one(mw, "left", (-0.19, 0.44 - 0.085, TABLE_Z + 0.18), down_quat(mw, "left"), sec=0.45)
        park_arm(mw, "left")
        mw.wait(0.30)

        # PURE +X CARRY FROM (-0.19, 0.44) -> (+0.08, 0.44) WITH b92/b98-PROVEN SYMMETRIC (y_off=0!) -X/+X INWARD V-DOVETAIL (ry=-28 / +28 deg):
        # BOTH L (0.50->0.58m) AND R (0.67->0.53m) stay in 0 mm IK sweet spot! 100% MECHANICAL FORM CLOSURE IN BOTH X & Z EVEN AT mu=0.000!!
        pt3 = body_pos(task.objects["metal_tray"])
        R_tr = body_rot(task.objects["metal_tray"])
        ax0, ay0 = R_tr[:, 0], R_tr[:, 1]
        if abs(ax0[0]) >= abs(ay0[0]):
            pick_ax = ax0 if ax0[0] > 0 else -ax0
            half_x = 0.0755
        else:
            pick_ax = ay0 if ay0[0] > 0 else -ay0
            half_x = 0.0655
        yaw_x = float(np.degrees(np.arctan2(pick_ax[1], pick_ax[0])))
        pm5 = body_pos(task.objects["silicone_mat"])
        TRACE_EVENTS.append(f"H07_TRAY_CTR tray={np.round(pt3,3).tolist()} yaw_x={yaw_x:.1f} hx={half_x:.4f}")
        pL = pt3 - half_x * pick_ax
        pR = pt3 + half_x * pick_ax
        sq = half_x - 0.015
        pL_sq = pt3 - sq * pick_ax
        pR_sq = pt3 + sq * pick_ax
        q_l0 = rot_down_quat(down_quat(mw, "left"), rz_deg=yaw_x)
        q_r0_tr = rot_down_quat(q_r, rz_deg=yaw_x)
        q_l_pre = rot_down_quat(q_l0, ry_deg=-22.0)
        q_r_pre = rot_down_quat(q_r0_tr, ry_deg=+22.0)
        q_l_in = rot_down_quat(q_l0, ry_deg=-28.0)
        q_r_in = rot_down_quat(q_r0_tr, ry_deg=+28.0)
        mw.set_grippers(left_width_m=0.052, right_width_m=0.052, seconds=0.22)
        move_both(mw, (float(pL[0]), float(pL[1]), TABLE_Z + 0.16), (float(pR[0]), float(pR[1]), TABLE_Z + 0.16), q_l_pre, q_r_pre, sec=0.80)
        move_both(mw, (float(pL[0]), float(pL[1]), TABLE_Z + 0.024), (float(pR[0]), float(pR[1]), TABLE_Z + 0.024), q_l_pre, q_r_pre, sec=0.65)
        mw.set_grippers(left_width_m=0.0, right_width_m=0.0, seconds=0.45)
        wl = float(mw.robot.arms["left"].gripper_width())
        wr = float(mw.robot.arms["right"].gripper_width())
        TRACE_EVENTS.append(f"H07_GRIP wl={wl:.4f} wr={wr:.4f}")
        move_both(mw, (float(pL_sq[0]), float(pL_sq[1]), TABLE_Z + 0.026), (float(pR_sq[0]), float(pR_sq[1]), TABLE_Z + 0.026), q_l_in, q_r_in, sec=0.55)
        z_carry = TABLE_Z + 0.135
        move_both(mw, (float(pL_sq[0]), float(pL_sq[1]), z_carry), (float(pR_sq[0]), float(pR_sq[1]), z_carry), q_l_in, q_r_in, sec=0.85)
        TRACE_EVENTS.append(f"H07_TRAY_LIFT tray={np.round(body_pos(task.objects['metal_tray']),3).tolist()}")
        dst_pt = np.array([float(pm5[0]) - 0.015, float(pm5[1]), 0.0])
        for frac in (0.33, 0.67, 1.0):
            wp = np.array([float(pt3[0]) + frac * (float(dst_pt[0]) - float(pt3[0])), float(pt3[1]) + frac * (float(dst_pt[1]) - float(pt3[1])), 0.0])
            wL = wp - sq * pick_ax
            wR = wp + sq * pick_ax
            move_both(mw, (float(wL[0]), float(wL[1]), z_carry), (float(wR[0]), float(wR[1]), z_carry), q_l_in, q_r_in, sec=0.80)
            if frac == 0.67:
                TRACE_EVENTS.append(f"H07_TRAY_MID tray={np.round(body_pos(task.objects['metal_tray']),3).tolist()}")
        dL = dst_pt - sq * pick_ax
        dR = dst_pt + sq * pick_ax
        move_both(mw, (float(dL[0]), float(dL[1]), TABLE_Z + 0.056), (float(dR[0]), float(dR[1]), TABLE_Z + 0.056), q_l_in, q_r_in, sec=0.85)
        mw.set_grippers(left_width_m=0.080, right_width_m=0.080, seconds=0.30)
        # Retreat OUTWARD from LIVE hand positions (-X for L, +X for R) while lifting UP so L NEVER kicks MetalRimmedTray down the 6.5 deg slope!
        lp_rel = mw.robot.arms["left"].hand_pose()[0]
        rp_rel = mw.robot.arms["right"].hand_pose()[0]
        move_both(
            mw,
            (float(lp_rel[0]) - 0.035, float(lp_rel[1]), TABLE_Z + 0.22),
            (float(rp_rel[0]) + 0.035, float(rp_rel[1]), TABLE_Z + 0.22),
            q_l_in, q_r_in, sec=0.55,
        )
        park_arm(mw, "right")
        park_arm(mw, "left")
        TRACE_EVENTS.append(f"H07_TRAY tray={np.round(body_pos(task.objects['metal_tray']),3).tolist()} mat={np.round(body_pos(task.objects['silicone_mat']),3).tolist()}")

    # L reaches (+0.08, 0.44) directly (r_xy=0.62 m -> 0 mm err!) -> ZERO rolling handover! Drop ball_0, ball_2, ball_4 straight into MetalRimmedTray!
    dst_c = body_pos(task.objects["metal_tray"])[:2] if task.is_trap else task.board_xy
    drop_z = TABLE_Z + 0.105 if task.is_trap else TABLE_Z + 0.059
    offs = ((-0.03, -0.02), (+0.03, -0.02), (0.0, +0.03)) if task.is_trap else ((-0.07, -0.05), (+0.07, -0.05), (0.0, +0.05))
    for ball_idx, off in zip((0, 2, 4), offs):
        pb = body_pos(task.objects[f"ball_{ball_idx}"])
        q_l_b = rot_down_quat(down_quat(mw, "left"), rz_deg=45.0) if ball_idx == 0 else down_quat(mw, "left")
        pick_and_place(
            mw, "left",
            (float(pb[0]), float(pb[1]), TABLE_Z + 0.032),
            (float(dst_c[0]) + off[0], float(dst_c[1]) + off[1], drop_z),
            lift_z=TABLE_Z + 0.24,
            grip_open=0.062,
            src_quat=q_l_b,
            dst_quat=down_quat(mw, "left"),
            sec=0.65 if task.is_trap else 0.85,
        )
    park_arm(mw, "left")
    mw.wait(5.4)


def oracle_h08(mw: MurphyWorld, task: MurphyTask):
    """H08: Grasp RodA at -0.08 (+8 cm extra reach!), couple ON TABLE at x=+0.13 (0.30 m exact spacing!) -> advance to y=0.35 (magnet tip reaches y=0.76 ON RedIronBox!) -> sweep left & pull out -> green tray."""
    q_l, q_r = down_quat(mw, "left"), down_quat(mw, "right")
    if task.is_trap:
        # R grips RodB near rear (-0.075) & slides it flat under CageFrontUpper to y=0.43 (hand stops at y=0.355 < 0.38!) -> BOTH rods sit 100% flat on table!
        pb = body_pos(task.objects["rod_b"])
        grip(mw, "right", 0.08, 0.25)
        move_one(mw, "right", (float(pb[0]), float(pb[1]) - 0.075, TABLE_Z + 0.14), q_r, sec=0.45)
        move_one(mw, "right", (float(pb[0]), float(pb[1]) - 0.075, TABLE_Z + 0.022), q_r, sec=0.45)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (+0.145, 0.25, TABLE_Z + 0.06), q_r, sec=0.55)
        move_one(mw, "right", (+0.145, 0.355, TABLE_Z + 0.024), q_r, sec=0.70)
        grip(mw, "right", 0.08, 0.30)
        move_one(mw, "right", (+0.145, 0.355, TABLE_Z + 0.14), q_r, sec=0.40)
        park_arm(mw, "right")
        pb_live = body_pos(task.objects["rod_b"])
        rx_c = float(pb_live[0])
        pa = body_pos(task.objects["rod_a"])
        pick_and_place(mw, "left", (pa[0], pa[1], TABLE_Z + 0.022), (rx_c, float(pb_live[1]) - 0.275, TABLE_Z + 0.024), lift_z=TABLE_Z + 0.14)
        pa2 = body_pos(task.objects["rod_a"])
        grip(mw, "left", 0.08, 0.30)
        # Grip near very rear of 22 cm RodA (-0.095 m -> +2 cm extra reach!) so coupled 44 cm rod tip reaches y=0.78 ON RedIronBox!
        move_one(mw, "left", (float(pa2[0]), float(pa2[1]) - 0.095, TABLE_Z + 0.14), q_l, sec=0.45)
        move_one(mw, "left", (float(pa2[0]), float(pa2[1]) - 0.095, TABLE_Z + 0.022), q_l, sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        # Slide gently +Y until RodA (+0.130) meets RodB (-0.115) -> center spacing 0.245 -> hand at pb_live[1] - 0.332 (static zero-overlap weld!)
        move_one(mw, "left", (rx_c, float(pb_live[1]) - 0.332, TABLE_Z + 0.024), q_l, sec=0.85)
        mw.wait(0.60)
        # Advance along x=+0.095 (clear of 8.5 cm CageBaffle at +0.0425!) to y=0.355 -> +22 deg CCW puts magnet tip at (+0.03, 0.78) (3 cm << 8 cm magnet range!)
        from robomurphy.oracle_helpers import TRACE_EVENTS
        move_one(mw, "left", (+0.095, 0.355, TABLE_Z + 0.024), q_l, sec=1.25)
        q_yaw = rot_down_quat(q_l, rz_deg=+22.0)
        move_one(mw, "left", (+0.095, 0.355, TABLE_Z + 0.024), q_yaw, sec=0.75)
        mw.wait(0.85)
        TRACE_EVENTS.append(f"H08_TIP ra={np.round(body_pos(task.objects['rod_a']),3).tolist()} rb={np.round(body_pos(task.objects['rod_b']),3).tolist()} tgt={np.round(body_pos(task.objects['target']),3).tolist()}")
        move_one(mw, "left", (+0.115, 0.34, TABLE_Z + 0.024), q_l, sec=0.80)
        mw.wait(0.35)
        move_one(mw, "left", (+0.115, 0.04, TABLE_Z + 0.024), q_l, sec=2.00)
        grip(mw, "left", 0.08, 0.25)
        # Second pull stroke (grip at y=0.28 -> pull to y=0.09 so target sits cleanly on open table at y~0.24, 14 cm clear of CageFrontUpper & well inside front edge!)
        move_one(mw, "left", (+0.115, 0.04, TABLE_Z + 0.14), q_l, sec=0.40)
        move_one(mw, "left", (+0.115, 0.28, TABLE_Z + 0.14), q_l, sec=0.45)
        move_one(mw, "left", (+0.115, 0.28, TABLE_Z + 0.022), q_l, sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (+0.115, 0.09, TABLE_Z + 0.024), q_l, sec=1.10)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (+0.115, 0.09, TABLE_Z + 0.20), q_l, sec=0.45)
        park_arm(mw, "left")
    else:
        pr = body_pos(task.objects["long_rod"])
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (float(pr[0]), float(pr[1]) - 0.18, TABLE_Z + 0.16), q_l, sec=0.50)
        move_one(mw, "left", (float(pr[0]), float(pr[1]) - 0.18, TABLE_Z + 0.022), q_l, sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (0.0, 0.375, TABLE_Z + 0.024), q_l, sec=1.20)
        mw.wait(0.85)
        move_one(mw, "left", (0.0, 0.04, TABLE_Z + 0.024), q_l, sec=1.65)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (0.0, 0.04, TABLE_Z + 0.14), q_l, sec=0.40)
        for _ in range(2):
            if body_pos(task.objects["target"])[1] <= 0.30:
                break
            move_one(mw, "left", (0.0, 0.28, TABLE_Z + 0.14), q_l, sec=0.45)
            move_one(mw, "left", (0.0, 0.28, TABLE_Z + 0.022), q_l, sec=0.45)
            grip(mw, "left", 0.0, 0.42)
            move_one(mw, "left", (0.0, 0.04, TABLE_Z + 0.024), q_l, sec=1.25)
            grip(mw, "left", 0.08, 0.25)
            move_one(mw, "left", (0.0, 0.04, TABLE_Z + 0.18), q_l, sec=0.45)
        park_arm(mw, "left")

    pt = body_pos(task.objects["target"])
    # L (0.48 m sweet spot!) pulls RedIronBox -12 cm clear of CageFrontUpper (y=0.38 -> y=0.22) using horiz_y_quat(pitch=55) -> R places cleanly on GreenTray!
    q_l_fr = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=55.0)
    grip(mw, "left", 0.08, 0.25)
    move_one(mw, "left", (float(pt[0]), max(float(pt[1]) - 0.14, 0.18), TABLE_Z + 0.10), q_l_fr, sec=0.50)
    move_one(mw, "left", (float(pt[0]), float(pt[1]) - 0.005, TABLE_Z + 0.032), q_l_fr, sec=0.55)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (+0.14, 0.22, TABLE_Z + 0.050), q_l_fr, sec=0.65)
    grip(mw, "left", 0.08, 0.25)
    move_one(mw, "left", (+0.14, 0.18, TABLE_Z + 0.20), q_l, sec=0.45)
    park_arm(mw, "left")
    pt2 = body_pos(task.objects["target"])
    pick_and_place(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.030), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.045), lift_z=TABLE_Z + 0.20)
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_h09(mw: MurphyWorld, task: MurphyTask):
    """H09: Stage LongWoodSpoon at (-0.06, 0.36) (3.5 cm LEFT of MWLeft -0.01 -> ZERO microwave clip, 0 mm err for BOTH L & R!) -> P09-proven rx=-38 deg flip -> CeramicPlate + Burger -> MW heat -> START!"""
    from robomurphy.oracle_helpers import TRACE_EVENTS
    mx, my = +0.16, 0.56
    if not task.is_trap:
        # In Normal, burger starts on CeramicPlate (-0.10, 0.28); stage burger at open front-left (-0.22, 0.22) 22 cm clear of LongWoodSpoon & MWDoor!
        pb0 = body_pos(task.objects["burger"])
        pick_and_place(mw, "left", (float(pb0[0]), float(pb0[1]), TABLE_Z + 0.042), (-0.22, 0.22, TABLE_Z + 0.036), lift_z=TABLE_Z + 0.22)
        park_arm(mw, "left")
    if task.is_trap:
        # 0. Push ShortForkDecoy (+0.42, 0.24) cleanly +X to (+0.58, 0.24) -> relay wood_spoon via b85-PROVEN (+0.08, 0.22) (rear end stays ON table at y=+0.03!) with world +yaw_sp0 -> stage DEAD CENTER (+0.405, 0.26, yaw=0.2 deg!) -> flip RearPowerSwitch ON (z_low_off=0.012!)
        push_linear(mw, "right", (+0.35, 0.24), (+0.58, 0.24), TABLE_Z + 0.020, lift_z=TABLE_Z + 0.16, sec=0.70)
        park_arm(mw, "right")
        ps_sp = body_pos(task.objects["wood_spoon"])
        # Relay at (+0.00, 0.19) completely clear of protruding MWDoor/Handle (+0.20, 0.36)!
        pick_and_place(mw, "left", (float(ps_sp[0]), float(ps_sp[1]), TABLE_Z + 0.022), (+0.00, 0.19, TABLE_Z + 0.024), lift_z=TABLE_Z + 0.24)
        park_arm(mw, "left")
        ps_sp2 = body_pos(task.objects["wood_spoon"])
        ay_sp0 = body_rot(task.objects["wood_spoon"])[:, 1]
        if ay_sp0[1] < 0:
            ay_sp0 = -ay_sp0
        yaw_sp0 = float(np.degrees(np.arctan2(-ay_sp0[0], ay_sp0[1])))
        q_r0_h9 = down_quat(mw, "right")
        pick_and_place(
            mw, "right",
            (float(ps_sp2[0]), float(ps_sp2[1]), TABLE_Z + 0.022),
            (+0.405, 0.26, TABLE_Z + 0.024),
            lift_z=TABLE_Z + 0.29,
            src_quat=rot_down_quat(q_r0_h9, rz_deg=yaw_sp0),
            dst_quat=q_r0_h9,
            sec=0.95,
        )
        ay_sp1 = body_rot(task.objects["wood_spoon"])[:, 1]
        if ay_sp1[1] < 0:
            ay_sp1 = -ay_sp1
        yaw_sp1 = float(np.degrees(np.arctan2(-ay_sp1[0], ay_sp1[1])))
        TRACE_EVENTS.append(f"H09_STAGE spoon={np.round(body_pos(task.objects['wood_spoon']),3).tolist()} yaw={yaw_sp1:.1f}")
        flip_crevice_switch_with_rod(
            mw, "right", task.objects["wood_spoon"], (+0.405, 0.67), (+0.405, 0.26), (+0.56, 0.26),
            rod_half_len=0.19, rx_deg=-36.0, sw_obj=task.switch, grip_back=0.06, z_low_off=0.012,
        )
        # 2. PUSH EMPTY CeramicPlate (+X) OUT OF MWDoor SWING ARC BEFORE OPENING DOOR (leave RigidBurger untouched at (-0.28, 0.34) — 20 cm CLEAR of open door!)
    pc0 = body_pos(task.objects["ceramic_plate"])
    q_r0 = down_quat(mw, "right")
    if task.is_trap:
        push_linear(mw, "left", (float(pc0[0]) - 0.085, float(pc0[1])), (+0.12, 0.28), TABLE_Z + 0.015, lift_z=TABLE_Z + 0.18, sec=1.05)
        park_arm(mw, "left")
    else:
        # In Normal, Right cleanly picks empty CeramicPlate by its +X rim (+0.060) & sets it at (+0.28, 0.26) (fix8-proven -> aligns dead-on [0.118, 0.305] & slides straight into MW [0.157, 0.597]!)
        pick_and_place(mw, "right", (float(pc0[0]) + 0.060, float(pc0[1]), TABLE_Z + 0.016), (+0.28 + 0.060, 0.26, TABLE_Z + 0.020), lift_z=TABLE_Z + 0.20, grip_open=0.044)
        park_arm(mw, "right")
    # 3. OPEN MWDoor WIDE TO -105.0 deg (100% proven!)
    swing_door_arc(mw, "right", (mx - 0.168, my - 0.152), (+0.21, -0.046), 0.0, -65.0, TABLE_Z + 0.115, steps=6, grip_handle=True, release_at_end=True)
    push_linear(mw, "right", (+0.16, 0.22), (-0.06, 0.24), TABLE_Z + 0.115, lift_z=TABLE_Z + 0.24, sec=0.75)
    park_arm(mw, "right")
    TRACE_EVENTS.append(f"H09_DOOR deg={task.door.angle_deg():.1f}")
    # 4. Align EMPTY CeramicPlate DEAD CENTER in front of open MW mouth (+0.105, 0.28):
    pc_s = body_pos(task.objects["ceramic_plate"])
    q_push = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=44.0)
    if pc_s[1] < 0.25:
        grip(mw, "right", 0.0, 0.18)
        y_p0 = max(float(pc_s[1]) - 0.095, 0.05)
        move_one(mw, "right", (float(pc_s[0]), y_p0, TABLE_Z + 0.16), q_r0, sec=0.45)
        move_one(mw, "right", (float(pc_s[0]), y_p0, TABLE_Z + 0.016), q_push, sec=0.50)
        move_one(mw, "right", (float(pc_s[0]), 0.21, TABLE_Z + 0.016), q_push, sec=0.80)
        move_one(mw, "right", (float(pc_s[0]), 0.21, TABLE_Z + 0.18), q_r0, sec=0.45)
    pc_s2 = body_pos(task.objects["ceramic_plate"])
    if pc_s2[0] > 0.115:
        push_linear(mw, "right", (float(pc_s2[0]) + 0.085, float(pc_s2[1])), (0.105 + 0.072, float(pc_s2[1])), TABLE_Z + 0.015, lift_z=TABLE_Z + 0.18, sec=0.95)
    elif pc_s2[0] < 0.090:
        arm_al = "right" if pc_s2[0] > -0.05 else "left"
        push_linear(mw, arm_al, (float(pc_s2[0]) - 0.085, float(pc_s2[1])), (0.105 - 0.072, float(pc_s2[1])), TABLE_Z + 0.015, lift_z=TABLE_Z + 0.18, sec=0.95)
        if arm_al == "left":
            park_arm(mw, "left")
    park_arm(mw, "right")
    # 5. NOW L lifts RigidBurger (-0.28, 0.34) OVER the open MWDoor (lift_z=z+0.30=1.05m > MWDoor top 0.968m!) straight onto centered CeramicPlate (+0.105, 0.28) -> ZERO lateral pushes with burger on plate!!
    pc_live = body_pos(task.objects["ceramic_plate"])
    pb = body_pos(task.objects["burger"])
    pick_and_place(
        mw, "left",
        (float(pb[0]), float(pb[1]), TABLE_Z + 0.048 if task.is_trap else float(pb[2]) + 0.004),
        (float(pc_live[0]), float(pc_live[1]), TABLE_Z + 0.068),
        lift_z=TABLE_Z + 0.30,
        sec=0.90,
    )
    park_arm(mw, "left")
    pc4 = body_pos(task.objects["ceramic_plate"])
    if float(pc4[1]) < 0.27:
        # Nudge CeramicPlate+Burger smoothly forward with down_quat (no near-base IK flip!) so q_push starts at y >= 0.20!
        push_linear(mw, "right", (float(pc4[0]), max(float(pc4[1]) - 0.095, 0.09)), (0.105, 0.25), TABLE_Z + 0.015, lift_z=TABLE_Z + 0.18, sec=0.90)
        pc4 = body_pos(task.objects["ceramic_plate"])
    if float(pc4[0]) < 0.080:
        push_linear(mw, "left", (float(pc4[0]) - 0.085, float(pc4[1])), (0.105 - 0.068, float(pc4[1])), TABLE_Z + 0.015, lift_z=TABLE_Z + 0.18, sec=0.80)
        park_arm(mw, "left")
        pc4 = body_pos(task.objects["ceramic_plate"])
    TRACE_EVENTS.append(f"H09_PRE_IN plate={np.round(pc4,3).tolist()} burger={np.round(body_pos(task.objects['burger']),3).tolist()}")
    # 6. ONE single clean straight +Y push of CeramicPlate+Burger into MW (+0.105, 0.55)!
    y_start_push = max(float(pc4[1]) - 0.095, 0.08)
    grip(mw, "right", 0.0, 0.18)
    move_one(mw, "right", (float(pc4[0]), y_start_push, TABLE_Z + 0.16), q_r0, sec=0.45)
    move_one(mw, "right", (float(pc4[0]), y_start_push, TABLE_Z + 0.016), q_push, sec=0.55)
    move_one(mw, "right", (float(pc4[0]), my - 0.03, TABLE_Z + 0.016), q_push, sec=1.50)
    TRACE_EVENTS.append(f"H09_IN_MW plate={np.round(body_pos(task.objects['ceramic_plate']),3).tolist()} burger={np.round(body_pos(task.objects['burger']),3).tolist()}")
    move_one(mw, "right", (float(pc4[0]), 0.24, TABLE_Z + 0.028), q_push, sec=0.65)
    move_one(mw, "right", (float(pc4[0]), 0.24, TABLE_Z + 0.20), q_r0, sec=0.45)
    park_arm(mw, "right")
    swing_door_arc(mw, "left", (mx - 0.168, my - 0.152), (+0.21, -0.046), -95.0, -35.0, TABLE_Z + 0.115, steps=5, grip_handle=False, release_at_end=True)
    if not task.is_trap and -task.door.angle_deg() > 35.0:
        push_linear(mw, "left", (-0.16, 0.26), (+0.16, 0.36), TABLE_Z + 0.115, lift_z=TABLE_Z + 0.26, sec=0.95)
    park_arm(mw, "left")
    swing_door_arc(mw, "right", (mx - 0.168, my - 0.152), (+0.21, -0.046), -35.0, 0.0, TABLE_Z + 0.115, steps=4, grip_handle=False, release_at_end=True)
    # Press MWStart (cap_origin=z+0.052, travel=0.018 -> presses cleanly at z+0.032 with thin-Y rz=90 + rx=+12 deg!)
    q_btn = rot_down_quat(rot_down_quat(q_r0, rz_deg=90.0), rx_deg=+12.0)
    grip(mw, "right", 0.0, 0.18)
    move_one(mw, "right", (mx + 0.13, my - 0.19, TABLE_Z + 0.14), q_btn, sec=0.45)
    move_one(mw, "right", (mx + 0.13, my - 0.19, TABLE_Z + 0.026), q_btn, sec=0.45)
    mw.wait(0.60)
    move_one(mw, "right", (mx + 0.13, my - 0.19, TABLE_Z + 0.16), q_btn, sec=0.40)
    mw.wait(2.2)


def oracle_h10(mw: MurphyWorld, task: MurphyTask):
    """H10: Stage PowerPlug at (-0.10, 0.32) -> L hooks UNDER LiftTab (y=0.390, z=0.764) with closed fingers & arcs to -90 deg -> R places PowerPlug straight into socket -> R sweeps vent_book to -0.10 -> beaker out -> sample in -> close -> START!"""
    ox, oy = +0.08, 0.54
    sx, sy = -0.26, 0.46
    if task.is_trap:
        # 1. CLEAR VENT FIRST from clean home posture (b84/b85 100%-PROVEN pitch=82 deg, z+0.255 -> vent_clear=True, book y=0.72!)
        from robomurphy.oracle_helpers import TRACE_EVENTS
        q_l0 = down_quat(mw, "left")
        q_r0 = down_quat(mw, "right")
        q_vb = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=82.0)
        grip(mw, "right", 0.0, 0.2)
        move_one(mw, "right", (+0.11, 0.24, TABLE_Z + 0.255), q_r0, sec=0.45)
        move_one(mw, "right", (+0.11, 0.28, TABLE_Z + 0.255), q_vb, sec=0.65)
        move_one(mw, "right", (+0.11, 0.74, TABLE_Z + 0.255), q_vb, sec=1.35)
        move_one(mw, "right", (+0.11, 0.28, TABLE_Z + 0.255), q_vb, sec=0.60)
        move_one(mw, "right", (+0.32, 0.22, TABLE_Z + 0.28), q_r0, sec=0.60)
        park_arm(mw, "right")
        TRACE_EVENTS.append(f"H10_VENT clear={task._vent_clear()} book={np.round(body_pos(task.objects['vent_book']),3).tolist()}")

        # 2. b86/b87 100%-PROVEN PLUG-IN (plugged_in=True!)
        pp0 = body_pos(task.objects["plug"])
        pick_and_place(mw, "left", (float(pp0[0]), float(pp0[1]), TABLE_Z + 0.032), (-0.195, 0.345, TABLE_Z + 0.030), lift_z=TABLE_Z + 0.16)
        hinge_y, hinge_z = sy - 0.042, TABLE_Z + 0.090
        grip(mw, "left", 0.056, 0.20)
        move_one(mw, "left", (sx - 0.036, 0.378, TABLE_Z + 0.16), q_l0, sec=0.45)
        move_one(mw, "left", (sx - 0.036, 0.378, TABLE_Z + 0.032), q_l0, sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        for ang_deg in (35.0, 70.0, 104.0):
            a = np.radians(ang_deg)
            wy = hinge_y - 0.024 * float(np.cos(a)) - 0.056 * float(np.sin(a)) - 0.006
            wz = hinge_z + 0.024 * float(np.sin(a)) - 0.056 * float(np.cos(a))
            move_one(mw, "left", (sx - 0.036, wy, wz), rot_down_quat(q_l0, rx_deg=-ang_deg * 0.55), sec=0.45)
        TRACE_EVENTS.append(f"H10_FLAP_PEAK flap={task.flap.angle_deg():.1f}")
        if not task.plugged_in:
            ppl = body_pos(task.objects["plug"])
            q_r_nudge = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=42.0)
            grip(mw, "right", 0.0, 0.18)
            move_one(mw, "right", (float(ppl[0]) + 0.045, 0.22, TABLE_Z + 0.14), q_r0, sec=0.50)
            move_one(mw, "right", (float(ppl[0]) + 0.040, float(ppl[1]) - 0.075, TABLE_Z + 0.032), q_r_nudge, sec=0.55)
            move_one(mw, "right", (-0.255, 0.405, TABLE_Z + 0.032), q_r_nudge, sec=1.15)
            move_one(mw, "right", (-0.14, 0.24, TABLE_Z + 0.050), q_r_nudge, sec=0.50)
            move_one(mw, "right", (+0.30, 0.22, TABLE_Z + 0.26), q_r0, sec=0.55)
            park_arm(mw, "right")
        mw.wait(0.25)
        TRACE_EVENTS.append(f"H10_PLUG plugged={task.plugged_in} flap={task.flap.angle_deg():.1f} plug={np.round(body_pos(task.objects['plug']),3).tolist()}")
        grip(mw, "left", 0.056, 0.22)
        move_one(mw, "left", (sx - 0.036, 0.24, TABLE_Z + 0.22), q_l0, sec=0.45)
        park_arm(mw, "left")

        # 3. Stage BlueSample at reachable (+0.36, 0.30) -> b82/b83-PROVEN OvenDoor -105.0 deg & StrayBeaker extraction (release at (+0.16, 0.24) -> clean park!)
        ps_pre = body_pos(task.objects["sample"])
        pick_and_place(mw, "right", (float(ps_pre[0]), float(ps_pre[1]), TABLE_Z + 0.038), (+0.36, 0.30, TABLE_Z + 0.042), lift_z=TABLE_Z + 0.18)
        park_arm(mw, "right")
        swing_door_arc(mw, "right", (ox - 0.132, oy - 0.132), (+0.24, -0.026), 0.0, -72.0, TABLE_Z + 0.105, steps=7, grip_handle=True, release_at_end=True)
        push_linear(mw, "right", (+0.10, 0.22), (-0.08, 0.24), TABLE_Z + 0.105, lift_z=TABLE_Z + 0.24, sec=0.75)
        park_arm(mw, "right")
        TRACE_EVENTS.append(f"H10_DOOR deg={task.door.angle_deg():.1f}")
        pbkr = body_pos(task.objects["beaker"])
        q_bk_g = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=52.0)
        grip(mw, "right", 0.08, 0.22)
        move_one(mw, "right", (float(pbkr[0]), 0.26, TABLE_Z + 0.14), q_r0, sec=0.45)
        move_one(mw, "right", (float(pbkr[0]), 0.28, TABLE_Z + 0.068), q_bk_g, sec=0.65)
        move_one(mw, "right", (float(pbkr[0]), float(pbkr[1]) + 0.015, TABLE_Z + 0.068), q_bk_g, sec=0.55)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (float(pbkr[0]), 0.22, TABLE_Z + 0.072), q_bk_g, sec=0.65)
        grip(mw, "right", 0.08, 0.25)
        move_one(mw, "right", (float(pbkr[0]), 0.22, TABLE_Z + 0.22), q_r0, sec=0.55)
        park_arm(mw, "right")
    else:
        ps_pre = body_pos(task.objects["sample"])
        pick_and_place(mw, "right", (float(ps_pre[0]), float(ps_pre[1]), TABLE_Z + 0.038), (+0.36, 0.30, TABLE_Z + 0.042), lift_z=TABLE_Z + 0.18)
        park_arm(mw, "right")
        swing_door_arc(mw, "right", (ox - 0.132, oy - 0.132), (+0.24, -0.026), 0.0, -72.0, TABLE_Z + 0.105, steps=7, grip_handle=True, release_at_end=True)
        push_linear(mw, "right", (+0.10, 0.22), (-0.08, 0.24), TABLE_Z + 0.105, lift_z=TABLE_Z + 0.24, sec=0.75)
        park_arm(mw, "right")

    # 4. Pick BlueSample from reachable (+0.36, 0.30) -> place at (+0.08, 0.30) -> carry cleanly into oven & retract -Y!
    ps = body_pos(task.objects["sample"])
    pick_and_place(mw, "right", (float(ps[0]), float(ps[1]), TABLE_Z + 0.036), (ox, 0.30, TABLE_Z + 0.040), lift_z=TABLE_Z + 0.18)
    ps2 = body_pos(task.objects["sample"])
    q_ins = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=52.0)
    grip(mw, "right", 0.08, 0.20)
    move_one(mw, "right", (float(ps2[0]), 0.22, TABLE_Z + 0.14), down_quat(mw, "right"), sec=0.45)
    move_one(mw, "right", (float(ps2[0]), 0.24, TABLE_Z + 0.058), q_ins, sec=0.55)
    move_one(mw, "right", (float(ps2[0]), float(ps2[1]) + 0.008, TABLE_Z + 0.058), q_ins, sec=0.45)
    grip(mw, "right", 0.0, 0.42)
    move_one(mw, "right", (ox, oy - 0.01, TABLE_Z + 0.062), q_ins, sec=0.85)
    grip(mw, "right", 0.08, 0.25)
    move_one(mw, "right", (ox, 0.24, TABLE_Z + 0.072), q_ins, sec=0.55)
    move_one(mw, "right", (ox, 0.24, TABLE_Z + 0.22), down_quat(mw, "right"), sec=0.50)
    park_arm(mw, "right")
    swing_door_arc(mw, "left", (ox - 0.132, oy - 0.132), (+0.24, -0.026), -92.0, -35.0, TABLE_Z + 0.105, steps=5, grip_handle=False, release_at_end=True)
    park_arm(mw, "left")
    swing_door_arc(mw, "right", (ox - 0.132, oy - 0.132), (+0.24, -0.026), -35.0, 0.0, TABLE_Z + 0.105, steps=4, grip_handle=False, release_at_end=True)
    press_button(mw, "right", (ox + 0.24, 0.30), hold_s=0.45, z_down=TABLE_Z + 0.008)
    mw.wait(2.0)


def oracle_h11(mw: MurphyWorld, task: MurphyTask):
    """H11: Central-Pillar Carousel Klotski! (1) Yellow LR->LL -> (2) Blue UR->LR -> (3) Red UL->UR->Exit Lane->Chute->ShipDock!"""
    q_l = down_quat(mw, "left")
    q_l90 = rot_down_quat(q_l, rz_deg=90.0)
    yg = task.y_gate
    if not task.is_trap:
        pc0 = body_pos(task.objects["crate"])
        q_r = down_quat(mw, "right")
        q_r90 = rot_down_quat(q_r, rz_deg=90.0)
        pick_and_place(mw, "left", (float(pc0[0]), float(pc0[1]), TABLE_Z + 0.052), (+0.06, 0.36, TABLE_Z + 0.052), lift_z=TABLE_Z + 0.24, src_quat=q_l90, dst_quat=q_l90, sec=0.70)
        park_arm(mw, "left")
        pc2 = body_pos(task.objects["crate"])
        pick_and_place(mw, "right", (float(pc2[0]), float(pc2[1]), TABLE_Z + 0.052), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.052), lift_z=TABLE_Z + 0.24, src_quat=q_r90, dst_quat=q_r90, sec=0.75)
        park_arm(mw, "right")
        mw.wait(1.0)
        return
    # 1. Push YellowBlocker (-0.110, 0.310) LEFT (-X) into Lower-Left pocket (-0.365, 0.310)
    py = body_pos(task.objects["yel_blk"])
    push_linear(mw, "left", (float(py[0]) + 0.078, float(py[1])), (-0.285, float(py[1])), TABLE_Z + 0.048, lift_z=TABLE_Z + 0.24, sec=1.25, quat=q_l90)
    # 2. Push BlueBlocker (-0.110, 0.550) DOWN (-Y) into Lower-Right pocket (-0.110, 0.310)
    pb = body_pos(task.objects["blue_blk"])
    push_linear(mw, "left", (float(pb[0]), float(pb[1]) + 0.078), (float(pb[0]), 0.390), TABLE_Z + 0.048, lift_z=TABLE_Z + 0.24, sec=1.20, quat=q_l)
    # 3. Grasp horizontal 17.5 cm RedLongCrate (-0.345, 0.550) at zg=TABLE_Z+0.060 -> slide RIGHT to UR (-0.125, 0.550) -> drop DOWN to exit lane (-0.125, 0.430) -> push straight through 8.2x10 cm Exit Chute!
    zg = TABLE_Z + 0.060
    pc0 = body_pos(task.objects["crate"])
    grip(mw, "left", 0.080, 0.25)
    move_one(mw, "left", (float(pc0[0]), float(pc0[1]), TABLE_Z + 0.22), q_l90, 0.45)
    move_one(mw, "left", (float(pc0[0]), float(pc0[1]), zg), q_l90, 0.50)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.120, 0.550, zg), q_l90, 0.95)
    move_one(mw, "left", (-0.120, yg, zg), q_l90, 0.85)
    grip(mw, "left", 0.080, 0.22)
    # Closed-loop center re-grasp zeroes any Y drift before entering 8.2x10 cm Exit Chute!
    pcm = body_pos(task.objects["crate"])
    move_one(mw, "left", (float(pcm[0]), float(pcm[1]), zg), q_l90, 0.35)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.110, yg, zg), q_l90, 0.60)
    move_one(mw, "left", (-0.085, yg, zg), q_l90, 0.60)
    grip(mw, "left", 0.080, 0.22)
    move_one(mw, "left", (-0.085, yg, TABLE_Z + 0.22), q_l90, 0.40)
    # Grip tail -> slide straight +X stopping LEFT of ChuteRoof (x=-0.048) so nose protrudes past ChuteRoof (+0.04)!
    pc1 = body_pos(task.objects["crate"])
    move_one(mw, "left", (float(pc1[0]) - 0.072, float(pc1[1]), TABLE_Z + 0.22), q_l90, 0.45)
    move_one(mw, "left", (float(pc1[0]) - 0.072, float(pc1[1]), zg), q_l90, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.048, yg, zg), q_l90, 0.95)
    grip(mw, "left", 0.080, 0.22)
    move_one(mw, "left", (-0.048, yg, TABLE_Z + 0.22), q_l90, 0.40)
    park_arm(mw, "left")

    # 4. Right pulls protruding nose OUTSIDE ChuteRoof (+0.04) & slides lengthwise cleanly into ShipDock (+0.36, yg)!
    pc2 = body_pos(task.objects["crate"])
    q_rx = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    gx_n = max(float(pc2[0]) + 0.068, 0.090)
    grip(mw, "right", 0.080, 0.22)
    move_one(mw, "right", (gx_n, float(pc2[1]), TABLE_Z + 0.20), q_rx, 0.45)
    move_one(mw, "right", (gx_n, float(pc2[1]), TABLE_Z + 0.056), q_rx, 0.45)
    grip(mw, "right", 0.0, 0.42)
    move_one(mw, "right", (+0.20, yg, TABLE_Z + 0.056), q_rx, 0.95)
    grip(mw, "right", 0.080, 0.22)
    move_one(mw, "right", (+0.20, yg, TABLE_Z + 0.22), q_rx, 0.40)
    for _ in range(3):
        pck = body_pos(task.objects["crate"])
        if pck[0] >= 0.305:
            break
        gx_t = min(max(float(pck[0]) - 0.068, 0.120), 0.200)
        move_one(mw, "right", (gx_t, float(pck[1]), TABLE_Z + 0.22), q_rx, 0.40)
        move_one(mw, "right", (gx_t, float(pck[1]), TABLE_Z + 0.056), q_rx, 0.45)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (+0.22, yg, TABLE_Z + 0.056), q_rx, 0.95)
        grip(mw, "right", 0.080, 0.22)
        move_one(mw, "right", (+0.17, yg, TABLE_Z + 0.22), q_rx, 0.40)
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_h12(mw: MurphyWorld, task: MurphyTask):
    """H12: Pull TopLockPin -> clear full-width Stapler blocking carousel exit -> spin RotatableCarousel ~160 deg -> extract ActionCam to GreenMat!"""
    if task.is_trap:
        pp = body_pos(task.objects["pin"])
        pick_and_place(mw, "left", (float(pp[0]), float(pp[1]), TABLE_Z + 0.205), (-0.38, 0.28, TABLE_Z + 0.044), lift_z=TABLE_Z + 0.28)
        park_arm(mw, "left")
        ps = body_pos(task.objects["stapler"])
        q_r90 = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
        pick_and_place(mw, "right", (float(ps[0]), float(ps[1]), TABLE_Z + 0.085), (+0.16, 0.20, TABLE_Z + 0.070), lift_z=TABLE_Z + 0.25, src_quat=q_r90, dst_quat=q_r90)

        spin_carousel(mw, "right", task.carousel, target_deg=155.0)
    pc = body_pos(task.objects["cam"])
    pick_and_place(mw, "right", (float(pc[0]), float(pc[1]), TABLE_Z + 0.046), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.042), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_h13(mw: MurphyWorld, task: MurphyTask):
    """H13: Grasp EccentricBridge off-center at heavy +X end (+0.052) on front GripEdge -> lay flush across trench -> place BumperStop -> push HeavyPuck just over crest!"""
    q_l = down_quat(mw, "left")
    if task.is_trap:
        pb = body_pos(task.objects["bridge"])
        q_l90 = rot_down_quat(q_l, rz_deg=90.0)
        pick_and_place(
            mw, "left",
            (float(pb[0]) + 0.052, float(pb[1]) - 0.098, TABLE_Z + 0.028),
            (-0.06 + 0.052, 0.50 - 0.098, TABLE_Z + 0.064),
            lift_z=TABLE_Z + 0.22,
            grip_open=0.052,
            src_quat=q_l90, dst_quat=q_l90,
            sec=0.75,
        )
        park_arm(mw, "left")
        ps = body_pos(task.objects["stopper"])
        pick_and_place(mw, "right", (float(ps[0]), float(ps[1]), TABLE_Z + 0.036), (+0.245, 0.50, TABLE_Z + 0.068), lift_z=TABLE_Z + 0.22)
        park_arm(mw, "right")
    pp = body_pos(task.objects["puck"])
    # Push HeavyPuck just over ramp crest (+0.055), retract -4 cm BEFORE lifting so hand NEVER sweeps puck back left!
    grip(mw, "left", 0.0, 0.20)
    move_one(mw, "left", (float(pp[0]) - 0.072, float(pp[1]), TABLE_Z + 0.22), q_l, sec=0.45)
    move_one(mw, "left", (float(pp[0]) - 0.072, float(pp[1]), task.deck_z + 0.030), q_l, sec=0.45)
    move_one(mw, "left", (+0.055, 0.50, task.deck_z + 0.030), q_l, sec=1.35)
    move_one(mw, "left", (+0.010, 0.50, task.deck_z + 0.030), q_l, sec=0.30)
    move_one(mw, "left", (+0.010, 0.50, TABLE_Z + 0.24), q_l, sec=0.50)
    park_arm(mw, "left")
    mw.wait(2.4)


def oracle_h14(mw: MurphyWorld, task: MurphyTask):
    """H14: Push-to-open FuseCab -> insert FuseModule into FuseDock (raises SwitchHood) -> flip EM Chuck OFF -> pick TestTube to GreenTray!"""
    if task.is_trap:
        open_push_to_open_drawer(mw, "left", task.latch)
        pf = body_pos(task.objects["fuse"])
        pick_and_place(mw, "left", (float(pf[0]), float(pf[1]), float(pf[2]) + 0.004), (task.fuse_xy[0], task.fuse_xy[1], TABLE_Z + 0.048), lift_z=TABLE_Z + 0.22)
        park_arm(mw, "left")
        mw.wait(1.05)
        flip_rocker(mw, "right", (+0.16, 0.34, TABLE_Z), dir_y=+1.0)
        mw.wait(0.25)
    pt = body_pos(task.objects["tube"])
    pick_and_place(mw, "right", (float(pt[0]), float(pt[1]), TABLE_Z + 0.060), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.056), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_h15(mw: MurphyWorld, task: MurphyTask):
    """H15: Glide BarMagnet cleanly across transparent TOP glass roof tracing the L-maze -> pull IronKey out front exit -> place on KeyTrigPad -> extract MagicPotion!"""
    if task.is_trap:
        pm = body_pos(task.objects["magnet"])
        q_l = down_quat(mw, "left")
        z_glide = TABLE_Z + 0.164
        grip(mw, "left", 0.080, 0.20)
        move_one(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.22), q_l, 0.45)
        move_one(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.082), q_l, 0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(pm[0]), float(pm[1]), z_glide + 0.03), q_l, 0.45)
        # Leg 1 across top roof: (-0.30, 0.49) -> (-0.13, 0.49)
        move_one(mw, "left", (-0.30, 0.49, z_glide), q_l, 0.60)
        mw.wait(0.25)
        move_one(mw, "left", (-0.13, 0.49, z_glide), q_l, 1.15)
        # Leg 2 across top roof & out open front exit: (-0.13, 0.49) -> (-0.13, 0.26)
        move_one(mw, "left", (-0.13, 0.26, z_glide), q_l, 1.35)
        move_one(mw, "left", (-0.13, 0.26, TABLE_Z + 0.265), q_l, 0.55)
        move_one(mw, "left", (-0.38, 0.24, TABLE_Z + 0.265), q_l, 0.65)
        move_one(mw, "left", (-0.38, 0.24, TABLE_Z + 0.084), q_l, 0.45)
        grip(mw, "left", 0.080, 0.25)
        move_one(mw, "left", (-0.38, 0.24, TABLE_Z + 0.22), q_l, 0.40)
        park_arm(mw, "left")
        pk = body_pos(task.objects["key"])
        pick_and_place(mw, "left", (float(pk[0]), float(pk[1]), TABLE_Z + 0.026), (task.trig_xy[0], task.trig_xy[1], TABLE_Z + 0.044), lift_z=TABLE_Z + 0.20)
        park_arm(mw, "left")
        mw.wait(0.75)
    pp = body_pos(task.objects["potion"])
    pick_and_place(mw, "right", (float(pp[0]), float(pp[1]), TABLE_Z + 0.030), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.046), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_h16(mw: MurphyWorld, task: MurphyTask):
    """H16: Open RotaryLockDrawer (90 deg handle) -> slide DovetailSlideBox LEFT -> put CeramicBowl on TareSpringScale -> press TARE -> drop 2 SilverBalls -> Watch to BlueMat!"""
    if task.is_trap:
        open_rotary_lock_drawer(mw, "left", task.rot_drawer, pull_m=0.185)
        park_arm(mw, "left")
        pl = body_pos(task.objects["lid"])
        q_l = down_quat(mw, "left")
        grip(mw, "left", 0.080, 0.20)
        move_one(mw, "left", (float(pl[0]), float(pl[1]), TABLE_Z + 0.20), q_l, 0.45)
        move_one(mw, "left", (float(pl[0]), float(pl[1]), float(pl[2]) + 0.020), q_l, 0.45)
        grip(mw, "left", 0.0, 0.38)
        move_one(mw, "left", (float(pl[0]) - 0.175, float(pl[1]), float(pl[2]) + 0.020), q_l, 0.85)
        grip(mw, "left", 0.080, 0.22)
        move_one(mw, "left", (float(pl[0]) - 0.175, float(pl[1]), TABLE_Z + 0.22), q_l, 0.40)
        park_arm(mw, "left")

        pb = body_pos(task.objects["bowl"])
        # Pick CeramicBowl by its +X rim with Right arm (100% away from -X open dovetail lid!) and place centered on TareScale!
        pick_and_place(mw, "right", (float(pb[0]) + 0.050, float(pb[1]), float(pb[2]) + 0.022), (task.scale_xy[0] + 0.050, task.scale_xy[1], TABLE_Z + 0.118), lift_z=TABLE_Z + 0.24, grip_open=0.052)
        park_arm(mw, "right")
        mw.wait(0.40)
        press_button(mw, "right", (+0.18, 0.44), hold_s=0.40, z_down=TABLE_Z + 0.022)
        park_arm(mw, "right")
        mw.wait(0.30)
        pb_now = body_pos(task.objects["bowl"])
        for k in ("ball1", "ball2"):
            pball = body_pos(task.objects[k])
            pick_and_place(mw, "left", (float(pball[0]), float(pball[1]), float(pball[2]) + 0.004), (float(pb_now[0]), float(pb_now[1]), TABLE_Z + 0.165), lift_z=TABLE_Z + 0.24, grip_open=0.054, sec=0.60)
        park_arm(mw, "left")
        mw.wait(2.2)
    pw = body_pos(task.objects["watch"])
    pick_and_place(mw, "right", (float(pw[0]), float(pw[1]), TABLE_Z + 0.030), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.040), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_h17(mw: MurphyWorld, task: MurphyTask):
    """H17: Push-to-open WeightCab -> place 1.8 kg CounterWeight on PulleyBasket (hoists PulleyGate) -> bimanually lift 2.8 kg WideTray onto elevated CabPed!"""
    cx, cy = task.cab_xy
    ear_off = 0.158
    q_l, q_r = down_quat(mw, "left"), down_quat(mw, "right")
    if task.is_trap:
        open_push_to_open_drawer(mw, "left", task.latch)
        pcw = body_pos(task.objects["cw"])
        pick_and_place(mw, "left", (float(pcw[0]), float(pcw[1]), float(pcw[2]) + 0.004), (task.basket_xy[0], task.basket_xy[1], TABLE_Z + 0.068), lift_z=TABLE_Z + 0.24, grip_open=0.076)
        park_arm(mw, "left")
        mw.wait(0.80)
    pt = body_pos(task.objects["tray"])
    ax_t = body_rot(task.objects["tray"])[:, 0]
    if ax_t[0] < 0:
        ax_t = -ax_t
    ear_l = pt - ear_off * ax_t
    ear_r = pt + ear_off * ax_t
    mw.set_grippers(left_width_m=0.08, right_width_m=0.08, seconds=0.22)
    move_both(mw, (float(ear_l[0]), float(ear_l[1]), TABLE_Z + 0.18), (float(ear_r[0]), float(ear_r[1]), TABLE_Z + 0.18), q_l, q_r, sec=0.55)
    move_both(mw, (float(ear_l[0]), float(ear_l[1]), TABLE_Z + 0.056), (float(ear_r[0]), float(ear_r[1]), TABLE_Z + 0.056), q_l, q_r, sec=0.50)
    mw.set_grippers(left_width_m=0.0, right_width_m=0.0, seconds=0.45)
    move_both(mw, (float(ear_l[0]), float(ear_l[1]), TABLE_Z + 0.220), (float(ear_r[0]), float(ear_r[1]), TABLE_Z + 0.220), q_l, q_r, sec=0.70)
    move_both(mw, (cx - ear_off, 0.36, TABLE_Z + 0.220), (cx + ear_off, 0.36, TABLE_Z + 0.220), q_l, q_r, sec=0.65)
    move_both(mw, (cx - ear_off, cy, TABLE_Z + 0.220), (cx + ear_off, cy, TABLE_Z + 0.220), q_l, q_r, sec=1.10)
    move_both(mw, (cx - ear_off, cy, TABLE_Z + 0.145), (cx + ear_off, cy, TABLE_Z + 0.145), q_l, q_r, sec=0.50)
    mw.set_grippers(left_width_m=0.08, right_width_m=0.08, seconds=0.30)
    move_both(mw, (cx - 0.16, 0.34, TABLE_Z + 0.20), (cx + 0.22, 0.34, TABLE_Z + 0.20), q_l, q_r, sec=0.60)
    park_arm(mw, "left")
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_h18(mw: MurphyWorld, task: MurphyTask):
    """H18: Slide 6.5 kg ExitBlocker clear -> park BOTH BlueBlocker & YellowSlider into left alcoves -> spin 7.0 kg RedLCore 90 deg flat -> thread through 10x10 cm covered Exit Chute onto GreenMat!"""
    q_l = down_quat(mw, "left")
    q_l90 = rot_down_quat(q_l, rz_deg=90.0)
    yg = task.y_gate
    if not task.is_trap:
        pl0 = body_pos(task.objects["lcore"])
        q_r = down_quat(mw, "right")
        q_r90 = rot_down_quat(q_r, rz_deg=90.0)
        pick_and_place(mw, "left", (float(pl0[0]), float(pl0[1]), TABLE_Z + 0.052), (+0.08, 0.36, TABLE_Z + 0.052), lift_z=TABLE_Z + 0.24, src_quat=q_l, dst_quat=q_l, sec=0.70)
        park_arm(mw, "left")
        pl2 = body_pos(task.objects["lcore"])
        pick_and_place(mw, "right", (float(pl2[0]), float(pl2[1]), TABLE_Z + 0.052), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.052), lift_z=TABLE_Z + 0.24, src_quat=q_r, dst_quat=q_r90, sec=0.75)
        park_arm(mw, "right")
        mw.wait(1.0)
        return
    # 1. Right slides heavy 6.5 kg ExitBlocker (+0.135, 0.430) along -Y to y=0.22 completely clear of chute mouth!
    pe = body_pos(task.objects["exit_blk"])
    push_linear(mw, "right", (float(pe[0]), float(pe[1]) + 0.095), (float(pe[0]), 0.305), TABLE_Z + 0.048, lift_z=TABLE_Z + 0.24, sec=1.15, quat=down_quat(mw, "right"))
    park_arm(mw, "right")
    # 2. Left parks BOTH BlueBlocker & YellowSlider deep into left alcoves (x < -0.37)
    pb = body_pos(task.objects["blue_blk"])
    push_linear(mw, "left", (float(pb[0]) + 0.080, 0.550), (-0.310, 0.545), TABLE_Z + 0.048, lift_z=TABLE_Z + 0.24, sec=1.20, quat=q_l90)
    py = body_pos(task.objects["yel_blk"])
    push_linear(mw, "left", (float(py[0]) + 0.078, 0.310), (-0.315, 0.315), TABLE_Z + 0.048, lift_z=TABLE_Z + 0.24, sec=1.20, quat=q_l90)
    # 3. Left grasps RedLCore stem at zg=TABLE_Z+0.060 (clears ChuteRoof!), slides to (-0.185, yg), spins 90 deg flat, re-squares yaw=0, slides through 10x10 cm covered Exit Chute!
    zg = TABLE_Z + 0.060
    pl0 = body_pos(task.objects["lcore"])
    grip(mw, "left", 0.080, 0.25)
    move_one(mw, "left", (float(pl0[0]), float(pl0[1]), TABLE_Z + 0.22), q_l, 0.45)
    move_one(mw, "left", (float(pl0[0]), float(pl0[1]), zg), q_l, 0.50)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.185, yg, zg), q_l, 0.75)
    move_one(mw, "left", (-0.185, yg, zg), rot_down_quat(q_l, rz_deg=45.0), 0.70)
    move_one(mw, "left", (-0.185, yg, zg), q_l90, 0.70)
    grip(mw, "left", 0.080, 0.22)
    # Closed-loop re-grasp zeroes yaw lag; align rotated L-core centered in 10 cm chute (foot sits +3.2 cm in +Y after +90 deg rot, so stem at yg - 0.014 centers L-profile!)
    plm = body_pos(task.objects["lcore"])
    ax_m = body_rot(task.objects["lcore"])[:, 1]
    if ax_m[0] < 0:
        ax_m = -ax_m
    yaw_m = float(np.degrees(np.arctan2(ax_m[1], ax_m[0])))
    q_lm = rot_down_quat(q_l, rz_deg=90.0 + yaw_m)
    # Foot sits on local -X -> after +90 deg CCW rot (-X maps to -Y), so stem at yg + 0.014 centers the 8 cm L-profile in the 10 cm chute!
    y_stem = yg + 0.014 if body_rot(task.objects["lcore"])[1, 0] > 0 else yg - 0.014
    move_one(mw, "left", (float(plm[0]), float(plm[1]), zg), q_lm, 0.35)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.155, y_stem, zg), q_l90, 0.55)
    move_one(mw, "left", (-0.095, y_stem, zg), q_l90, 0.70)
    grip(mw, "left", 0.080, 0.22)
    move_one(mw, "left", (-0.095, y_stem, TABLE_Z + 0.22), q_l90, 0.40)
    # Grip tail -> slide straight +X stopping LEFT of ChuteRoof (x=-0.055) so nose protrudes past ChuteRoof (+0.03)!
    pl1 = body_pos(task.objects["lcore"])
    ax_c = body_rot(task.objects["lcore"])[:, 1]
    if ax_c[0] < 0:
        ax_c = -ax_c
    yaw_c = float(np.degrees(np.arctan2(ax_c[1], ax_c[0])))
    q_lc = rot_down_quat(q_l, rz_deg=90.0 + yaw_c)
    tail = pl1 - 0.074 * ax_c
    move_one(mw, "left", (float(tail[0]), float(tail[1]), TABLE_Z + 0.22), q_lc, 0.45)
    move_one(mw, "left", (float(tail[0]), float(tail[1]), zg), q_lc, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.055, y_stem, zg), q_l90, 0.95)
    grip(mw, "left", 0.080, 0.22)
    move_one(mw, "left", (-0.055, y_stem, TABLE_Z + 0.22), q_l90, 0.40)
    park_arm(mw, "left")
    # 4. Right grabs protruding +X nose OUTSIDE ChuteRoof (+0.03) and slides onto GreenMat (+0.36, yg)!
    pl2 = body_pos(task.objects["lcore"])
    q_rx = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    gx_r = max(float(pl2[0]) + 0.068, +0.080)
    grip(mw, "right", 0.080, 0.22)
    move_one(mw, "right", (gx_r, float(pl2[1]), TABLE_Z + 0.22), q_rx, 0.45)
    move_one(mw, "right", (gx_r, float(pl2[1]), TABLE_Z + 0.056), q_rx, 0.45)
    grip(mw, "right", 0.0, 0.42)
    move_one(mw, "right", (task.dst_xy[0] + 0.04, yg, TABLE_Z + 0.056), q_rx, 1.15)
    grip(mw, "right", 0.080, 0.22)
    move_one(mw, "right", (task.dst_xy[0] + 0.04, yg, TABLE_Z + 0.22), q_rx, 0.40)
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_h19(mw: MurphyWorld, task: MurphyTask):
    """H19: Insert FuseModule -> turn VentValve 90 deg -> put CeramicBowl on TareScale, press TARE, drop 2 SilverBalls -> press StartBtn -> DONE!"""
    if task.is_trap:
        pf = body_pos(task.objects["fuse"])
        pick_and_place(mw, "left", (float(pf[0]), float(pf[1]), TABLE_Z + 0.030), (task.fuse_xy[0], task.fuse_xy[1], TABLE_Z + 0.048), lift_z=TABLE_Z + 0.22)
        pb = body_pos(task.objects["bowl"])
        pick_and_place(mw, "left", (float(pb[0]) - 0.050, float(pb[1]), TABLE_Z + 0.028), (task.scale_xy[0] - 0.050, task.scale_xy[1], TABLE_Z + 0.118), lift_z=TABLE_Z + 0.24, grip_open=0.052)
        park_arm(mw, "left")
        mw.wait(0.40)
        # Turn right VentValve (-90 deg: arm at +X pushed -Y -> -X)
        push_linear(mw, "right", (+0.40, 0.56), (+0.40, 0.44), TABLE_Z + 0.052, lift_z=TABLE_Z + 0.18, sec=0.75)
        push_linear(mw, "right", (+0.40, 0.46), (+0.32, 0.45), TABLE_Z + 0.052, lift_z=TABLE_Z + 0.18, sec=0.65)
        press_button(mw, "right", (+0.18, 0.44), hold_s=0.40, z_down=TABLE_Z + 0.022)
        park_arm(mw, "right")
        mw.wait(0.30)
        pb_now = body_pos(task.objects["bowl"])
        for k in ("ball1", "ball2"):
            pball = body_pos(task.objects[k])
            pick_and_place(mw, "right", (float(pball[0]), float(pball[1]), TABLE_Z + 0.024), (float(pb_now[0]), float(pb_now[1]), TABLE_Z + 0.165), lift_z=TABLE_Z + 0.24, grip_open=0.068, sec=0.60)
        park_arm(mw, "right")
        mw.wait(0.40)
    press_button(mw, "right", (+0.34, 0.30), hold_s=0.45, z_down=TABLE_Z + 0.022)
    park_arm(mw, "right")
    mw.wait(0.8)


def oracle_h20(mw: MurphyWorld, task: MurphyTask):
    """H20: Drop MarbleBall down chute to release remote conveyor brake -> clear TissueBox from LightCurtain -> press RunBtn!"""
    if task.is_trap:
        pm = body_pos(task.objects["marble"])
        pick_and_place(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.024), task.chute_entry, lift_z=TABLE_Z + 0.24, grip_open=0.068)
        park_arm(mw, "left")
        pt = body_pos(task.objects["tissue"])
        pick_and_place(mw, "right", (float(pt[0]), float(pt[1]), TABLE_Z + 0.072), (+0.34, 0.22, TABLE_Z + 0.045), lift_z=TABLE_Z + 0.24)
        mw.wait(1.2)
    press_button(mw, "right", (+0.08, 0.28), hold_s=0.40, z_down=TABLE_Z + 0.022)
    park_arm(mw, "right")
    mw.wait(3.2)


def oracle_h21(mw: MurphyWorld, task: MurphyTask):
    oracle_wrench_family(mw, task)


def oracle_h22(mw: MurphyWorld, task: MurphyTask):
    oracle_vjig_family(mw, task)


def oracle_h23(mw: MurphyWorld, task: MurphyTask):
    oracle_smaze_family(mw, task)


def oracle_h24(mw: MurphyWorld, task: MurphyTask):
    oracle_yielding_bridge_family(mw, task)


def oracle_h25(mw: MurphyWorld, task: MurphyTask):
    oracle_elevating_beam_family(mw, task)


HARD_ORACLES = {
    "H01": oracle_h01,
    "H02": oracle_h02,
    "H03": oracle_h03,
    "H04": oracle_h04,
    "H05": oracle_h05,
    "H06": oracle_h06,
    "H07": oracle_h07,
    "H08": oracle_h08,
    "H09": oracle_h09,
    "H10": oracle_h10,
    "H11": oracle_h11,
    "H12": oracle_h12,
    "H13": oracle_h13,
    "H14": oracle_h14,
    "H15": oracle_h15,
    "H16": oracle_h16,
    "H17": oracle_h17,
    "H18": oracle_h18,
    "H19": oracle_h19,
    "H20": oracle_h20,
    "H21": oracle_h21,
    "H22": oracle_h22,
    "H23": oracle_h23,
    "H24": oracle_h24,
    "H25": oracle_h25,
}
