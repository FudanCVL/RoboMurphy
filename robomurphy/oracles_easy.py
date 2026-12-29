"""14-DoF continuous-control demonstration oracles for all 26 Easy tasks (E01-E26)."""

from __future__ import annotations

import math

import numpy as np

from robomurphy.oracle_helpers import (
    down_quat,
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
)
from robomurphy.sim.robot import TABLE_Z
from robomurphy.tasks.base import MurphyTask, body_pos, body_rot
from robomurphy.world import MurphyWorld


def oracle_e01(mw: MurphyWorld, task: MurphyTask):
    """E01: Under-shelf overhang blind-zone horizontal slide-out + handover to green mat."""
    p = body_pos(task.objects["target_box"])
    dq_l = down_quat(mw, "left")
    if task.is_trap:
        q_reach = rot_down_quat(dq_l, rx_deg=+55.0)
        grip(mw, "left", 0.08, 0.22)
        move_one(mw, "left", (p[0], task.shelf_front_y - 0.07, TABLE_Z + 0.16), q_reach, 0.55)
        move_one(mw, "left", (p[0], task.shelf_front_y - 0.05, TABLE_Z + 0.048), q_reach, 0.55)
        move_one(mw, "left", (p[0], p[1] - 0.035, TABLE_Z + 0.042), q_reach, 0.60)
        grip(mw, "left", 0.0, 0.40)
        move_one(mw, "left", (p[0], task.shelf_front_y - 0.12, TABLE_Z + 0.046), q_reach, 0.85)
        grip(mw, "left", 0.08, 0.28)
        move_one(mw, "left", (p[0], task.shelf_front_y - 0.14, TABLE_Z + 0.22), dq_l, 0.50)
    p2 = body_pos(task.objects["target_box"])
    handover_pick_place(mw, (p2[0], p2[1], TABLE_Z + 0.036), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.046), mid_xy=(0.04, 0.30))
    mw.wait(1.0)


def oracle_e02(mw: MurphyWorld, task: MurphyTask):
    """E02: Tip tall green thermos flat along X, stage directly in front of the low kitchen cubby, and slide horizontally inside."""
    p = body_pos(task.objects["thermos"])
    if task.is_trap:
        # 1. Gently tip tall upright thermos (21 cm) flat along +X
        push_linear(mw, "left", (p[0] - 0.08, p[1]), (p[0] + 0.10, p[1]), TABLE_Z + 0.175, lift_z=TABLE_Z + 0.28, sec=0.65)
        mw.wait(0.45)
        # 2. Left picks flat thermos (jaws along Y via rz=90 clamp 6.2 cm diameter cleanly) and hands off at (+0.04, 0.24)
        pt = body_pos(task.objects["thermos"])
        q_l90 = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
        pick_and_place(mw, "left", (float(pt[0]), float(pt[1]), TABLE_Z + 0.032), (+0.04, 0.24, TABLE_Z + 0.036), lift_z=TABLE_Z + 0.18, src_quat=q_l90, dst_quat=q_l90, sec=0.55)
        park_arm(mw, "left")
        mw.wait(0.25)
        # 3. Right aligns flat thermos lengthwise along X in front of cubby mouth (+0.26, 0.29), then pushes straight +Y inside with flat pitch=74 deg (clears ShelfTop!)
        pt2 = body_pos(task.objects["thermos"])
        q_r90 = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
        pick_and_place(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.032), (task.dst_xy[0], 0.29, TABLE_Z + 0.034), lift_z=TABLE_Z + 0.18, src_quat=q_r90, dst_quat=q_r90, sec=0.55)
        mw.wait(0.20)
        pt3 = body_pos(task.objects["thermos"])
        q_push = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=74.0)
        push_linear(mw, "right", (float(pt3[0]), max(float(pt3[1]) - 0.055, 0.24)), (task.dst_xy[0], task.dst_xy[1] - 0.020), TABLE_Z + 0.032, lift_z=TABLE_Z + 0.16, sec=0.95, quat=q_push)
        park_arm(mw, "right")
    else:
        # Normal: tall 28.5 cm cubby fits upright thermos -> grip top 2.5 cm (z+0.185, zero palm clash!), place in front of cubby mouth & glide straight +Y below CoM!
        pick_and_place(mw, "left", (float(p[0]), float(p[1]), TABLE_Z + 0.185), (+0.02, 0.30, TABLE_Z + 0.188), lift_z=TABLE_Z + 0.27)
        park_arm(mw, "left")
        pt2 = body_pos(task.objects["thermos"])
        pick_and_place(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.185), (task.dst_xy[0], 0.30, TABLE_Z + 0.188), lift_z=TABLE_Z + 0.27)
        pt3 = body_pos(task.objects["thermos"])
        push_linear(mw, "right", (float(pt3[0]), float(pt3[1]) - 0.065), (task.dst_xy[0], task.dst_xy[1] - 0.035), TABLE_Z + 0.055, lift_z=TABLE_Z + 0.20, sec=1.05)
        park_arm(mw, "right")
    mw.wait(1.0)


def oracle_e03(mw: MurphyWorld, task: MurphyTask):
    """E03: Push-slide 8.5 kg unliftable heavy metal toolbox horizontally into yellow zone."""
    p = body_pos(task.objects["toolbox"])
    if task.is_trap:
        push_linear(mw, "left", (p[0] - 0.12, p[1]), (+0.02, p[1]), TABLE_Z + 0.055, lift_z=TABLE_Z + 0.18, sec=1.0)
        park_arm(mw, "left")
        p2 = body_pos(task.objects["toolbox"])
        push_linear(mw, "right", (p2[0] - 0.12, p2[1]), (+0.20, p2[1]), TABLE_Z + 0.055, lift_z=TABLE_Z + 0.18, sec=1.0)
        for _ in range(2):
            pc = body_pos(task.objects["toolbox"])
            if abs(pc[0] - task.dst_xy[0]) < 0.08 and abs(pc[1] - task.dst_xy[1]) < 0.08:
                break
            if pc[1] > task.dst_xy[1] + 0.05:
                push_linear(mw, "right", (pc[0], pc[1] + 0.11), (pc[0], task.dst_xy[1] + 0.06), TABLE_Z + 0.055, sec=0.55)
            elif pc[1] < task.dst_xy[1] - 0.05:
                push_linear(mw, "right", (pc[0], pc[1] - 0.11), (pc[0], task.dst_xy[1] - 0.06), TABLE_Z + 0.055, sec=0.55)
    else:
        handover_pick_place(mw, (p[0], p[1], TABLE_Z + 0.115), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.120), mid_xy=(0.0, 0.38))
    mw.wait(1.0)


def oracle_e04(mw: MurphyWorld, task: MurphyTask):
    """E04: Rotate front cam-lock handle 90 deg to unlock fixed drawer -> pull drawer open -> pick yellow cube -> BlueCoaster."""
    open_rotary_lock_drawer(mw, "left", task.rot_drawer, pull_m=0.165)
    park_arm(mw, "left")
    pc = body_pos(task.objects["cube"])
    pick_and_place(mw, "right", (float(pc[0]), float(pc[1]), float(pc[2]) + 0.004), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.045))
    mw.wait(1.0)


def oracle_e05(mw: MurphyWorld, task: MurphyTask):
    """E05: Slide enlarged Norman cabinet door LEFT -0.25 m -> reach comfortably into spacious 26x29 cm bay -> BlueDrive -> green mat."""
    pd = body_pos(task.objects["door"])
    if task.is_trap:
        hx, hy = pd[0] + 0.085, pd[1] - 0.028
        pull_front_handle(
            mw, "right",
            (hx, hy, TABLE_Z + 0.12),
            (-0.245, 0.0, 0.0),
            jaws_axis="X",
            pitch_deg=54.0,
            approach_dy=-0.09,
            release_at_end=True,
            sec=0.95,
        )
    else:
        from robomurphy.oracle_helpers import swing_door_arc
        # Normal: outward hinged pull door around left hinge (+0.005, 0.456) -> LEFT arm swings cleanly -105 deg (high damping holds rock-steady!)
        swing_door_arc(mw, "left", (0.005, 0.456), (+0.215, -0.028), 0.0, -105.0, TABLE_Z + 0.12, steps=12, grip_handle=True, release_at_end=False, pitch_deg=42.0)
        mw.wait(0.25)
        grip(mw, "left", 0.080, 0.25)
        lp_d = mw.robot.arms["left"].hand_pose()[0]
        move_one(mw, "left", (float(lp_d[0]) - 0.04, float(lp_d[1]), TABLE_Z + 0.26), down_quat(mw, "left"), sec=0.50)
        park_arm(mw, "left")
    pv = body_pos(task.objects["drive"])
    # Generous 29 cm tall x 26 cm wide open bay lets Right arm clamp BlueDrive directly with clean horiz_y_quat!
    q_grab = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=66.0)
    grip(mw, "right", 0.080, 0.22)
    if not task.is_trap:
        # Match Trap's smooth transition into horiz_y_quat (zero IK joint-limit jump!)
        move_one(mw, "right", (+0.16, 0.34, TABLE_Z + 0.18), horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=54.0), sec=0.55)
    move_one(mw, "right", (float(pv[0]), 0.34, TABLE_Z + 0.060), q_grab, sec=0.55)
    move_one(mw, "right", (float(pv[0]), float(pv[1]) - 0.006, TABLE_Z + 0.036), q_grab, sec=0.65)
    grip(mw, "right", 0.0, 0.42 if task.is_trap else 0.45)
    move_one(mw, "right", (float(pv[0]), 0.28, TABLE_Z + 0.052), q_grab, sec=0.85)
    grip(mw, "right", 0.080, 0.25)
    move_one(mw, "right", (float(pv[0]), 0.22 if task.is_trap else 0.24, TABLE_Z + 0.22), down_quat(mw, "right"), sec=0.45 if task.is_trap else 0.55)
    pv2 = body_pos(task.objects["drive"])
    pick_and_place(mw, "right", (pv2[0], pv2[1], TABLE_Z + 0.036), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.046), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_e06(mw: MurphyWorld, task: MurphyTask):
    """E06: Slide orange bolt latch left, flip red toolbox lid open, extract yellow socket -> gray mat."""
    if task.is_trap:
        pl = body_pos(task.objects["latch"])
        push_linear(mw, "left", (pl[0] + 0.045, pl[1] - 0.022), (pl[0] - 0.155, pl[1] - 0.022), TABLE_Z + 0.155, lift_z=TABLE_Z + 0.24, sec=0.80)
        park_arm(mw, "left")
    cx, cy = -0.06, 0.44
    flip_hinged_lid_back(mw, "right", (cx + 0.070, cy - 0.121, TABLE_Z + 0.128), hinge_y=cy + 0.084, hinge_z=TABLE_Z + 0.120)
    ps = body_pos(task.objects["socket"])
    pick_and_place(mw, "right", (ps[0], ps[1], TABLE_Z + 0.032), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.042), lift_z=TABLE_Z + 0.25)
    mw.wait(1.0)


def oracle_e07(mw: MurphyWorld, task: MurphyTask):
    """E07: Grasp 64 cm LHook near rear handle (s=-0.18, y=0.24 -> +0.50 m reach ahead!) -> low-hover swing behind far RedPart (0.0, 0.99) -> rake straight -Y -> R picks into GreenTray!"""
    if task.is_trap:
        from robomurphy.oracle_helpers import TRACE_EVENTS
        ph = body_pos(task.objects["hook"])
        q_l = down_quat(mw, "left")
        q_tip_up = rot_down_quat(q_l, rx_deg=+10.0)
        grip(mw, "left", 0.08, 0.20)
        gy = float(ph[1]) - 0.14
        move_one(mw, "left", (float(ph[0]), gy, TABLE_Z + 0.16), q_l, sec=0.50)
        move_one(mw, "left", (float(ph[0]), gy, TABLE_Z + 0.022), q_l, sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        # Tilt nose UP +10 deg so front hook glides cleanly OVER table (zero drag/slip!), advance behind RedPart (0.0, 0.99) at (-0.04, 0.63), level & rake -Y!
        move_one(mw, "left", (float(ph[0]), gy, TABLE_Z + 0.082), q_tip_up, sec=0.40)
        move_one(mw, "left", (-0.22, 0.63, TABLE_Z + 0.082), q_tip_up, sec=0.80)
        move_one(mw, "left", (-0.04, 0.63, TABLE_Z + 0.082), q_tip_up, sec=0.55)
        move_one(mw, "left", (-0.04, 0.63, TABLE_Z + 0.030), q_l, sec=0.45)
        TRACE_EVENTS.append(f"E07_BEHIND hook={np.round(body_pos(task.objects['hook']),3).tolist()} part={np.round(body_pos(task.objects['part']),3).tolist()}")
        move_one(mw, "left", (-0.04, 0.18, TABLE_Z + 0.030), q_l, sec=1.25)
        # Second short rake if part still > 0.56
        if float(body_pos(task.objects["part"])[1]) > 0.56:
            pp_m = body_pos(task.objects["part"])
            move_one(mw, "left", (-0.03, 0.16, TABLE_Z + 0.075), q_l, sec=0.30)
            move_one(mw, "left", (float(pp_m[0]) - 0.03, 0.40, TABLE_Z + 0.075), q_l, sec=0.50)
            move_one(mw, "left", (float(pp_m[0]) - 0.03, 0.40, TABLE_Z + 0.028), q_l, sec=0.30)
            move_one(mw, "left", (float(pp_m[0]) - 0.03, 0.14, TABLE_Z + 0.028), q_l, sec=0.85)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (-0.03, 0.22, TABLE_Z + 0.20), q_l, sec=0.40)
        park_arm(mw, "left")
        TRACE_EVENTS.append(f"E07_AFTER_PULL part={np.round(body_pos(task.objects['part']),3).tolist()}")
    pp = body_pos(task.objects["part"])
    pick_and_place(mw, "right", (pp[0], pp[1], TABLE_Z + 0.036), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.048))
    mw.wait(1.0)


def oracle_e08(mw: MurphyWorld, task: MurphyTask):
    """E08: Two-stroke re-grasp push (sol62 proven!): grasp PushRod near center -> push halfway -> release, slide +12 cm back along rod, re-grasp tail & push specimen completely out to -0.24 -> left picks cleanly into GreenTray!"""
    if task.is_trap:
        pr = body_pos(task.objects["rod"])
        q_r = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
        grip(mw, "right", 0.08, 0.2)
        # Stroke 1: grasp slightly right of center (+0.08), align at (+0.48, 0.44), push left to (+0.22, 0.44) (stops clear of tunnel mouth +0.18!)
        move_one(mw, "right", (pr[0] + 0.08, pr[1], TABLE_Z + 0.16), q_r, sec=0.45)
        move_one(mw, "right", (pr[0] + 0.08, pr[1], TABLE_Z + 0.024), q_r, sec=0.45)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (+0.48, pr[1], TABLE_Z + 0.030), q_r, sec=0.55)
        move_one(mw, "right", (+0.48, 0.44, TABLE_Z + 0.030), q_r, sec=0.55)
        move_one(mw, "right", (+0.22, 0.44, TABLE_Z + 0.026), q_r, sec=1.10)
        # Stroke 2: release, slide +0.16 m right to tail (+0.38), re-grasp & push to (+0.22) -> specimen exits completely past x=-0.25!
        grip(mw, "right", 0.08, 0.25)
        move_one(mw, "right", (+0.38, 0.44, TABLE_Z + 0.026), q_r, sec=0.55)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (+0.22, 0.44, TABLE_Z + 0.026), q_r, sec=1.00)
        move_one(mw, "right", (+0.48, 0.44, TABLE_Z + 0.030), q_r, sec=0.55)
        grip(mw, "right", 0.08, 0.25)
        park_arm(mw, "right")
    ps = body_pos(task.objects["specimen"])
    q_l90 = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
    pick_and_place(mw, "left", (ps[0], ps[1], TABLE_Z + 0.036), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.055), lift_z=TABLE_Z + 0.18, src_quat=q_l90, dst_quat=q_l90)
    mw.wait(1.0)


def oracle_e09(mw: MurphyWorld, task: MurphyTask):
    """E09: Flip left power rocker switch ON (push -Y!), drop thick toast into toaster slot, press lever until DONE."""
    if task.is_trap:
        flip_rocker(mw, "left", (-0.24, 0.44, TABLE_Z), dir_y=-1.0)
        park_arm(mw, "left")
    pt = body_pos(task.objects["toast"])
    q_t = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    pick_and_place(
        mw, "right",
        (pt[0], pt[1], TABLE_Z + 0.050),
        (task.slot_xy[0], task.slot_xy[1], TABLE_Z + 0.165),
        lift_z=TABLE_Z + 0.26,
        src_quat=q_t,
        dst_quat=q_t,
    )
    press_button(mw, "right", (0.355, 0.44), hold_s=1.8, z_down=TABLE_Z + 0.072)
    mw.wait(0.6)


def oracle_e10(mw: MurphyWorld, task: MurphyTask):
    """E10: Remove blocking cardboard carton from optical light curtain, then press green START button."""
    if task.is_trap:
        pb = body_pos(task.objects["blocker"])
        pick_and_place(mw, "right", (pb[0], pb[1], TABLE_Z + 0.072), (0.32, 0.20, TABLE_Z + 0.055), lift_z=TABLE_Z + 0.24)
    press_button(mw, "left", (0.0, 0.24), hold_s=0.45, z_down=TABLE_Z + 0.025)
    mw.wait(2.8)


def oracle_e11(mw: MurphyWorld, task: MurphyTask):
    """E11: Push inward on handleless PushToOpenLatch drawer -> springs open -> pick Calculator -> GreenMat."""
    if task.is_trap:
        open_push_to_open_drawer(mw, "left", task.latch)
        park_arm(mw, "left")
    pc = body_pos(task.objects["calc"])
    pick_and_place(mw, "right", (pc[0], pc[1], TABLE_Z + 0.048), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.045))
    mw.wait(1.0)


def oracle_e12(mw: MurphyWorld, task: MurphyTask):
    """E12: Flip ElectromagneticChuck red rocker switch OFF (dir_y=+1.0) -> lift released FactoryNut effortlessly -> GreenMat."""
    if task.is_trap:
        flip_rocker(mw, "left", (-0.42, 0.36, TABLE_Z), dir_y=+1.0)
        park_arm(mw, "left")
        mw.wait(0.25)
    pn = body_pos(task.objects["nut"])
    handover_pick_place(mw, (pn[0], pn[1], TABLE_Z + 0.044), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.048), mid_xy=(0.04, 0.34))
    mw.wait(1.0)


def oracle_e13(mw: MurphyWorld, task: MurphyTask):
    """E13: Grasp EccentricBox off-center at its heavy -X end (-0.085 m -> zero tipping torque!) and lift smoothly onto elevated 10.5 cm TargetPlatform."""
    p = body_pos(task.objects["bar"])
    q_l90 = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
    q_r90 = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    off = -0.082 if task.is_trap else 0.0
    # Left lifts heavy -X end cleanly to central handover (+0.08, 0.38), then Right grasps heavy -X end onto elevated TargetPlatform!
    pick_and_place(
        mw, "left",
        (float(p[0]) + off, float(p[1]), TABLE_Z + 0.032),
        (+0.08 + off, 0.38, TABLE_Z + 0.036),
        lift_z=TABLE_Z + 0.24, src_quat=q_l90, dst_quat=q_l90, sec=0.70,
    )
    park_arm(mw, "left")
    p2 = body_pos(task.objects["bar"])
    pick_and_place(
        mw, "right",
        (float(p2[0]) + off, float(p2[1]), TABLE_Z + 0.032),
        (task.dst_xy[0] + off, task.dst_xy[1], TABLE_Z + task.plat_h + 0.038),
        lift_z=TABLE_Z + 0.26, src_quat=q_r90, dst_quat=q_r90, sec=0.75,
    )
    park_arm(mw, "right")
    mw.wait(1.2)


def oracle_e14(mw: MurphyWorld, task: MurphyTask):
    """E14: Place empty CeramicBowl on TareSpringScale -> press cyan TARE button -> drop both SilverBalls into bowl -> hands off 1.8 s!"""
    pb = body_pos(task.objects["bowl"])
    # Grasp CeramicBowl by its -X rim wall (width 1.0 cm) and place centered on TareScale (0.0, 0.50)
    pick_and_place(
        mw, "left",
        (float(pb[0]) - 0.055, float(pb[1]), TABLE_Z + 0.030),
        (task.scale_xy[0] - 0.055, task.scale_xy[1], TABLE_Z + 0.118),
        lift_z=TABLE_Z + 0.24,
        grip_open=0.055,
    )
    park_arm(mw, "left")
    mw.wait(0.45)
    # Press TARE button at (+0.20, 0.44)
    press_button(mw, "right", (+0.20, 0.44), hold_s=0.40, z_down=TABLE_Z + 0.022)
    mw.wait(0.30)
    # Drop both silver balls gently into the bowl on scale
    pb_now = body_pos(task.objects["bowl"])
    for k in ("ball1", "ball2"):
        pball = body_pos(task.objects[k])
        pick_and_place(
            mw, "right",
            (float(pball[0]), float(pball[1]), TABLE_Z + 0.024),
            (float(pb_now[0]), float(pb_now[1]), TABLE_Z + 0.165),
            lift_z=TABLE_Z + 0.24,
            grip_open=0.068,
            sec=0.60,
        )
    park_arm(mw, "right")
    mw.wait(2.0)


def oracle_e15(mw: MurphyWorld, task: MurphyTask):
    """E15: 2-Step Sequential Klotski! (1) Grasp-slide YellowBlocker LEFT into upper-left alcove -> (2) Grasp-slide BlueBlocker UP -> (3) Slide RedCameraCrate straight RIGHT through 8.2x10 cm Exit Chute!"""
    q_l = down_quat(mw, "left")
    q_l90 = rot_down_quat(q_l, rz_deg=90.0)
    yg = task.y_gate
    if not task.is_trap:
        pc0 = body_pos(task.objects["target"])
        q_r90 = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
        pick_and_place(mw, "left", (float(pc0[0]), float(pc0[1]), TABLE_Z + 0.048), (+0.06, 0.34, TABLE_Z + 0.048), lift_z=TABLE_Z + 0.24, src_quat=q_l90, dst_quat=q_l90, sec=0.70)
        park_arm(mw, "left")
        pc2 = body_pos(task.objects["target"])
        pick_and_place(mw, "right", (float(pc2[0]), float(pc2[1]), TABLE_Z + 0.048), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.048), lift_z=TABLE_Z + 0.24, src_quat=q_r90, dst_quat=q_r90, sec=0.75)
        park_arm(mw, "right")
        mw.wait(1.0)
        return
    zg = TABLE_Z + 0.060
    zk = TABLE_Z + 0.080
    # 1. Grasp YellowBlocker by its unobstructed 3.8x3.8 cm TopKnob & slide LEFT into upper-left (-0.335, 0.545)
    py = body_pos(task.objects["yel_blk"])
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (float(py[0]), float(py[1]), TABLE_Z + 0.22), q_l, 0.45)
    move_one(mw, "left", (float(py[0]), float(py[1]), zk), q_l, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.335, 0.545, zk), q_l, 1.15)
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (-0.335, 0.545, TABLE_Z + 0.22), q_l, 0.40)
    # 2. Grasp BlueBlocker by its TopKnob & slide UP into upper-right (-0.105, 0.515)
    pb = body_pos(task.objects["blocker"])
    move_one(mw, "left", (float(pb[0]), float(pb[1]), TABLE_Z + 0.22), q_l, 0.45)
    move_one(mw, "left", (float(pb[0]), float(pb[1]), zk), q_l, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.105, 0.515, zk), q_l, 1.05)
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (-0.105, 0.515, TABLE_Z + 0.22), q_l, 0.40)
    # 3. Grasp RedCameraCrate at zg (clears ChuteRoof!), slide to (-0.105, yg), then grip tail & push ONLY to x=-0.055 (LEFT of ChuteRoof x=-0.02!)
    pc0 = body_pos(task.objects["target"])
    grip(mw, "left", 0.080, 0.20)
    move_one(mw, "left", (float(pc0[0]), float(pc0[1]), TABLE_Z + 0.22), q_l90, 0.45)
    move_one(mw, "left", (float(pc0[0]), float(pc0[1]), zg), q_l90, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.105, yg, zg), q_l90, 0.90)
    grip(mw, "left", 0.080, 0.20)
    move_one(mw, "left", (-0.105, yg, TABLE_Z + 0.22), q_l90, 0.40)
    pc1 = body_pos(task.objects["target"])
    move_one(mw, "left", (float(pc1[0]) - 0.072, float(pc1[1]), TABLE_Z + 0.22), q_l90, 0.45)
    move_one(mw, "left", (float(pc1[0]) - 0.072, float(pc1[1]), zg), q_l90, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.055, yg, zg), q_l90, 0.95)
    grip(mw, "left", 0.080, 0.20)
    move_one(mw, "left", (-0.055, yg, TABLE_Z + 0.22), q_l90, 0.40)
    park_arm(mw, "left")
    # 4. Right pulls protruding nose OUTSIDE ChuteRoof (+0.03), then center-grasps onto GreenShipMat (+0.30, yg)
    pc2 = body_pos(task.objects["target"])
    q_rx = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    grip(mw, "right", 0.080, 0.20)
    gx_n = max(float(pc2[0]) + 0.062, 0.072)
    move_one(mw, "right", (gx_n, float(pc2[1]), TABLE_Z + 0.20), q_rx, 0.45)
    move_one(mw, "right", (gx_n, float(pc2[1]), TABLE_Z + 0.056), q_rx, 0.45)
    grip(mw, "right", 0.0, 0.42)
    move_one(mw, "right", (+0.22, yg, TABLE_Z + 0.056), q_rx, 0.95)
    grip(mw, "right", 0.080, 0.20)
    move_one(mw, "right", (+0.22, yg, TABLE_Z + 0.20), q_rx, 0.35)
    pc3 = body_pos(task.objects["target"])
    if pc3[0] < task.dst_xy[0] - 0.04:
        move_one(mw, "right", (float(pc3[0]), float(pc3[1]), TABLE_Z + 0.20), q_rx, 0.35)
        move_one(mw, "right", (float(pc3[0]), float(pc3[1]), TABLE_Z + 0.056), q_rx, 0.40)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.056), q_rx, 0.95)
        grip(mw, "right", 0.080, 0.20)
        move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.22), q_rx, 0.35)
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_e16(mw: MurphyWorld, task: MurphyTask):
    """E16: Slide DovetailSlideBox lid horizontally LEFT -0.17 m -> pick Watch -> BlueMat."""
    if task.is_trap:
        pl = body_pos(task.objects["lid"])
        q_l = down_quat(mw, "left")
        grip(mw, "left", 0.080, 0.20)
        move_one(mw, "left", (float(pl[0]), float(pl[1]), TABLE_Z + 0.20), q_l, sec=0.45)
        move_one(mw, "left", (float(pl[0]), float(pl[1]), float(pl[2]) + 0.020), q_l, sec=0.45)
        grip(mw, "left", 0.0, 0.38)
        move_one(mw, "left", (float(pl[0]) - 0.165, float(pl[1]), float(pl[2]) + 0.020), q_l, sec=0.85)
        grip(mw, "left", 0.080, 0.22)
        move_one(mw, "left", (float(pl[0]) - 0.165, float(pl[1]), TABLE_Z + 0.22), q_l, sec=0.40)
        park_arm(mw, "left")
    pw = body_pos(task.objects["watch"])
    pick_and_place(mw, "right", (float(pw[0]), float(pw[1]), TABLE_Z + 0.036), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.042), grip_open=0.068)
    mw.wait(1.0)


def oracle_e17(mw: MurphyWorld, task: MurphyTask):
    """E17: Spin RotatableCarousel ~160 deg by sweeping pegs -> Donut rotates to front-right exit -> pick to CeramicPlate!"""
    if task.is_trap:
        spin_carousel(mw, "right", task.carousel, target_deg=155.0)
    pd = body_pos(task.objects["donut"])
    pick_and_place(mw, "right", (float(pd[0]), float(pd[1]), TABLE_Z + 0.044), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.045), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_e18(mw: MurphyWorld, task: MurphyTask):
    """E18: Grasp BarMagnet -> glide smoothly across transparent TOP glass roof (-0.26 -> +0.08, y=0.51) to pull SilverKey out open right exit -> place in GreenTray!"""
    if task.is_trap:
        pm = body_pos(task.objects["magnet"])
        q_l = down_quat(mw, "left")
        grip(mw, "left", 0.080, 0.20)
        move_one(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.22), q_l, sec=0.45)
        move_one(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.082), q_l, sec=0.45)
        grip(mw, "left", 0.0, 0.40)
        # Lift cleanly above glass roof (z_roof=TABLE_Z+0.072 -> magnet center TABLE_Z+0.108 -> hand z=TABLE_Z+0.164!)
        z_glide = TABLE_Z + 0.164
        move_one(mw, "left", (float(pm[0]), float(pm[1]), z_glide + 0.03), q_l, sec=0.45)
        move_one(mw, "left", (-0.26, 0.51, z_glide), q_l, sec=0.60)
        mw.wait(0.25)
        # Glide steadily across top glass roof straight out open right exit to x=+0.05 (100% IK-reachable for Left arm lift!)
        move_one(mw, "left", (+0.05, 0.51, z_glide), q_l, sec=1.45)
        # Lift cleanly to IK-reachable z=TABLE_Z+0.255 (magnet center +0.199 -> dz=0.176 > max_dist 0.135 -> ZERO pull!) BEFORE moving away!
        move_one(mw, "left", (+0.05, 0.51, TABLE_Z + 0.255), q_l, sec=0.55)
        move_one(mw, "left", (-0.28, 0.26, TABLE_Z + 0.255), q_l, sec=0.65)
        move_one(mw, "left", (-0.28, 0.26, TABLE_Z + 0.084), q_l, sec=0.45)
        grip(mw, "left", 0.080, 0.25)
        move_one(mw, "left", (-0.28, 0.26, TABLE_Z + 0.22), q_l, sec=0.40)
        park_arm(mw, "left")
    pk = body_pos(task.objects["key"])
    pick_and_place(mw, "right", (float(pk[0]), float(pk[1]), TABLE_Z + 0.026), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.048))
    mw.wait(1.0)


def oracle_e19(mw: MurphyWorld, task: MurphyTask):
    """E19: Insert unplugged orange FuseModule into left FuseDock -> press green StartBtn -> DONE."""
    if task.is_trap:
        pf = body_pos(task.objects["fuse"])
        pick_and_place(mw, "left", (pf[0], pf[1], TABLE_Z + 0.030), (task.fuse_xy[0], task.fuse_xy[1], TABLE_Z + 0.048), lift_z=TABLE_Z + 0.20)
        park_arm(mw, "left")
    press_button(mw, "right", (+0.06, 0.32), hold_s=0.45, z_down=TABLE_Z + 0.022)
    mw.wait(0.6)


def oracle_e20(mw: MurphyWorld, task: MurphyTask):
    """E20: First place heavy rubber BumperStop across ice ramp at (+0.29, 0.46) -> then push 6.5 kg HeavyPuck onto ramp so it stops dead inside GreenZone!"""
    if task.is_trap:
        ps = body_pos(task.objects["stopper"])
        pick_and_place(mw, "right", (ps[0], ps[1], TABLE_Z + 0.036), (+0.29, 0.46, TABLE_Z + 0.068), lift_z=TABLE_Z + 0.22)
        park_arm(mw, "right")
    pp = body_pos(task.objects["puck"])
    # Push HeavyPuck just over ramp crest (+0.065), retract -4 cm BEFORE lifting so hand NEVER sweeps puck back left!
    q_l = down_quat(mw, "left")
    grip(mw, "left", 0.0, 0.20)
    move_one(mw, "left", (float(pp[0]) - 0.072, float(pp[1]), TABLE_Z + 0.22), q_l, sec=0.45)
    move_one(mw, "left", (float(pp[0]) - 0.072, float(pp[1]), TABLE_Z + 0.084), q_l, sec=0.45)
    move_one(mw, "left", (+0.065, 0.46, TABLE_Z + 0.084), q_l, sec=1.25)
    move_one(mw, "left", (+0.020, 0.46, TABLE_Z + 0.084), q_l, sec=0.30)
    move_one(mw, "left", (+0.020, 0.46, TABLE_Z + 0.24), q_l, sec=0.50)
    park_arm(mw, "left")
    mw.wait(2.4)


def oracle_e21(mw: MurphyWorld, task: MurphyTask):
    """E21: Remove brass StopBlock behind already-aligned BlueSlider -> slide RedSlider smoothly from -0.12 to +0.12 (Blue detours +4 cm & returns to its original mark!)."""
    if task.is_trap:
        ps = body_pos(task.objects["stop_block"])
        pick_and_place(mw, "right", (float(ps[0]), float(ps[1]), TABLE_Z + 0.066), (+0.32, 0.48, TABLE_Z + 0.052), lift_z=TABLE_Z + 0.24)
        park_arm(mw, "right")
    q_l = down_quat(mw, "left")
    pr = body_pos(task.objects["red_slider"])
    grip(mw, "left", 0.080, 0.20)
    move_one(mw, "left", (float(pr[0]), float(pr[1]), TABLE_Z + 0.22), q_l, sec=0.50)
    move_one(mw, "left", (float(pr[0]), float(pr[1]), TABLE_Z + 0.084), q_l, sec=0.45)
    grip(mw, "left", 0.020, 0.35)
    # Smoothly slide RedSlider across center (x=0 -> Blue peaks at +40 mm) to right green goal mark (+0.120)!
    move_one(mw, "left", (0.000, float(pr[1]), TABLE_Z + 0.084), q_l, sec=0.85)
    move_one(mw, "left", (+0.120, float(pr[1]), TABLE_Z + 0.084), q_l, sec=0.85)
    grip(mw, "left", 0.080, 0.25)
    move_one(mw, "left", (+0.120, float(pr[1]), TABLE_Z + 0.24), q_l, sec=0.45)
    park_arm(mw, "left")
    mw.wait(1.2)


def oracle_e22(mw: MurphyWorld, task: MurphyTask):
    oracle_wrench_family(mw, task)


def oracle_e23(mw: MurphyWorld, task: MurphyTask):
    oracle_vjig_family(mw, task)


def oracle_e24(mw: MurphyWorld, task: MurphyTask):
    oracle_smaze_family(mw, task)


def oracle_e25(mw: MurphyWorld, task: MurphyTask):
    oracle_yielding_bridge_family(mw, task)


def oracle_e26(mw: MurphyWorld, task: MurphyTask):
    oracle_elevating_beam_family(mw, task)


EASY_ORACLES = {
    "E01": oracle_e01,
    "E02": oracle_e02,
    "E03": oracle_e03,
    "E04": oracle_e04,
    "E05": oracle_e05,
    "E06": oracle_e06,
    "E07": oracle_e07,
    "E08": oracle_e08,
    "E09": oracle_e09,
    "E10": oracle_e10,
    "E11": oracle_e11,
    "E12": oracle_e12,
    "E13": oracle_e13,
    "E14": oracle_e14,
    "E15": oracle_e15,
    "E16": oracle_e16,
    "E17": oracle_e17,
    "E18": oracle_e18,
    "E19": oracle_e19,
    "E20": oracle_e20,
    "E21": oracle_e21,
    "E22": oracle_e22,
    "E23": oracle_e23,
    "E24": oracle_e24,
    "E25": oracle_e25,
    "E26": oracle_e26,
}
