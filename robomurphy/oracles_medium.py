"""14-DoF continuous-control demonstration oracles for all 25 Medium tasks (M01-M25)."""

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
    swing_door_arc,
)
from robomurphy.sim.robot import TABLE_Z
from robomurphy.tasks.base import MurphyTask, body_pos, body_rot
from robomurphy.world import MurphyWorld


def oracle_m01(mw: MurphyWorld, task: MurphyTask):
    """M01: Pull sliding tray halfway, remove tall thermos blocking overhead beam, pull tray full, pick red can -> coaster."""
    dq_l = down_quat(mw, "left")
    grip(mw, "left", 0.08, 0.2)
    hy = body_pos(task.objects["tray"])[1] - 0.262
    move_one(mw, "left", (0.0, hy, TABLE_Z + 0.16), dq_l, 0.5)
    move_one(mw, "left", (0.0, hy, TABLE_Z + 0.042), dq_l, 0.45)
    grip(mw, "left", 0.0, 0.35)
    move_one(mw, "left", (0.0, hy - 0.12, TABLE_Z + 0.042), dq_l, 0.65)
    grip(mw, "left", 0.08, 0.25)
    move_one(mw, "left", (0.0, hy - 0.12, TABLE_Z + 0.24), dq_l, 0.45)
    park_arm(mw, "left")

    if task.is_trap:
        pb = body_pos(task.objects["bottle"])
        # Grasp TallBottle cleanly by its 3.4 cm top CapKnob (z=TABLE_Z+0.245, ABOVE OverheadBeam 0.215!) & lift straight up out of 6.5 cm cradle!
        q_l = down_quat(mw, "left")
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (float(pb[0]), 0.42, TABLE_Z + 0.34), q_l, sec=0.50)
        move_one(mw, "left", (float(pb[0]), float(pb[1]), TABLE_Z + 0.34), q_l, sec=0.50)
        move_one(mw, "left", (float(pb[0]), float(pb[1]), TABLE_Z + 0.242), q_l, sec=0.50)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(pb[0]), float(pb[1]), TABLE_Z + 0.34), q_l, sec=0.65)
        move_one(mw, "left", (-0.34, 0.46, TABLE_Z + 0.34), q_l, sec=0.65)
        move_one(mw, "left", (-0.34, 0.46, TABLE_Z + 0.245), q_l, sec=0.50)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (-0.34, 0.46, TABLE_Z + 0.34), q_l, sec=0.45)
        park_arm(mw, "left")

    hy2 = body_pos(task.objects["tray"])[1] - 0.262
    grip(mw, "left", 0.08, 0.2)
    move_one(mw, "left", (0.0, hy2, TABLE_Z + 0.16), dq_l, 0.5)
    move_one(mw, "left", (0.0, hy2, TABLE_Z + 0.042), dq_l, 0.45)
    grip(mw, "left", 0.0, 0.35)
    move_one(mw, "left", (0.0, hy2 - 0.25, TABLE_Z + 0.042), dq_l, 1.15)
    grip(mw, "left", 0.08, 0.25)
    park_arm(mw, "left")

    mw.wait(0.75)
    pc = body_pos(task.objects["can"])
    # RedCan stays upright on tray; grasp dead-center (pc[2]+0.005) & hand off cleanly OUTSIDE SlidingTray at (+0.18, 0.24) (or direct Right pick if x >= -0.02)!
    gz = float(pc[2]) + 0.005
    if not task.is_trap:
        # Normal: OverheadBeam at y=0.47 sits right behind RedCan (y=0.456); first pull tray side rail another -0.08 m so RedCan sits wide open at y=0.38!
        pt_n = body_pos(task.objects["tray"])
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (-0.103, float(pt_n[1]) + 0.12, TABLE_Z + 0.16), dq_l, 0.45)
        move_one(mw, "left", (-0.103, float(pt_n[1]) + 0.12, TABLE_Z + 0.056), dq_l, 0.45)
        grip(mw, "left", 0.0, 0.40)
        move_one(mw, "left", (-0.103, float(pt_n[1]) + 0.02, TABLE_Z + 0.056), dq_l, 0.70)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (-0.103, float(pt_n[1]) + 0.02, TABLE_Z + 0.20), dq_l, 0.45)
        park_arm(mw, "left")
        mw.wait(0.30)
        pc = body_pos(task.objects["can"])
        gz = float(pc[2]) + 0.005
        pick_and_place(mw, "right", (float(pc[0]), float(pc[1]), gz), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.052), lift_z=TABLE_Z + 0.22, sec=0.65)
        park_arm(mw, "right")
        mw.wait(1.8)
        return
    if pc[0] < -0.02:
        handover_pick_place(mw, (float(pc[0]), float(pc[1]), gz), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.052), mid_xy=(+0.18, 0.24), lift_z=TABLE_Z + 0.24)
    else:
        pick_and_place(mw, "right", (float(pc[0]), float(pc[1]), gz), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.052), lift_z=TABLE_Z + 0.24, sec=0.55)
    park_arm(mw, "right")
    mw.wait(1.8)


def oracle_m02(mw: MurphyWorld, task: MurphyTask):
    """M02: Right clears blocker, left pushes/carries BluePart straight through the pass-through window (ry=-32 deg keeps forearm clear of DivTop!) to x=+0.075 -> right places in YellowBin!"""
    if task.is_trap:
        pb = body_pos(task.objects["blocker"])
        push_linear(mw, "right", (pb[0], pb[1] - 0.10), (pb[0] + 0.06, 0.62), TABLE_Z + 0.055, lift_z=TABLE_Z + 0.20, sec=0.95)
        park_arm(mw, "right")
    pt = body_pos(task.objects["target"])
    q_l = down_quat(mw, "left")
    q_reach_x = rot_down_quat(rot_down_quat(q_l, rz_deg=90.0), ry_deg=-34.0)
    grip(mw, "left", 0.08, 0.20)
    move_one(mw, "left", (pt[0], pt[1], TABLE_Z + 0.12), q_l, sec=0.45)
    move_one(mw, "left", (pt[0], pt[1], TABLE_Z + 0.036), q_l, sec=0.45)
    grip(mw, "left", 0.0, 0.38)
    # Gentle -34 deg tilt toward +X keeps forearm left of DivTop while carrying BluePart cleanly through window to x=+0.075!
    move_one(mw, "left", (-0.16, 0.37, TABLE_Z + 0.042), q_reach_x, sec=0.55)
    move_one(mw, "left", (+0.075, 0.37, TABLE_Z + 0.040), q_reach_x, sec=0.85)
    grip(mw, "left", 0.08, 0.25)
    move_one(mw, "left", (-0.18, 0.37, TABLE_Z + 0.055), q_reach_x, sec=0.55)
    move_one(mw, "left", (-0.24, 0.37, TABLE_Z + 0.20), q_l, sec=0.45)
    park_arm(mw, "left")
    pt2 = body_pos(task.objects["target"])
    # Right tilts +42 deg toward -X to reach deep INTO window and clamp BluePart cleanly -> pull out to YellowBin!
    q_r = down_quat(mw, "right")
    q_r_reach = rot_down_quat(rot_down_quat(q_r, rz_deg=90.0), ry_deg=+42.0)
    grip(mw, "right", 0.08, 0.20)
    move_one(mw, "right", (+0.16, float(pt2[1]), TABLE_Z + 0.065), q_r_reach, sec=0.50)
    move_one(mw, "right", (float(pt2[0]) - 0.015, float(pt2[1]), TABLE_Z + 0.038), q_r_reach, sec=0.55)
    grip(mw, "right", 0.0, 0.42)
    move_one(mw, "right", (+0.22, float(pt2[1]), TABLE_Z + 0.075), q_r_reach, sec=0.65)
    move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.16), q_r, sec=0.60)
    move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.055), q_r, sec=0.45)
    grip(mw, "right", 0.08, 0.25)
    move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.20), q_r, sec=0.40)
    mw.wait(1.0)


def oracle_m03(mw: MurphyWorld, task: MurphyTask):
    """M03: Nudge IronWeight gently to y=0.30, grasp with rz=90 -> place at (-0.118, 0.44) (exact 0 deg balance!) -> right places BlueSpecimen at (+0.145, 0.44) -> holds 3.4 s!"""
    pw0 = body_pos(task.objects["iron_weight"])
    pt = body_pos(task.objects["target"])
    if task.is_trap:
        push_linear(mw, "left", (pw0[0], pw0[1] - 0.065), (pw0[0], 0.30), TABLE_Z + 0.032, lift_z=TABLE_Z + 0.16, sec=0.60)
        pw = body_pos(task.objects["iron_weight"])
        q_l90 = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
        pick_and_place(mw, "left", (pw[0], pw[1], TABLE_Z + 0.038), (-0.118, 0.44, TABLE_Z + 0.112), lift_z=TABLE_Z + 0.22, src_quat=q_l90, dst_quat=q_l90, sec=0.65)
        park_arm(mw, "left")
    pick_and_place(mw, "right", (pt[0], pt[1], TABLE_Z + 0.042), (+0.145, 0.44, TABLE_Z + 0.145), lift_z=TABLE_Z + 0.24, sec=0.70)
    park_arm(mw, "right")
    mw.wait(3.4)


def oracle_m04(mw: MurphyWorld, task: MurphyTask):
    """M04: Stage 2.0 kg 22 cm WideTray at (+0.34, 0.20) -> L swings 0.44 m full-height door -102 deg, R props dumbbell at (-0.11, 0.29) -> BOTH arms lift onto elevated CabPedestal (+4.4 cm/side clearance!)"""
    cx, cy = task.cab_center
    hx, hy = cx - 0.220, cy - 0.142
    ear_off = 0.128
    pt0 = body_pos(task.objects["tray"])
    q_l, q_r = down_quat(mw, "left"), down_quat(mw, "right")
    mw.set_grippers(left_width_m=0.08, right_width_m=0.08, seconds=0.22)
    move_both(mw, (pt0[0] - ear_off, pt0[1], TABLE_Z + 0.18), (pt0[0] + ear_off, pt0[1], TABLE_Z + 0.18), q_l, q_r, sec=0.55)
    move_both(mw, (pt0[0] - ear_off, pt0[1], TABLE_Z + 0.048), (pt0[0] + ear_off, pt0[1], TABLE_Z + 0.048), q_l, q_r, sec=0.45)
    mw.set_grippers(left_width_m=0.0, right_width_m=0.0, seconds=0.45)
    move_both(mw, (pt0[0] - ear_off, pt0[1], TABLE_Z + 0.140), (pt0[0] + ear_off, pt0[1], TABLE_Z + 0.140), q_l, q_r, sec=0.55)
    stage_x = +0.34
    move_both(mw, (stage_x - ear_off, 0.20, TABLE_Z + 0.140), (stage_x + ear_off, 0.20, TABLE_Z + 0.140), q_l, q_r, sec=0.70)
    move_both(mw, (stage_x - ear_off, 0.20, TABLE_Z + 0.048), (stage_x + ear_off, 0.20, TABLE_Z + 0.048), q_l, q_r, sec=0.45)
    mw.set_grippers(left_width_m=0.08, right_width_m=0.08, seconds=0.30)
    move_both(mw, (stage_x - ear_off, 0.20, TABLE_Z + 0.24), (stage_x + ear_off, 0.20, TABLE_Z + 0.24), q_l, q_r, sec=0.55)
    park_arm(mw, "right")
    park_arm(mw, "left")

    # 2. Left swings 0.44 m full-height door smoothly to -102 deg (Trap-proven 21 mm IK sweet spot; damping=0.35 in Normal holds rock-steady!)
    open_ang = -102.0
    swing_door_arc(mw, "left", (hx, hy), (+0.22, -0.064), 0.0, open_ang, TABLE_Z + 0.096, steps=12, grip_handle=True, release_at_end=False, pitch_deg=24.0, approach_top=True)
    if task.is_trap:
        pd = body_pos(task.objects["dumbbell"])
        pick_and_place(mw, "right", (float(pd[0]), float(pd[1]), TABLE_Z + 0.104), (-0.11, 0.29, TABLE_Z + 0.108), lift_z=TABLE_Z + 0.26, sec=0.75)
        park_arm(mw, "right")
    else:
        mw.wait(0.25)
    grip(mw, "left", 0.08, 0.28)
    # Step off handle -> park (resets Left 7-DOF elbow posture!) -> in Normal push door fully open to -125 deg (clear of Left shoulder!) -> arc OVER open door top!
    q_end = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=24.0, yaw_deg=open_ang)
    move_one(mw, "left", (-0.34, 0.24, TABLE_Z + 0.18), q_end, sec=0.45)
    park_arm(mw, "left")
    if not task.is_trap:
        # Right (from +X side, zero conflict with Left!) gently swings un-sprung door all the way to -125 deg stop (x=-0.45, clear of Left shoulder!)
        push_linear(mw, "right", (-0.10, 0.24), (-0.30, 0.32), TABLE_Z + 0.16, lift_z=TABLE_Z + 0.30, sec=0.85)
        park_arm(mw, "right")
    move_one(mw, "left", (-0.34, 0.22, TABLE_Z + 0.54), q_l, sec=0.50)
    move_one(mw, "left", (-0.02, 0.22, TABLE_Z + 0.54), q_l, sec=0.55)
    move_one(mw, "left", (+0.18, 0.20, TABLE_Z + 0.34), q_l, sec=0.50)
    mw.wait(0.85)

    # 3. TRUE BIMANUAL LIFT of 2.0 kg WideTray onto elevated 4.5 cm CabPedestal (carry +0.195 clears BOTH CabPedestal & CabTop by +5 cm!)
    pt2 = body_pos(task.objects["tray"])
    ax_t = body_rot(task.objects["tray"])[:, 0]
    if ax_t[0] < 0:
        ax_t = -ax_t
    ear_l = pt2 - ear_off * ax_t
    ear_r = pt2 + ear_off * ax_t
    mw.set_grippers(left_width_m=0.08, right_width_m=0.08, seconds=0.22)
    move_both(mw, (float(ear_l[0]), float(ear_l[1]), TABLE_Z + 0.20), (float(ear_r[0]), float(ear_r[1]), TABLE_Z + 0.20), q_l, q_r, sec=0.60)
    move_both(mw, (float(ear_l[0]), float(ear_l[1]), TABLE_Z + 0.048), (float(ear_r[0]), float(ear_r[1]), TABLE_Z + 0.048), q_l, q_r, sec=0.50)
    mw.set_grippers(left_width_m=0.0, right_width_m=0.0, seconds=0.45)
    move_both(mw, (float(ear_l[0]), float(ear_l[1]), TABLE_Z + 0.195), (float(ear_r[0]), float(ear_r[1]), TABLE_Z + 0.195), q_l, q_r, sec=0.75)
    move_both(mw, (cx - ear_off, 0.40, TABLE_Z + 0.195), (cx + ear_off, 0.40, TABLE_Z + 0.195), q_l, q_r, sec=0.80)
    move_both(mw, (cx - ear_off, cy - 0.03, TABLE_Z + 0.195), (cx + ear_off, cy - 0.03, TABLE_Z + 0.195), q_l, q_r, sec=1.10)
    move_both(mw, (cx - ear_off, cy - 0.03, TABLE_Z + 0.110), (cx + ear_off, cy - 0.03, TABLE_Z + 0.110), q_l, q_r, sec=0.55)
    mw.set_grippers(left_width_m=0.08, right_width_m=0.08, seconds=0.30)
    move_both(mw, (cx - 0.14, 0.34, TABLE_Z + 0.18), (cx + 0.18, 0.34, TABLE_Z + 0.18), q_l, q_r, sec=0.65)
    park_arm(mw, "left")
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_m05(mw: MurphyWorld, task: MurphyTask):
    """M05: Remove tall oil can, push upper drawer shut & retract BACKWARDS (unlocked=True proven!), pull lower drawer at pitch 64 deg (clears UpperDrawer AND table!) -> pick blue part."""
    cx, cy = -0.04, 0.56
    if task.is_trap:
        po = body_pos(task.objects["oil_can"])
        pick_and_place(mw, "left", (po[0], po[1], TABLE_Z + 0.22), (-0.34, 0.36, TABLE_Z + 0.10), lift_z=TABLE_Z + 0.34)
        pu = body_pos(task.objects["upper"])
        q_l = down_quat(mw, "left")
        grip(mw, "left", 0.0, 0.20)
        move_one(mw, "left", (cx, pu[1] - 0.165, TABLE_Z + 0.28), q_l, sec=0.45)
        move_one(mw, "left", (cx, pu[1] - 0.165, TABLE_Z + 0.165), q_l, sec=0.45)
        move_one(mw, "left", (cx, cy - 0.138, TABLE_Z + 0.165), q_l, sec=0.75)
        move_one(mw, "left", (cx, 0.28, TABLE_Z + 0.165), q_l, sec=0.45)
        move_one(mw, "left", (cx, 0.28, TABLE_Z + 0.28), q_l, sec=0.40)
        park_arm(mw, "left")
        mw.wait(0.35)
    pl = body_pos(task.objects["lower"])
    # Protruding T-knob at -0.142 cleanly clears UpperDrawer/Handle -> jaws_axis='X' pitch=72 deg pulls straight open!
    pull_front_handle(
        mw, "left",
        (cx, pl[1] - 0.140, float(pl[2])),
        (0.0, -0.180, 0.0),
        jaws_axis="X",
        pitch_deg=72.0,
        approach_dy=-0.09,
        release_at_end=True,
        sec=1.35,
        open_w=0.078,
    )
    move_one(mw, "left", (-0.28, 0.24, TABLE_Z + 0.24), down_quat(mw, "left"), sec=0.55)
    park_arm(mw, "left")
    pp = body_pos(task.objects["part"])
    pick_and_place(mw, "right", (pp[0], pp[1], TABLE_Z + 0.058), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.042))
    mw.wait(1.0)


def oracle_m06(mw: MurphyWorld, task: MurphyTask):
    """M06: Left directly grasps 7.2 cm GlassJar body (<8 cm!), right grasps 3.4 cm WingBar & twists +75 deg CCW -> lifts lid -> left pours RedTeaBox out -> right places on BlueMat."""
    if task.is_trap:
        pl = body_pos(task.objects["lid"])
        wing_z = float(pl[2]) + 0.025
        q_r0 = down_quat(mw, "right")
        grip(mw, "right", 0.08, 0.20)
        move_one(mw, "right", (pl[0], pl[1], wing_z + 0.12), q_r0, sec=0.45)
        move_one(mw, "right", (pl[0], pl[1], wing_z), q_r0, sec=0.45)
        grip(mw, "right", 0.0, 0.40)

        # Left directly clamps the 7.2 cm GlassJar body (fits cleanly inside 8.0 cm parallel jaws!)
        pj2 = body_pos(task.objects["jar"])
        q_l_front = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=55.0)
        grip(mw, "left", 0.08, 0.22)
        move_one(mw, "left", (pj2[0], pj2[1] - 0.14, TABLE_Z + 0.12), q_l_front, sec=0.45)
        move_one(mw, "left", (pj2[0], pj2[1] - 0.12, TABLE_Z + 0.055), q_l_front, sec=0.45)
        move_one(mw, "left", (pj2[0], pj2[1] - 0.008, TABLE_Z + 0.055), q_l_front, sec=0.55)
        grip(mw, "left", 0.0, 0.42)

        # Multi-turn unscrew >= 360 deg: perform 3 smooth 140 deg CCW strokes (with regrip reset between strokes -> ~420 deg total!)
        for stroke in range(3):
            pl_cur = body_pos(task.objects["lid"])
            fx, fy = float(pl_cur[0]), float(pl_cur[1])
            wing_z = float(pl_cur[2]) + 0.025
            # Read current lid yaw so WingBar (thin along local X!) aligns with right gripper jaws
            Rl = body_rot(task.objects["lid"])
            lid_yaw = float(np.degrees(np.arctan2(Rl[1, 0], Rl[0, 0])))
            # Pick symmetric yaw in [-90, 90] (since WingBar is 180-deg symmetric!)
            while lid_yaw > 90.0:
                lid_yaw -= 180.0
            while lid_yaw < -90.0:
                lid_yaw += 180.0
            q_start = rot_down_quat(q_r0, rz_deg=lid_yaw)
            if stroke > 0:
                move_one(mw, "right", (fx, fy, wing_z + 0.09), q_start, sec=0.40)
                move_one(mw, "right", (fx, fy, wing_z), q_start, sec=0.35)
                grip(mw, "right", 0.0, 0.35)
            else:
                # Re-align initial grip if needed
                pass
            for step_d in (45.0, 90.0, 140.0):
                q_rk = rot_down_quat(q_r0, rz_deg=lid_yaw + step_d)
                move_one(mw, "right", (fx, fy, wing_z), q_rk, sec=0.45)
            mw.wait(0.15)
            if getattr(task, "bayonet_released", False):
                break
            grip(mw, "right", 0.08, 0.25)
            move_one(mw, "right", (fx, fy, wing_z + 0.09), rot_down_quat(q_r0, rz_deg=lid_yaw + 140.0), sec=0.35)
        mw.wait(0.20)
        q_rend = q_r0
        pl_end = body_pos(task.objects["lid"])
        move_one(mw, "right", (pl_end[0], pl_end[1], TABLE_Z + 0.28), q_rend, sec=0.45)
        move_one(mw, "right", (+0.26, 0.52, TABLE_Z + 0.24), q_rend, sec=0.55)
        move_one(mw, "right", (+0.26, 0.52, TABLE_Z + 0.06), q_rend, sec=0.45)
        grip(mw, "right", 0.08, 0.25)
        move_one(mw, "right", (+0.26, 0.52, TABLE_Z + 0.22), q_r0, sec=0.40)
        park_arm(mw, "right")
        # Left firmly grips 7.2 cm GlassJar (mu=0.85 walls) -> lift & roll +145 deg around world Y (true upside-down pour!) so 4.4 cm RedTeaBox drops cleanly!
        move_one(mw, "left", (+0.02, 0.34, TABLE_Z + 0.18), q_l_front, sec=0.50)
        q_pour_mid = rot_down_quat(q_l_front, ry_deg=+75.0)
        q_pour = rot_down_quat(q_l_front, ry_deg=+145.0)
        move_one(mw, "left", (+0.04, 0.34, TABLE_Z + 0.20), q_pour_mid, sec=0.55)
        move_one(mw, "left", (+0.04, 0.34, TABLE_Z + 0.20), q_pour, sec=0.65)
        move_one(mw, "left", (+0.04, 0.34, TABLE_Z + 0.15), q_pour, sec=0.35)
        move_one(mw, "left", (+0.04, 0.34, TABLE_Z + 0.21), q_pour, sec=0.35)
        mw.wait(0.55)
        move_one(mw, "left", (-0.30, 0.46, TABLE_Z + 0.20), q_pour_mid, sec=0.65)
        move_one(mw, "left", (-0.32, 0.46, TABLE_Z + 0.08), q_l_front, sec=0.55)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (-0.32, 0.46, TABLE_Z + 0.22), down_quat(mw, "left"), sec=0.40)
        park_arm(mw, "left")
    else:
        pl = body_pos(task.objects["lid"])
        q_r0 = down_quat(mw, "right")
        pick_and_place(mw, "right", (pl[0], pl[1], float(pl[2]) + 0.025), (+0.26, 0.52, TABLE_Z + 0.06), lift_z=TABLE_Z + 0.26, src_quat=q_r0)
        park_arm(mw, "right")
        pj3 = body_pos(task.objects["jar"])
        q_l_front = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=55.0)
        grip(mw, "left", 0.08, 0.22)
        move_one(mw, "left", (pj3[0], pj3[1] - 0.14, TABLE_Z + 0.12), q_l_front, sec=0.45)
        move_one(mw, "left", (pj3[0], pj3[1] - 0.12, TABLE_Z + 0.055), q_l_front, sec=0.45)
        move_one(mw, "left", (pj3[0], pj3[1] - 0.008, TABLE_Z + 0.055), q_l_front, sec=0.55)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (+0.02, 0.34, TABLE_Z + 0.18), q_l_front, sec=0.50)
        q_pour_mid = rot_down_quat(q_l_front, ry_deg=+75.0)
        q_pour = rot_down_quat(q_l_front, ry_deg=+145.0)
        move_one(mw, "left", (+0.04, 0.34, TABLE_Z + 0.20), q_pour_mid, sec=0.55)
        move_one(mw, "left", (+0.04, 0.34, TABLE_Z + 0.20), q_pour, sec=0.65)
        move_one(mw, "left", (+0.04, 0.34, TABLE_Z + 0.15), q_pour, sec=0.35)
        move_one(mw, "left", (+0.04, 0.34, TABLE_Z + 0.21), q_pour, sec=0.35)
        mw.wait(0.55)
        move_one(mw, "left", (-0.30, 0.46, TABLE_Z + 0.20), q_pour_mid, sec=0.65)
        move_one(mw, "left", (-0.32, 0.46, TABLE_Z + 0.08), q_l_front, sec=0.55)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (-0.32, 0.46, TABLE_Z + 0.22), down_quat(mw, "left"), sec=0.40)
        park_arm(mw, "left")
    mw.wait(0.35)
    pt_end = body_pos(task.objects["tea"])
    if pt_end[0] < +0.05:
        handover_pick_place(mw, (float(pt_end[0]), float(pt_end[1]), TABLE_Z + 0.028), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.040), mid_xy=(+0.08, 0.26), lift_z=TABLE_Z + 0.22)
    else:
        pick_and_place(mw, "right", (float(pt_end[0]), float(pt_end[1]), TABLE_Z + 0.028), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.040), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_m07(mw: MurphyWorld, task: MurphyTask):
    """M07: Grasp big magnet, glide up transparent tube outer wall to extract silver iron cube, carry straight over green tray & scrape off with left arm!"""
    dq_r = down_quat(mw, "right")
    if task.is_trap:
        pm = body_pos(task.objects["magnet"])
        tx, ty = task.tube_xy
        grip(mw, "right", 0.08, 0.2)
        move_one(mw, "right", (pm[0], pm[1], TABLE_Z + 0.18), dq_r, 0.45)
        move_one(mw, "right", (pm[0], pm[1], TABLE_Z + 0.072), dq_r, 0.45)
        grip(mw, "right", 0.0, 0.35)
        move_one(mw, "right", (pm[0], pm[1], TABLE_Z + 0.18), dq_r, 0.45)
        # Press against tube outer right wall & slowly drag iron up & OVER rim
        move_one(mw, "right", (tx + 0.105, ty, TABLE_Z + 0.18), dq_r, 0.50)
        move_one(mw, "right", (tx + 0.105, ty, TABLE_Z + 0.078), dq_r, 0.45)
        mw.wait(0.25)
        move_one(mw, "right", (tx + 0.105, ty, TABLE_Z + 0.265), dq_r, 1.35)
        move_one(mw, "right", (tx + 0.185, ty, TABLE_Z + 0.265), dq_r, 0.60)
        # Slowly carry magnet + attached iron directly OVER the green tray (+0.34, 0.28)!
        move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.240), dq_r, 0.85)
        move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.088), dq_r, 0.65)
        # Left arm holds iron inside tray while right yanks magnet straight UP & away!
        pi = body_pos(task.objects["iron"])
        grip(mw, "left", 0.0, 0.20)
        move_one(mw, "left", (pi[0] - 0.02, pi[1], TABLE_Z + 0.16), down_quat(mw, "left"), sec=0.45)
        move_one(mw, "left", (pi[0], pi[1], TABLE_Z + 0.044), down_quat(mw, "left"), sec=0.45)
        move_one(mw, "right", (+0.48, 0.56, TABLE_Z + 0.28), dq_r, 0.55)
        move_one(mw, "right", (+0.48, 0.56, TABLE_Z + 0.075), dq_r, 0.45)
        grip(mw, "right", 0.08, 0.25)
        park_arm(mw, "right")
        park_arm(mw, "left")
        pi2 = body_pos(task.objects["iron"])
        if abs(pi2[0] - task.dst_xy[0]) > 0.07 or abs(pi2[1] - task.dst_xy[1]) > 0.07:
            pick_and_place(mw, "right", (pi2[0], pi2[1], TABLE_Z + 0.014), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.055), lift_z=TABLE_Z + 0.20)
    else:
        pi = body_pos(task.objects["iron"])
        pick_and_place(mw, "right", (pi[0], pi[1], TABLE_Z + 0.025), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.055), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_m08(mw: MurphyWorld, task: MurphyTask):
    """M08: 3-STROKE INCHWORM (hand ALWAYS in y in [0.18, 0.27] -> ZERO singularity AND ZERO DomeFrontUpper collision!) along LEFT safe corridor x=-0.172 -> pivot-sweep rz=-34 deg -> 3-stroke inchworm along RIGHT safe corridor x=+0.100 -> rake straight -Y out!"""
    if task.is_trap:
        from robomurphy.oracle_helpers import TRACE_EVENTS
        pp = body_pos(task.objects["long_paddle"])
        q_l = down_quat(mw, "left")
        grip(mw, "left", 0.08, 0.20)
        # 1. LIVE body_rot SHAFT TRACKING (0.0 mm grip miss!) -> RIGHT corridor (+0.100) -> +34 deg CCW bats fob LEFT -> LEFT corridor (-0.185) +X hook rakes fob OUT!
        from robomurphy.tasks.base import body_rot

        def _shaft_pt(target_y=0.22):
            p = body_pos(task.objects["long_paddle"])
            ay = body_rot(task.objects["long_paddle"])[:, 1]
            if ay[1] < 0:
                ay = -ay
            s = float(np.clip((target_y - p[1]) / max(float(ay[1]), 0.35), -0.18, +0.17))
            pt_g = p + s * ay
            yaw_deg = float(np.degrees(np.arctan2(-ay[0], ay[1])))
            return float(pt_g[0]), float(pt_g[1]), yaw_deg

        # 1. OVER-THE-DOME FLYOVER WITH PLAIN q_l (b92 PROVEN yaw=-8.0 -> -2.3 deg!!):
        # Put shaft at x=-0.160 (hook [-0.160, -0.084]: 3.4 cm CLEAR of InternalPillar -0.050!) & push to hand_y=0.355 so pad_y reaches 0.480 (hook_y=0.690, 7 cm BEHIND fob 0.620!)
        gx0, gy0, y0 = _shaft_pt(0.30)
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (gx0, gy0, TABLE_Z + 0.14), rot_down_quat(q_l, rz_deg=y0), sec=0.45)
        move_one(mw, "left", (gx0, gy0, TABLE_Z + 0.022), rot_down_quat(q_l, rz_deg=y0), sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (gx0, gy0, TABLE_Z + 0.275), q_l, sec=0.70)
        move_one(mw, "left", (-0.160, 0.155, TABLE_Z + 0.275), q_l, sec=0.85)
        move_one(mw, "left", (-0.160, 0.155, TABLE_Z + 0.022), q_l, sec=0.65)
        move_one(mw, "left", (-0.160, 0.340, TABLE_Z + 0.024), q_l, sec=0.70)
        grip(mw, "left", 0.08, 0.20)
        _, _, yaw_al = _shaft_pt(0.24)
        TRACE_EVENTS.append(f"M08_ALIGN pad={np.round(body_pos(task.objects['long_paddle']),3).tolist()} yaw={yaw_al:.1f}")
        for _ in range(9):
            pp_lk = body_pos(task.objects["long_paddle"])
            if pp_lk[1] >= 0.475:
                break
            ty_lk = max(0.20, float(pp_lk[1]) - 0.17)
            gxl, gyl, yl = _shaft_pt(ty_lk)
            q_gl = rot_down_quat(q_l, rz_deg=yl)
            move_one(mw, "left", (gxl, gyl, TABLE_Z + 0.10), q_gl, sec=0.30)
            move_one(mw, "left", (gxl, gyl, TABLE_Z + 0.022), q_gl, sec=0.35)
            grip(mw, "left", 0.0, 0.42)
            move_one(mw, "left", (-0.160, 0.355, TABLE_Z + 0.024), q_l, sec=0.60)
            grip(mw, "left", 0.08, 0.20)
        _, _, yaw_pu = _shaft_pt(0.29)
        TRACE_EVENTS.append(f"M08_PUSH pad={np.round(body_pos(task.objects['long_paddle']),3).tolist()} yaw={yaw_pu:.1f}")
        # 2. b106-PROVEN BAT TO DomeRight (+0.181, 0.541) -> stop at (-0.29, 0.26) so L stays FIRMLY gripped on shaft (NEVER pulls off & NEVER rolls paddle 90 deg onto its side z=0.764!)
        gxs, gys, ys = _shaft_pt(0.32)
        move_one(mw, "left", (gxs, gys, TABLE_Z + 0.10), rot_down_quat(q_l, rz_deg=ys), sec=0.35)
        move_one(mw, "left", (gxs, gys, TABLE_Z + 0.022), rot_down_quat(q_l, rz_deg=ys), sec=0.35)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (-0.24, 0.355, TABLE_Z + 0.024), rot_down_quat(q_l, rz_deg=-30.0), sec=0.80)
        move_one(mw, "left", (-0.28, 0.29, TABLE_Z + 0.024), rot_down_quat(q_l, rz_deg=-30.0), sec=0.65)
        move_one(mw, "left", (-0.295, 0.265, TABLE_Z + 0.024), rot_down_quat(q_l, rz_deg=-26.0), sec=0.60)
        TRACE_EVENTS.append(f"M08_BAT pad={np.round(body_pos(task.objects['long_paddle']),3).tolist()} fob={np.round(body_pos(task.objects['fob']),3).tolist()}")
        # 3. Still firmly gripped at (-0.295, 0.265, rz=-26) -> un-yaw IN PLACE at y=0.27 (NEVER push +Y into DomeFrontUpper 0.375!)
        #    so hook swings CLEAR of InternalPillar (-0.050) -> pull straight -Y completely out of dome (pad_y <= 0.165) -> carry FLAT to (+0.070, 0.21, q_l)!
        move_one(mw, "left", (-0.240, 0.27, TABLE_Z + 0.024), rot_down_quat(q_l, rz_deg=-10.0), sec=0.55)
        move_one(mw, "left", (-0.180, 0.27, TABLE_Z + 0.024), rot_down_quat(q_l, rz_deg=+8.0), sec=0.65)
        move_one(mw, "left", (-0.180, 0.15, TABLE_Z + 0.024), rot_down_quat(q_l, rz_deg=+4.0), sec=0.80)
        grip(mw, "left", 0.08, 0.20)
        for _ in range(3):
            pp_o = body_pos(task.objects["long_paddle"])
            if pp_o[1] <= 0.165:
                break
            # Keep grip y <= 0.29 (100% clear of DomeFrontUpper 0.375!) and pull straight -Y to y=0.15!
            ty_o = min(0.29, float(pp_o[1]) + 0.05)
            gxo, gyo, yo = _shaft_pt(ty_o)
            move_one(mw, "left", (gxo, gyo, TABLE_Z + 0.10), rot_down_quat(q_l, rz_deg=yo), sec=0.30)
            move_one(mw, "left", (gxo, gyo, TABLE_Z + 0.022), rot_down_quat(q_l, rz_deg=yo), sec=0.35)
            grip(mw, "left", 0.0, 0.42)
            move_one(mw, "left", (-0.180, 0.15, TABLE_Z + 0.024), q_l, sec=0.75)
            grip(mw, "left", 0.08, 0.20)
        # Grip near CoM (s~0..+0.04, y<=0.29) and place LongPaddle DEAD STRAIGHT (yaw=0) at x_lane=+0.070 (hook [+0.056, +0.146]: CLEAR of Pillar +0.050 & Fob +0.154!)
        pp_x0 = body_pos(task.objects["long_paddle"])
        gxo2, gyo2, yo2 = _shaft_pt(min(0.29, max(0.20, float(pp_x0[1]) + 0.04)))
        move_one(mw, "left", (gxo2, gyo2, TABLE_Z + 0.10), rot_down_quat(q_l, rz_deg=yo2), sec=0.30)
        move_one(mw, "left", (gxo2, gyo2, TABLE_Z + 0.022), rot_down_quat(q_l, rz_deg=yo2), sec=0.35)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (gxo2, gyo2, TABLE_Z + 0.055), rot_down_quat(q_l, rz_deg=yo2), sec=0.30)
        move_one(mw, "left", (+0.070, 0.21, TABLE_Z + 0.055), q_l, sec=0.95)
        move_one(mw, "left", (+0.070, 0.21, TABLE_Z + 0.022), q_l, sec=0.35)
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (+0.070, 0.21, TABLE_Z + 0.20), q_l, sec=0.40)
        park_arm(mw, "left")
        _, _, yaw_xf = _shaft_pt(0.20)
        az_xf = float(body_rot(task.objects["long_paddle"])[2, 2])
        TRACE_EVENTS.append(f"M08_XFER pad={np.round(body_pos(task.objects['long_paddle']),3).tolist()} yaw={yaw_xf:.1f} az={az_xf:.2f}")

        # 4. R slides LongPaddle STRAIGHT +Y along x_lane=+0.070 through 10.35cm gap [+0.050, +0.154] to pad_y>=0.43 (hook at y=0.64, 10cm BEHIND fob 0.541!)
        #    Keep hand y <= 0.320 (ZERO DomeFrontUpper collision!) -> shifts +X to +0.125 -> rakes straight -Y out of dome!
        q_r = down_quat(mw, "right")
        grip(mw, "right", 0.08, 0.20)
        x_lane = 0.070
        for _ in range(6):
            pp_rk = body_pos(task.objects["long_paddle"])
            if pp_rk[1] >= 0.430:
                break
            gxr, gyr, yr = _shaft_pt(min(0.29, max(0.20, float(pp_rk[1]) - 0.16)))
            q_gr = rot_down_quat(q_r, rz_deg=yr)
            move_one(mw, "right", (gxr, gyr, TABLE_Z + 0.10), q_gr, sec=0.30)
            move_one(mw, "right", (gxr, gyr, TABLE_Z + 0.022), q_gr, sec=0.35)
            grip(mw, "right", 0.0, 0.42)
            move_one(mw, "right", (x_lane, 0.320, TABLE_Z + 0.024), q_r, sec=0.65)
            grip(mw, "right", 0.08, 0.20)
        ay_rp = body_rot(task.objects["long_paddle"])[:, 1]
        TRACE_EVENTS.append(f"M08_RPUSH pad={np.round(body_pos(task.objects['long_paddle']),3).tolist()} ayz={float(ay_rp[2]):.3f} fob={np.round(body_pos(task.objects['fob']),3).tolist()}")
        # Shift +X to +0.125 behind RedFob & rake straight -Y out to fob_y <= 0.26 (11cm+ CLEAR of DomeFrontUpper 0.375!)
        for _ in range(4):
            if body_pos(task.objects["fob"])[1] <= 0.26:
                break
            pp_rk2 = body_pos(task.objects["long_paddle"])
            gxr2, gyr2, yr2 = _shaft_pt(min(0.30, float(pp_rk2[1]) + 0.14))
            move_one(mw, "right", (gxr2, gyr2, TABLE_Z + 0.10), rot_down_quat(q_r, rz_deg=yr2), sec=0.30)
            move_one(mw, "right", (gxr2, gyr2, TABLE_Z + 0.022), rot_down_quat(q_r, rz_deg=yr2), sec=0.35)
            grip(mw, "right", 0.0, 0.42)
            move_one(mw, "right", (+0.125, gyr2, TABLE_Z + 0.024), q_r, sec=0.45)
            move_one(mw, "right", (+0.125, 0.15, TABLE_Z + 0.022), q_r, sec=1.05)
            grip(mw, "right", 0.08, 0.20)
        move_one(mw, "right", (+0.125, 0.18, TABLE_Z + 0.20), q_r, sec=0.40)
        TRACE_EVENTS.append(f"M08_RAKE pad={np.round(body_pos(task.objects['long_paddle']),3).tolist()} fob={np.round(body_pos(task.objects['fob']),3).tolist()}")
        park_arm(mw, "right")
    pf2 = body_pos(task.objects["fob"])
    # Place cleanly inside GreenMat (+0.32, 0.22) ± 0.085 at y>=0.235 (zero Joint-4 limit, clear of ShortRuler at (+0.30, 0.28)!)
    dst_clear = (task.dst_xy[0] + 0.040, task.dst_xy[1] - 0.035, TABLE_Z + 0.032) if task.is_trap else (task.dst_xy[0] + 0.045, 0.235, TABLE_Z + 0.034)
    if pf2[0] < -0.02:
        handover_pick_place(mw, (pf2[0], pf2[1], TABLE_Z + 0.028), dst_clear, mid_xy=(+0.06, 0.24), lift_z=TABLE_Z + 0.20)
    else:
        pick_and_place(mw, "right", (pf2[0], pf2[1], TABLE_Z + 0.028), dst_clear)
    mw.wait(1.4)


def oracle_m09(mw: MurphyWorld, task: MurphyTask):
    """M09: Weigh BlueSteel (0.6 kg) + YellowSteel (0.5 kg) on electronic scale -> unlock glass box -> flip lid -> extract gold cube."""
    if task.is_trap:
        for name, dx in (("BlueSteel", -0.04), ("YellowSteel", +0.04)):
            p = body_pos(task.objects[name])
            pick_and_place(mw, "left", (p[0], p[1], TABLE_Z + 0.028), (-0.18 + dx, 0.44, TABLE_Z + 0.130), lift_z=TABLE_Z + 0.24)
        park_arm(mw, "left")
        mw.wait(1.85)
    flip_hinged_lid_back(mw, "right", (+0.24, 0.357, TABLE_Z + 0.080), hinge_y=0.532, hinge_z=TABLE_Z + 0.074)
    pg = body_pos(task.objects["gold"])
    pick_and_place(mw, "right", (pg[0], pg[1], TABLE_Z + 0.028), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.038), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_m10(mw: MurphyWorld, task: MurphyTask):
    """M10: Push overhanging wooden crate off shaft rim, press BOTH green safety buttons simultaneously until lift locks UP, pick yellow parcel -> blue mat."""
    if task.is_trap:
        pc = body_pos(task.objects["crate"])
        push_linear(mw, "left", (pc[0] + 0.10, pc[1]), (pc[0] - 0.18, pc[1]), TABLE_Z + 0.195, lift_z=TABLE_Z + 0.28, sec=0.75)
    q_l, q_r = down_quat(mw, "left"), down_quat(mw, "right")
    mw.set_grippers(left_width_m=0.0, right_width_m=0.0, seconds=0.2)
    move_both(mw, (-0.22, 0.25, TABLE_Z + 0.16), (+0.22, 0.25, TABLE_Z + 0.16), q_l, q_r, sec=0.5)
    move_both(mw, (-0.22, 0.25, TABLE_Z + 0.025), (+0.22, 0.25, TABLE_Z + 0.025), q_l, q_r, sec=0.45)
    mw.wait(1.9)
    move_both(mw, (-0.22, 0.25, TABLE_Z + 0.22), (+0.22, 0.25, TABLE_Z + 0.22), q_l, q_r, sec=0.45)
    park_arm(mw, "left")
    pp = body_pos(task.objects["parcel"])
    pick_and_place(mw, "right", (pp[0], pp[1], pp[2] + 0.005), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.048), lift_z=TABLE_Z + 0.28)
    mw.wait(1.0)


def oracle_m11(mw: MurphyWorld, task: MurphyTask):
    """M11: Slide 6.2 kg full-width CoffeeCrate completely clear of tight 14.8 cm rack mouth -> tip wine bottle flat -> align along Y -> push straight into low rack."""
    q_r = down_quat(mw, "right")
    q_r90 = rot_down_quat(q_r, rz_deg=90.0)
    if task.is_trap:
        # Grasp 6.2 kg CoffeeCrate by its unobstructed TopKnob (z=TABLE_Z+0.104) & slide straight +X to (+0.50, 0.355) completely clear of rack mouth!
        pb = body_pos(task.objects["coffee_bag"])
        grip(mw, "right", 0.072, 0.20)
        move_one(mw, "right", (float(pb[0]), float(pb[1]), TABLE_Z + 0.22), q_r, 0.45)
        move_one(mw, "right", (float(pb[0]), float(pb[1]), TABLE_Z + 0.104), q_r, 0.45)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (+0.50, float(pb[1]), TABLE_Z + 0.104), q_r, 1.10)
        grip(mw, "right", 0.072, 0.20)
        move_one(mw, "right", (+0.50, float(pb[1]), TABLE_Z + 0.22), q_r, 0.40)
        park_arm(mw, "right")
    p = body_pos(task.objects["wine"])
    if task.is_trap:
        # Tip WineBottle gently along +Y (falls ALREADY aligned along Y & rolls sideways on table, NEVER off front edge!)
        push_linear(mw, "left", (float(p[0]), float(p[1]) - 0.075), (float(p[0]), float(p[1]) + 0.085), TABLE_Z + 0.175, lift_z=TABLE_Z + 0.28, sec=0.75)
        mw.wait(0.60)
        pt = body_pos(task.objects["wine"])
        q_l = down_quat(mw, "left")
        z_l = body_rot(task.objects["wine"])[:, 2]
        if z_l[1] < 0:
            z_l = -z_l
        yaw_l = math.degrees(math.atan2(float(z_l[1]), float(z_l[0])))
        q_l_grab = rot_down_quat(q_l, rz_deg=yaw_l - 90.0)
        pick_and_place(mw, "left", (float(pt[0]), float(pt[1]), TABLE_Z + 0.032), (+0.02, 0.30, TABLE_Z + 0.034), lift_z=TABLE_Z + 0.18, src_quat=q_l_grab, dst_quat=q_l, sec=0.60)
        park_arm(mw, "left")
        mw.wait(0.35)
        pt2 = body_pos(task.objects["wine"])
        z_ax = body_rot(task.objects["wine"])[:, 2]
        if z_ax[1] < 0:
            z_ax = -z_ax
        yaw_w = math.degrees(math.atan2(float(z_ax[1]), float(z_ax[0])))
        q_r_grab = rot_down_quat(q_r, rz_deg=yaw_w - 90.0)
        # Right lowers flat Y-aligned bottle at y=0.285 (front tip 0.390 clears ShelfTop y_front=0.42!), slides straight +Y into rack mouth to y=0.395 while holding, then pushes rear straight in!
        grip(mw, "right", 0.080, 0.20)
        move_one(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.18), q_r_grab, 0.45)
        move_one(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.032), q_r_grab, 0.45)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.18), q_r_grab, 0.45)
        move_one(mw, "right", (task.dst_xy[0], 0.285, TABLE_Z + 0.18), q_r, 0.55)
        move_one(mw, "right", (task.dst_xy[0], 0.285, TABLE_Z + 0.036), q_r, 0.45)
        move_one(mw, "right", (task.dst_xy[0], 0.395, TABLE_Z + 0.036), q_r, 0.65)
        grip(mw, "right", 0.080, 0.22)
        move_one(mw, "right", (task.dst_xy[0], 0.395, TABLE_Z + 0.12), q_r, 0.30)
        # Push bottle rear (now at y~0.27 with nose inside rack!) straight +Y UNDER ShelfTop using horiz_y_quat(pitch=66) -> center reaches 0.56!
        pt3 = body_pos(task.objects["wine"])
        q_push = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=66.0)
        push_linear(mw, "right", (task.dst_xy[0], max(float(pt3[1]) - 0.125, 0.23)), (task.dst_xy[0], 0.455), TABLE_Z + 0.034, lift_z=TABLE_Z + 0.14, sec=0.95, quat=q_push)
        park_arm(mw, "right")
    else:
        # Normal: tall 28 cm rack fits upright wine bottle -> grip top 2.5 cm (z+0.185, zero palm clash!), place in front of rack mouth & glide straight +Y below CoM!
        pick_and_place(mw, "left", (float(p[0]), float(p[1]), TABLE_Z + 0.185), (+0.02, 0.30, TABLE_Z + 0.188), lift_z=TABLE_Z + 0.27)
        park_arm(mw, "left")
        pt2 = body_pos(task.objects["wine"])
        pick_and_place(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.185), (task.dst_xy[0], 0.30, TABLE_Z + 0.188), lift_z=TABLE_Z + 0.27)
        pt3 = body_pos(task.objects["wine"])
        push_linear(mw, "right", (float(pt3[0]), float(pt3[1]) - 0.065), (task.dst_xy[0], task.dst_xy[1] - 0.005), TABLE_Z + 0.048, lift_z=TABLE_Z + 0.20, sec=1.15)
        park_arm(mw, "right")
    mw.wait(1.0)


def oracle_m12(mw: MurphyWorld, task: MurphyTask):
    """M12: Align EccentricBox (heavy -X end!) with offset narrow window y=0.50 -> push through wall -> Right slides bar fully clear of wall, re-grasps heavy -X end, and lifts level onto tall 11.5 cm pedestal!"""
    gy = task.door_y
    pb = body_pos(task.objects["bar"])
    q_l90 = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
    q_r90 = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    if not task.is_trap:
        pick_and_place(mw, "left", (float(pb[0]), float(pb[1]), TABLE_Z + 0.030), (+0.02, 0.34, TABLE_Z + 0.032), lift_z=TABLE_Z + 0.24, src_quat=q_l90, dst_quat=q_l90)
        park_arm(mw, "left")
        pb2 = body_pos(task.objects["bar"])
        pick_and_place(mw, "right", (float(pb2[0]), float(pb2[1]), TABLE_Z + 0.030), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + task.plat_h + 0.036), lift_z=TABLE_Z + 0.26, src_quat=q_r90, dst_quat=q_r90)
        park_arm(mw, "right")
        mw.wait(1.2)
        return
    # 1. Left grasps heavy -X end (-0.080), aligns bar straight with offset window y=0.50 at (-0.17, 0.50), then pushes dead-straight +X through window (low-friction bottom runner -> 0 yaw!)
    pick_and_place(mw, "left", (float(pb[0]) - 0.080, float(pb[1]), TABLE_Z + 0.030), (-0.17 - 0.080, gy, TABLE_Z + 0.032), lift_z=TABLE_Z + 0.16, src_quat=q_l90, dst_quat=q_l90, sec=0.70)
    pb1 = body_pos(task.objects["bar"])
    push_linear(mw, "left", (float(pb1[0]) - 0.135, float(pb1[1])), (-0.032, gy), TABLE_Z + 0.028, lift_z=TABLE_Z + 0.18, sec=1.05, quat=q_l90)
    park_arm(mw, "left")
    # 2. Right grabs protruding +X half WELL CLEAR of DivTop (+0.15) & slides flat straight +X to x_center=+0.27!
    pb2 = body_pos(task.objects["bar"])
    grip(mw, "right", 0.080, 0.20)
    gx_pull = max(float(pb2[0]) + 0.065, 0.145)
    move_one(mw, "right", (gx_pull, float(pb2[1]), TABLE_Z + 0.18), q_r90, 0.45)
    move_one(mw, "right", (gx_pull, float(pb2[1]), TABLE_Z + 0.028), q_r90, 0.45)
    grip(mw, "right", 0.0, 0.42)
    move_one(mw, "right", (+0.34, gy, TABLE_Z + 0.028), q_r90, 1.05)
    grip(mw, "right", 0.080, 0.22)
    move_one(mw, "right", (+0.34, gy, TABLE_Z + 0.18), q_r90, 0.40)
    # 4. Now heavy -X end is completely free in right workspace -> Right grasps heavy -X end (-0.080) & lifts level onto tall 11.5 cm TargetPlatform!
    pb3 = body_pos(task.objects["bar"])
    ax_b = body_rot(task.objects["bar"])[:, 0]
    if ax_b[0] < 0:
        ax_b = -ax_b
    yaw_b = math.degrees(math.atan2(float(ax_b[1]), float(ax_b[0])))
    com_w = pb3 - 0.080 * ax_b
    q_r_bar = rot_down_quat(q_r90, rz_deg=yaw_b)
    pick_and_place(
        mw, "right",
        (float(com_w[0]), float(com_w[1]), TABLE_Z + 0.030),
        (task.dst_xy[0] - 0.080, task.dst_xy[1], TABLE_Z + task.plat_h + 0.036),
        lift_z=TABLE_Z + 0.26, src_quat=q_r_bar, dst_quat=q_r90, sec=0.75,
    )
    park_arm(mw, "right")
    mw.wait(1.2)


def oracle_m13(mw: MurphyWorld, task: MurphyTask):
    """M13: Push inward on PushToOpenLatch control drawer -> pops open -> pull red PowerCore out to cut chuck power -> lift TapeMeasure to GreenMat!"""
    if task.is_trap:
        open_push_to_open_drawer(mw, "left", task.latch)
        pc = body_pos(task.objects["core"])
        pick_and_place(mw, "left", (float(pc[0]), float(pc[1]), TABLE_Z + 0.050), (-0.48, 0.26, TABLE_Z + 0.035), lift_z=TABLE_Z + 0.20)
        park_arm(mw, "left")
        mw.wait(0.25)
    pt = body_pos(task.objects["target"])
    pick_and_place(mw, "right", (float(pt[0]), float(pt[1]), TABLE_Z + 0.044), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.045), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_m14(mw: MurphyWorld, task: MurphyTask):
    """M14: Lay BridgePlank flush across recessed trench -> push-slide 8.5 kg GraphicsCardCrate across bridge onto RightDeck GreenDeckPad!"""
    if task.is_trap:
        pb = body_pos(task.objects["bridge"])
        pick_and_place(
            mw, "right",
            (float(pb[0]), float(pb[1]) - 0.095, TABLE_Z + 0.018),
            (0.0, 0.50 - 0.095, TABLE_Z + 0.056),
            lift_z=TABLE_Z + 0.20,
            sec=0.70,
        )
        park_arm(mw, "right")
        mw.wait(0.25)
    pc = body_pos(task.objects["crate"])
    push_linear(mw, "left", (float(pc[0]) - 0.075, float(pc[1])), (+0.04, 0.50), task.deck_z + 0.036, lift_z=TABLE_Z + 0.22, sec=1.25)
    park_arm(mw, "left")
    pc2 = body_pos(task.objects["crate"])
    push_linear(mw, "right", (float(pc2[0]) - 0.075, float(pc2[1])), (task.dst_xy[0] - 0.03, task.dst_xy[1]), task.deck_z + 0.036, lift_z=TABLE_Z + 0.22, sec=1.05)
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_m15(mw: MurphyWorld, task: MurphyTask):
    """M15: 3-Step Sequential Rush-Hour Klotski! (1) Grasp-slide Green UP -> (2) Grasp-slide Yellow LEFT -> (3) Grasp-slide Blue DOWN -> (4) Slide Red RIGHT through 8.2x10 cm Exit Chute!"""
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
    # 1. Grasp GreenBlocker by its TopKnob using q_l90 (palm thin along X -> ZERO hit on BayLeft x=-0.44!) & slide UP into upper-left (-0.388, 0.555)
    pg = body_pos(task.objects["grn_blk"])
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (float(pg[0]), float(pg[1]), TABLE_Z + 0.22), q_l90, 0.45)
    move_one(mw, "left", (float(pg[0]), float(pg[1]), zk), q_l90, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.388, 0.555, zk), q_l90, 1.15)
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (-0.388, 0.555, TABLE_Z + 0.22), q_l90, 0.40)
    # 2. Grasp YellowBlocker by its TopKnob & slide LEFT into lower-left (-0.315, 0.305)
    py = body_pos(task.objects["yel_blk"])
    move_one(mw, "left", (float(py[0]), float(py[1]), TABLE_Z + 0.22), q_l, 0.45)
    move_one(mw, "left", (float(py[0]), float(py[1]), zk), q_l, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.315, 0.305, zk), q_l, 1.15)
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (-0.315, 0.305, TABLE_Z + 0.22), q_l, 0.40)
    # 3. Grasp BlueBlocker by its TopKnob & slide DOWN into lower-right (-0.115, 0.315)
    pb = body_pos(task.objects["blue_blk"])
    move_one(mw, "left", (float(pb[0]), float(pb[1]), TABLE_Z + 0.22), q_l, 0.45)
    move_one(mw, "left", (float(pb[0]), float(pb[1]), zk), q_l, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.115, 0.315, zk), q_l, 1.05)
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (-0.115, 0.315, TABLE_Z + 0.22), q_l, 0.40)
    # 4. Grasp RedPliersCrate at zg, slide to (-0.105, yg), then grip tail & push ONLY to x=-0.048 (LEFT of ChuteRoof x=-0.01!)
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
    move_one(mw, "left", (-0.048, yg, zg), q_l90, 0.95)
    grip(mw, "left", 0.080, 0.20)
    move_one(mw, "left", (-0.048, yg, TABLE_Z + 0.22), q_l90, 0.40)
    park_arm(mw, "left")
    # 5. Right pulls protruding nose OUTSIDE ChuteRoof (+0.04), then center-grasps onto GreenShipMat (+0.30, yg)
    pc2 = body_pos(task.objects["target"])
    q_rx = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    grip(mw, "right", 0.080, 0.20)
    gx_n = max(float(pc2[0]) + 0.066, 0.075)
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


def oracle_m16(mw: MurphyWorld, task: MurphyTask):
    """M16: Remove track-blocking mug, slide FrontDoor right (+0.25), slide InnerDoor left (-0.25), extract waffle through wide 30 cm doorway with pitch=56 deg."""
    if task.is_trap:
        pm = body_pos(task.objects["mug"])
        pick_and_place(mw, "right", (float(pm[0]), float(pm[1]), TABLE_Z + 0.068), (+0.38, 0.26, TABLE_Z + 0.055), lift_z=TABLE_Z + 0.24)
        park_arm(mw, "right")
        push_linear(mw, "right", (-0.185, 0.436), (+0.14, 0.436), TABLE_Z + 0.120, lift_z=TABLE_Z + 0.26, sec=0.95)
        park_arm(mw, "right")
        # Push InnerDoor/Knob (-0.06, 0.482, z=0.86) LEFT from front using horiz_y_quat (clear of both CabTop & FrontDoor!)
        q_in_push = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=52.0)
        q_l = down_quat(mw, "left")
        grip(mw, "left", 0.0, 0.20)
        move_one(mw, "left", (-0.015, 0.34, TABLE_Z + 0.14), q_l, 0.45)
        move_one(mw, "left", (-0.015, 0.41, TABLE_Z + 0.11), q_in_push, 0.45)
        move_one(mw, "left", (-0.015, 0.482, TABLE_Z + 0.11), q_in_push, 0.45)
        move_one(mw, "left", (-0.31, 0.482, TABLE_Z + 0.11), q_in_push, 0.95)
        move_one(mw, "left", (-0.31, 0.34, TABLE_Z + 0.14), q_l, 0.45)
        park_arm(mw, "left")
    pw = body_pos(task.objects["waffle"])
    q_in = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=68.0)
    q_l = down_quat(mw, "left")
    grip(mw, "left", 0.08, 0.20)
    move_one(mw, "left", (float(pw[0]), 0.26, TABLE_Z + 0.16), q_l, 0.45)
    move_one(mw, "left", (float(pw[0]), 0.34, TABLE_Z + 0.085), q_in, 0.55)
    move_one(mw, "left", (float(pw[0]), float(pw[1]) - 0.01, TABLE_Z + 0.058), q_in, 0.65)
    move_one(mw, "left", (float(pw[0]), float(pw[1]) - 0.01, TABLE_Z + 0.032), q_in, 0.35)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (float(pw[0]), float(pw[1]) - 0.01, TABLE_Z + 0.068), q_in, 0.35)
    move_one(mw, "left", (float(pw[0]), 0.30, TABLE_Z + 0.068), q_in, 0.70)
    move_one(mw, "left", (float(pw[0]), 0.26, TABLE_Z + 0.16), q_l, 0.45)
    move_one(mw, "left", (+0.04, 0.24, TABLE_Z + 0.16), q_l, 0.50)
    move_one(mw, "left", (+0.04, 0.24, TABLE_Z + 0.032), q_l, 0.40)
    grip(mw, "left", 0.08, 0.25)
    park_arm(mw, "left")
    pw2 = body_pos(task.objects["waffle"])
    pick_and_place(mw, "right", (float(pw2[0]), float(pw2[1]), TABLE_Z + 0.026), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.036), lift_z=TABLE_Z + 0.20)
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_m17(mw: MurphyWorld, task: MurphyTask):
    """M17: Slide top cover open with left arm, then left arm drags potion up well left exterior wall & bimanually places in green tray."""
    dq_l, dq_r = down_quat(mw, "left"), down_quat(mw, "right")
    cx, cy = task.well_xy
    if task.is_trap:
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (cx - 0.025, cy, TABLE_Z + 0.28), dq_l, 0.50)
        move_one(mw, "left", (cx - 0.025, cy, TABLE_Z + 0.196), dq_l, 0.45)
        grip(mw, "left", 0.0, 0.35)
        move_one(mw, "left", (cx - 0.155, cy, TABLE_Z + 0.196), dq_l, 0.75)
        grip(mw, "left", 0.08, 0.22)
        move_one(mw, "left", (cx - 0.155, cy, TABLE_Z + 0.28), dq_l, 0.40)

        pm = body_pos(task.objects["magnet"])
        grip(mw, "left", 0.08, 0.22)
        move_one(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.20), dq_l, 0.55)
        move_one(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.084), dq_l, 0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.18), dq_l, 0.45)
        # Drag up FRONT wall (cy - 0.072) so BarMagnet completely clears the open WellCover overhanging on the left (-0.32)!
        move_one(mw, "left", (cx, cy - 0.072, TABLE_Z + 0.18), dq_l, 0.55)
        move_one(mw, "left", (cx, cy - 0.072, TABLE_Z + 0.086), dq_l, 0.45)
        mw.wait(0.35)
        move_one(mw, "left", (cx, cy - 0.072, TABLE_Z + 0.268), dq_l, 1.40)
        move_one(mw, "left", (cx, cy - 0.145, TABLE_Z + 0.268), dq_l, 0.55)
        move_one(mw, "left", (+0.02, 0.24, TABLE_Z + 0.250), dq_l, 0.80)
        move_one(mw, "left", (+0.02, 0.24, TABLE_Z + 0.086), dq_l, 0.55)
        grip(mw, "left", 0.08, 0.22)
        move_one(mw, "left", (+0.02, 0.24, TABLE_Z + 0.24), dq_l, 0.45)
        park_arm(mw, "left")
        pp = body_pos(task.objects["potion"])
        pm2 = body_pos(task.objects["magnet"])
        grip(mw, "right", 0.08, 0.20)
        move_one(mw, "right", (float(pp[0]), float(pp[1]), TABLE_Z + 0.18), dq_r, 0.45)
        move_one(mw, "right", (float(pp[0]), float(pp[1]), TABLE_Z + 0.024), dq_r, 0.45)
        grip(mw, "right", 0.0, 0.42)
        # Left simply pushes magnet far left to x=-0.30 while Right holds potion (zero grip/wrist clash!)
        push_linear(mw, "left", (float(pm2[0]) + 0.06, float(pm2[1])), (-0.30, float(pm2[1])), TABLE_Z + 0.045, lift_z=TABLE_Z + 0.22, sec=0.95, quat=dq_l)
        park_arm(mw, "left")
        move_one(mw, "right", (float(pp[0]), float(pp[1]), TABLE_Z + 0.20), dq_r, 0.45)
        move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.20), dq_r, 0.65)
        move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.044), dq_r, 0.45)
        grip(mw, "right", 0.08, 0.25)
        park_arm(mw, "right")
    else:
        pp = body_pos(task.objects["potion"])
        handover_pick_place(mw, (float(pp[0]), float(pp[1]), TABLE_Z + 0.024), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.040), mid_xy=(0.0, 0.22))
    mw.wait(1.0)


def oracle_m18(mw: MurphyWorld, task: MurphyTask):
    """M18: Place light CeramicBowl on TareSpringScale -> press TARE -> drop 2 SilverBalls -> vault pops open -> transfer Cake to ServePlate!"""
    if task.is_trap:
        pb = body_pos(task.objects["bowl"])
        pick_and_place(mw, "left", (float(pb[0]) - 0.050, float(pb[1]), TABLE_Z + 0.028), (task.scale_xy[0] - 0.050, task.scale_xy[1], TABLE_Z + 0.118), lift_z=TABLE_Z + 0.24, grip_open=0.052)
        park_arm(mw, "left")
        mw.wait(0.40)
        press_button(mw, "right", (+0.04, 0.44), hold_s=0.40, z_down=TABLE_Z + 0.022)
        park_arm(mw, "right")
        mw.wait(0.30)
        pb_now = body_pos(task.objects["bowl"])
        for k in ("ball1", "ball2"):
            pball = body_pos(task.objects[k])
            pick_and_place(mw, "left", (float(pball[0]), float(pball[1]), TABLE_Z + 0.024), (float(pb_now[0]), float(pb_now[1]), TABLE_Z + 0.165), lift_z=TABLE_Z + 0.24, grip_open=0.068, sec=0.60)
        park_arm(mw, "left")
        mw.wait(2.2)
    pc = body_pos(task.objects["cake"])
    pick_and_place(mw, "right", (float(pc[0]), float(pc[1]), TABLE_Z + 0.032), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.036), lift_z=TABLE_Z + 0.22, sec=0.75)
    park_arm(mw, "right")
    mw.wait(2.0)


def oracle_m19(mw: MurphyWorld, task: MurphyTask):
    """M19: Drop MarbleBall into inclined chute -> rolls into sealed TriggerHood unlocking FixedJoint on SpringClamp -> Left lifts & holds clamp while Right reaches straight DOWN into 4-walled dock to extract Gamepad!"""
    cx, cy = task.dock_xy
    q_l, q_r = down_quat(mw, "left"), down_quat(mw, "right")
    if task.is_trap:
        pm = body_pos(task.objects["marble"])
        pick_and_place(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.024), task.chute_entry, lift_z=TABLE_Z + 0.24, grip_open=0.068)
        mw.wait(1.5)
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (cx, cy - 0.114, TABLE_Z + 0.19), q_l, 0.45)
        move_one(mw, "left", (cx, cy - 0.114, TABLE_Z + 0.096), q_l, 0.45)
        grip(mw, "left", 0.0, 0.42)
        import math as _m
        for ang in (28.0, 58.0, 88.0, 108.0):
            a = _m.radians(ang)
            wy = (cy + 0.072) - 0.186 * _m.cos(a)
            wz = (TABLE_Z + 0.080) + 0.186 * _m.sin(a)
            move_one(mw, "left", (cx, wy, wz), q_l, 0.40)
    # Reach straight DOWN from top into the open 4-walled dock to pick Gamepad!
    pg = body_pos(task.objects["gamepad"])
    grip(mw, "right", 0.08, 0.20)
    move_one(mw, "right", (float(pg[0]), float(pg[1]), TABLE_Z + 0.19), q_r, 0.50)
    move_one(mw, "right", (float(pg[0]), float(pg[1]), TABLE_Z + 0.032), q_r, 0.50)
    grip(mw, "right", 0.0, 0.42)
    move_one(mw, "right", (float(pg[0]), float(pg[1]), TABLE_Z + 0.19), q_r, 0.45)
    move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.18), q_r, 0.55)
    move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.036), q_r, 0.45)
    grip(mw, "right", 0.08, 0.25)
    move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.18), q_r, 0.35)
    park_arm(mw, "right")
    if task.is_trap:
        grip(mw, "left", 0.08, 0.22)
        park_arm(mw, "left")
    mw.wait(1.0)


def oracle_m20(mw: MurphyWorld, task: MurphyTask):
    """M20: Remove tissue box blocking optical curtain, flip motor rocker switch ON, press green Run button."""
    if task.is_trap:
        pt = body_pos(task.objects["tissue"])
        pick_and_place(mw, "right", (float(pt[0]), float(pt[1]), TABLE_Z + 0.072), (+0.34, 0.22, TABLE_Z + 0.045), lift_z=TABLE_Z + 0.22)
        park_arm(mw, "right")
        flip_rocker(mw, "left", (-0.22, 0.28))
        park_arm(mw, "left")
    press_button(mw, "right", (+0.04, 0.28), press_z=TABLE_Z + 0.026, hold_s=0.35)
    park_arm(mw, "right")
    mw.wait(3.2)


def oracle_m21(mw: MurphyWorld, task: MurphyTask):
    oracle_wrench_family(mw, task)


def oracle_m22(mw: MurphyWorld, task: MurphyTask):
    oracle_vjig_family(mw, task)


def oracle_m23(mw: MurphyWorld, task: MurphyTask):
    oracle_smaze_family(mw, task)


def oracle_m24(mw: MurphyWorld, task: MurphyTask):
    oracle_yielding_bridge_family(mw, task)


def oracle_m25(mw: MurphyWorld, task: MurphyTask):
    oracle_elevating_beam_family(mw, task)


MEDIUM_ORACLES = {
    "M01": oracle_m01,
    "M02": oracle_m02,
    "M03": oracle_m03,
    "M04": oracle_m04,
    "M05": oracle_m05,
    "M06": oracle_m06,
    "M07": oracle_m07,
    "M08": oracle_m08,
    "M09": oracle_m09,
    "M10": oracle_m10,
    "M11": oracle_m11,
    "M12": oracle_m12,
    "M13": oracle_m13,
    "M14": oracle_m14,
    "M15": oracle_m15,
    "M16": oracle_m16,
    "M17": oracle_m17,
    "M18": oracle_m18,
    "M19": oracle_m19,
    "M20": oracle_m20,
    "M21": oracle_m21,
    "M22": oracle_m22,
    "M23": oracle_m23,
    "M24": oracle_m24,
    "M25": oracle_m25,
}
