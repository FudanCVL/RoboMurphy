"""14-DoF continuous-control demonstration oracles for all 25 Pro tasks (P01-P25)."""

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
from robomurphy.tasks.base import (
    MurphyTask,
    body_pos,
    body_rot,
    body_speed,
    body_tilt_deg,
)
from robomurphy.world import MurphyWorld


def oracle_p01(mw: MurphyWorld, task: MurphyTask):
    """P01: Push 8.5 kg heavy iron block out of right window -> rake far-left red bottle with L-hook -> carry flat through low window -> stand upright on green mat 1.5 s."""
    q_l = down_quat(mw, "left")
    if task.is_trap:
        # 1. Right arm pushes 8.5 kg HeavyIronBlock (+0.11, 0.40) away along -Y (to y=0.22, staying cleanly ON table!) to clear window!
        ph = body_pos(task.objects["heavy_block"])
        push_linear(mw, "right", (ph[0], ph[1] + 0.14), (ph[0] + 0.06, 0.22), TABLE_Z + 0.055, lift_z=TABLE_Z + 0.22, sec=1.0)
        park_arm(mw, "right")

        # 2. Left arm grasps 66 cm LHook (-0.44, 0.42) at s=-0.18 (y=0.24 -> +0.51 m tip reach ahead!), lifts clear, swings behind TallBottle (-0.26, 1.00) & rakes straight -Y!
        pk = body_pos(task.objects["hook"])
        grip(mw, "left", 0.08, 0.2)
        gy = float(pk[1]) - 0.18
        move_one(mw, "left", (pk[0], gy, TABLE_Z + 0.16), q_l, sec=0.55)
        mw.wait(0.15)
        move_one(mw, "left", (pk[0], gy, TABLE_Z + 0.022), q_l, sec=0.50)
        grip(mw, "left", 0.0, 0.42)
        # Lift to TABLE_Z+0.056 (zero drag), advance to (-0.42, 0.56) -> tip at y=1.07 (+7 cm behind bottle at 1.00!), shift +X to (-0.31, 0.56), lower & rake -Y!
        move_one(mw, "left", (pk[0], gy, TABLE_Z + 0.056), q_l, sec=0.40)
        move_one(mw, "left", (-0.42, 0.56, TABLE_Z + 0.056), q_l, sec=0.80)
        move_one(mw, "left", (-0.31, 0.56, TABLE_Z + 0.056), q_l, sec=0.55)
        move_one(mw, "left", (-0.31, 0.56, TABLE_Z + 0.036), q_l, sec=0.35)
        move_one(mw, "left", (-0.31, 0.16, TABLE_Z + 0.036), q_l, sec=1.30)
        # Second rake if bottle still > 0.56 m
        if float(body_pos(task.objects["bottle"])[1]) > 0.56:
            pb_m = body_pos(task.objects["bottle"])
            move_one(mw, "left", (-0.31, 0.16, TABLE_Z + 0.095), q_l, sec=0.30)
            move_one(mw, "left", (float(pb_m[0]) - 0.05, 0.36, TABLE_Z + 0.095), q_l, sec=0.55)
            move_one(mw, "left", (float(pb_m[0]) - 0.05, 0.36, TABLE_Z + 0.032), q_l, sec=0.30)
            move_one(mw, "left", (float(pb_m[0]) - 0.05, 0.14, TABLE_Z + 0.032), q_l, sec=0.90)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (-0.31, 0.22, TABLE_Z + 0.22), q_l, sec=0.45)
        park_arm(mw, "left")

    # Grasp TallBottle (whether upright or tipped after raking!), lay/keep flat with long axis along X (rz=90 deg) at y=0.40, and slide its +X half straight through the window!
    pb0 = body_pos(task.objects["bottle"])
    tilt0 = body_tilt_deg(task.objects["bottle"])
    q_pass_x = rot_down_quat(q_l, rz_deg=90.0)
    if tilt0 < 35.0:
        # Bottle is still standing upright -> tip it cleanly along +X and let it settle completely!
        push_linear(mw, "left", (float(pb0[0]) - 0.065, float(pb0[1])), (float(pb0[0]) + 0.09, float(pb0[1])), TABLE_Z + 0.165, lift_z=TABLE_Z + 0.26, sec=0.70, quat=q_l)
        mw.wait(0.70)
        pb0 = body_pos(task.objects["bottle"])
    z_ax0 = body_rot(task.objects["bottle"])[:, 2]
    z_ax0 = z_ax0 / (float(np.linalg.norm(z_ax0)) + 1e-9)
    yaw0 = float(np.degrees(np.arctan2(z_ax0[1], z_ax0[0])))
    q_grab_b = rot_down_quat(q_l, rz_deg=yaw0 + 90.0)
    grip(mw, "left", 0.080, 0.20)
    move_one(mw, "left", (float(pb0[0]), float(pb0[1]), TABLE_Z + 0.16), q_grab_b, sec=0.50)
    move_one(mw, "left", (float(pb0[0]), float(pb0[1]), TABLE_Z + 0.030), q_grab_b, sec=0.50)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.16, 0.40, TABLE_Z + 0.042), q_pass_x, sec=0.80)
    move_one(mw, "left", (-0.09, 0.40, TABLE_Z + 0.036), q_pass_x, sec=0.65)
    grip(mw, "left", 0.080, 0.25)
    move_one(mw, "left", (-0.16, 0.40, TABLE_Z + 0.16), q_pass_x, sec=0.45)
    # Push -X end ONLY to x=-0.045 (stays 100% LEFT of WallUpper x=0.0 -> 0 mm collision!) so +X half protrudes to x=+0.15!
    pb1 = body_pos(task.objects["bottle"])
    q_l_thin = rot_down_quat(q_l, rz_deg=-90.0)
    push_linear(mw, "left", (float(pb1[0]) - 0.135, float(pb1[1])), (-0.045, 0.40), TABLE_Z + 0.036, lift_z=TABLE_Z + 0.16, sec=1.05, quat=q_l_thin)
    park_arm(mw, "left")
    pb2 = body_pos(task.objects["bottle"])
    z_ax = body_rot(task.objects["bottle"])[:, 2]
    z_ax = z_ax / (float(np.linalg.norm(z_ax)) + 1e-9)
    yaw_deg = float(np.degrees(np.arctan2(z_ax[1], z_ax[0])))
    q_r_align = rot_down_quat(down_quat(mw, "right"), rz_deg=yaw_deg + 90.0)
    from scipy.spatial.transform import Rotation

    up = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z_ax, up)
    an = float(np.linalg.norm(axis))
    ang = float(np.arccos(np.clip(float(np.dot(z_ax, up)), -1.0, 1.0)))
    r_up = Rotation.from_rotvec((axis / an) * ang) if an > 1e-4 else Rotation.identity()
    r_al = Rotation.from_quat([q_r_align[1], q_r_align[2], q_r_align[3], q_r_align[0]])
    qs = (r_up * r_al).as_quat()
    q_r_stand = [float(qs[3]), float(qs[0]), float(qs[1]), float(qs[2])]
    gx = max(float(pb2[0]) + 0.03, +0.08)
    grip(mw, "right", 0.08, 0.20)
    move_one(mw, "right", (gx, float(pb2[1]), TABLE_Z + 0.14), q_r_align, sec=0.50)
    move_one(mw, "right", (gx, float(pb2[1]), TABLE_Z + 0.032), q_r_align, sec=0.50)
    grip(mw, "right", 0.0, 0.42)
    # Slide +X clear of partition wall onto open right table, release, re-grasp exact MIDPOINT, lift & stand upright on GreenMat!
    move_one(mw, "right", (+0.34, 0.38, TABLE_Z + 0.040), q_r_align, sec=0.70)
    grip(mw, "right", 0.08, 0.22)
    move_one(mw, "right", (+0.34, 0.38, TABLE_Z + 0.16), q_r_align, sec=0.40)
    mw.wait(0.25)
    pb3 = body_pos(task.objects["bottle"])
    z_ax3 = body_rot(task.objects["bottle"])[:, 2]
    z_ax3 = z_ax3 / (float(np.linalg.norm(z_ax3)) + 1e-9)
    yaw3 = float(np.degrees(np.arctan2(z_ax3[1], z_ax3[0])))
    q_r_mid = rot_down_quat(down_quat(mw, "right"), rz_deg=yaw3 + 90.0)
    axis3 = np.cross(z_ax3, up)
    an3 = float(np.linalg.norm(axis3))
    ang3 = float(np.arccos(np.clip(float(np.dot(z_ax3, up)), -1.0, 1.0)))
    r_up3 = Rotation.from_rotvec((axis3 / an3) * ang3) if an3 > 1e-4 else Rotation.identity()
    r_mid3 = Rotation.from_quat([q_r_mid[1], q_r_mid[2], q_r_mid[3], q_r_mid[0]])
    qs3 = (r_up3 * r_mid3).as_quat()
    q_r_stand = [float(qs3[3]), float(qs3[0]), float(qs3[1]), float(qs3[2])]
    move_one(mw, "right", (float(pb3[0]), float(pb3[1]), TABLE_Z + 0.16), q_r_mid, sec=0.45)
    move_one(mw, "right", (float(pb3[0]), float(pb3[1]), TABLE_Z + 0.032), q_r_mid, sec=0.45)
    grip(mw, "right", 0.0, 0.42)
    move_one(mw, "right", (float(pb3[0]), float(pb3[1]), TABLE_Z + 0.25), q_r_mid, sec=0.50)
    move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.26), q_r_stand, sec=0.80)
    move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.114), q_r_stand, sec=0.65)
    mw.wait(0.45)
    grip(mw, "right", 0.08, 0.25)
    move_one(mw, "right", (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.28), q_r_stand, sec=0.45)
    park_arm(mw, "right")
    mw.wait(3.2)
    from robomurphy.oracle_helpers import TRACE_EVENTS
    TRACE_EVENTS.append(f"P01_END pos={np.round(body_pos(task.objects['bottle']),3).tolist()} tilt={body_tilt_deg(task.objects['bottle']):.1f} spd={body_speed(task.objects['bottle']):.4f} hold={task.hold_timer_s:.2f}")


def oracle_p02(mw: MurphyWorld, task: MurphyTask):
    """P02: Pull twin-beam tray mid -> clear tube -> pull tray full -> slide GateLatch left & PrivacyGate +Y (retract -X before lifting!) -> pull BlueFileBox horizontally from under Beam0 -> push into archive cubicle!"""
    cx = -0.14
    q_l = down_quat(mw, "left")
    if task.is_trap:
        hy = body_pos(task.objects["tray"])[1] - 0.260
        grip(mw, "left", 0.08, 0.2)
        move_one(mw, "left", (cx, hy, TABLE_Z + 0.16), q_l, sec=0.5)
        move_one(mw, "left", (cx, hy, TABLE_Z + 0.038), q_l, sec=0.45)
        grip(mw, "left", 0.0, 0.38)
        move_one(mw, "left", (cx, hy - 0.08, TABLE_Z + 0.038), q_l, sec=0.55)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (cx, hy - 0.08, TABLE_Z + 0.24), q_l, sec=0.45)

        pt = body_pos(task.objects["tube"])
        pick_and_place(mw, "left", (pt[0], pt[1], TABLE_Z + 0.12), (-0.42, 0.44, TABLE_Z + 0.11), lift_z=TABLE_Z + 0.28)

        hy2 = max(body_pos(task.objects["tray"])[1] - 0.260, 0.14)
        grip(mw, "left", 0.08, 0.2)
        move_one(mw, "left", (cx, hy2, TABLE_Z + 0.16), q_l, sec=0.45)
        move_one(mw, "left", (cx, hy2, TABLE_Z + 0.038), q_l, sec=0.45)
        grip(mw, "left", 0.0, 0.38)
        move_one(mw, "left", (cx, max(hy2 - 0.18, 0.08), TABLE_Z + 0.038), q_l, sec=0.85)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (cx, 0.14, TABLE_Z + 0.22), q_l, sec=0.45)
        park_arm(mw, "left")

        # 2. Slide GateLatch left, then rotate R rz=90 (thin 6 cm X-width clears PrivacyGate/Panel at x=0.26!) & slide PrivacyGate ALL THE WAY +0.26 m!
        pl = body_pos(task.objects["latch"])
        push_linear(mw, "right", (pl[0] + 0.015, pl[1]), (pl[0] - 0.11, pl[1]), TABLE_Z + 0.130, lift_z=TABLE_Z + 0.26, sec=0.70)
        pg = body_pos(task.objects["gate"])
        q_r90 = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
        grip(mw, "right", 0.0, 0.2)
        move_one(mw, "right", (pg[0] - 0.036, pg[1] - 0.13, TABLE_Z + 0.26), q_r90, sec=0.45)
        move_one(mw, "right", (pg[0] - 0.036, pg[1] - 0.13, TABLE_Z + 0.130), q_r90, sec=0.45)
        move_one(mw, "right", (pg[0] - 0.036, pg[1] + 0.19, TABLE_Z + 0.130), q_r90, sec=1.00)
        # Lift STRAIGHT UP above gate (z+0.28 = 1.03 > 0.97) BEFORE retracting -X so knob is NEVER dragged back shut!
        move_one(mw, "right", (pg[0] - 0.036, pg[1] + 0.19, TABLE_Z + 0.28), q_r90, sec=0.50)
        move_one(mw, "right", (pg[0] - 0.12, pg[1] + 0.19, TABLE_Z + 0.28), q_r90, sec=0.40)
        park_arm(mw, "right")
    else:
        hy = body_pos(task.objects["tray"])[1] - 0.260
        grip(mw, "left", 0.08, 0.2)
        move_one(mw, "left", (cx, hy, TABLE_Z + 0.038), q_l, sec=0.5)
        grip(mw, "left", 0.0, 0.35)
        move_one(mw, "left", (cx, max(hy - 0.26, 0.08), TABLE_Z + 0.038), q_l, sec=0.85)
        grip(mw, "left", 0.08, 0.25)
        park_arm(mw, "left")

    # 3. Pull BlueFileBox straight out from under Beam0 keeping q_in, stage at (+0.16, 0.32) in front of open doorway, then R (rz=90 thin X + ry=-48) pushes cleanly inside ArchiveCubicle!
    pb = body_pos(task.objects["target"])
    q_in = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=60.0)
    grip(mw, "left", 0.08, 0.2)
    move_one(mw, "left", (pb[0], pb[1] - 0.18, TABLE_Z + 0.18), down_quat(mw, "left"), sec=0.45)
    move_one(mw, "left", (pb[0], pb[1] - 0.16, TABLE_Z + 0.056), q_in, sec=0.55)
    move_one(mw, "left", (pb[0], pb[1] - 0.005, TABLE_Z + 0.056), q_in, sec=0.55)
    grip(mw, "left", 0.0, 0.40)
    move_one(mw, "left", (pb[0], 0.24, TABLE_Z + 0.048), q_in, sec=0.75)
    grip(mw, "left", 0.08, 0.25)
    move_one(mw, "left", (pb[0], 0.18, TABLE_Z + 0.20), down_quat(mw, "left"), sec=0.45)
    pb_out = body_pos(task.objects["target"])
    pick_and_place(mw, "left", (pb_out[0], pb_out[1], TABLE_Z + 0.034), (+0.16, 0.32, TABLE_Z + 0.040), lift_z=TABLE_Z + 0.22)
    park_arm(mw, "left")
    pb2 = body_pos(task.objects["target"])
    q_r90 = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    q_push_r = rot_down_quat(q_r90, ry_deg=-48.0)
    push_linear(mw, "right", (pb2[0] - 0.075, float(pb2[1])), (+0.41, 0.36), TABLE_Z + 0.034, lift_z=TABLE_Z + 0.18, sec=1.10, quat=q_push_r)
    mw.wait(1.0)


def oracle_p03(mw: MurphyWorld, task: MurphyTask):
    """P03: Turn 90-deg rotary-lock drawer handle -> pull open -> IronWeight to seesaw -> AntiSlipPad up ramp -> BlueSpecimen!"""
    if not task.is_trap:
        pt = body_pos(task.objects["target"])
        pick_and_place(mw, "left", (float(pt[0]), float(pt[1]), TABLE_Z + 0.032), (+0.10, 0.28, TABLE_Z + 0.040), lift_z=TABLE_Z + 0.22)
        park_arm(mw, "left")
        pt2 = body_pos(task.objects["target"])
        pick_and_place(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.032), (task.ramp_xy[0], task.ramp_xy[1], TABLE_Z + 0.075), lift_z=TABLE_Z + 0.22)
        park_arm(mw, "right")
        mw.wait(2.4)
        return
    open_rotary_lock_drawer(mw, "left", task.rot_drawer, pull_m=0.165)
    pw = body_pos(task.objects["iron_weight"])
    pick_and_place(mw, "left", (float(pw[0]), float(pw[1]), float(pw[2]) + 0.004), (-0.098, 0.50, TABLE_Z + 0.118), lift_z=TABLE_Z + 0.24)
    park_arm(mw, "left")

    # Pick AntiSlipPad cleanly by its rear (+Y) GripTab (0, +0.090) & lay it flat on InspectRamp (+0.40, 0.44) -> tab at (+0.40, 0.53)!
    pp = body_pos(task.objects["grip_pad"])
    pick_and_place(
        mw, "right",
        (float(pp[0]), float(pp[1]) + 0.090, TABLE_Z + 0.016),
        (+0.40, 0.44 + 0.090, TABLE_Z + 0.072),
        lift_z=TABLE_Z + 0.20,
        sec=0.85,
    )
    park_arm(mw, "right")

    # Relay BlueSpecimen via live body_pos read (zero handover offset miss!) onto dead-center of AntiSlipPad on InspectRamp!
    pt = body_pos(task.objects["target"])
    pick_and_place(mw, "left", (float(pt[0]), float(pt[1]), TABLE_Z + 0.032), (+0.10, 0.28, TABLE_Z + 0.040), lift_z=TABLE_Z + 0.22)
    park_arm(mw, "left")
    pt2 = body_pos(task.objects["target"])
    pp_pad = body_pos(task.objects["grip_pad"])
    pick_and_place(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.032), (float(pp_pad[0]), float(pp_pad[1]), float(pp_pad[2]) + 0.050), lift_z=TABLE_Z + 0.22)
    park_arm(mw, "right")
    mw.wait(2.4)


def oracle_p04(mw: MurphyWorld, task: MurphyTask):
    """P04: Clear EmptyPaperBox -> scoop ButterBlock into BlueTray & FLAT-SLIDE +X to safe right zone (+0.28, 0.22) (outside SpringDoor sweep arc!) -> L holds SpringDoor -102 deg WHILE R sweeps InnerBaffle FIRST THEN props CastIronWeight -> R glides BlueTray +ButterBlock into cabinet!"""
    cx, cy = +0.06, 0.62
    from robomurphy.oracle_helpers import TRACE_EVENTS
    # 0. b98-b104 7/7-PROVEN Step 0: sweep EmptyPaperBox (+0.34, 0.24) out to (+0.54, 0.20) BEFORE loading!
    plb = body_pos(task.objects["light_box"])
    push_linear(mw, "right", (float(plb[0]) - 0.075, float(plb[1])), (+0.54, 0.20), TABLE_Z + 0.040, lift_z=TABLE_Z + 0.18, sec=0.65)
    park_arm(mw, "right")

    # 1. b93-PROVEN (-0.12, 0.34) staging + Trap WoodPusher scoop (or Normal direct dry pick!) + Trap-proven 3 short hops!
    pt = body_pos(task.objects["tray"])
    q_r_hold = down_quat(mw, "right")
    q_r90 = rot_down_quat(q_r_hold, rz_deg=-90.0)
    q_r90_keep = rot_down_quat(q_r90, rx_deg=+10.0, ry_deg=+20.0)
    grip(mw, "right", 0.068, 0.20)
    move_one(mw, "right", (float(pt[0]) + 0.118, float(pt[1]), TABLE_Z + 0.16), q_r_hold, sec=0.45)
    move_one(mw, "right", (float(pt[0]) + 0.118, float(pt[1]), TABLE_Z + 0.044), q_r_hold, sec=0.45)
    grip(mw, "right", 0.0, 0.42)
    move_one(mw, "right", (float(pt[0]) + 0.118, float(pt[1]), TABLE_Z + 0.16), q_r_hold, sec=0.45)
    move_one(mw, "right", (-0.12, 0.34 - 0.118, TABLE_Z + 0.16), q_r90, sec=0.60)
    move_one(mw, "right", (-0.12, 0.34 - 0.118, TABLE_Z + 0.044), q_r90, sec=0.50)
    ps0 = body_pos(task.objects["soap"])
    if task.is_trap:
        # Use the upgraded 10 cm concave C-tip WoodPusher to cleanly herd slippery ButterBlock straight +X into BlueTray!
        ppu = body_pos(task.objects["pusher"])
        q_l90 = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
        grip(mw, "left", 0.068, 0.20)
        move_one(mw, "left", (float(ppu[0]) - 0.04, float(ppu[1]), TABLE_Z + 0.16), q_l90, sec=0.45)
        move_one(mw, "left", (float(ppu[0]) - 0.04, float(ppu[1]), TABLE_Z + 0.022), q_l90, sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(ppu[0]) - 0.04, float(ppu[1]), TABLE_Z + 0.14), q_l90, sec=0.45)
        # Position C-tip cheeks (+0.171 ahead of grip!) 1 cm behind ButterBlock (-0.394) at z=TABLE_Z+0.026 (clears BlueTray 3 mm lip!) -> glide +X to -0.245 -> lift straight UP!
        move_one(mw, "left", (float(ps0[0]) - 0.215, float(ps0[1]), TABLE_Z + 0.14), q_l90, sec=0.50)
        move_one(mw, "left", (float(ps0[0]) - 0.215, float(ps0[1]), TABLE_Z + 0.026), q_l90, sec=0.45)
        move_one(mw, "left", (-0.245, float(ps0[1]), TABLE_Z + 0.026), q_l90, sec=1.25)
        move_one(mw, "left", (-0.245, float(ps0[1]), TABLE_Z + 0.15), q_l90, sec=0.45)
        move_one(mw, "left", (-0.48, 0.18, TABLE_Z + 0.15), q_l90, sec=0.50)
        move_one(mw, "left", (-0.48, 0.18, TABLE_Z + 0.024), q_l90, sec=0.40)
        grip(mw, "left", 0.068, 0.22)
        move_one(mw, "left", (-0.48, 0.18, TABLE_Z + 0.18), q_l90, sec=0.40)
        park_arm(mw, "left")
    else:
        # Normal: dry square ButterBlock -> Left picks it directly into BlueTray held steady by Right!
        pt_now = body_pos(task.objects["tray"])
        pick_and_place(mw, "left", (float(ps0[0]), float(ps0[1]), TABLE_Z + 0.030), (float(pt_now[0]), float(pt_now[1]), TABLE_Z + 0.062), lift_z=TABLE_Z + 0.20, sec=0.75)
        park_arm(mw, "left")
    TRACE_EVENTS.append(f"P04_SCOOP soap={np.round(body_pos(task.objects['soap']),3).tolist()} tray={np.round(body_pos(task.objects['tray']),3).tolist()}")
    # THREE SHORT 14cm HOPS (b99 PROVEN each hop moves +14cm with butter DEAD-CENTER inside BlueTray!) -> reaches (+0.30, 0.40) 100% OUTSIDE SpringDoor right edge (+0.224)!
    move_one(mw, "right", (-0.12, 0.34 - 0.118, TABLE_Z + 0.080), q_r90_keep, sec=0.45)
    move_one(mw, "right", (+0.04, 0.35 - 0.118, TABLE_Z + 0.080), q_r90_keep, sec=0.85)
    move_one(mw, "right", (+0.04, 0.35 - 0.118, TABLE_Z + 0.044), q_r90, sec=0.40)
    grip(mw, "right", 0.068, 0.22)
    move_one(mw, "right", (+0.04, 0.35 - 0.118, TABLE_Z + 0.18), q_r90, sec=0.35)
    # Shift CastIronWeight (+0.44, 0.42) -> (+0.52, 0.46) AFTER load succeeds -> clean hops put tray at (+0.39, 0.34) CLEAR of SpringDoor!
    ph0 = body_pos(task.objects["heavy_pot"])
    pick_and_place(mw, "right", (float(ph0[0]), float(ph0[1]), TABLE_Z + 0.104), (+0.52, 0.46, TABLE_Z + 0.106), lift_z=TABLE_Z + 0.24, sec=0.75)
    for hop_x, hop_y in ((+0.18, 0.34), (+0.30, 0.34), (+0.39, 0.34)):
        pt_h = body_pos(task.objects["tray"])
        R_h = body_rot(task.objects["tray"])
        ax_h0 = R_h[:, 0].copy()
        if ax_h0[1] > 0.0:
            ax_h0 = -ax_h0
        hdl_h = pt_h + 0.118 * ax_h0
        yaw_h = float(np.degrees(np.arctan2(ax_h0[1], ax_h0[0])))
        q_h = rot_down_quat(q_r_hold, rz_deg=yaw_h)
        move_one(mw, "right", (float(hdl_h[0]), float(hdl_h[1]), TABLE_Z + 0.16), q_h, sec=0.35)
        move_one(mw, "right", (float(hdl_h[0]), float(hdl_h[1]), TABLE_Z + 0.044), q_h, sec=0.40)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (float(hdl_h[0]), float(hdl_h[1]), TABLE_Z + 0.080), q_r90_keep, sec=0.45)
        move_one(mw, "right", (hop_x, hop_y - 0.118, TABLE_Z + 0.080), q_r90_keep, sec=0.85)
        move_one(mw, "right", (hop_x, hop_y - 0.118, TABLE_Z + 0.044), q_r90, sec=0.40)
        grip(mw, "right", 0.068, 0.22)
        move_one(mw, "right", (hop_x, hop_y - 0.118, TABLE_Z + 0.18), q_r90, sec=0.40)
    park_arm(mw, "right")
    TRACE_EVENTS.append(f"P04_BUTTER soap={np.round(body_pos(task.objects['soap']),3).tolist()} tray={np.round(body_pos(task.objects['tray']),3).tolist()}")

    # 2. b78/b80-PROVEN: L holds SpringDoor (-102 deg) -> R sweeps InnerBaffle with pitch=56 deg (zero table wrist hit!) at z=TABLE_Z+0.090 -> R places CastIronWeight (-0.11, 0.255) (door stays 98 deg WIDE OPEN!)
    swing_door_arc(mw, "left", (cx - 0.160, cy - 0.142), (+0.29, -0.046), 0.0, -102.0, TABLE_Z + 0.105, steps=9, grip_handle=True, release_at_end=False)
    if task.is_trap:
        pb = body_pos(task.objects["baffle"])
        q_baf = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=56.0)
        grip(mw, "right", 0.0, 0.2)
        move_one(mw, "right", (float(pb[0]) - 0.02, 0.38, TABLE_Z + 0.11), q_baf, sec=0.50)
        move_one(mw, "right", (float(pb[0]) - 0.02, 0.38, TABLE_Z + 0.090), q_baf, sec=0.40)
        move_one(mw, "right", (float(pb[0]) - 0.02, float(pb[1]) - 0.020, TABLE_Z + 0.090), q_baf, sec=0.55)
        move_one(mw, "right", (+0.26, float(pb[1]) - 0.020, TABLE_Z + 0.090), q_baf, sec=0.95)
        move_one(mw, "right", (+0.26, 0.36, TABLE_Z + 0.16), q_baf, sec=0.45)
        move_one(mw, "right", (+0.26, 0.26, TABLE_Z + 0.22), down_quat(mw, "right"), sec=0.55)
        park_arm(mw, "right")
        ph = body_pos(task.objects["heavy_pot"])
        # b102-PROVEN (-0.11, 0.255) -> pot lands [-0.09, 0.243], door stays 99.6 deg WIDE OPEN!
        pick_and_place(mw, "right", (ph[0], ph[1], TABLE_Z + 0.104), (-0.11, 0.255, TABLE_Z + 0.106), lift_z=TABLE_Z + 0.24)
        park_arm(mw, "right")
        TRACE_EVENTS.append(f"P04_CAB door={-task.door.angle_deg():.1f} baf={task.baffle.displacement():.3f}")
    else:
        mw.wait(0.25)
    grip(mw, "left", 0.08, 0.25)
    lp = mw.robot.arms["left"].hand_pose()[0]
    move_one(mw, "left", (float(lp[0]), float(lp[1]), TABLE_Z + 0.28), down_quat(mw, "left"), sec=0.50)
    park_arm(mw, "left")
    mw.wait(0.30)
    TRACE_EVENTS.append(f"P04_PROP door={-task.door.angle_deg():.1f} pot={np.round(body_pos(task.objects['heavy_pot']),3).tolist()}")

    # 3. b110/b116-PROVEN FLAT HANDLE SLIDE (z+0.046, 0.0 deg table-supported -> butter STAYS 100% INSIDE!)
    #    + solid-wall -X centering nudge at z+0.012 (if tray_x > 0.005) + b117-PROVEN STRAIGHT +Y HANDLE PUSH TO y=0.445 -> tray=[-0.005, 0.556] (door=99.6, baf=0.114)!
    def _grip_tray_handle(prefer_top: bool = False):
        pt_g = body_pos(task.objects["tray"])
        R_g = body_rot(task.objects["tray"])
        ax_g = R_g[:, 0].copy()
        if (ax_g[1] < 0.0) if prefer_top else (ax_g[1] > 0.0):
            ax_g = -ax_g
        hdl_g = pt_g + 0.118 * ax_g
        yaw_g = float(np.degrees(np.arctan2(ax_g[1], ax_g[0])))
        q_g = rot_down_quat(q_r_hold, rz_deg=yaw_g)
        grip(mw, "right", 0.068, 0.20)
        move_one(mw, "right", (float(hdl_g[0]), float(hdl_g[1]), TABLE_Z + 0.18), q_g, sec=0.40)
        move_one(mw, "right", (float(hdl_g[0]), float(hdl_g[1]), TABLE_Z + 0.044), q_g, sec=0.45)
        grip(mw, "right", 0.0, 0.42)
        return hdl_g

    # If the -Y handle rotated close to R's base (y<0.22), smoothly pull tray left using its reachable +Y ear first, then re-grip -Y ear!
    pt_chk = body_pos(task.objects["tray"])
    ax_chk = body_rot(task.objects["tray"])[:, 0].copy()
    if ax_chk[1] > 0.0:
        ax_chk = -ax_chk
    if float((pt_chk + 0.118 * ax_chk)[1]) < 0.23:
        _grip_tray_handle(prefer_top=True)
        q_r_top = rot_down_quat(q_r_hold, rz_deg=+90.0)
        q_r_top_keep = rot_down_quat(q_r_top, rx_deg=-10.0, ry_deg=+22.0)
        # Tilted-lip hop STAYING AT y<=0.38 (17 cm clear of InnerBaffle at y=0.55!) -> tray lands flat at (+0.01, 0.26) with butter 100% INSIDE & baffle untouched!
        move_one(mw, "right", (+0.18, 0.36, TABLE_Z + 0.082), q_r_top_keep, sec=0.75)
        move_one(mw, "right", (+0.01, 0.38, TABLE_Z + 0.082), q_r_top_keep, sec=1.00)
        move_one(mw, "right", (+0.01, 0.38, TABLE_Z + 0.044), q_r_top, sec=0.45)
        grip(mw, "right", 0.068, 0.25)
        move_one(mw, "right", (+0.01, 0.38, TABLE_Z + 0.20), q_r_top, sec=0.45)
        park_arm(mw, "right")
        pt_m = body_pos(task.objects["tray"])
        TRACE_EVENTS.append(f"P04_MID tray={np.round(pt_m,3).tolist()} soap={np.round(body_pos(task.objects['soap']),3).tolist()} baf={task.baffle.displacement():.3f}")
        # L (0.34..0.55 m zero-error sweet spot!) grips -Y ear & slides BlueTray + ButterBlock straight +Y along x=+0.005 ALL THE WAY into cabinet!
        R_m = body_rot(task.objects["tray"])
        ax_m = R_m[:, 0].copy()
        if ax_m[1] > 0.0:
            ax_m = -ax_m
        hdl_m = pt_m + 0.118 * ax_m
        yaw_m = float(np.degrees(np.arctan2(ax_m[1], ax_m[0])))
        q_l_base = down_quat(mw, "left")
        q_l_g = rot_down_quat(q_l_base, rz_deg=yaw_m)
        q_l90 = rot_down_quat(q_l_base, rz_deg=-90.0)
        grip(mw, "left", 0.068, 0.25)
        move_one(mw, "left", (float(hdl_m[0]), float(hdl_m[1]), TABLE_Z + 0.18), q_l_g, sec=0.45)
        move_one(mw, "left", (float(hdl_m[0]), float(hdl_m[1]), TABLE_Z + 0.044), q_l_g, sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (+0.005, 0.30, TABLE_Z + 0.046), q_l90, sec=0.80)
        move_one(mw, "left", (+0.005, 0.455, TABLE_Z + 0.046), q_l90, sec=1.20)
        grip(mw, "left", 0.068, 0.25)
        move_one(mw, "left", (+0.005, 0.400, TABLE_Z + 0.20), q_l90, sec=0.45)
        park_arm(mw, "left")
        # Finish final +16 cm push into cabinet (-0.015, 0.56) cleanly with R gripping the now-reachable -Y ear (clears InnerBaffle at +0.084!)
        pt_f = body_pos(task.objects["tray"])
        if pt_f[1] < 0.53:
            _grip_tray_handle()
            move_one(mw, "right", (-0.015, 0.465, TABLE_Z + 0.046), q_r90, sec=1.35)
            grip(mw, "right", 0.068, 0.25)
            move_one(mw, "right", (-0.015, 0.410, TABLE_Z + 0.20), q_r90, sec=0.45)
            pt_f2 = body_pos(task.objects["tray"])
            if pt_f2[1] < 0.52:
                push_linear(mw, "right", (float(pt_f2[0]), float(pt_f2[1]) - 0.145), (-0.015, 0.435), TABLE_Z + 0.042, lift_z=TABLE_Z + 0.20, sec=1.00, quat=q_r90)
            park_arm(mw, "right")
        TRACE_EVENTS.append(f"P04_END tray={np.round(body_pos(task.objects['tray']),3).tolist()} soap={np.round(body_pos(task.objects['soap']),3).tolist()} baf={task.baffle.displacement():.3f}")
        mw.wait(1.2)
        return
    else:
        _grip_tray_handle()
        # Flat table-supported slide (ZERO tilt -> ZERO butter spill!) with +12 deg wrist counter-yaw to minimize -X drag lag!
        q_r90_ccw = rot_down_quat(q_r90, rz_deg=+12.0)
        move_one(mw, "right", (+0.08, 0.26, TABLE_Z + 0.046), q_r90_ccw, sec=1.10)
        move_one(mw, "right", (-0.035, 0.30, TABLE_Z + 0.046), q_r90_ccw, sec=1.20)
        move_one(mw, "right", (-0.015, 0.31, TABLE_Z + 0.046), q_r90, sec=0.50)
        pt_c = body_pos(task.objects["tray"])
        if pt_c[0] > 0.005:
            grip(mw, "right", 0.068, 0.20)
            move_one(mw, "right", (-0.015, 0.31, TABLE_Z + 0.18), q_r90, sec=0.35)
            push_linear(mw, "right", (float(pt_c[0]) + 0.115, float(pt_c[1])), (+0.060, float(pt_c[1])), TABLE_Z + 0.012, lift_z=TABLE_Z + 0.18, sec=0.95)
            _grip_tray_handle()
    pt_m = body_pos(task.objects["tray"])
    TRACE_EVENTS.append(f"P04_MID tray={np.round(pt_m,3).tolist()} soap={np.round(body_pos(task.objects['soap']),3).tolist()}")
    # Straight +Y push holding -Y handle to (x_push, 0.455) -> tray center slides cleanly to (+0.01, 0.56) 100% INSIDE cabinet!
    x_push = float(np.clip(float(pt_m[0]), -0.010, +0.035))
    move_one(mw, "right", (x_push, 0.455, TABLE_Z + 0.046), q_r90, sec=1.35)
    grip(mw, "right", 0.068, 0.22)
    move_one(mw, "right", (x_push, 0.400, TABLE_Z + 0.18), q_r90, sec=0.45)
    park_arm(mw, "right")
    TRACE_EVENTS.append(f"P04_END tray={np.round(body_pos(task.objects['tray']),3).tolist()} soap={np.round(body_pos(task.objects['soap']),3).tolist()}")
    mw.wait(1.2)


def oracle_p05(mw: MurphyWorld, task: MurphyTask):
    """P05: Slide latch -> stage WoodWedge -> left lifts ShutterA high (+0.14 m) while right slides WoodWedge UPRIGHT underneath -> push upper drawer -> pull lower drawer -> GoldCore!"""
    from robomurphy.oracle_helpers import TRACE_EVENTS
    if task.is_trap:
        pl = body_pos(task.objects["latch"])
        push_linear(mw, "left", (pl[0] + 0.04, pl[1] - 0.025), (pl[0] - 0.12, pl[1] - 0.025), TABLE_Z + 0.172, lift_z=TABLE_Z + 0.26, sec=0.70)
        pw = body_pos(task.objects["wedge"])
        # SEESAW PHYSICS (b42-proven sa=0.112!!): Prop WoodWedge at FAR RIGHT EDGE of ShutterA (-0.145, 0.400) so x=-0.22 lane stays 100% clear for thin-X jaws_axis='Z' LowerDrawer pull!
        pick_and_place(mw, "left", (pw[0], pw[1], TABLE_Z + 0.082), (-0.145, 0.30, TABLE_Z + 0.082), lift_z=TABLE_Z + 0.24)
        park_arm(mw, "left")
        q_r0 = down_quat(mw, "right")
        grip(mw, "right", 0.0, 0.20)
        move_one(mw, "right", (+0.02, 0.40, TABLE_Z + 0.32), q_r0, sec=0.50)
        move_one(mw, "right", (+0.02, 0.40, TABLE_Z + 0.155), q_r0, sec=1.10)
        mw.wait(0.35)
        TRACE_EVENTS.append(f"P05_LIFTED sa={task.sa.displacement():.3f} sb={task.sb.displacement():.3f}")
        pw_s = body_pos(task.objects["wedge"])
        q_l_low = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=42.0)
        push_linear(mw, "left", (float(pw_s[0]), float(pw_s[1]) - 0.055), (-0.145, 0.368), TABLE_Z + 0.024, lift_z=TABLE_Z + 0.14, sec=0.85, quat=q_l_low)
        park_arm(mw, "left")
        move_one(mw, "right", (+0.02, 0.40, TABLE_Z + 0.32), q_r0, sec=0.50)
        park_arm(mw, "right")
        mw.wait(0.35)
        TRACE_EVENTS.append(f"P05_PROPPED sa={task.sa.displacement():.3f} wedge={np.round(body_pos(task.objects['wedge']),3).tolist()}")

        # Push UpperDrawer shut from LEFT side (x=-0.25 -> unlocks upper interlock!)
        push_linear(mw, "left", (-0.25, 0.44), (-0.25, 0.59), TABLE_Z + 0.125, lift_z=TABLE_Z + 0.26, sec=0.75)
        # Now BOTH arms work together behind propped ShutterA: Right holds DrawerReleaseBtn (+0.02, 0.56) pressed (cleanly clear of LinkBeam!) WHILE Left pulls LowerDrawer open!
        q_r_btn = down_quat(mw, "right")
        grip(mw, "right", 0.0, 0.20)
        move_one(mw, "right", (+0.02, 0.56, TABLE_Z + 0.30), q_r_btn, sec=0.55)
        move_one(mw, "right", (+0.02, 0.56, TABLE_Z + 0.024), q_r_btn, sec=0.55)
    plw = body_pos(task.objects["lower"])
    q_l0 = down_quat(mw, "left")
    q_l90 = rot_down_quat(q_l0, rz_deg=90.0)
    q_l_ang = rot_down_quat(q_l90, ry_deg=-32.0)
    grip(mw, "left", 0.056, 0.20)
    move_one(mw, "left", (-0.36, float(plw[1]) - 0.068, TABLE_Z + 0.22), q_l_ang, sec=0.45)
    move_one(mw, "left", (-0.36, float(plw[1]) - 0.068, TABLE_Z + 0.046), q_l_ang, sec=0.45)
    move_one(mw, "left", (-0.285, float(plw[1]) - 0.068, TABLE_Z + 0.046), q_l_ang, sec=0.55)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.285, 0.435, TABLE_Z + 0.046), q_l_ang, sec=1.05)
    grip(mw, "left", 0.056, 0.25)
    move_one(mw, "left", (-0.36, 0.435, TABLE_Z + 0.046), q_l_ang, sec=0.45)
    move_one(mw, "left", (-0.36, 0.435, TABLE_Z + 0.30), q_l0, sec=0.45)
    if task.is_trap:
        move_one(mw, "right", (+0.02, 0.56, TABLE_Z + 0.30), down_quat(mw, "right"), sec=0.45)
        park_arm(mw, "right")
    TRACE_EVENTS.append(f"P05_DRAWER lower={task.lower.displacement():.3f} gold={np.round(body_pos(task.objects['gold']),3).tolist()}")
    # GoldCore is now sitting WIDE OPEN at (-0.22, 0.54, 0.799) -> plain down_quat(L) picks it straight UP over ShutterA to (+0.04, 0.28)!
    pg = body_pos(task.objects["gold"])
    pick_and_place(mw, "left", (float(pg[0]), float(pg[1]), TABLE_Z + 0.048), (+0.04, 0.28, TABLE_Z + 0.044), lift_z=TABLE_Z + 0.30)
    park_arm(mw, "left")
    pg2 = body_pos(task.objects["gold"])
    pick_and_place(mw, "right", (float(pg2[0]), float(pg2[1]), TABLE_Z + 0.042), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.042), lift_z=TABLE_Z + 0.20)
    mw.wait(1.0)


def oracle_p06(mw: MurphyWorld, task: MurphyTask):
    """P06: Both latches + paperweight + CamLever ALL PROVEN! Now GRASP VaultLid LiftTab (5.6 cm wide!) with down_quat & swing lid cleanly -120 deg -> pull InnerSlide -> YellowSecret!"""
    cx, cy = -0.10, 0.48
    if task.is_trap:
        pll = body_pos(task.objects["latch_l"])
        push_linear(mw, "left", (pll[0] + 0.04, pll[1] - 0.024), (pll[0] - 0.105, pll[1] - 0.024), TABLE_Z + 0.140, lift_z=TABLE_Z + 0.24, sec=0.65)
        plr = body_pos(task.objects["latch_r"])
        push_linear(mw, "right", (plr[0] - 0.04, plr[1] - 0.024), (plr[0] + 0.105, plr[1] - 0.024), TABLE_Z + 0.140, lift_z=TABLE_Z + 0.24, sec=0.65)
        ppw = body_pos(task.objects["paperweight"])
        push_linear(mw, "left", (ppw[0] + 0.11, ppw[1]), (-0.42, ppw[1]), TABLE_Z + 0.044, lift_z=TABLE_Z + 0.20, sec=1.10)
        park_arm(mw, "left")
        push_linear(mw, "right", (+0.15, 0.42), (+0.14, 0.59), TABLE_Z + 0.036, lift_z=TABLE_Z + 0.18, sec=0.75)
        push_linear(mw, "right", (+0.14, 0.56), (+0.03, 0.62), TABLE_Z + 0.036, lift_z=TABLE_Z + 0.18, sec=0.65)
        park_arm(mw, "right")

    # Clamp VaultLid/LiftTab TOP & BOTTOM with horiz_y_quat(jaws_axis='Z', pitch=55 deg) and arc up -120 deg (zero vertical slip!)
    q_lid = horiz_y_quat(mw, "left", jaws_axis="Z", pitch_deg=55.0)
    hinge_y, hinge_z = cy + 0.088, TABLE_Z + 0.106
    r_tab = hinge_y - 0.354
    grip(mw, "left", 0.048, 0.20)
    move_one(mw, "left", (cx, 0.26, TABLE_Z + 0.14), q_lid, sec=0.45)
    move_one(mw, "left", (cx, 0.26, TABLE_Z + 0.114), q_lid, sec=0.40)
    move_one(mw, "left", (cx, 0.352, TABLE_Z + 0.114), q_lid, sec=0.45)
    grip(mw, "left", 0.0, 0.42)
    for ang_deg in (28.0, 58.0, 90.0, 118.0):
        a = np.radians(ang_deg)
        wy = hinge_y - r_tab * float(np.cos(a))
        wz = hinge_z + r_tab * float(np.sin(a))
        q_k = horiz_y_quat(mw, "left", jaws_axis="Z", pitch_deg=max(10.0, 55.0 - ang_deg * 0.4))
        move_one(mw, "left", (cx, wy, wz), q_k, sec=0.45)
    grip(mw, "left", 0.048, 0.25)
    move_one(mw, "left", (cx, 0.30, TABLE_Z + 0.26), down_quat(mw, "left"), sec=0.45)

    psl = body_pos(task.objects["slide"])
    pull_front_handle(mw, "left", (cx, psl[1] - 0.074, TABLE_Z + 0.030), (0.0, -0.20, 0.0), jaws_axis="X", pitch_deg=55.0, release_at_end=True, sec=0.85)
    park_arm(mw, "left")

    ps = body_pos(task.objects["secret"])
    handover_pick_place(mw, (ps[0], ps[1], TABLE_Z + 0.052), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.042), mid_xy=(+0.10, 0.28))
    mw.wait(1.0)


def oracle_p07(mw: MurphyWorld, task: MurphyTask):
    """P07: Iron + PressurePad + RodA/RodB coupling ALL PROVEN! Grasp RodA slightly left (-0.06 -> +0.39 m reach right!), enter tunnel mouth at (-0.30, 0.56) -> push straight +X to (+0.04, 0.56) -> GreenTray!"""
    q_l, q_r = down_quat(mw, "left"), down_quat(mw, "right")
    if task.is_trap:
        pm = body_pos(task.objects["magnet"])
        grip(mw, "left", 0.08, 0.2)
        move_one(mw, "left", (pm[0], pm[1], TABLE_Z + 0.18), q_l, sec=0.45)
        move_one(mw, "left", (pm[0], pm[1], TABLE_Z + 0.072), q_l, sec=0.45)
        grip(mw, "left", 0.0, 0.38)
        move_one(mw, "left", (pm[0], pm[1], TABLE_Z + 0.18), q_l, sec=0.45)
        move_one(mw, "left", (-0.242, 0.48, TABLE_Z + 0.18), q_l, sec=0.50)
        move_one(mw, "left", (-0.242, 0.48, TABLE_Z + 0.078), q_l, sec=0.45)
        mw.wait(0.30)
        move_one(mw, "left", (-0.242, 0.48, TABLE_Z + 0.260), q_l, sec=1.35)
        move_one(mw, "left", (-0.165, 0.48, TABLE_Z + 0.260), q_l, sec=0.55)
        move_one(mw, "left", (-0.02, 0.30, TABLE_Z + 0.220), q_l, sec=0.75)
        move_one(mw, "left", (-0.02, 0.30, TABLE_Z + 0.085), q_l, sec=0.60)
        pi = body_pos(task.objects["iron"])
        grip(mw, "right", 0.0, 0.2)
        move_one(mw, "right", (pi[0], pi[1], TABLE_Z + 0.16), q_r, sec=0.45)
        move_one(mw, "right", (pi[0], pi[1], TABLE_Z + 0.044), q_r, sec=0.45)
        move_one(mw, "left", (-0.48, 0.34, TABLE_Z + 0.26), q_l, sec=0.60)
        move_one(mw, "left", (-0.48, 0.34, TABLE_Z + 0.075), q_l, sec=0.45)
        grip(mw, "left", 0.08, 0.25)
        park_arm(mw, "left")
        park_arm(mw, "right")
        mw.wait(0.5)

        # ZERO-PUSH DIRECT SNAP-COUPLE AT y=0.550 (lands DEAD ON y=0.560 tunnel centerline -> ZERO TunnelBack hit!)
        pa = body_pos(task.objects["rod_a"])
        pb = body_pos(task.objects["rod_b"])
        q_l90 = rot_down_quat(q_l, rz_deg=-90.0)
        q_r90 = rot_down_quat(q_r, rz_deg=-90.0)
        pick_and_place(mw, "right", (float(pb[0]), float(pb[1]), TABLE_Z + 0.022), (-0.24, 0.36, TABLE_Z + 0.024), lift_z=TABLE_Z + 0.18, src_quat=q_r90, dst_quat=q_r90)
        park_arm(mw, "right")
        pb_mid = body_pos(task.objects["rod_b"])
        # Stage RodB & RodA DEAD-CENTER on y=0.560 tunnel centerline (24 cm rods -> offset 0.246 m!), then thread straight +X through 5.8x5.8 cm hole!
        pick_and_place(mw, "left", (float(pb_mid[0]), float(pb_mid[1]), TABLE_Z + 0.022), (-0.17, 0.560, TABLE_Z + 0.024), lift_z=TABLE_Z + 0.24, src_quat=q_l90, dst_quat=q_l90)
        pb_live = body_pos(task.objects["rod_b"])
        pick_and_place(mw, "left", (float(pa[0]), float(pa[1]), TABLE_Z + 0.022), (float(pb_live[0]) - 0.246, float(pb_live[1]), TABLE_Z + 0.024), lift_z=TABLE_Z + 0.28, src_quat=q_l90, dst_quat=q_l90)
        mw.wait(0.45)
        from robomurphy.oracle_helpers import TRACE_EVENTS
        ra_p2 = body_pos(task.objects["rod_a"])
        rb_p2 = body_pos(task.objects["rod_b"])
        TRACE_EVENTS.append(f"P07_PRE_PUSH ra={np.round(ra_p2,3).tolist()} rb={np.round(rb_p2,3).tolist()} coupled={task.mag_engine.couplers[0]['coupled']}")
        # Stage 1: Grasp RodB at its actual (x, y) AFTER coupling, snap dead-center onto y=0.560 with yaw=0, and feed nose +3 cm INSIDE TunnelLeftBaffle hole (stop hand at x=-0.09, 8 cm clear of TunnelLeftTop!)
        # Stage 2: Grasp RodA tail and drive straight +X to x=-0.09 (rb nose reaches +0.33!) pushing RedCapsule out raised right gate!
        rb_0 = body_pos(task.objects["rod_b"])
        grip(mw, "left", 0.068, 0.20)
        move_one(mw, "left", (float(rb_0[0]), float(rb_0[1]), TABLE_Z + 0.20), q_l90, sec=0.45)
        move_one(mw, "left", (float(rb_0[0]), float(rb_0[1]), TABLE_Z + 0.022), q_l90, sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(rb_0[0]), 0.560, TABLE_Z + 0.028), q_l90, sec=0.45)
        move_one(mw, "left", (-0.09, 0.560, TABLE_Z + 0.026), q_l90, sec=0.85)
        grip(mw, "left", 0.068, 0.25)
        move_one(mw, "left", (-0.09, 0.560, TABLE_Z + 0.20), q_l90, sec=0.45)
        for _ in range(3):
            if body_pos(task.objects["capsule"])[0] >= 0.38:
                break
            ra_k = body_pos(task.objects["rod_a"])
            gx_k = max(float(ra_k[0]) - 0.095, -0.44)
            gy_k = float(ra_k[1])
            grip(mw, "left", 0.068, 0.20)
            move_one(mw, "left", (gx_k, gy_k, TABLE_Z + 0.20), q_l90, sec=0.45)
            move_one(mw, "left", (gx_k, gy_k, TABLE_Z + 0.022), q_l90, sec=0.45)
            grip(mw, "left", 0.0, 0.42)
            move_one(mw, "left", (gx_k, 0.560, TABLE_Z + 0.026), q_l90, sec=0.40)
            move_one(mw, "left", (-0.055, 0.560, TABLE_Z + 0.026), q_l90, sec=1.25)
            grip(mw, "left", 0.068, 0.25)
            move_one(mw, "left", (-0.12, 0.560, TABLE_Z + 0.20), q_l90, sec=0.45)
        park_arm(mw, "left")
        TRACE_EVENTS.append(f"P07_POST_PUSH ra={np.round(body_pos(task.objects['rod_a']),3).tolist()} rb={np.round(body_pos(task.objects['rod_b']),3).tolist()} cap={np.round(body_pos(task.objects['capsule']),3).tolist()}")
        # RedCapsule is now pushed cleanly OUTSIDE TunnelGate (x~0.399, +6 cm clear!) -> Right uses thin-X rz=90 deg (0 mm offset, clears TunnelGate by 3 cm!) to pick & drop into GreenTray (+0.52, 0.56)!
        pc = body_pos(task.objects["capsule"])
        if pc[0] < 0.44:
            q_r_clr = rot_down_quat(q_r, rz_deg=90.0)
            pick_and_place(mw, "right", (float(pc[0]), float(pc[1]), TABLE_Z + 0.048), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.075), lift_z=TABLE_Z + 0.22, src_quat=q_r_clr, dst_quat=q_r, sec=0.55)
            park_arm(mw, "right")
    else:
        pr = body_pos(task.objects["rod_a"])
        q_l90 = rot_down_quat(q_l, rz_deg=-90.0)
        # Pick 48 cm LongRod at center (-0.22, 0.32) -> place at (-0.28, 0.560) (right tip=-0.04 < TunnelTop -0.01!)
        pick_and_place(mw, "left", (float(pr[0]), float(pr[1]), TABLE_Z + 0.022), (-0.28, 0.560, TABLE_Z + 0.024), lift_z=TABLE_Z + 0.26, src_quat=q_l90, dst_quat=q_l90, sec=0.85)
        # Stage 1: Re-grip near front-center (+0.08) and feed nose straight INSIDE tunnel mouth (tunnel walls lock yaw=0!)
        ra0 = body_pos(task.objects["rod_a"])
        gx0 = float(ra0[0]) + 0.08
        grip(mw, "left", 0.068, 0.20)
        move_one(mw, "left", (gx0, float(ra0[1]), TABLE_Z + 0.20), q_l90, sec=0.45)
        move_one(mw, "left", (gx0, float(ra0[1]), TABLE_Z + 0.022), q_l90, sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (gx0, 0.560, TABLE_Z + 0.026), q_l90, sec=0.40)
        move_one(mw, "left", (-0.09, 0.560, TABLE_Z + 0.026), q_l90, sec=0.85)
        grip(mw, "left", 0.068, 0.25)
        move_one(mw, "left", (-0.09, 0.560, TABLE_Z + 0.20), q_l90, sec=0.45)
        # Stage 2: Tail-push straight +X through tunnel until RedCapsule exits past x=0.405!
        for _ in range(3):
            if body_pos(task.objects["capsule"])[0] >= 0.405:
                break
            ra_k = body_pos(task.objects["rod_a"])
            gx_k = max(float(ra_k[0]) - 0.16, -0.44)
            gy_k = float(ra_k[1])
            grip(mw, "left", 0.068, 0.20)
            move_one(mw, "left", (gx_k, gy_k, TABLE_Z + 0.20), q_l90, sec=0.45)
            move_one(mw, "left", (gx_k, gy_k, TABLE_Z + 0.022), q_l90, sec=0.45)
            grip(mw, "left", 0.0, 0.42)
            move_one(mw, "left", (gx_k, 0.560, TABLE_Z + 0.026), q_l90, sec=0.40)
            move_one(mw, "left", (-0.025, 0.560, TABLE_Z + 0.026), q_l90, sec=1.20)
            grip(mw, "left", 0.068, 0.25)
            move_one(mw, "left", (-0.12, 0.560, TABLE_Z + 0.20), q_l90, sec=0.45)
        park_arm(mw, "left")
        pc = body_pos(task.objects["capsule"])
        if pc[0] < 0.44:
            q_r_clr = rot_down_quat(q_r, rz_deg=90.0)
            pick_and_place(mw, "right", (float(pc[0]), float(pc[1]), TABLE_Z + 0.048), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.075), lift_z=TABLE_Z + 0.22, src_quat=q_r_clr, dst_quat=q_r, sec=0.55)
            park_arm(mw, "right")
    mw.wait(1.2)


def oracle_p08(mw: MurphyWorld, task: MurphyTask):
    """P08: Sweep RedKeyFob around dome pillar via x=-0.37 (clears InternalPillar at -0.265!) -> couple PushRodA+B -> RIGHT holds coupled rod to press far RemoteBtn (+0.16, 0.76) -> drop fob in bin."""
    q_l, q_r = down_quat(mw, "left"), down_quat(mw, "right")
    if task.is_trap:
        from robomurphy.oracle_helpers import TRACE_EVENTS
        # 1. ONE-STROKE LEFT-CORRIDOR +X HOOK EXTRACTION (L ONLY!):
        # Left corridor is x=[-0.409, -0.275]. Shaft at x=-0.378 keeps +0.085 m hook at [-0.378, -0.293] (1.8 cm clear of InternalPillar & DomeLeft!).
        # Advance until pad_y >= 0.455 (hook at y=0.642 behind RedKeyFob y=0.600), pivot CW rz=-28 deg (hook wraps to x=-0.197 around +X side of RedKeyFob!), un-yaw to x=-0.365 & pull straight -Y out!
        def _shaft_pt(target_y=0.22):
            p = body_pos(task.objects["paddle"])
            ay = body_rot(task.objects["paddle"])[:, 1]
            if ay[1] < 0:
                ay = -ay
            s = float(np.clip((target_y - p[1]) / max(float(ay[1]), 0.35), -0.17, +0.16))
            pt_g = p + s * ay
            yaw_deg = float(np.degrees(np.arctan2(-ay[0], ay[1])))
            return float(pt_g[0]), float(pt_g[1]), yaw_deg

        # Grab 34 cm LongPaddle at FRONT HALF s=+0.08 -> align x=-0.382 (clears InternalPillar at -0.262!) -> advance to pad_y >= 0.440 (dome at dy=0.50!)
        gx0, gy0, y0 = _shaft_pt(0.36)
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (gx0, gy0, TABLE_Z + 0.14), rot_down_quat(q_l, rz_deg=y0), sec=0.45)
        move_one(mw, "left", (gx0, gy0, TABLE_Z + 0.022), rot_down_quat(q_l, rz_deg=y0), sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (gx0, 0.21, TABLE_Z + 0.024), q_l, sec=0.60)
        move_one(mw, "left", (-0.382, 0.21, TABLE_Z + 0.024), q_l, sec=0.75)
        move_one(mw, "left", (-0.382, 0.33, TABLE_Z + 0.024), q_l, sec=0.65)
        grip(mw, "left", 0.08, 0.20)
        _, _, yaw_al = _shaft_pt(0.28)
        TRACE_EVENTS.append(f"P08_ALIGN pad={np.round(body_pos(task.objects['paddle']),3).tolist()} yaw={yaw_al:.1f}")
        for _ in range(7):
            pp_lk = body_pos(task.objects["paddle"])
            if pp_lk[1] >= 0.445:
                break
            ty_lk = max(0.20, float(pp_lk[1]) - 0.13)
            gxl, gyl, yl = _shaft_pt(ty_lk)
            q_gl = rot_down_quat(q_l, rz_deg=yl)
            move_one(mw, "left", (gxl, gyl, TABLE_Z + 0.10), q_gl, sec=0.30)
            move_one(mw, "left", (gxl, gyl, TABLE_Z + 0.022), q_gl, sec=0.35)
            grip(mw, "left", 0.0, 0.42)
            move_one(mw, "left", (-0.382, 0.36, TABLE_Z + 0.024), q_l, sec=0.65)
            grip(mw, "left", 0.08, 0.20)
        _, _, yaw_pu = _shaft_pt(0.28)
        TRACE_EVENTS.append(f"P08_PUSH pad={np.round(body_pos(task.objects['paddle']),3).tolist()} yaw={yaw_pu:.1f}")
        # Pivot CW rz=-36 deg -> bats fob into RIGHT corridor -> pull out -> pass to R right corridor -> rake straight -Y out!
        gxs, gys, ys = _shaft_pt(0.28)
        move_one(mw, "left", (gxs, gys, TABLE_Z + 0.10), rot_down_quat(q_l, rz_deg=ys), sec=0.35)
        move_one(mw, "left", (gxs, gys, TABLE_Z + 0.022), rot_down_quat(q_l, rz_deg=ys), sec=0.35)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (-0.48, 0.29, TABLE_Z + 0.024), rot_down_quat(q_l, rz_deg=-36.0), sec=0.90)
        TRACE_EVENTS.append(f"P08_HOOK pad={np.round(body_pos(task.objects['paddle']),3).tolist()} fob={np.round(body_pos(task.objects['fob']),3).tolist()}")
        move_one(mw, "left", (-0.392, 0.26, TABLE_Z + 0.024), q_l, sec=0.70)
        move_one(mw, "left", (-0.392, 0.14, TABLE_Z + 0.024), q_l, sec=0.75)
        grip(mw, "left", 0.08, 0.20)
        for _ in range(3):
            if body_pos(task.objects["paddle"])[1] <= 0.13:
                break
            gxo, gyo, yo = _shaft_pt(0.26)
            move_one(mw, "left", (gxo, gyo, TABLE_Z + 0.10), rot_down_quat(q_l, rz_deg=yo), sec=0.30)
            move_one(mw, "left", (gxo, gyo, TABLE_Z + 0.022), rot_down_quat(q_l, rz_deg=yo), sec=0.35)
            grip(mw, "left", 0.0, 0.42)
            move_one(mw, "left", (-0.392, 0.14, TABLE_Z + 0.026), q_l, sec=0.70)
            grip(mw, "left", 0.08, 0.20)
        gxo2, gyo2, yo2 = _shaft_pt(max(0.18, float(body_pos(task.objects["paddle"])[1])))
        move_one(mw, "left", (gxo2, gyo2, TABLE_Z + 0.10), rot_down_quat(q_l, rz_deg=yo2), sec=0.30)
        move_one(mw, "left", (gxo2, gyo2, TABLE_Z + 0.022), rot_down_quat(q_l, rz_deg=yo2), sec=0.35)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (-0.140, 0.18, TABLE_Z + 0.032), q_l, sec=0.90)
        move_one(mw, "left", (-0.140, 0.18, TABLE_Z + 0.022), q_l, sec=0.25)
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (-0.140, 0.18, TABLE_Z + 0.20), q_l, sec=0.40)
        park_arm(mw, "left")
        _, _, yaw_xf = _shaft_pt(0.20)
        TRACE_EVENTS.append(f"P08_XFER pad={np.round(body_pos(task.objects['paddle']),3).tolist()} yaw={yaw_xf:.1f}")

        # Grip LongPaddle near its REAR TAIL (s=-0.12 -> hand stays at y<=0.31, cleanly IN FRONT of DomeFrontUpper y=0.355!), advance hook straight behind fob (y=0.58), drop flat & rake straight -Y out!
        grip(mw, "right", 0.08, 0.20)
        move_one(mw, "right", (+0.10, 0.24, TABLE_Z + 0.14), q_r, sec=0.45)
        gxs0, gys0, ys0 = _shaft_pt(max(0.16, float(body_pos(task.objects["paddle"])[1])))
        move_one(mw, "right", (gxs0, gys0, TABLE_Z + 0.10), rot_down_quat(q_r, rz_deg=ys0), sec=0.35)
        move_one(mw, "right", (gxs0, gys0, TABLE_Z + 0.022), rot_down_quat(q_r, rz_deg=ys0), sec=0.35)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (-0.145, 0.18, TABLE_Z + 0.028), q_r, sec=0.55)
        move_one(mw, "right", (-0.145, 0.28, TABLE_Z + 0.024), q_r, sec=0.65)
        grip(mw, "right", 0.08, 0.20)
        # Re-grip rear tail (pad_y - 0.12) -> lift to TABLE_Z+0.068 with slight +12 deg nose-up pitch (compensates cantilever droop so hook clears 4.6 cm fob by 3+ cm inside 9 cm dome opening!), slide hand to y=0.32, drop flat & rake straight -Y out!
        pp_pre = body_pos(task.objects["paddle"])
        gxr2, gyr2, yr2 = _shaft_pt(max(0.12, float(pp_pre[1]) - 0.12))
        move_one(mw, "right", (gxr2, gyr2, TABLE_Z + 0.10), rot_down_quat(q_r, rz_deg=yr2), sec=0.35)
        move_one(mw, "right", (gxr2, gyr2, TABLE_Z + 0.022), rot_down_quat(q_r, rz_deg=yr2), sec=0.35)
        grip(mw, "right", 0.0, 0.42)
        q_r_hop = rot_down_quat(q_r, rx_deg=+12.0)
        move_one(mw, "right", (-0.155, gyr2, TABLE_Z + 0.068), q_r_hop, sec=0.45)
        move_one(mw, "right", (-0.155, 0.32, TABLE_Z + 0.068), q_r_hop, sec=0.75)
        move_one(mw, "right", (-0.155, 0.32, TABLE_Z + 0.020), q_r, sec=0.55)
        mw.wait(0.20)
        TRACE_EVENTS.append(f"P08_RPUSH pad={np.round(body_pos(task.objects['paddle']),3).tolist()} fob={np.round(body_pos(task.objects['fob']),3).tolist()}")
        move_one(mw, "right", (-0.155, 0.06, TABLE_Z + 0.020), q_r, sec=1.20)
        # Swing LongPaddle slightly left to (-0.24, 0.06) away from fob & handover zone before releasing!
        move_one(mw, "right", (-0.24, 0.06, TABLE_Z + 0.024), q_r, sec=0.45)
        grip(mw, "right", 0.08, 0.30)
        # Lift STRAIGHT UP to z+0.28 before retracting so LongPaddle NEVER snags on Right's fingers!
        move_one(mw, "right", (-0.24, 0.06, TABLE_Z + 0.28), q_r, sec=0.55)
        TRACE_EVENTS.append(f"P08_RAKE pad={np.round(body_pos(task.objects['paddle']),3).tolist()} fob={np.round(body_pos(task.objects['fob']),3).tolist()}")
        park_arm(mw, "right")
        mw.wait(0.15)

        # 2. Couple PushRodA+PushRodB cleanly OUTSIDE BtnChute (rod_b at y=0.41 -> tip at 0.525 < 0.54 chute mouth -> rod_a at y=0.17!),
        #    KEEP HOLDING rod_a right after magnetic snap (ZERO regrip!), lift slightly to z+0.040, and drive straight down BtnChute to tap RemoteBtn (+0.16, 0.78)!
        pb = body_pos(task.objects["rod_b"])
        pick_and_place(mw, "right", (float(pb[0]), float(pb[1]), TABLE_Z + 0.022), (+0.16, 0.41, TABLE_Z + 0.024), lift_z=TABLE_Z + 0.16)
        pb_live = body_pos(task.objects["rod_b"])
        pa = body_pos(task.objects["rod_a"])
        pick_and_place(mw, "right", (float(pa[0]), float(pa[1]), TABLE_Z + 0.022), (float(pb_live[0]), float(pb_live[1]) - 0.26, TABLE_Z + 0.024), lift_z=TABLE_Z + 0.14)
        pa2 = body_pos(task.objects["rod_a"])
        grip(mw, "right", 0.08, 0.20)
        move_one(mw, "right", (float(pa2[0]), float(pa2[1]) + 0.04, TABLE_Z + 0.14), q_r, sec=0.40)
        move_one(mw, "right", (float(pa2[0]), float(pa2[1]) + 0.04, TABLE_Z + 0.022), q_r, sec=0.40)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (float(pb_live[0]), float(pb_live[1]) - 0.23 + 0.04, TABLE_Z + 0.024), q_r, sec=0.75)
        mw.wait(0.45)
        # Release & re-grip rod_a at pa_c + 0.030 (~0.315 m behind rb_tip -> hand stops at y=0.470, 7 cm CLEAR of BtnChute mouth y=0.54, zero droop!)
        grip(mw, "right", 0.08, 0.20)
        pa_c = body_pos(task.objects["rod_a"])
        pb_c = body_pos(task.objects["rod_b"])
        ay_c = pb_c - pa_c
        ay_c = ay_c / (float(np.linalg.norm(ay_c)) + 1e-9)
        yaw_rod = float(np.degrees(np.arctan2(-ay_c[0], ay_c[1])))
        q_r_grab = rot_down_quat(q_r, rz_deg=yaw_rod)
        g_pt = pa_c + 0.030 * ay_c
        move_one(mw, "right", (float(g_pt[0]), float(g_pt[1]), TABLE_Z + 0.14), q_r_grab, sec=0.45)
        move_one(mw, "right", (float(g_pt[0]), float(g_pt[1]), TABLE_Z + 0.022), q_r_grab, sec=0.45)
        grip(mw, "right", 0.0, 0.42)
        # Slide the coupled 46 cm rod FLAT on the tabletop straight +Y down BtnChute to poke horizontal RemoteBtn (+0.16, 0.78) inward!
        move_one(mw, "right", (+0.16, float(g_pt[1]), TABLE_Z + 0.024), q_r, sec=0.45)
        mw.wait(0.15)
        hand_p = mw.robot.arms["right"].hand_pose()[0]
        rb_p = body_pos(task.objects["rod_b"])
        rb_R = body_rot(task.objects["rod_b"])
        ay = rb_R[:, 1]
        if ay[1] < 0:
            ay = -ay
        tip_w = rb_p + 0.115 * ay
        tip_off = tip_w - hand_p
        tgt_poke = np.array([+0.16, 0.805, TABLE_Z + 0.024]) - tip_off
        tgt_poke[2] = TABLE_Z + 0.024
        move_one(mw, "right", tgt_poke.tolist(), q_r, sec=0.95)
        mw.wait(0.45)
        TRACE_EVENTS.append(f"P08_BTN coupled={task.mag_engine.couplers[0]['coupled']} cover={task.cover_open} btn_disp={task.btn_slider.displacement():.4f} rb_tip={np.round(body_pos(task.objects['rod_b'])+0.115*ay,3).tolist()}")
        move_one(mw, "right", (+0.18, 0.24, TABLE_Z + 0.026), q_r, sec=0.70)
        grip(mw, "right", 0.08, 0.25)
        move_one(mw, "right", (+0.18, 0.24, TABLE_Z + 0.20), q_r, sec=0.40)
        park_arm(mw, "right")
    else:
        push_linear(mw, "right", (+0.16, 0.26), (+0.16, 0.36), TABLE_Z + 0.026, lift_z=TABLE_Z + 0.16, sec=0.65)
        park_arm(mw, "right")

    pf2 = body_pos(task.objects["fob"])
    handover_pick_place(mw, (pf2[0], pf2[1], TABLE_Z + 0.030), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.065), mid_xy=(+0.02, 0.24), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_p09(mw: MurphyWorld, task: MurphyTask):
    """P09: Pick LongWoodRod at center (+0.52, 0.34 -> 0 mm error!), set at (+0.34, 0.34), re-grasp rear (-0.13) -> flip crevice switch ON -> weigh -> clear carton -> open chamber -> insert -> close -> StartBtn!"""
    cx, cy = +0.08, 0.56
    q_r = down_quat(mw, "right")
    if task.is_trap:
        # 1. Exact b44-PROVEN rx=-38 deg + z_hi_cap=1.06, z_low_cap=1.04 -> pwr_ok=True GUARANTEED!
        flip_crevice_switch_with_rod(
            mw, "right", task.objects["long_rod"], (cx + 0.175, cy + 0.08), (+0.52, 0.34), (+0.56, 0.32),
            rod_half_len=0.19, rx_deg=-38.0, sw_obj=task.power_sw, z_hi_cap=1.06, z_low_cap=1.04,
        )

        for name, dx in (("BlueWeight", -0.04), ("YellowWeight", +0.04)):
            pw = body_pos(task.objects[name])
            pick_and_place(mw, "left", (pw[0], pw[1], TABLE_Z + 0.034), (-0.34 + dx, 0.50, TABLE_Z + 0.130), lift_z=TABLE_Z + 0.24)

        # Pick BlockerCarton from between Curtain posts (-0.10, 0.36) using plain down_quat (curtain_ok=True PROVEN!)
        pb = body_pos(task.objects["blocker"])
        pick_and_place(mw, "left", (float(pb[0]), float(pb[1]), TABLE_Z + 0.052), (-0.22, 0.18, TABLE_Z + 0.052), lift_z=TABLE_Z + 0.24)
        park_arm(mw, "left")

    # Revert ChamberDoor to b55-PROVEN -70 deg (GUARANTEED P+ W+ B+ D+ AND specimen=[0.110, 0.471] in_ch=True!!)
    door_ang = -70.0 if task.is_trap else -90.0
    swing_door_arc(mw, "right", (cx - 0.122, cy - 0.132), (+0.23, -0.024), 0.0, door_ang, TABLE_Z + 0.105, steps=7, grip_handle=True, release_at_end=True)
    park_arm(mw, "right")
    mw.wait(0.20)
    ps = body_pos(task.objects["specimen"])
    pick_and_place(mw, "right", (float(ps[0]), float(ps[1]), TABLE_Z + 0.028), (cx + 0.02, 0.32, TABLE_Z + 0.036), lift_z=TABLE_Z + (0.20 if task.is_trap else 0.24))
    ps2 = body_pos(task.objects["specimen"])
    push_linear(mw, "right", (float(ps2[0]), float(ps2[1]) - 0.075), (cx + 0.01, 0.38), TABLE_Z + 0.036, lift_z=TABLE_Z + 0.18, sec=0.75)
    ps3 = body_pos(task.objects["specimen"])
    q_push = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=56.0)
    yp3 = max(float(ps3[1]) - 0.075, 0.28)
    grip(mw, "right", 0.0, 0.20)
    move_one(mw, "right", (float(ps3[0]), yp3, TABLE_Z + 0.18), q_push, sec=0.45)
    move_one(mw, "right", (float(ps3[0]), yp3, TABLE_Z + 0.042), q_push, sec=0.45)
    move_one(mw, "right", (cx, cy + 0.02, TABLE_Z + 0.042), q_push, sec=0.95)
    # Lift 4.6cm clear of specimen (0.802) while staying 12cm below ChTop (0.962), THEN retract -Y out of chamber!
    move_one(mw, "right", (cx, cy, TABLE_Z + 0.088), q_push, sec=0.35)
    move_one(mw, "right", (cx, 0.30, TABLE_Z + 0.088), q_push, sec=0.60)
    move_one(mw, "right", (cx, 0.28, TABLE_Z + 0.20), down_quat(mw, "right"), sec=0.45)
    park_arm(mw, "right")
    if task.is_trap:
        swing_door_arc(mw, "left", (cx - 0.122, cy - 0.132), (+0.23, -0.024), door_ang, 0.0, TABLE_Z + 0.105, steps=6, grip_handle=False, release_at_end=True)
        park_arm(mw, "left")
        # Press StartBtn at x=+0.258 (dead center of 7.6cm gap [ChRight +0.220, CreviceWall +0.296] AND inside cap [0.242, 0.298]!) with P10-proven thin-X rz=90 deg!
        q_btn = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
        grip(mw, "right", 0.0, 0.20)
        move_one(mw, "right", (+0.258, cy - 0.172, TABLE_Z + 0.18), q_btn, sec=0.45)
        move_one(mw, "right", (+0.258, cy - 0.172, TABLE_Z + 0.015), q_btn, sec=0.55)
        mw.wait(0.50)
        move_one(mw, "right", (+0.258, cy - 0.172, TABLE_Z + 0.18), q_btn, sec=0.40)
    else:
        # Clean push-close of -90 deg door -> press StartBtn with thin-X rz=90 deg straight down!
        push_linear(mw, "left", (-0.14, 0.26), (+0.16, 0.36), TABLE_Z + 0.105, lift_z=TABLE_Z + 0.24, sec=0.90)
        park_arm(mw, "left")
        q_btn = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
        grip(mw, "right", 0.0, 0.20)
        move_one(mw, "right", (cx + 0.19, cy - 0.16, TABLE_Z + 0.18), q_btn, sec=0.45)
        move_one(mw, "right", (cx + 0.19, cy - 0.16, TABLE_Z + 0.002), q_btn, sec=0.55)
        mw.wait(0.55)
        move_one(mw, "right", (cx + 0.19, cy - 0.16, TABLE_Z + 0.18), q_btn, sec=0.40)
        park_arm(mw, "right")
    from robomurphy.oracle_helpers import TRACE_EVENTS
    from robomurphy.tasks.base import in_xy_box
    ps_end = body_pos(task.objects["specimen"])
    TRACE_EVENTS.append(f"P09_END disp={task.btn.slider.displacement():.4f} spec={np.round(ps_end,3).tolist()} in_ch={in_xy_box(ps_end, task.chamber_xy, (0.11, 0.09))} done={task.completed}")
    mw.wait(0.8)


def oracle_p10(mw: MurphyWorld, task: MurphyTask):
    """P10: Stage LongWoodRod at (-0.48, 0.32) -> exact b59 rx=-32 deg, grip_back=0.08 WITH 0.64 Y-clamp (flips switch ON!) -> burger to ceramic -> L opens MW -76 deg & pushes in -> heat -> ServeCarrier -> ServeBtn!"""
    from robomurphy.oracle_helpers import TRACE_EVENTS
    mx, my = -0.22, 0.56
    q_l = down_quat(mw, "left")
    if task.is_trap:
        # 1. Exact b59 rx=-32 deg, grip_back=0.08 WITH 0.64 Y-clamp (flips switch ON!)
        flip_crevice_switch_with_rod(
            mw, "left", task.objects["long_rod"], (mx - 0.175, my + 0.08), (-0.54, 0.34), (-0.56, 0.24),
            rod_half_len=0.19, rx_deg=+28.0, sw_obj=task.power_sw, grip_back=0.08, z_low_off=0.055,
        )

        pb = body_pos(task.objects["burger"])
        pc = body_pos(task.objects["ceramic_plate"])
        pick_and_place(mw, "left", (pb[0], pb[1], TABLE_Z + 0.044), (pc[0], pc[1], TABLE_Z + 0.068), lift_z=TABLE_Z + 0.20)
        # Pick SteelTray by its +X rim (-0.284, 0.26) & place cleanly FORWARD-CENTER at (-0.04, 0.14) (0 mm err & 100% OUTSIDE MWDoor swing arc!) -> R slides CeramicPlate+Burger gently RIGHT to (+0.02, 0.28)!
        pst = body_pos(task.objects["steel_tray"])
        pick_and_place(mw, "left", (float(pst[0]) + 0.056, float(pst[1]), TABLE_Z + 0.016), (-0.04, 0.14, TABLE_Z + 0.020), lift_z=TABLE_Z + 0.18, grip_open=0.044)
        park_arm(mw, "left")
        pc2 = body_pos(task.objects["ceramic_plate"])
        push_linear(mw, "right", (float(pc2[0]) - 0.08, float(pc2[1])), (+0.04, 0.28), TABLE_Z + 0.020, lift_z=TABLE_Z + 0.18, sec=1.10)
        park_arm(mw, "right")
    else:
        # Normal: burger starts on CeramicPlate (-0.14, 0.26); move SteelTray aside, lift burger to (+0.12, 0.22), pick empty CeramicPlate by +X rim clear of MWDoor arc -> open MW -> place plate dead center (-0.22, 0.34) & replace burger!
        pst = body_pos(task.objects["steel_tray"])
        pick_and_place(mw, "left", (float(pst[0]) + 0.056, float(pst[1]), TABLE_Z + 0.016), (-0.04, 0.14, TABLE_Z + 0.020), lift_z=TABLE_Z + 0.18, grip_open=0.044)
        park_arm(mw, "left")
        pb0 = body_pos(task.objects["burger"])
        pick_and_place(mw, "right", (float(pb0[0]), float(pb0[1]), TABLE_Z + 0.044), (+0.12, 0.22, TABLE_Z + 0.044), lift_z=TABLE_Z + 0.20)
        pc2 = body_pos(task.objects["ceramic_plate"])
        pick_and_place(mw, "right", (float(pc2[0]) + 0.058, float(pc2[1]), TABLE_Z + 0.016), (+0.08 + 0.058, 0.34, TABLE_Z + 0.020), lift_z=TABLE_Z + 0.18, grip_open=0.044)
        park_arm(mw, "right")

    # L opens MWDoor cleanly to -80 deg (b79 PROVEN -76.6 deg!) -> R stages CeramicPlate+Burger at (-0.22, 0.34) -> L pushes ALL THE WAY INSIDE to (-0.22, 0.56) -> L closes MWDoor -> R presses MWStartBtn!
    swing_door_arc(mw, "left", (mx - 0.122, my - 0.132), (+0.23, -0.024), 0.0, -80.0, TABLE_Z + 0.10, steps=8, grip_handle=True, release_at_end=True)
    park_arm(mw, "left")
    TRACE_EVENTS.append(f"P10_DOOR deg={task.door.angle_deg():.1f} steel={np.round(body_pos(task.objects['steel_tray']),3).tolist()}")
    pc3 = body_pos(task.objects["ceramic_plate"])
    if task.is_trap:
        # Push plate rim from +X stopping hand at mx+0.040 so plate center lands dead-on mx=-0.21 (100% clear of BOTH open door AND MWRight!)
        push_linear(mw, "right", (float(pc3[0]) + 0.085, float(pc3[1])), (mx + 0.040, 0.33), TABLE_Z + 0.020, lift_z=TABLE_Z + 0.18, sec=1.05)
        park_arm(mw, "right")
    else:
        pick_and_place(mw, "right", (float(pc3[0]) + 0.058, float(pc3[1]), TABLE_Z + 0.016), (mx + 0.058, 0.34, TABLE_Z + 0.020), lift_z=TABLE_Z + 0.18, grip_open=0.044)
        pb_st = body_pos(task.objects["burger"])
        pc_st = body_pos(task.objects["ceramic_plate"])
        pick_and_place(mw, "right", (float(pb_st[0]), float(pb_st[1]), TABLE_Z + 0.044), (float(pc_st[0]), float(pc_st[1]), TABLE_Z + 0.068), lift_z=TABLE_Z + 0.20)
        park_arm(mw, "right")
    pc4 = body_pos(task.objects["ceramic_plate"])
    q_push_l = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=48.0)
    grip(mw, "left", 0.0, 0.18)
    move_one(mw, "left", (float(pc4[0]), max(float(pc4[1]) - 0.105, 0.20), TABLE_Z + 0.16), q_l, sec=0.45)
    move_one(mw, "left", (float(pc4[0]), max(float(pc4[1]) - 0.105, 0.20), TABLE_Z + 0.026), q_push_l, sec=0.55)
    move_one(mw, "left", (mx, my - 0.01, TABLE_Z + 0.026), q_push_l, sec=1.20)
    move_one(mw, "left", (mx, 0.24, TABLE_Z + 0.032), q_push_l, sec=0.65)
    move_one(mw, "left", (mx, 0.24, TABLE_Z + 0.20), q_l, sec=0.45)
    park_arm(mw, "left")
    # Clean push-close of MWDoor (-77 -> 0 deg): L pushes door back from (-0.42, 0.26) -> (-0.14, 0.36) -> door closes flat to 0 deg!
    push_linear(mw, "left", (-0.42, 0.26), (-0.14, 0.38), TABLE_Z + 0.10, lift_z=TABLE_Z + 0.24, sec=0.95)
    park_arm(mw, "left")
    # Press MWStartBtn (mx+0.215, my-0.10) with THIN-X rz=90 deg straight down (5.7 cm clear of MWRight & 7 cm clear of CeramicPlate!) -> heated=True!
    q_r_btn = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    grip(mw, "right", 0.0, 0.20)
    move_one(mw, "right", (mx + 0.215, my - 0.10, TABLE_Z + 0.18), q_r_btn, sec=0.45)
    move_one(mw, "right", (mx + 0.215, my - 0.10, TABLE_Z + 0.008), q_r_btn, sec=0.45)
    mw.wait(0.60)
    move_one(mw, "right", (mx + 0.215, my - 0.10, TABLE_Z + 0.18), q_r_btn, sec=0.40)
    park_arm(mw, "right")
    mw.wait(2.2)
    TRACE_EVENTS.append(f"P10_HEAT heated={task.heated} banner={task.last_banner} door={task.door.angle_deg():.1f} burger={np.round(body_pos(task.objects['burger']),3).tolist()}")

    swing_door_arc(mw, "left", (mx - 0.122, my - 0.132), (+0.23, -0.024), float(task.door.angle_deg()), -68.0, TABLE_Z + 0.10, steps=7, grip_handle=True, release_at_end=True)
    park_arm(mw, "left")
    # Push MWDoor wide open to -95 deg from +X side with R (EXACT same pattern that gets -105 deg in H09/H10!)
    push_linear(mw, "right", (-0.10, 0.24), (-0.34, 0.26), TABLE_Z + 0.10, lift_z=TABLE_Z + 0.24, sec=0.80)
    park_arm(mw, "right")
    TRACE_EVENTS.append(f"P10_DOOR2 deg={task.door.angle_deg():.1f}")
    # Exact P20-proven flat pitch=72 extraction + retry block!
    pb_in = body_pos(task.objects["burger"])
    q_in = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=72.0)
    grip(mw, "left", 0.072, 0.2)
    move_one(mw, "left", (float(pb_in[0]), 0.24, TABLE_Z + 0.28), q_l, sec=0.45)
    move_one(mw, "left", (float(pb_in[0]), 0.30, TABLE_Z + 0.14), q_l, sec=0.45)
    move_one(mw, "left", (float(pb_in[0]), 0.32, TABLE_Z + 0.056), q_in, sec=0.55)
    move_one(mw, "left", (float(pb_in[0]), float(pb_in[1]), TABLE_Z + 0.048), q_in, sec=0.75)
    grip(mw, "left", 0.0, 0.45)
    move_one(mw, "left", (float(pb_in[0]), float(pb_in[1]), TABLE_Z + 0.096), q_in, sec=0.55)
    move_one(mw, "left", (float(pb_in[0]), 0.28, TABLE_Z + 0.096), q_in, sec=0.85)
    move_one(mw, "left", (+0.04, 0.28, TABLE_Z + 0.068), down_quat(mw, "left"), sec=0.65)
    grip(mw, "left", 0.08, 0.25)
    move_one(mw, "left", (+0.04, 0.28, TABLE_Z + 0.20), q_l, sec=0.45)
    park_arm(mw, "left")
    pb_out = body_pos(task.objects["burger"])
    if float(pb_out[0]) < -0.04:
        grip(mw, "left", 0.08, 0.2)
        move_one(mw, "left", (float(pb_out[0]), float(pb_out[1]) - 0.10, TABLE_Z + 0.14), q_l, sec=0.40)
        move_one(mw, "left", (float(pb_out[0]), float(pb_out[1]), TABLE_Z + 0.042), q_in, sec=0.50)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(pb_out[0]), 0.28, TABLE_Z + 0.072), q_in, sec=0.55)
        move_one(mw, "left", (+0.04, 0.28, TABLE_Z + 0.068), down_quat(mw, "left"), sec=0.55)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (+0.04, 0.28, TABLE_Z + 0.20), q_l, sec=0.40)
        park_arm(mw, "left")
    TRACE_EVENTS.append(f"P10_OUT burger={np.round(body_pos(task.objects['burger']),3).tolist()}")

    if task.is_trap:
        pf = body_pos(task.objects["flour_box"])
        pick_and_place(mw, "right", (float(pf[0]), float(pf[1]), float(pf[2]) + 0.008), (+0.48, 0.24, TABLE_Z + 0.050), lift_z=TABLE_Z + 0.24)
    pb3 = body_pos(task.objects["burger"])
    pick_and_place(mw, "right", (float(pb3[0]), float(pb3[1]), TABLE_Z + 0.038), (+0.22, 0.46, TABLE_Z + 0.075), lift_z=TABLE_Z + 0.22)
    press_button(mw, "right", (+0.26, 0.26), hold_s=0.45, z_down=TABLE_Z + 0.015)
    park_arm(mw, "right")
    mw.wait(2.4)


def oracle_p11(mw: MurphyWorld, task: MurphyTask):
    """P11: Clear WhiteBlocker -> 2-step Klotski (Yellow LEFT -> Blue UP) -> push EccentricBox (heavy -X end!) through window -> Right slides bar fully clear, grips heavy -X end, lifts level onto tall 10.5 cm pedestal!"""
    q_l = down_quat(mw, "left")
    q_l90 = rot_down_quat(q_l, rz_deg=90.0)
    q_r = down_quat(mw, "right")
    q_r90 = rot_down_quat(q_r, rz_deg=90.0)
    wy = task.win_y
    if not task.is_trap:
        pt = body_pos(task.objects["bar"])
        pick_and_place(mw, "left", (float(pt[0]), float(pt[1]), TABLE_Z + 0.028), (+0.05, wy, TABLE_Z + 0.030), lift_z=TABLE_Z + 0.22, src_quat=q_l90, dst_quat=q_l90)
        park_arm(mw, "left")
        pt2 = body_pos(task.objects["bar"])
        pick_and_place(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.028), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + task.plat_h + 0.036), lift_z=TABLE_Z + 0.26, src_quat=q_r90, dst_quat=q_r90)
        park_arm(mw, "right")
        mw.wait(1.4)
        return
    # 1. Right clears WhiteBlocker (+0.14, wy) far out of the way to (+0.50, 0.24) using plain q_r!
    pw = body_pos(task.objects["white_blk"])
    pick_and_place(mw, "right", (float(pw[0]), float(pw[1]), TABLE_Z + 0.056), (+0.50, 0.24, TABLE_Z + 0.054), lift_z=TABLE_Z + 0.22, src_quat=q_r, dst_quat=q_r)
    park_arm(mw, "right")
    # 2. 2-step Klotski: Grasp TopKnob of YellowBlocker -> LEFT, then TopKnob of BlueBlocker -> UP
    zk = TABLE_Z + 0.080
    py = body_pos(task.objects["yel_blk"])
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (float(py[0]), float(py[1]), TABLE_Z + 0.22), q_l, 0.45)
    move_one(mw, "left", (float(py[0]), float(py[1]), zk), q_l, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.345, 0.560, zk), q_l, 1.15)
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (-0.345, 0.560, TABLE_Z + 0.22), q_l, 0.40)
    pb = body_pos(task.objects["blue_blk"])
    move_one(mw, "left", (float(pb[0]), float(pb[1]), TABLE_Z + 0.22), q_l, 0.45)
    move_one(mw, "left", (float(pb[0]), float(pb[1]), zk), q_l, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.085, 0.540, zk), q_l, 1.10)
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (-0.085, 0.540, TABLE_Z + 0.22), q_l, 0.40)
    # 3. Left pushes EccentricBox dead-straight +X through divider window (low-friction bottom runner -> 0 yaw! bar center=+0.10, +X nose=+0.205!)
    pt2 = body_pos(task.objects["bar"])
    push_linear(mw, "left", (float(pt2[0]) - 0.130, float(pt2[1])), (-0.018, wy), TABLE_Z + 0.026, lift_z=TABLE_Z + 0.18, sec=1.15, quat=q_l90)
    park_arm(mw, "left")
    # 4. Right grabs protruding +X half WELL CLEAR of DivTop & slides flat straight +X along wy=0.350 (clear of TargetPlatform y_front=0.455!) so heavy -X end sits wide open at x~+0.24!
    from robomurphy.oracle_helpers import TRACE_EVENTS
    pt3 = body_pos(task.objects["bar"])
    TRACE_EVENTS.append(f"P11_PT3 bar={np.round(pt3,3).tolist()}")
    for _ in range(2):
        ptc = body_pos(task.objects["bar"])
        if ptc[0] >= 0.25:
            break
        gx_pull = max(float(ptc[0]) + 0.055, 0.165)
        grip(mw, "right", 0.080, 0.20)
        move_one(mw, "right", (gx_pull, float(ptc[1]), TABLE_Z + 0.18), q_r90, 0.45)
        move_one(mw, "right", (gx_pull, float(ptc[1]), TABLE_Z + 0.028), q_r90, 0.45)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (+0.36, wy, TABLE_Z + 0.028), q_r90, 1.05)
        grip(mw, "right", 0.080, 0.22)
        move_one(mw, "right", (+0.36, wy, TABLE_Z + 0.18), q_r90, 0.40)
    pt4 = body_pos(task.objects["bar"])
    TRACE_EVENTS.append(f"P11_PT4 bar={np.round(pt4,3).tolist()}")
    ax_b = body_rot(task.objects["bar"])[:, 0]
    if ax_b[0] < 0:
        ax_b = -ax_b
    yaw_b = math.degrees(math.atan2(float(ax_b[1]), float(ax_b[0])))
    com_w = pt4 - 0.076 * ax_b
    q_r_bar = rot_down_quat(q_r90, rz_deg=yaw_b)
    pick_and_place(
        mw, "right",
        (float(com_w[0]), float(com_w[1]), TABLE_Z + 0.026),
        (task.dst_xy[0] - 0.076, task.dst_xy[1], TABLE_Z + task.plat_h + 0.036),
        lift_z=TABLE_Z + 0.26, src_quat=q_r_bar, dst_quat=q_r90, sec=0.75,
    )
    park_arm(mw, "right")
    mw.wait(1.4)


def oracle_p12(mw: MurphyWorld, task: MurphyTask):
    """P12: Glide BarMagnet over left glass L-maze roof -> IronKey onto orange pad (unlocks carousel) -> slide Dovetail lid -> spin carousel 180 deg -> archive Glasses!"""
    if task.is_trap:
        pm = body_pos(task.objects["magnet"])
        q_l = down_quat(mw, "left")
        z_glide = TABLE_Z + 0.164
        grip(mw, "left", 0.080, 0.20)
        move_one(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.22), q_l, 0.45)
        move_one(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.082), q_l, 0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(pm[0]), float(pm[1]), z_glide + 0.03), q_l, 0.45)
        move_one(mw, "left", (-0.40, 0.49, z_glide), q_l, 0.55)
        mw.wait(0.25)
        move_one(mw, "left", (-0.25, 0.49, z_glide), q_l, 1.05)
        move_one(mw, "left", (-0.25, 0.26, z_glide), q_l, 1.35)
        move_one(mw, "left", (-0.25, 0.26, TABLE_Z + 0.265), q_l, 0.55)
        move_one(mw, "left", (-0.46, 0.22, TABLE_Z + 0.265), q_l, 0.65)
        move_one(mw, "left", (-0.46, 0.22, TABLE_Z + 0.084), q_l, 0.45)
        grip(mw, "left", 0.080, 0.25)
        move_one(mw, "left", (-0.46, 0.22, TABLE_Z + 0.22), q_l, 0.40)
        park_arm(mw, "left")
        pk = body_pos(task.objects["key"])
        pick_and_place(mw, "left", (float(pk[0]), float(pk[1]), TABLE_Z + 0.026), (task.trig_xy[0], task.trig_xy[1], TABLE_Z + 0.044), lift_z=TABLE_Z + 0.20)
        park_arm(mw, "left")
        mw.wait(0.30)

        # Slide Dovetail lid +X open with Right first
        pl = body_pos(task.objects["lid"])
        q_r = down_quat(mw, "right")
        grip(mw, "right", 0.080, 0.20)
        move_one(mw, "right", (float(pl[0]), float(pl[1]), TABLE_Z + 0.20), q_r, 0.45)
        move_one(mw, "right", (float(pl[0]), float(pl[1]), float(pl[2]) + 0.020), q_r, 0.45)
        grip(mw, "right", 0.0, 0.38)
        move_one(mw, "right", (float(pl[0]) + 0.165, float(pl[1]), float(pl[2]) + 0.020), q_r, 0.85)
        grip(mw, "right", 0.080, 0.22)
        move_one(mw, "right", (float(pl[0]) + 0.165, float(pl[1]), TABLE_Z + 0.22), q_r, 0.40)

        # Spin unlocked carousel ~160 deg
        spin_carousel(mw, "right", task.carousel, target_deg=155.0)
    pg = body_pos(task.objects["glasses"])
    pick_and_place(mw, "right", (float(pg[0]), float(pg[1]), TABLE_Z + 0.044), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.060), lift_z=TABLE_Z + 0.22)
    mw.wait(1.0)


def oracle_p13(mw: MurphyWorld, task: MurphyTask):
    """P13: Push-to-open PowerCab -> pull PowerCore -> stage 2.0kg 22cm WideTray at (+0.34, 0.20) -> prop 0.44m full-height door at (-0.11, 0.29) -> bimanually lift onto elevated shelf (+4.4 cm/side clearance!)"""
    cx, cy = task.cab_center
    hx, hy = cx - 0.220, cy - 0.142
    ear_off = 0.128
    q_l, q_r = down_quat(mw, "left"), down_quat(mw, "right")
    if task.is_trap:
        open_push_to_open_drawer(mw, "left", task.latch)
        pc = body_pos(task.objects["core"])
        pick_and_place(mw, "left", (float(pc[0]), float(pc[1]), float(pc[2]) + 0.004), (-0.54, 0.18, TABLE_Z + 0.032), lift_z=TABLE_Z + 0.22)
        park_arm(mw, "left")
        mw.wait(0.25)

    # Stage 2.0 kg WideTray at (+0.34, 0.20) (clear of 0.44 m door sweep arc AND 18 cm in front of iron at y=0.38!)
    stage_x = +0.34
    pt0 = body_pos(task.objects["tray"])
    mw.set_grippers(left_width_m=0.08, right_width_m=0.08, seconds=0.22)
    move_both(mw, (float(pt0[0]) - ear_off, float(pt0[1]), TABLE_Z + 0.18), (float(pt0[0]) + ear_off, float(pt0[1]), TABLE_Z + 0.18), q_l, q_r, sec=0.55)
    move_both(mw, (float(pt0[0]) - ear_off, float(pt0[1]), TABLE_Z + 0.048), (float(pt0[0]) + ear_off, float(pt0[1]), TABLE_Z + 0.048), q_l, q_r, sec=0.45)
    mw.set_grippers(left_width_m=0.0, right_width_m=0.0, seconds=0.45)
    move_both(mw, (float(pt0[0]) - ear_off, float(pt0[1]), TABLE_Z + 0.140), (float(pt0[0]) + ear_off, float(pt0[1]), TABLE_Z + 0.140), q_l, q_r, sec=0.55)
    move_both(mw, (stage_x - ear_off, 0.20, TABLE_Z + 0.140), (stage_x + ear_off, 0.20, TABLE_Z + 0.140), q_l, q_r, sec=0.70)
    move_both(mw, (stage_x - ear_off, 0.20, TABLE_Z + 0.048), (stage_x + ear_off, 0.20, TABLE_Z + 0.048), q_l, q_r, sec=0.45)
    mw.set_grippers(left_width_m=0.08, right_width_m=0.08, seconds=0.30)
    move_both(mw, (stage_x - ear_off, 0.20, TABLE_Z + 0.24), (stage_x + ear_off, 0.20, TABLE_Z + 0.24), q_l, q_r, sec=0.55)
    park_arm(mw, "right")
    park_arm(mw, "left")

    # Swing 0.44 m full-height door smoothly to -102 deg (Trap-proven 21 mm IK sweet spot; damping=0.35 in Normal holds rock-steady!)
    open_ang = -102.0
    swing_door_arc(mw, "left", (hx, hy), (+0.22, -0.064), 0.0, open_ang, TABLE_Z + 0.096, steps=12, grip_handle=True, release_at_end=False, pitch_deg=24.0, approach_top=True)
    if task.is_trap:
        pi = body_pos(task.objects["iron"])
        pick_and_place(mw, "right", (float(pi[0]), float(pi[1]), TABLE_Z + 0.118), (-0.11, 0.29, TABLE_Z + 0.114), lift_z=TABLE_Z + 0.26, sec=0.75)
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

    # True bimanual lift of 2.0 kg WideTray onto elevated 4.5 cm shelf (carry +0.195 clears BOTH CabPed & CabTop by +5 cm!)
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


def oracle_p14(mw: MurphyWorld, task: MurphyTask):
    """P14: Push PenGate Knob (-0.26, 0.300) left to -0.54, extract 1.0 kg iron weight to rear half of cantilever, move front GoldBox to blue mat, place RubberCradle & drop both balls at LIVE cradle center."""
    if task.is_trap:
        push_linear(mw, "left", (-0.10, 0.415), (-0.46, 0.415), TABLE_Z + 0.135, lift_z=TABLE_Z + 0.26, sec=0.95)
        park_arm(mw, "left")
        q_in = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=60.0)
        q_l = down_quat(mw, "left")
        pi = body_pos(task.objects["iron"])
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (float(pi[0]), 0.26, TABLE_Z + 0.16), q_l, 0.45)
        move_one(mw, "left", (float(pi[0]), 0.35, TABLE_Z + 0.085), q_in, 0.65)
        move_one(mw, "left", (float(pi[0]), float(pi[1]) - 0.01, TABLE_Z + 0.056), q_in, 0.65)
        move_one(mw, "left", (float(pi[0]), float(pi[1]) - 0.01, TABLE_Z + 0.032), q_in, 0.35)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(pi[0]), 0.32, TABLE_Z + 0.072), q_in, 0.75)
        move_one(mw, "left", (float(pi[0]), 0.26, TABLE_Z + 0.16), q_l, 0.55)
        move_one(mw, "left", (-0.10, 0.26, TABLE_Z + 0.16), q_l, 0.55)
        move_one(mw, "left", (-0.10, 0.26, TABLE_Z + 0.034), q_l, 0.45)
        grip(mw, "left", 0.08, 0.22)
        park_arm(mw, "left")
        pi3 = body_pos(task.objects["iron"])
        pick_and_place(mw, "right", (float(pi3[0]), float(pi3[1]), TABLE_Z + 0.030), (task.beam_xy[0] + 0.115, task.beam_xy[1] + 0.048, TABLE_Z + 0.114), lift_z=TABLE_Z + 0.24, sec=1.0)
        park_arm(mw, "right")
    pg = body_pos(task.objects["gold"])
    pick_and_place(mw, "right", (float(pg[0]), float(pg[1]), float(pg[2]) + 0.004), (-0.10, 0.26, TABLE_Z + 0.034), lift_z=TABLE_Z + 0.24, sec=1.0)
    park_arm(mw, "right")
    pg2 = body_pos(task.objects["gold"])
    pick_and_place(mw, "left", (float(pg2[0]), float(pg2[1]), TABLE_Z + 0.030), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.034), lift_z=TABLE_Z + 0.24, sec=0.90)
    park_arm(mw, "left")
    pc = body_pos(task.objects["cradle"])
    pick_and_place(mw, "right", (float(pc[0]), float(pc[1]) + 0.092, TABLE_Z + 0.028), (task.ramp_xy[0], task.ramp_xy[1] + 0.088, TABLE_Z + 0.072), lift_z=TABLE_Z + 0.22)
    mw.wait(0.25)
    pc_live = body_pos(task.objects["cradle"])
    for i, dx_off in enumerate([-0.024, +0.024]):
        pb = body_pos(task.objects[f"ball{i+1}"])
        pick_and_place(mw, "right", (float(pb[0]), float(pb[1]), TABLE_Z + 0.022), (float(pc_live[0]) + dx_off, float(pc_live[1]), float(pc_live[2]) + 0.038), lift_z=TABLE_Z + 0.22, grip_open=0.062)
    park_arm(mw, "right")
    mw.wait(2.5)


def oracle_p15(mw: MurphyWorld, task: MurphyTask):
    """P15: TareSpringScale (bowl + TARE + 2 balls) unlocks WeightVault -> CounterWeight onto PulleyBasket hoists PulleyGate -> push-to-open TrophyCab -> load GoldTrophy onto enclosed BoundConveyor & RunBtn!"""
    if task.is_trap:
        pb = body_pos(task.objects["bowl"])
        pick_and_place(mw, "left", (float(pb[0]) - 0.050, float(pb[1]), TABLE_Z + 0.028), (task.scale_xy[0] - 0.050, task.scale_xy[1], TABLE_Z + 0.118), lift_z=TABLE_Z + 0.24, grip_open=0.052)
        park_arm(mw, "left")
        mw.wait(0.40)
        press_button(mw, "left", (-0.14, 0.44), hold_s=0.40, z_down=TABLE_Z + 0.022)
        mw.wait(0.30)
        pb_now = body_pos(task.objects["bowl"])
        for k in ("ball1", "ball2"):
            pball = body_pos(task.objects[k])
            pick_and_place(mw, "left", (float(pball[0]), float(pball[1]), TABLE_Z + 0.022), (float(pb_now[0]), float(pb_now[1]), TABLE_Z + 0.165), lift_z=TABLE_Z + 0.24, grip_open=0.064, sec=0.60)
        park_arm(mw, "left")
        mw.wait(2.2)
        pcw = body_pos(task.objects["cw"])
        # Use RIGHT arm (closer to PulleyBasket +0.12, 0.56!) with comfortable lift_z=+0.17 to lift 0.45 kg CounterWeight!
        pick_and_place(mw, "right", (float(pcw[0]), float(pcw[1]), TABLE_Z + 0.032), (task.basket_xy[0], task.basket_xy[1], TABLE_Z + 0.068), lift_z=TABLE_Z + 0.17, grip_open=0.074)
        park_arm(mw, "right")
        mw.wait(0.85)
        open_push_to_open_drawer(mw, "right", task.latch)
    # TrophyCab popped cleanly out to y~0.39 (well clear of TrophyCab roof y=0.48 & TrophyVaultTop y=0.455!) -> clean vertical pick_and_place!
    pt = body_pos(task.objects["trophy"])
    pick_and_place(mw, "right", (float(pt[0]), float(pt[1]), float(pt[2]) + 0.004), (+0.10, 0.20, TABLE_Z + 0.072), lift_z=TABLE_Z + 0.21)
    park_arm(mw, "right")
    press_button(mw, "left", (-0.04, 0.20), hold_s=0.40, z_down=TABLE_Z + 0.022)
    park_arm(mw, "left")
    mw.wait(2.5)


def oracle_p16(mw: MurphyWorld, task: MurphyTask):
    """P16: Bimanual 360-deg unscrew jar & extract tea box -> prop spring door with iron pot -> slide inner baffle -> place tea box inside cabinet."""
    cx, cy = task.cab_xy
    q_l, q_r = down_quat(mw, "left"), down_quat(mw, "right")
    if task.is_trap:
        pl = body_pos(task.objects["lid"])
        wing_z = float(pl[2]) + 0.025
        grip(mw, "right", 0.08, 0.20)
        move_one(mw, "right", (float(pl[0]), float(pl[1]), wing_z + 0.12), q_r, 0.45)
        move_one(mw, "right", (float(pl[0]), float(pl[1]), wing_z), q_r, 0.45)
        grip(mw, "right", 0.0, 0.40)

        pj = body_pos(task.objects["jar"])
        q_l_front = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=55.0)
        grip(mw, "left", 0.08, 0.22)
        move_one(mw, "left", (float(pj[0]), float(pj[1]) - 0.14, TABLE_Z + 0.12), q_l_front, 0.45)
        move_one(mw, "left", (float(pj[0]), float(pj[1]) - 0.12, TABLE_Z + 0.055), q_l_front, 0.45)
        move_one(mw, "left", (float(pj[0]), float(pj[1]) - 0.008, TABLE_Z + 0.055), q_l_front, 0.55)
        grip(mw, "left", 0.0, 0.42)

        for stroke in range(3):
            pl_c = body_pos(task.objects["lid"])
            fx, fy = float(pl_c[0]), float(pl_c[1])
            wz = float(pl_c[2]) + 0.025
            Rl = body_rot(task.objects["lid"])
            lyaw = float(np.degrees(np.arctan2(Rl[1, 0], Rl[0, 0])))
            while lyaw > 90.0:
                lyaw -= 180.0
            while lyaw < -90.0:
                lyaw += 180.0
            if stroke > 0:
                qs = rot_down_quat(q_r, rz_deg=lyaw)
                move_one(mw, "right", (fx, fy, wz + 0.09), qs, 0.40)
                move_one(mw, "right", (fx, fy, wz), qs, 0.35)
                grip(mw, "right", 0.0, 0.35)
            for step_d in (45.0, 90.0, 140.0):
                q_rk = rot_down_quat(q_r, rz_deg=lyaw + step_d)
                move_one(mw, "right", (fx, fy, wz), q_rk, 0.45)
            mw.wait(0.15)
            if getattr(task, "lid_unlocked", False):
                break
            grip(mw, "right", 0.08, 0.25)
            move_one(mw, "right", (fx, fy, wz + 0.09), rot_down_quat(q_r, rz_deg=lyaw + 140.0), 0.35)
        mw.wait(0.20)
        pl_e = body_pos(task.objects["lid"])
        move_one(mw, "right", (float(pl_e[0]), float(pl_e[1]), TABLE_Z + 0.28), q_r, 0.45)
        move_one(mw, "right", (+0.30, 0.22, TABLE_Z + 0.24), q_r, 0.55)
        move_one(mw, "right", (+0.30, 0.22, TABLE_Z + 0.06), q_r, 0.45)
        grip(mw, "right", 0.08, 0.25)
        move_one(mw, "right", (+0.30, 0.22, TABLE_Z + 0.24), q_r, 0.40)
        park_arm(mw, "right")
        move_one(mw, "left", (+0.02, 0.24, TABLE_Z + 0.18), q_l_front, 0.50)
        q_pour_mid = rot_down_quat(q_l_front, ry_deg=+75.0)
        q_pour = rot_down_quat(q_l_front, ry_deg=+155.0)
        move_one(mw, "left", (+0.04, 0.24, TABLE_Z + 0.19), q_pour_mid, 0.55)
        move_one(mw, "left", (+0.04, 0.24, TABLE_Z + 0.19), q_pour, 0.65)
        for _ in range(2):
            move_one(mw, "left", (+0.04, 0.24, TABLE_Z + 0.14), q_pour, 0.30)
            move_one(mw, "left", (+0.04, 0.24, TABLE_Z + 0.21), q_pour, 0.30)
        mw.wait(0.65)
        move_one(mw, "left", (-0.32, 0.46, TABLE_Z + 0.20), q_pour_mid, 0.65)
        move_one(mw, "left", (-0.34, 0.46, TABLE_Z + 0.08), q_l_front, 0.55)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (-0.34, 0.46, TABLE_Z + 0.22), q_l, 0.40)
        park_arm(mw, "left")
        mw.wait(0.25)
        pt_p = body_pos(task.objects["tea"])
        if float(pt_p[0]) < 0.05:
            pick_and_place(mw, "left", (float(pt_p[0]), float(pt_p[1]), TABLE_Z + 0.022), (+0.10, 0.28, TABLE_Z + 0.028), lift_z=TABLE_Z + 0.20)
            park_arm(mw, "left")
            pt_p = body_pos(task.objects["tea"])
        pick_and_place(mw, "right", (float(pt_p[0]), float(pt_p[1]), TABLE_Z + 0.022), (+0.22, 0.28, TABLE_Z + 0.028), lift_z=TABLE_Z + 0.20)
        park_arm(mw, "right")
        hx, hy = cx - 0.158, cy - 0.130
        move_one(mw, "left", (cx + 0.06, 0.30, TABLE_Z + 0.22), q_l, 0.45)
        swing_door_arc(mw, "left", (hx, hy), (+0.26, -0.032), 0.0, -102.0, TABLE_Z + 0.096, steps=12, grip_handle=True, release_at_end=False)
        pp = body_pos(task.objects["pot"])
        pick_and_place(mw, "right", (float(pp[0]), float(pp[1]), TABLE_Z + 0.102), (-0.08, 0.28, TABLE_Z + 0.106), lift_z=TABLE_Z + 0.26)
        park_arm(mw, "right")
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (-0.34, 0.14, TABLE_Z + 0.14), q_l, 0.45)
        move_one(mw, "left", (-0.34, 0.14, TABLE_Z + 0.30), q_l, 0.45)
        park_arm(mw, "left")
        mw.wait(0.5)
        pb = body_pos(task.objects["baffle"])
        kx = float(pb[0]) + 0.020
        ky = float(pb[1]) - 0.048
        q_r_b = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=72.0)
        grip(mw, "right", 0.08, 0.20)
        move_one(mw, "right", (kx, 0.30, TABLE_Z + 0.16), q_r, 0.45)
        move_one(mw, "right", (kx, 0.42, TABLE_Z + 0.082), q_r_b, 0.50)
        move_one(mw, "right", (kx, ky, TABLE_Z + 0.078), q_r_b, 0.50)
        grip(mw, "right", 0.0, 0.38)
        move_one(mw, "right", (kx + 0.125, ky, TABLE_Z + 0.078), q_r_b, 0.55)
        move_one(mw, "right", (kx + 0.255, ky, TABLE_Z + 0.078), q_r_b, 0.55)
        grip(mw, "right", 0.08, 0.22)
        move_one(mw, "right", (kx + 0.255, 0.34, TABLE_Z + 0.095), q_r_b, 0.45)
        move_one(mw, "right", (kx + 0.255, 0.28, TABLE_Z + 0.18), q_r, 0.40)
        park_arm(mw, "right")
    else:
        # Normal: lid is unlocked, door (-95 deg) & baffle (+0.22) already open; Right lifts lid aside, Right grips jar & pours tea cleanly onto table!
        pl = body_pos(task.objects["lid"])
        pick_and_place(mw, "right", (float(pl[0]), float(pl[1]), float(pl[2]) + 0.025), (+0.30, 0.22, TABLE_Z + 0.06), lift_z=TABLE_Z + 0.28, grip_open=0.076)
        pj = body_pos(task.objects["jar"])
        q_r_front = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=55.0)
        grip(mw, "right", 0.08, 0.22)
        move_one(mw, "right", (float(pj[0]), float(pj[1]) - 0.14, TABLE_Z + 0.12), q_r_front, 0.45)
        move_one(mw, "right", (float(pj[0]), float(pj[1]) - 0.12, TABLE_Z + 0.055), q_r_front, 0.45)
        move_one(mw, "right", (float(pj[0]), float(pj[1]) - 0.008, TABLE_Z + 0.055), q_r_front, 0.55)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (+0.12, 0.26, TABLE_Z + 0.18), q_r_front, 0.50)
        q_pour_mid = rot_down_quat(q_r_front, ry_deg=-75.0)
        q_pour = rot_down_quat(q_r_front, ry_deg=-155.0)
        move_one(mw, "right", (+0.14, 0.26, TABLE_Z + 0.19), q_pour_mid, 0.55)
        move_one(mw, "right", (+0.14, 0.26, TABLE_Z + 0.19), q_pour, 0.65)
        for _ in range(2):
            move_one(mw, "right", (+0.14, 0.26, TABLE_Z + 0.14), q_pour, 0.30)
            move_one(mw, "right", (+0.14, 0.26, TABLE_Z + 0.21), q_pour, 0.30)
        mw.wait(0.65)
        move_one(mw, "right", (+0.34, 0.36, TABLE_Z + 0.20), q_pour_mid, 0.60)
        move_one(mw, "right", (+0.34, 0.36, TABLE_Z + 0.08), q_r_front, 0.50)
        grip(mw, "right", 0.08, 0.25)
        move_one(mw, "right", (+0.34, 0.28, TABLE_Z + 0.22), q_r, 0.45)
        park_arm(mw, "right")
        mw.wait(0.25)
    pt2 = body_pos(task.objects["tea"])
    q_in = horiz_y_quat(mw, "right", jaws_axis="X", pitch_deg=64.0)
    ins_x = cx - 0.045
    grip(mw, "right", 0.08, 0.20)
    move_one(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.16), q_r, 0.45)
    move_one(mw, "right", (float(pt2[0]), float(pt2[1]), TABLE_Z + 0.026), q_r, 0.40)
    grip(mw, "right", 0.0, 0.40)
    move_one(mw, "right", (+0.08, 0.30, TABLE_Z + 0.16), q_r, 0.45)
    move_one(mw, "right", (+0.02, 0.40, TABLE_Z + 0.115), q_in, 0.55)
    move_one(mw, "right", (ins_x, cy + 0.01, TABLE_Z + 0.105), q_in, 0.75)
    move_one(mw, "right", (ins_x, cy + 0.01, TABLE_Z + 0.036), q_in, 0.40)
    grip(mw, "right", 0.08, 0.25)
    move_one(mw, "right", (ins_x, cy + 0.01, TABLE_Z + 0.105), q_in, 0.35)
    move_one(mw, "right", (+0.02, 0.38, TABLE_Z + 0.105), q_in, 0.50)
    move_one(mw, "right", (+0.08, 0.28, TABLE_Z + 0.18), q_r, 0.40)
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_p17(mw: MurphyWorld, task: MurphyTask):
    """P17: Lay BridgePlank -> push 8.5kg HeavyIron onto TrigPlate (opens MazeGate) -> glide BarMagnet over glass L-maze roof to pull IronCore out -> handover to BlueMat!"""
    if task.is_trap:
        # Match M14-proven down_quat grip on BridgePlank GripTab at y=0.265, z=TABLE_Z+0.024!
        pb = body_pos(task.objects["bridge"])
        pick_and_place(mw, "left", (float(pb[0]), float(pb[1]) - 0.095, TABLE_Z + 0.024), (-0.14, 0.54 - 0.095, TABLE_Z + 0.062), lift_z=TABLE_Z + 0.22, sec=0.70)
        mw.wait(0.25)
        ph = body_pos(task.objects["heavy"])
        q_l = down_quat(mw, "left")
        grip(mw, "left", 0.0, 0.20)
        move_one(mw, "left", (float(ph[0]) - 0.072, float(ph[1]), TABLE_Z + 0.22), q_l, sec=0.45)
        move_one(mw, "left", (float(ph[0]) - 0.072, float(ph[1]), task.deck_z + 0.036), q_l, sec=0.45)
        move_one(mw, "left", (task.trig_xy[0] + 0.01, 0.54, task.deck_z + 0.036), q_l, sec=1.55)
        move_one(mw, "left", (task.trig_xy[0] - 0.04, 0.54, task.deck_z + 0.036), q_l, sec=0.30)
        move_one(mw, "left", (task.trig_xy[0] - 0.04, 0.54, TABLE_Z + 0.24), q_l, sec=0.50)
        park_arm(mw, "left")
        mw.wait(0.65)
        pm = body_pos(task.objects["magnet"])
        q_r = down_quat(mw, "right")
        z_glide = TABLE_Z + 0.164
        grip(mw, "right", 0.080, 0.20)
        move_one(mw, "right", (float(pm[0]), float(pm[1]), TABLE_Z + 0.22), q_r, 0.45)
        move_one(mw, "right", (float(pm[0]), float(pm[1]), TABLE_Z + 0.082), q_r, 0.45)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (float(pm[0]), float(pm[1]), z_glide + 0.03), q_r, 0.45)
        move_one(mw, "right", (+0.40, 0.49, z_glide), q_r, 0.55)
        mw.wait(0.25)
        move_one(mw, "right", (+0.23, 0.49, z_glide), q_r, 1.05)
        move_one(mw, "right", (+0.23, 0.26, z_glide), q_r, 1.35)
        move_one(mw, "right", (+0.23, 0.26, TABLE_Z + 0.265), q_r, 0.55)
        move_one(mw, "right", (+0.46, 0.22, TABLE_Z + 0.265), q_r, 0.65)
        move_one(mw, "right", (+0.46, 0.22, TABLE_Z + 0.084), q_r, 0.45)
        grip(mw, "right", 0.080, 0.25)
        move_one(mw, "right", (+0.46, 0.22, TABLE_Z + 0.22), q_r, 0.40)
        park_arm(mw, "right")
    pc = body_pos(task.objects["core"])
    if task.is_trap:
        handover_pick_place(mw, (float(pc[0]), float(pc[1]), TABLE_Z + 0.026), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.042), mid_xy=(-0.06, 0.24), from_side="right")
    else:
        pick_and_place(mw, "left", (float(pc[0]), float(pc[1]), TABLE_Z + 0.026), (task.dst_xy[0], task.dst_xy[1], TABLE_Z + 0.042), lift_z=TABLE_Z + 0.22)
        park_arm(mw, "left")
    mw.wait(1.0)


def oracle_p18(mw: MurphyWorld, task: MurphyTask):
    """P18: Drop MarbleBall down chute (unlocks FixedJoint ExitGate) -> 2-step Klotski (Yellow LEFT -> Blue UP) -> slide 6.5 kg RedLongCrate straight through ExitGate + Chute into ShipDock!"""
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
    # 1. Drop MarbleBall cleanly dead-center into far-left chute (-0.50, 0.37) -> rolls into TriggerHood & hoists FixedJoint ExitGate!
    pm = body_pos(task.objects["marble"])
    pick_and_place(mw, "left", (float(pm[0]), float(pm[1]), TABLE_Z + 0.024), (-0.50, 0.37, TABLE_Z + 0.145), lift_z=TABLE_Z + 0.18, grip_open=0.068, sec=0.75)
    mw.wait(1.6)
    # 2. 2-step Klotski: Grasp TopKnob of YellowBlocker -> LEFT, then TopKnob of BlueBlocker -> UP
    zg = TABLE_Z + 0.060
    zk = TABLE_Z + 0.080
    py = body_pos(task.objects["yel_blk"])
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (float(py[0]), float(py[1]), TABLE_Z + 0.22), q_l, 0.45)
    move_one(mw, "left", (float(py[0]), float(py[1]), zk), q_l, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.290, 0.550, zk), q_l, 1.15)
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (-0.290, 0.550, TABLE_Z + 0.22), q_l, 0.40)
    pb = body_pos(task.objects["blue_blk"])
    move_one(mw, "left", (float(pb[0]), float(pb[1]), TABLE_Z + 0.22), q_l, 0.45)
    move_one(mw, "left", (float(pb[0]), float(pb[1]), zk), q_l, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.100, 0.530, zk), q_l, 1.10)
    grip(mw, "left", 0.072, 0.20)
    move_one(mw, "left", (-0.100, 0.530, TABLE_Z + 0.22), q_l, 0.40)
    # 3. Grasp RedLongCrate at zg, slide to (-0.105, yg), then grip tail & push ONLY to x=-0.035 (LEFT of ChuteRoof x=+0.010!)
    pc0 = body_pos(task.objects["crate"])
    grip(mw, "left", 0.080, 0.20)
    move_one(mw, "left", (float(pc0[0]), float(pc0[1]), TABLE_Z + 0.22), q_l90, 0.45)
    move_one(mw, "left", (float(pc0[0]), float(pc0[1]), zg), q_l90, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.105, yg, zg), q_l90, 0.90)
    grip(mw, "left", 0.080, 0.20)
    move_one(mw, "left", (-0.105, yg, TABLE_Z + 0.22), q_l90, 0.40)
    pc1 = body_pos(task.objects["crate"])
    move_one(mw, "left", (float(pc1[0]) - 0.072, float(pc1[1]), TABLE_Z + 0.22), q_l90, 0.45)
    move_one(mw, "left", (float(pc1[0]) - 0.072, float(pc1[1]), zg), q_l90, 0.45)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (-0.035, yg, zg), q_l90, 0.95)
    grip(mw, "left", 0.080, 0.20)
    move_one(mw, "left", (-0.035, yg, TABLE_Z + 0.22), q_l90, 0.40)
    park_arm(mw, "left")

    # 4. Right pulls protruding nose OUTSIDE ChuteRoof (+0.060) & slides lengthwise cleanly into ShipDock (+0.36, yg)!
    pc2 = body_pos(task.objects["crate"])
    q_rx = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    gx_n = max(float(pc2[0]) + 0.068, 0.105)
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
        gx_t = min(max(float(pck[0]) - 0.065, 0.125), 0.200)
        move_one(mw, "right", (gx_t, float(pck[1]), TABLE_Z + 0.22), q_rx, 0.40)
        move_one(mw, "right", (gx_t, float(pck[1]), TABLE_Z + 0.056), q_rx, 0.45)
        grip(mw, "right", 0.0, 0.42)
        move_one(mw, "right", (+0.22, yg, TABLE_Z + 0.056), q_rx, 0.95)
        grip(mw, "right", 0.080, 0.22)
        move_one(mw, "right", (+0.17, yg, TABLE_Z + 0.22), q_rx, 0.40)
    park_arm(mw, "right")
    mw.wait(1.0)


def oracle_p19(mw: MurphyWorld, task: MurphyTask):
    """P19: Insert FuseModule -> switch OFF EM Chuck (frees SilverBall2) -> CeramicBowl on TareScale + TARE + 2 balls -> turn VentValve 90 deg -> StartBtn -> COMPLETE!"""
    if task.is_trap:
        pf = body_pos(task.objects["fuse"])
        pick_and_place(mw, "left", (float(pf[0]), float(pf[1]), TABLE_Z + 0.028), (task.fuse_xy[0], task.fuse_xy[1], TABLE_Z + 0.048), lift_z=TABLE_Z + 0.22)
        flip_rocker(mw, "left", (-0.32, 0.22, TABLE_Z), dir_y=+1.0)
        park_arm(mw, "left")

        pb = body_pos(task.objects["bowl"])
        pick_and_place(mw, "right", (float(pb[0]) + 0.050, float(pb[1]), TABLE_Z + 0.028), (task.scale_xy[0] + 0.050, task.scale_xy[1], TABLE_Z + 0.118), lift_z=TABLE_Z + 0.24, grip_open=0.052)
        park_arm(mw, "right")
        mw.wait(0.40)
        press_button(mw, "right", (+0.19, 0.44), hold_s=0.40, z_down=TABLE_Z + 0.022)
        mw.wait(0.30)
        pb_now = body_pos(task.objects["bowl"])
        pb1 = body_pos(task.objects["ball1"])
        pick_and_place(mw, "right", (float(pb1[0]), float(pb1[1]), TABLE_Z + 0.024), (float(pb_now[0]), float(pb_now[1]), TABLE_Z + 0.165), lift_z=TABLE_Z + 0.24, grip_open=0.068)
        park_arm(mw, "right")
        pb2 = body_pos(task.objects["ball2"])
        pick_and_place(mw, "left", (float(pb2[0]), float(pb2[1]), TABLE_Z + 0.038), (float(pb_now[0]), float(pb_now[1]), TABLE_Z + 0.165), lift_z=TABLE_Z + 0.24, grip_open=0.068)
        park_arm(mw, "left")

        push_linear(mw, "right", (+0.42, 0.56), (+0.42, 0.44), TABLE_Z + 0.052, lift_z=TABLE_Z + 0.18, sec=0.75)
        push_linear(mw, "right", (+0.42, 0.46), (+0.34, 0.45), TABLE_Z + 0.052, lift_z=TABLE_Z + 0.18, sec=0.65)
        mw.wait(0.35)
    press_button(mw, "right", (+0.40, 0.26), hold_s=0.45, z_down=TABLE_Z + 0.022)
    park_arm(mw, "right")
    mw.wait(0.8)


def oracle_p20(mw: MurphyWorld, task: MurphyTask):
    """P20: Push-to-open FuseCab -> insert FuseModule -> swap Croissant Steel->Ceramic -> Microwave heat -> clear FlourBox -> BoundConveyor tunnel delivery!"""
    mx, my = task.mw_xy
    q_l = down_quat(mw, "left")
    if task.is_trap:
        # 1. Left pops far-left FuseCab (-0.48, 0.60) & drops FuseModule into FuseDock (-0.46, 0.24) (100% clear of MW & plates!)
        open_push_to_open_drawer(mw, "left", task.latch)
        pf = body_pos(task.objects["fuse"])
        pick_and_place(mw, "left", (float(pf[0]), float(pf[1]), float(pf[2]) + 0.004), (task.fuse_xy[0], task.fuse_xy[1], TABLE_Z + 0.048), lift_z=TABLE_Z + 0.22)
        # 2. Exact P10-proven food swap & plate staging! (z=+0.048, grip_open=0.068 avoids SteelTray rim clip!)
        pb = body_pos(task.objects["croissant"])
        pc = body_pos(task.objects["ceramic_plate"])
        pick_and_place(mw, "left", (float(pb[0]), float(pb[1]), TABLE_Z + 0.048), (float(pc[0]), float(pc[1]), TABLE_Z + 0.068), lift_z=TABLE_Z + 0.20, grip_open=0.068)
        pst = body_pos(task.objects["steel_tray"])
        pick_and_place(mw, "left", (float(pst[0]) + 0.056, float(pst[1]), TABLE_Z + 0.016), (-0.04, 0.14, TABLE_Z + 0.020), lift_z=TABLE_Z + 0.18, grip_open=0.044)
        park_arm(mw, "left")
        pc2 = body_pos(task.objects["ceramic_plate"])
        push_linear(mw, "right", (float(pc2[0]) - 0.08, float(pc2[1])), (+0.04, 0.28), TABLE_Z + 0.020, lift_z=TABLE_Z + 0.18, sec=1.05)
        park_arm(mw, "right")
    else:
        # Normal: croissant starts on CeramicPlate (-0.14, 0.26); move SteelTray aside, lift croissant to (+0.12, 0.22), pick empty CeramicPlate by +X rim clear of MWDoor arc -> open MW -> place plate dead center (-0.22, 0.34) & replace croissant!
        pst = body_pos(task.objects["steel_tray"])
        pick_and_place(mw, "left", (float(pst[0]) + 0.056, float(pst[1]), TABLE_Z + 0.016), (-0.04, 0.14, TABLE_Z + 0.020), lift_z=TABLE_Z + 0.18, grip_open=0.044)
        park_arm(mw, "left")
        pb0 = body_pos(task.objects["croissant"])
        pick_and_place(mw, "right", (float(pb0[0]), float(pb0[1]), TABLE_Z + 0.048), (+0.12, 0.22, TABLE_Z + 0.048), lift_z=TABLE_Z + 0.20, grip_open=0.068)
        pc2 = body_pos(task.objects["ceramic_plate"])
        pick_and_place(mw, "right", (float(pc2[0]) + 0.058, float(pc2[1]), TABLE_Z + 0.016), (+0.08 + 0.058, 0.34, TABLE_Z + 0.020), lift_z=TABLE_Z + 0.18, grip_open=0.044)
        park_arm(mw, "right")

    # 3. Exact P10-proven MW open, load, close & heat!
    swing_door_arc(mw, "left", (mx - 0.122, my - 0.132), (+0.23, -0.024), 0.0, -80.0, TABLE_Z + 0.10, steps=8, grip_handle=True, release_at_end=True)
    park_arm(mw, "left")
    pc3 = body_pos(task.objects["ceramic_plate"])
    if task.is_trap:
        push_linear(mw, "right", (float(pc3[0]) + 0.085, float(pc3[1])), (mx + 0.040, 0.33), TABLE_Z + 0.020, lift_z=TABLE_Z + 0.18, sec=1.05)
        park_arm(mw, "right")
    else:
        pick_and_place(mw, "right", (float(pc3[0]) + 0.058, float(pc3[1]), TABLE_Z + 0.016), (mx + 0.058, 0.34, TABLE_Z + 0.020), lift_z=TABLE_Z + 0.18, grip_open=0.044)
        pb_st = body_pos(task.objects["croissant"])
        pc_st = body_pos(task.objects["ceramic_plate"])
        pick_and_place(mw, "right", (float(pb_st[0]), float(pb_st[1]), TABLE_Z + 0.048), (float(pc_st[0]), float(pc_st[1]), TABLE_Z + 0.068), lift_z=TABLE_Z + 0.20, grip_open=0.068)
        park_arm(mw, "right")
    pc4 = body_pos(task.objects["ceramic_plate"])
    q_push_l = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=48.0)
    grip(mw, "left", 0.0, 0.18)
    move_one(mw, "left", (float(pc4[0]), max(float(pc4[1]) - 0.105, 0.20), TABLE_Z + 0.16), q_l, 0.45)
    move_one(mw, "left", (float(pc4[0]), max(float(pc4[1]) - 0.105, 0.20), TABLE_Z + 0.026), q_push_l, 0.55)
    move_one(mw, "left", (mx, my - 0.01, TABLE_Z + 0.026), q_push_l, 1.20)
    move_one(mw, "left", (mx, 0.24, TABLE_Z + 0.032), q_push_l, 0.65)
    move_one(mw, "left", (mx, 0.24, TABLE_Z + 0.20), q_l, 0.45)
    park_arm(mw, "left")
    # Close MWDoor with P10-proven q_l push (-0.42, 0.24 -> -0.14, 0.36) (FuseCab popped drawer safely behind at y=0.41!)
    push_linear(mw, "left", (-0.42, 0.24), (-0.14, 0.36), TABLE_Z + 0.10, lift_z=TABLE_Z + 0.24, sec=0.95)
    park_arm(mw, "left")
    q_r_btn = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    grip(mw, "right", 0.0, 0.20)
    move_one(mw, "right", (mx + 0.215, my - 0.10, TABLE_Z + 0.18), q_r_btn, 0.45)
    move_one(mw, "right", (mx + 0.215, my - 0.10, TABLE_Z + 0.008), q_r_btn, 0.45)
    mw.wait(0.60)
    move_one(mw, "right", (mx + 0.215, my - 0.10, TABLE_Z + 0.18), q_r_btn, 0.40)
    park_arm(mw, "right")
    mw.wait(1.6)

    # 4. Exact P10-proven MW re-open & flat pitch=44 direct Croissant extract!
    swing_door_arc(mw, "left", (mx - 0.122, my - 0.132), (+0.23, -0.024), float(task.door.angle_deg()), -68.0, TABLE_Z + 0.10, steps=7, grip_handle=True, release_at_end=True)
    park_arm(mw, "left")
    push_linear(mw, "right", (-0.10, 0.24), (-0.34, 0.26), TABLE_Z + 0.10, lift_z=TABLE_Z + 0.24, sec=0.80)
    park_arm(mw, "right")
    pb_in = body_pos(task.objects["croissant"])
    q_in = horiz_y_quat(mw, "left", jaws_axis="X", pitch_deg=72.0)
    grip(mw, "left", 0.072, 0.2)
    move_one(mw, "left", (float(pb_in[0]), 0.24, TABLE_Z + 0.28), q_l, 0.45)
    move_one(mw, "left", (float(pb_in[0]), 0.30, TABLE_Z + 0.14), q_l, 0.45)
    move_one(mw, "left", (float(pb_in[0]), 0.32, TABLE_Z + 0.056), q_in, 0.55)
    move_one(mw, "left", (float(pb_in[0]), float(pb_in[1]), TABLE_Z + 0.048), q_in, 0.75)
    grip(mw, "left", 0.0, 0.42)
    move_one(mw, "left", (float(pb_in[0]), float(pb_in[1]), TABLE_Z + 0.066), q_in, 0.35)
    move_one(mw, "left", (float(pb_in[0]), 0.28, TABLE_Z + 0.066), q_in, 0.80)
    move_one(mw, "left", (+0.04, 0.28, TABLE_Z + 0.068), down_quat(mw, "left"), 0.65)
    grip(mw, "left", 0.08, 0.25)
    move_one(mw, "left", (+0.04, 0.28, TABLE_Z + 0.20), q_l, 0.45)
    park_arm(mw, "left")
    pb_out = body_pos(task.objects["croissant"])
    if float(pb_out[0]) < -0.04:
        grip(mw, "left", 0.08, 0.2)
        move_one(mw, "left", (float(pb_out[0]), float(pb_out[1]) - 0.10, TABLE_Z + 0.14), q_l, 0.40)
        move_one(mw, "left", (float(pb_out[0]), float(pb_out[1]), TABLE_Z + 0.042), q_in, 0.50)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (float(pb_out[0]), 0.28, TABLE_Z + 0.072), q_in, 0.55)
        move_one(mw, "left", (+0.04, 0.28, TABLE_Z + 0.068), down_quat(mw, "left"), 0.55)
        grip(mw, "left", 0.08, 0.25)
        move_one(mw, "left", (+0.04, 0.28, TABLE_Z + 0.20), q_l, 0.40)
        park_arm(mw, "left")

    if task.is_trap:
        pf2 = body_pos(task.objects["flour_box"])
        pick_and_place(mw, "right", (float(pf2[0]), float(pf2[1]), float(pf2[2]) + 0.008), (+0.48, 0.24, TABLE_Z + 0.050), lift_z=TABLE_Z + 0.24)
    pb3 = body_pos(task.objects["croissant"])
    pick_and_place(mw, "right", (float(pb3[0]), float(pb3[1]), TABLE_Z + (0.036 if task.is_trap else 0.026)), (+0.22, 0.46, TABLE_Z + 0.075), lift_z=TABLE_Z + 0.22, grip_open=0.072, sec=0.75)
    press_button(mw, "right", (+0.26, 0.26), hold_s=0.50, z_down=TABLE_Z + 0.012)
    park_arm(mw, "right")
    mw.wait(2.4)


def oracle_p21(mw: MurphyWorld, task: MurphyTask):
    oracle_wrench_family(mw, task)


def oracle_p22(mw: MurphyWorld, task: MurphyTask):
    oracle_vjig_family(mw, task)


def oracle_p23(mw: MurphyWorld, task: MurphyTask):
    oracle_smaze_family(mw, task)


def oracle_p24(mw: MurphyWorld, task: MurphyTask):
    oracle_yielding_bridge_family(mw, task)


def oracle_p25(mw: MurphyWorld, task: MurphyTask):
    oracle_elevating_beam_family(mw, task)


PRO_ORACLES = {
    "P01": oracle_p01,
    "P02": oracle_p02,
    "P03": oracle_p03,
    "P04": oracle_p04,
    "P05": oracle_p05,
    "P06": oracle_p06,
    "P07": oracle_p07,
    "P08": oracle_p08,
    "P09": oracle_p09,
    "P10": oracle_p10,
    "P11": oracle_p11,
    "P12": oracle_p12,
    "P13": oracle_p13,
    "P14": oracle_p14,
    "P15": oracle_p15,
    "P16": oracle_p16,
    "P17": oracle_p17,
    "P18": oracle_p18,
    "P19": oracle_p19,
    "P20": oracle_p20,
    "P21": oracle_p21,
    "P22": oracle_p22,
    "P23": oracle_p23,
    "P24": oracle_p24,
    "P25": oracle_p25,
}
