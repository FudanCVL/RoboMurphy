"""Reusable 14-DoF continuous-control primitives for RoboMurphy scripted demonstration oracles.

Every primitive moves Dual Franka Panda strictly through continuous 30 Hz IK / joint-drive
trajectories and parallel gripper actuation in 240 Hz PhysX — zero object teleportation!
"""

from __future__ import annotations

import inspect
import math
from typing import Sequence

import numpy as np

from robomurphy.sim.robot import TABLE_Z
from robomurphy.tasks.base import MurphyTask, body_pos
from robomurphy.world import MurphyWorld

TRACE_EVENTS: list[str] = []


def reset_trace():
    TRACE_EVENTS.clear()


def _caller_loc() -> str:
    for frame in inspect.stack()[2:10]:
        fn = frame.filename.rsplit("/", 1)[-1]
        if fn.startswith("oracles_"):
            return f"{fn}:{frame.lineno}"
    return "?"


def _record_move(mw: MurphyWorld, side: str, tgt: Sequence[float], st: str):
    act = mw.robot.arms[side].hand_pose()[0]
    err_mm = float(np.linalg.norm(act - np.asarray(tgt, dtype=np.float64)) * 1000.0)
    if st != "ok" or err_mm >= 14.0:
        TRACE_EVENTS.append(
            f"{_caller_loc()} {side[0].upper()} st={st} err={err_mm:.0f}mm "
            f"tgt={[round(float(x),3) for x in tgt]} act={[round(float(x),3) for x in act]}"
        )


def down_quat(mw: MurphyWorld, side: str) -> list[float]:
    return list(mw.robot.down_quat_wxyz[side])


def rot_down_quat(dq_wxyz: Sequence[float], rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0) -> list[float]:
    from scipy.spatial.transform import Rotation

    r_base = Rotation.from_quat([dq_wxyz[1], dq_wxyz[2], dq_wxyz[3], dq_wxyz[0]])
    r_new = Rotation.from_euler("xyz", [math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)]) * r_base
    q = r_new.as_quat()
    return [float(q[3]), float(q[0]), float(q[1]), float(q[2])]


def horiz_y_quat(
    mw: MurphyWorld,
    side: str,
    jaws_axis: str = "X",
    pitch_deg: float = 72.0,
    yaw_deg: float = 0.0,
    jaw_deg: float | None = None,
) -> list[float]:
    """Gripper pitched horizontally toward +Y so panda_hand stays completely clear of cabinet/door fronts!

    jaws_axis='X': fingers open left/right along X (for vertical door handles & boxes).
    jaws_axis='Z': fingers open up/down along Z (for horizontal drawer & shutter handle bars).
    jaw_deg: optional explicit roll (e.g. 42 deg diagonal!) shrinking palm Z-extent to clear BOTH table & upper drawer!
    yaw_deg: optional world Z rotation (e.g. tracking a swinging hinged door).
    """
    from scipy.spatial.transform import Rotation

    dq = down_quat(mw, side)
    r_base = Rotation.from_quat([dq[1], dq[2], dq[3], dq[0]])
    if jaw_deg is not None:
        r_jaw = Rotation.from_euler("z", math.radians(jaw_deg))
    else:
        # Use -90 deg (puts Franka j7 near -0.785 rad dead-center instead of +2.36 rad near +2.897 hard stop!)
        r_jaw = Rotation.from_euler("z", math.radians(-90.0)) if jaws_axis.upper() == "Z" else Rotation.identity()
    r_pitch = Rotation.from_euler("x", math.radians(pitch_deg))
    r_yaw = Rotation.from_euler("z", math.radians(yaw_deg))
    r_new = r_yaw * r_pitch * r_jaw * r_base
    q = r_new.as_quat()
    return [float(q[3]), float(q[0]), float(q[1]), float(q[2])]


def move_one(mw: MurphyWorld, side: str, xyz: Sequence[float], quat: Sequence[float] | None = None, sec: float = 0.65) -> str:
    q = down_quat(mw, side) if quat is None else quat
    kw = {"left_target": (xyz, q)} if side == "left" else {"right_target": (xyz, q)}
    st = mw.move_arms_ik(**kw, seconds=sec)
    _record_move(mw, side, xyz, st[side])
    return st[side]


def move_both(
    mw: MurphyWorld,
    left_xyz: Sequence[float] | None = None,
    right_xyz: Sequence[float] | None = None,
    left_quat: Sequence[float] | None = None,
    right_quat: Sequence[float] | None = None,
    sec: float = 0.7,
) -> dict[str, str]:
    lt = None if left_xyz is None else (left_xyz, down_quat(mw, "left") if left_quat is None else left_quat)
    rt = None if right_xyz is None else (right_xyz, down_quat(mw, "right") if right_quat is None else right_quat)
    st = mw.move_arms_ik(left_target=lt, right_target=rt, seconds=sec)
    if left_xyz is not None:
        _record_move(mw, "left", left_xyz, st["left"])
    if right_xyz is not None:
        _record_move(mw, "right", right_xyz, st["right"])
    return st


def grip(mw: MurphyWorld, side: str, width_m: float, sec: float = 0.35):
    kw = {"left_width_m": width_m} if side == "left" else {"right_width_m": width_m}
    mw.set_grippers(**kw, seconds=sec)
    if width_m <= 0.03:
        w = float(mw.robot.arms[side].gripper_width())
        TRACE_EVENTS.append(f"{_caller_loc()} GRIP-{side[0].upper()} cmd={width_m:.3f} act_w={w:.4f}")


def park_arm(mw: MurphyWorld, side: str, sec: float = 0.50):
    x = -0.36 if side == "left" else +0.36
    move_one(mw, side, (x, 0.16, TABLE_Z + 0.34), down_quat(mw, side), sec=sec)


def pick_and_place(
    mw: MurphyWorld,
    side: str,
    src_xyz: Sequence[float],
    dst_xyz: Sequence[float],
    lift_z: float = TABLE_Z + 0.22,
    grip_close: float = 0.0,
    grip_open: float = 0.08,
    src_quat: Sequence[float] | None = None,
    dst_quat: Sequence[float] | None = None,
    sec: float = 0.55,
):
    qs = down_quat(mw, side) if src_quat is None else src_quat
    qd = qs if dst_quat is None else dst_quat
    grip(mw, side, grip_open, 0.22)
    move_one(mw, side, (src_xyz[0], src_xyz[1], lift_z), qs, sec=sec)
    move_one(mw, side, src_xyz, qs, sec=sec)
    grip(mw, side, grip_close, 0.38)
    move_one(mw, side, (src_xyz[0], src_xyz[1], lift_z), qs, sec=sec)
    move_one(mw, side, (dst_xyz[0], dst_xyz[1], lift_z), qd, sec=sec + 0.15)
    move_one(mw, side, dst_xyz, qd, sec=sec)
    grip(mw, side, grip_open, 0.30)
    move_one(mw, side, (dst_xyz[0], dst_xyz[1], lift_z), qd, sec=0.45)


def handover_pick_place(
    mw: MurphyWorld,
    src_xyz: Sequence[float],
    dst_xyz: Sequence[float],
    mid_xy: tuple[float, float] = (0.0, 0.32),
    lift_z: float = TABLE_Z + 0.22,
    from_side: str = "left",
    grip_close: float = 0.0,
):
    to_side = "right" if from_side == "left" else "left"
    pick_and_place(mw, from_side, src_xyz, (mid_xy[0], mid_xy[1], src_xyz[2] + 0.008), lift_z=lift_z, grip_close=grip_close)
    park_arm(mw, from_side)
    pick_and_place(mw, to_side, (mid_xy[0], mid_xy[1], src_xyz[2]), dst_xyz, lift_z=lift_z, grip_close=grip_close)


def push_linear(
    mw: MurphyWorld,
    side: str,
    p0_xy: Sequence[float],
    p1_xy: Sequence[float],
    z: float,
    lift_z: float = TABLE_Z + 0.18,
    sec: float = 0.9,
    quat: Sequence[float] | None = None,
):
    q = down_quat(mw, side) if quat is None else quat
    grip(mw, side, 0.0, 0.22)
    move_one(mw, side, (p0_xy[0], p0_xy[1], lift_z), q, sec=0.5)
    move_one(mw, side, (p0_xy[0], p0_xy[1], z), q, sec=0.45)
    move_one(mw, side, (p1_xy[0], p1_xy[1], z), q, sec=sec)
    move_one(mw, side, (p1_xy[0], p1_xy[1], lift_z), q, sec=0.4)


def press_button(mw: MurphyWorld, side: str, xy: Sequence[float], hold_s: float = 0.35, z_down: float = TABLE_Z + 0.025, press_z: float | None = None):
    if press_z is not None:
        z_down = press_z
    q = down_quat(mw, side)
    grip(mw, side, 0.0, 0.20)
    move_one(mw, side, (xy[0], xy[1], TABLE_Z + 0.16), q, sec=0.45)
    move_one(mw, side, (xy[0], xy[1], z_down), q, sec=0.40)
    mw.wait(hold_s)
    move_one(mw, side, (xy[0], xy[1], TABLE_Z + 0.16), q, sec=0.40)


def open_rotary_lock_drawer(mw: MurphyWorld, side: str, rot_drawer, pull_m: float = 0.165):
    """Turn RotaryLockDrawer's front cam-lock lever 90 deg DOWN (+90 deg -> completely clear of open drawer top!) to unlock, then pull drawer straight open!"""
    hx, hy, hz = rot_drawer.handle_world_init
    q_d = down_quat(mw, side)
    if rot_drawer.locked and not rot_drawer.unlocked:
        # Sweep downward on +X lever knob (hx + 0.044, hy - 0.008) to rotate cam handle +90 deg cleanly (clears table by 2.8 cm!)
        grip(mw, side, 0.0, 0.18)
        move_one(mw, side, (hx + 0.044, hy - 0.008, hz + 0.085), q_d, sec=0.40)
        move_one(mw, side, (hx + 0.044, hy - 0.008, hz + 0.028), q_d, sec=0.38)
        move_one(mw, side, (hx + 0.026, hy - 0.008, hz - 0.048), q_d, sec=0.72)
        move_one(mw, side, (hx + 0.026, hy - 0.075, hz + 0.10), q_d, sec=0.40)
        mw.wait(0.30)
    ang_now = rot_drawer.handle.angle_deg()
    z_grip = hz - 0.022 if ang_now > 0 else hz + 0.022
    pull_front_handle(
        mw, side,
        (hx, hy - 0.004, z_grip),
        (0.0, -pull_m, 0.0),
        jaws_axis="X",
        pitch_deg=32.0,
        approach_dy=-0.085,
        release_at_end=True,
        sec=1.10,
        open_w=0.072,
    )


def open_push_to_open_drawer(mw: MurphyWorld, side: str, push_latch, extra_pull_m: float = 0.0):
    """Push PushToOpenLatch proud front panel inward (+Y ~1.5 cm) with straight down_quat fist (100% IK-reachable across full table & clears cabinet shell!) so it springs open!"""
    from robomurphy.tasks.base import body_pos

    pd = body_pos(push_latch.drawer.body)
    fx, fy, fz = float(pd[0]), float(push_latch.front_world_y), float(push_latch.center_z)
    q_d = down_quat(mw, side)
    grip(mw, side, 0.0, 0.18)
    move_one(mw, side, (fx, fy - 0.070, fz + 0.14), q_d, sec=0.40)
    move_one(mw, side, (fx, fy - 0.070, fz), q_d, sec=0.40)
    # Push straight +Y inward ~1.8 cm (finger front face leads TCP by ~1.3 cm -> front moves +2.0 cm > 0.8 cm click trigger while hand stays completely clear of cabinet roof!)
    move_one(mw, side, (fx, fy + 0.012, fz), q_d, sec=0.55)
    # Retract cleanly straight -Y so spring pops drawer ALL THE WAY outward!
    move_one(mw, side, (fx, fy - 0.16, fz), q_d, sec=0.40)
    move_one(mw, side, (fx, fy - 0.16, fz + 0.16), q_d, sec=0.40)
    mw.wait(1.05)
    if extra_pull_m > 0.01:
        pd2 = body_pos(push_latch.drawer.body)
        q_d90 = rot_down_quat(q_d, rz_deg=90.0)
        grip(mw, side, 0.060, 0.20)
        fy2 = float(pd2[1]) - (float(pd[1]) - fy)
        move_one(mw, side, (fx, fy2, fz + 0.12), q_d90, sec=0.40)
        move_one(mw, side, (fx, fy2, fz + 0.036), q_d90, sec=0.40)
        grip(mw, side, 0.0, 0.35)
        move_one(mw, side, (fx, fy2 - extra_pull_m, fz + 0.036), q_d90, sec=0.70)
        grip(mw, side, 0.075, 0.22)
        move_one(mw, side, (fx, fy2 - extra_pull_m, fz + 0.16), q_d, sec=0.40)


def spin_carousel(mw: MurphyWorld, side: str, carousel, target_deg: float = 155.0):
    """Spin 6-peg RotatableCarousel CW strictly inside its unobstructed front open arc ([-96, -16] deg, 100% clear of rear roof!)."""
    cx, cy = carousel.center_xy
    r_peg = carousel.radius - 0.016
    q = down_quat(mw, side)
    for _ in range(5):
        cur_deg = carousel.angle_deg()
        if abs(cur_deg) >= target_deg:
            break
        # Find peg strictly inside unobstructed front arc [-58, -14] deg (closest to -26 deg) -> sweep CW to -94 deg!
        cands = [((b + cur_deg + 180.0) % 360.0) - 180.0 for b in (-30.0, -90.0, 30.0, 90.0, 150.0, 210.0)]
        in_arc = [a for a in cands if -62.0 <= a <= -14.0]
        best_a = min(in_arc, key=lambda a: abs(a - (-26.0))) if in_arc else min(cands, key=lambda a: abs(a - (-30.0)))
        a0 = math.radians(best_a)
        p0x, p0y = cx + r_peg * math.cos(a0), cy + r_peg * math.sin(a0)
        grip(mw, side, 0.064, 0.18)
        move_one(mw, side, (p0x, p0y, TABLE_Z + 0.19), q, sec=0.38)
        move_one(mw, side, (p0x, p0y, TABLE_Z + 0.068), q, sec=0.38)
        grip(mw, side, 0.0, 0.32)
        sweep = math.radians(min(66.0, max(38.0, best_a - (-96.0))))
        for s in (0.35, 0.70, 1.0):
            ang = a0 - sweep * s
            move_one(mw, side, (cx + r_peg * math.cos(ang), cy + r_peg * math.sin(ang), TABLE_Z + 0.068), q, sec=0.30)
        grip(mw, side, 0.068, 0.18)
        ang_end = a0 - sweep
        move_one(mw, side, (cx + r_peg * math.cos(ang_end), cy + r_peg * math.sin(ang_end), TABLE_Z + 0.19), q, sec=0.35)


def flip_crevice_switch_with_rod(

    mw: MurphyWorld,
    side: str,
    rod_prim,
    sw_xy: Sequence[float],
    stage_xy: Sequence[float],
    park_drop_xy: Sequence[float],
    rod_half_len: float = 0.19,
    rx_deg: float = -38.0,
    sw_obj=None,
    grip_back: float = 0.08,
    z_low_off: float = 0.088,
    z_hi_cap: float = 1.12,
    z_low_cap: float = 1.09,
):
    """Flip a deep crevice RockerSwitch using P09-proven ONE-ARM down_quat + rx_deg nose-down tilt (ZERO mid-air handover, hand hovers above CreviceWall in dead-center workspace!)."""
    from robomurphy.tasks.base import body_pos, body_rot

    q_s0 = down_quat(mw, side)
    q_poke = rot_down_quat(q_s0, rx_deg=rx_deg)
    pr = body_pos(rod_prim)
    gx, gy = float(pr[0]), float(pr[1]) - grip_back
    grip(mw, side, 0.076, 0.20)
    move_one(mw, side, (gx, gy, TABLE_Z + 0.18), q_s0, sec=0.45)
    move_one(mw, side, (gx, gy, TABLE_Z + 0.022), q_s0, sec=0.45)
    grip(mw, side, 0.0, 0.42)
    w_act = float(mw.robot.arms[side].gripper_width())
    # 2. Lift straight UP & tilt nose-down rx_deg (EXACT b44 P09-PROVEN pwr_ok=True!)
    move_one(mw, side, (gx, max(gy, 0.32), TABLE_Z + 0.30), q_poke, sec=0.65)
    mw.wait(0.15)
    def _live_tip():
        rp_l = body_pos(rod_prim)
        rR_l = body_rot(rod_prim)
        ay_l = rR_l[:, 1]
        # Rod tilts nose-down (rx_deg < 0), so the working tip ALWAYS points downward (-Z)!
        if ay_l[2] > 0:
            ay_l = -ay_l
        return rp_l, rp_l + rod_half_len * ay_l
    hand_p = mw.robot.arms[side].hand_pose()[0]
    _, tip_w = _live_tip()
    tip_off = tip_w - hand_p
    sw_x, sw_y = float(sw_xy[0]), float(sw_xy[1])
    # 3. CLOSED-LOOP SERVO (EXACT b44 P09-PROVEN pwr_ok=True!!): NO 0.30 clamp on tgt_pre (avoids CreviceWall hit!), tgt_pre/tgt_hi at z+0.195, tgt_hi2<=1.06, tgt_low<=1.04!
    tgt_pre = np.array([sw_x, sw_y - 0.22, TABLE_Z + 0.195]) - tip_off
    tgt_hi = np.array([sw_x, sw_y + 0.055, TABLE_Z + 0.195]) - tip_off
    move_one(mw, side, tgt_pre.tolist(), q_poke, sec=0.70)
    move_one(mw, side, tgt_hi.tolist(), q_poke, sec=0.65)
    mw.wait(0.10)
    hand_hi = mw.robot.arms[side].hand_pose()[0]
    _, tip_hi = _live_tip()
    tip_off_live = tip_hi - hand_hi
    tgt_hi2 = np.array([sw_x, sw_y + 0.055, TABLE_Z + 0.195]) - tip_off_live
    tgt_hi2[1] = min(float(tgt_hi2[1]), 0.68)
    tgt_hi2[2] = min(float(tgt_hi2[2]), z_hi_cap)
    tgt_low = np.array([sw_x, sw_y + 0.055, TABLE_Z + z_low_off]) - tip_off_live
    tgt_low[1] = min(float(tgt_low[1]), 0.68)
    tgt_low[2] = min(float(tgt_low[2]), z_low_cap)
    move_one(mw, side, tgt_hi2.tolist(), q_poke, sec=0.55)
    move_one(mw, side, tgt_low.tolist(), q_poke, sec=0.55)
    _, tip_low = _live_tip()
    # CRITICAL: Anchor pull Z to ACTUAL hand_z at tgt_low (flat pull when z_low_off < 0.05 so tip sweeps horizontally through paddle instead of smashing downward!)
    act_low = mw.robot.arms[side].hand_pose()[0]
    dz_pull = 0.0 if z_low_off < 0.05 else -0.028
    tgt_pull = np.array([sw_x - float(tip_off_live[0]), float(act_low[1]) - 0.16, float(act_low[2]) + dz_pull])
    move_one(mw, side, tgt_pull.tolist(), q_poke, sec=0.90)
    _, tip_pul = _live_tip()
    if sw_obj is not None:
        TRACE_EVENTS.append(
            f"SW({side[0].upper()}) w={w_act:.4f} on={sw_obj.is_on} ang={sw_obj.hinge.angle_deg():.1f} "
            f"offL={np.round(tip_off_live,3).tolist()} tip_low={np.round(tip_low,3).tolist()} tip_pul={np.round(tip_pul,3).tolist()}"
        )
    move_one(mw, side, tgt_hi2.tolist(), q_poke, sec=0.45)
    move_one(mw, side, tgt_pre.tolist(), q_poke, sec=0.55)
    move_one(mw, side, (float(park_drop_xy[0]), float(park_drop_xy[1]), TABLE_Z + 0.24), q_s0, sec=0.65)
    move_one(mw, side, (float(park_drop_xy[0]), float(park_drop_xy[1]), TABLE_Z + 0.12), q_s0, sec=0.45)
    grip(mw, side, 0.08, 0.25)
    park_arm(mw, side)


def flip_rocker(mw: MurphyWorld, side: str, base_xyz: Sequence[float], dir_y: float = -1.0):
    """Flip a RockerSwitch paddle (axis X, -28 deg OFF tilts top +Y -> push toward -Y at bz+0.068 flips +35 deg ON!)."""
    bx = float(base_xyz[0])
    by = float(base_xyz[1])
    bz = float(base_xyz[2]) if len(base_xyz) >= 3 else TABLE_Z
    y0 = by - 0.060 * dir_y
    y1 = by + 0.060 * dir_y
    push_linear(mw, side, (bx, y0), (bx, y1), bz + 0.068, lift_z=bz + 0.16, sec=0.65)


def pull_front_handle(
    mw: MurphyWorld,
    side: str,
    handle_xyz: Sequence[float],
    delta_xyz: Sequence[float],
    jaws_axis: str = "Z",
    pitch_deg: float = 80.0,
    approach_dy: float = -0.10,
    release_at_end: bool = True,
    sec: float = 0.85,
    open_w: float | None = None,
    jaw_deg: float | None = None,
):
    """Approach a front-facing drawer/shutter handle horizontally, pinch top/bottom or left/right with zero wedge-slip, and pull/lift."""
    hx, hy, hz = float(handle_xyz[0]), float(handle_xyz[1]), float(handle_xyz[2])
    dx, dy, dz = float(delta_xyz[0]), float(delta_xyz[1]), float(delta_xyz[2])
    q = horiz_y_quat(mw, side, jaws_axis=jaws_axis, pitch_deg=pitch_deg, jaw_deg=jaw_deg)
    if open_w is None:
        open_w = 0.068 if jaws_axis.upper() == "Z" else 0.076
    hy_grip = hy - 0.004
    grip(mw, side, open_w, 0.22)
    move_one(mw, side, (hx, hy_grip + approach_dy, max(hz + 0.04, TABLE_Z + 0.075)), q, sec=0.65)
    move_one(mw, side, (hx, hy_grip + approach_dy, hz), q, sec=0.45)
    move_one(mw, side, (hx, hy_grip, hz), q, sec=0.50)
    grip(mw, side, 0.0, 0.42)
    move_one(mw, side, (hx + dx, hy_grip + dy, hz + dz), q, sec=sec)
    if release_at_end:
        grip(mw, side, open_w, 0.25)
        move_one(mw, side, (hx + dx, hy_grip + dy + approach_dy, hz + dz + 0.06), q, sec=0.45)


def swing_door_arc(
    mw: MurphyWorld,
    side: str,
    hinge_xy: Sequence[float],
    handle_local_xy: Sequence[float],
    deg_start: float,
    deg_end: float,
    z: float,
    steps: int = 8,
    grip_handle: bool = True,
    release_at_end: bool = True,
    quat: Sequence[float] | None = None,
    pitch_deg: float = 24.0,
    approach_top: bool = False,
):
    """Smoothly follow a circular arc around a vertical Z-hinge door using near-vertical 24 deg wrist + exact handle yaw (100% reachable to -90 deg!)."""
    hx, hy = float(hinge_xy[0]), float(hinge_xy[1])
    lx, ly = float(handle_local_xy[0]), float(handle_local_xy[1])
    z_eff = float(z) + (0.022 if grip_handle else 0.0)

    def _pt(deg: float, extra_out: float = 0.0):
        a = math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        ly_eff = ly - extra_out
        return (hx + ca * lx - sa * ly_eff, hy + sa * lx + ca * ly_eff)

    def _q(deg: float):
        if quat is not None:
            return quat
        return horiz_y_quat(mw, side, jaws_axis="X", pitch_deg=pitch_deg, yaw_deg=deg)

    p0_pre = _pt(deg_start, extra_out=0.085)
    p0 = _pt(deg_start, extra_out=0.0)
    q0 = _q(deg_start)
    if grip_handle:
        grip(mw, side, 0.076, 0.22)
        if approach_top:
            move_one(mw, side, (p0[0], p0[1], z_eff + 0.13), q0, sec=0.50)
            move_one(mw, side, (p0[0], p0[1], z_eff), q0, sec=0.45)
        else:
            move_one(mw, side, (p0_pre[0], p0_pre[1], z_eff + 0.06), q0, sec=0.45)
            move_one(mw, side, (p0_pre[0], p0_pre[1], z_eff), q0, sec=0.35)
            move_one(mw, side, (p0[0], p0[1], z_eff), q0, sec=0.45)
        grip(mw, side, 0.0, 0.38)
    else:
        grip(mw, side, 0.0, 0.22)
        p_push0 = _pt(deg_start, extra_out=0.065)
        move_one(mw, side, (p_push0[0], p_push0[1], z_eff + 0.08), q0, sec=0.45)
        move_one(mw, side, (p_push0[0], p_push0[1], z_eff), q0, sec=0.40)

    for k in range(1, steps + 1):
        d = deg_start + (deg_end - deg_start) * (k / steps)
        pk = _pt(d, extra_out=0.0 if grip_handle else 0.032)
        move_one(mw, side, (pk[0], pk[1], z_eff), _q(d), sec=0.35)

    if release_at_end:
        grip(mw, side, 0.076, 0.25)
        pe_out = _pt(deg_end, extra_out=0.10)
        move_one(mw, side, (pe_out[0], pe_out[1], z_eff + 0.08), _q(deg_end), sec=0.45)


def flip_hinged_lid_back(
    mw: MurphyWorld,
    side: str,
    tab_xyz: Sequence[float],
    hinge_y: float,
    hinge_z: float,
):
    """Hook underneath a front LiftTab and sweep upward & backward around an X-hinge (-X rotation opens lid)."""
    tx, ty, tz = float(tab_xyz[0]), float(tab_xyz[1]), float(tab_xyz[2])
    q = down_quat(mw, side)
    grip(mw, side, 0.0, 0.20)
    move_one(mw, side, (tx, ty - 0.055, tz + 0.10), q, sec=0.45)
    move_one(mw, side, (tx, ty - 0.055, tz - 0.014), q, sec=0.40)
    move_one(mw, side, (tx, ty + 0.008, tz - 0.012), q, sec=0.40)
    r = max(0.08, hinge_y - ty)
    for ang_deg in (25.0, 55.0, 88.0, 112.0):
        a = math.radians(ang_deg)
        wy = hinge_y - r * math.cos(a)
        wz = hinge_z + r * math.sin(a)
        move_one(mw, side, (tx, wy, wz), q, sec=0.38)
    move_one(mw, side, (tx, hinge_y + 0.02, hinge_z + r + 0.06), q, sec=0.35)

# ===========================================================================
# Shared Cross-Tier Family Oracle Routines
# ===========================================================================

def _slide_dovetail(mw: MurphyWorld, side: str, lid_prim, dx: float):
    pl = body_pos(lid_prim)
    q = down_quat(mw, side)
    grip(mw, side, 0.080, 0.20)
    move_one(mw, side, (float(pl[0]), float(pl[1]), TABLE_Z + 0.20), q, sec=0.45)
    move_one(mw, side, (float(pl[0]), float(pl[1]), float(pl[2]) + 0.020), q, sec=0.45)
    grip(mw, side, 0.0, 0.38)
    move_one(mw, side, (float(pl[0]) + dx, float(pl[1]), float(pl[2]) + 0.020), q, sec=0.85)
    grip(mw, side, 0.080, 0.22)
    move_one(mw, side, (float(pl[0]) + dx, float(pl[1]), TABLE_Z + 0.22), q, sec=0.40)
    park_arm(mw, side)


def _push_retract(mw: MurphyWorld, side: str, p0_xy, p1_xy, z: float, lift_z: float = TABLE_Z + 0.18, sec: float = 0.9, quat=None, retract_xy=(-0.04, 0.0)):
    q = down_quat(mw, side) if quat is None else quat
    grip(mw, side, 0.0, 0.20)
    move_one(mw, side, (p0_xy[0], p0_xy[1], lift_z), q, sec=0.45)
    move_one(mw, side, (p0_xy[0], p0_xy[1], z), q, sec=0.40)
    move_one(mw, side, (p1_xy[0], p1_xy[1], z), q, sec=sec)
    move_one(mw, side, (p1_xy[0] + retract_xy[0], p1_xy[1] + retract_xy[1], z), q, sec=0.35)
    move_one(mw, side, (p1_xy[0] + retract_xy[0], p1_xy[1] + retract_xy[1], lift_z), q, sec=0.40)


def oracle_wrench_family(mw: MurphyWorld, task: MurphyTask):
    ql = down_quat(mw, "left")

    # 1. Optional PushToOpenLatch -> plug FuseModule into FuseDock (P21)
    if task.use_fuse_drawer and task.is_trap:
        open_push_to_open_drawer(mw, "left", task.latch)
        pf = body_pos(task.objects["fuse"])
        pick_and_place(
            mw, "left",
            (float(pf[0]), float(pf[1]), TABLE_Z + 0.048),
            (task.fuse_xy[0], task.fuse_xy[1], TABLE_Z + 0.050),
            lift_z=TABLE_Z + 0.22,
        )
        park_arm(mw, "left")

    # 2. Optional ElectromagneticChuck OFF to release LargeWrench (M21, H21, P21)
    if task.use_chuck and task.is_trap:
        flip_rocker(mw, "left", (task.chuck_sw_xy[0], task.chuck_sw_xy[1], TABLE_Z), dir_y=+1.0)
        mw.wait(0.25)

    # 3. Pick LargeWrench -> mate square boss -> swing CW -90 deg -> pop open VaultLid!
    if task.is_trap:
        wp = body_pos(task.big_wrench)
        gx, gy = float(wp[0]), float(wp[1]) - 0.11
        gz = float(wp[2]) + 0.004
        grip(mw, "left", 0.08, 0.20)
        move_one(mw, "left", (gx, gy, TABLE_Z + 0.18), ql, sec=0.45)
        move_one(mw, "left", (gx, gy, gz), ql, sec=0.45)
        grip(mw, "left", 0.0, 0.42)
        move_one(mw, "left", (gx, gy, TABLE_Z + 0.20), ql, sec=0.45)

        vx, vy = task.valve_xy
        vz = TABLE_Z + 0.090
        r_arm = 0.164
        move_one(mw, "left", (vx, vy - r_arm, vz + 0.10), ql, sec=0.55)
        move_one(mw, "left", (vx, vy - r_arm, vz), ql, sec=0.50)
        mw.wait(0.15)
        for deg in (-22.0, -46.0, -70.0, -90.0):
            rad = math.radians(deg)
            hx = vx + r_arm * math.sin(rad)
            hy = vy - r_arm * math.cos(rad)
            move_one(mw, "left", (hx, hy, vz), rot_down_quat(ql, rz_deg=deg), sec=0.45)
        mw.wait(0.65)
        move_one(mw, "left", (vx - r_arm, vy, vz + 0.14), rot_down_quat(ql, rz_deg=-90.0), sec=0.45)
        move_one(mw, "left", (-0.42, 0.34, TABLE_Z + 0.12), ql, sec=0.50)
        grip(mw, "left", 0.08, 0.25)
        park_arm(mw, "left")

    # 4. Extract GoldBlock -> GoalTray OR BoundConveyor + OpticalLightCurtain!
    tp = body_pos(task.target)
    if task.use_conveyor:
        qr = down_quat(mw, "right")
        qr90 = rot_down_quat(qr, rz_deg=90.0)
        # Right arm clears BlockerBox FIRST using rz=90 (3 cm thin along X -> zero ServeTunRoof clip!)
        if task.is_trap:
            pb = body_pos(task.objects["blocker"])
            pick_and_place(
                mw, "right",
                (float(pb[0]), float(pb[1]), TABLE_Z + 0.082),
                (+0.52, 0.22, TABLE_Z + 0.050),
                lift_z=TABLE_Z + 0.26, src_quat=qr90, dst_quat=qr90, sec=0.65,
            )
            park_arm(mw, "right")
        # Right arm picks GoldBlock from Vault (+0.02, 0.48) with plain down_quat (thin 3 cm along Y -> clears VaultFront/Back!)
        pick_and_place(
            mw, "right",
            (float(tp[0]), float(tp[1]), TABLE_Z + 0.052),
            (+0.24, task.conv_y, TABLE_Z + 0.074),
            lift_z=TABLE_Z + 0.22, src_quat=qr, dst_quat=qr, sec=0.65,
        )
        move_one(mw, "right", (task.btn_xy[0], task.btn_xy[1], TABLE_Z + 0.18), qr, sec=0.55)
        press_button(mw, "right", task.btn_xy, hold_s=0.45, z_down=TABLE_Z + 0.022)
        park_arm(mw, "right")
        mw.wait(2.2)
    else:
        pick_and_place(
            mw, "right",
            (float(tp[0]), float(tp[1]), TABLE_Z + 0.052),
            (task.goal_xy[0], task.goal_xy[1], TABLE_Z + 0.055),
            lift_z=TABLE_Z + 0.22, sec=0.65,
        )
        park_arm(mw, "right")
        mw.wait(0.5)


def oracle_vjig_family(mw: MurphyWorld, task: MurphyTask):
    ql = down_quat(mw, "left")
    ql90 = rot_down_quat(ql, rz_deg=90.0)
    qr = down_quat(mw, "right")
    qr90 = rot_down_quat(qr, rz_deg=90.0)

    if not task.is_trap:
        # Normal: cylinder anchored -> directly place RedGaugeBlock on TopMount!
        cp = body_pos(task.cyl)
        tp = body_pos(task.target)
        pick_and_place(
            mw, "right",
            (float(tp[0]), float(tp[1]), float(tp[2]) + 0.002),
            (float(cp[0]), float(cp[1]), float(cp[2]) + 0.086),
            lift_z=TABLE_Z + 0.24, sec=0.60,
        )
        park_arm(mw, "right")
        mw.wait(1.8)
        return

    # 1. Optional PushToOpenLatch for Brick 1 (H22, P22) — extra pull clears BrickCab_Top for ql90!
    if task.brick1_latch:
        open_push_to_open_drawer(mw, "left", task.latch, extra_pull_m=0.045)
        park_arm(mw, "left")

    # 2. Optional RotaryLockDrawer for Brick 2 (P22) — brick2 is yaw=90 inside drawer -> pick with plain qr (3 cm thin along Y)!
    if task.brick2_rotary:
        open_rotary_lock_drawer(mw, "right", task.rot_drawer, pull_m=0.165)
        park_arm(mw, "right")

    # 3. Optional ElectromagneticChuck OFF (M22, H22, P22)
    if task.chuck is not None:
        side_sw = "left" if task.chuck_sw_xy[0] < 0.0 else "right"
        flip_rocker(mw, side_sw, (task.chuck_sw_xy[0], task.chuck_sw_xy[1], TABLE_Z), dir_y=+1.0)
        park_arm(mw, side_sw)
        mw.wait(0.25)

    # 4. Place MasonryBrick_1 at cy + 0.158 (clears RollDrum + 10 cm palm completely!)
    cp = body_pos(task.cyl)
    cx, cy = float(cp[0]), float(cp[1])
    b1 = body_pos(task.brick1)
    pick_and_place(
        mw, "left",
        (float(b1[0]), float(b1[1]), float(b1[2]) + 0.002),
        (cx, cy + 0.158, TABLE_Z + 0.030),
        lift_z=TABLE_Z + 0.20, src_quat=ql90, dst_quat=ql90, sec=0.68,
    )
    park_arm(mw, "left")

    # 5. Place MasonryBrick_2 at cy - 0.158 (clears RollDrum + 10 cm palm completely!)
    b2 = body_pos(task.brick2)
    if float(b2[0]) > 0.12:
        b2_src_q = qr if task.brick2_rotary else qr90
        pick_and_place(
            mw, "right",
            (float(b2[0]), float(b2[1]), float(b2[2]) + 0.004),
            (cx, cy - 0.158, TABLE_Z + 0.030),
            lift_z=TABLE_Z + 0.22, src_quat=b2_src_q, dst_quat=qr90, sec=0.68,
        )
        park_arm(mw, "right")
    else:
        pick_and_place(
            mw, "left",
            (float(b2[0]), float(b2[1]), float(b2[2]) + 0.002),
            (cx, cy - 0.158, TABLE_Z + 0.030),
            lift_z=TABLE_Z + 0.20, src_quat=ql90, dst_quat=ql90, sec=0.68,
        )

    # 6. Snug both bricks gently inward against RollDrum (stop at cy +- 0.126 so bricks touch without rolling cylinder!)
    _push_retract(mw, "left", (cx, cy + 0.205), (cx, cy + 0.126), TABLE_Z + 0.030, lift_z=TABLE_Z + 0.18, sec=0.55, quat=ql, retract_xy=(0.0, +0.04))
    _push_retract(mw, "left", (cx, cy - 0.205), (cx, cy - 0.126), TABLE_Z + 0.030, lift_z=TABLE_Z + 0.18, sec=0.55, quat=ql, retract_xy=(0.0, -0.04))
    park_arm(mw, "left")

    # 7. Seat RedGaugeBlock squarely on RollDrum TopMount & park clear 1.8 s!
    cp2 = body_pos(task.cyl)
    tp = body_pos(task.target)
    pick_and_place(
        mw, "right",
        (float(tp[0]), float(tp[1]), float(tp[2]) + 0.002),
        (float(cp2[0]), float(cp2[1]), float(cp2[2]) + 0.086),
        lift_z=TABLE_Z + 0.24, sec=0.60,
    )
    park_arm(mw, "right")
    mw.wait(1.8)


def oracle_smaze_family(mw: MurphyWorld, task: MurphyTask):
    ql = down_quat(mw, "left")

    if not task.is_trap:
        tp = body_pos(task.target)
        handover_pick_place(
            mw,
            (float(tp[0]), float(tp[1]), TABLE_Z + 0.032),
            (task.goal_xy[0], task.goal_xy[1], TABLE_Z + 0.048),
            mid_xy=(0.0, 0.34), lift_z=TABLE_Z + 0.20,
        )
        park_arm(mw, "right")
        mw.wait(0.5)
        return

    # 1. Optional DovetailSlideBox -> reveal MagneticWand (M23, H23, P23)
    if task.use_dovetail:
        _slide_dovetail(mw, "left", task.objects["dovetail_lid"], dx=+0.155)

    # 2. Optional PushToOpenLatch -> IronKeyWeight -> WeightPad -> Hoist MazeExitGate (H23, P23)
    if task.use_weight_latch:
        open_push_to_open_drawer(mw, "right", task.latch)
        park_arm(mw, "right")
    if task.use_exit_gate:
        pw = body_pos(task.iron_weight)
        pick_and_place(
            mw, "right",
            (float(pw[0]), float(pw[1]), float(pw[2]) + 0.002),
            (task.wpad_xy[0], task.wpad_xy[1], TABLE_Z + 0.052),
            lift_z=TABLE_Z + 0.22, sec=0.72,
        )
        park_arm(mw, "right")
        mw.wait(1.0)

    # 3. Pick MagneticWand -> glide across sealed 2D S-maze roof -> pull SilverToken out exit!
    ql90 = rot_down_quat(ql, rz_deg=90.0)
    mp = body_pos(task.mag_wand)
    grip(mw, "left", 0.08, 0.20)
    move_one(mw, "left", (float(mp[0]), float(mp[1]), TABLE_Z + 0.20), ql90, sec=0.45)
    move_one(mw, "left", (float(mp[0]), float(mp[1]), float(mp[2]) + task.wand_grip_dz), ql90, sec=0.45)
    grip(mw, "left", 0.0, 0.40)

    dx = task.maze_dx
    z_glide = task.wand_glide_z
    move_one(mw, "left", (float(mp[0]), float(mp[1]), z_glide + 0.08), ql90, sec=0.45)
    waypoints = [
        (-0.260 + dx, 0.665),
        (+0.055 + dx, 0.665),
        (+0.055 + dx, 0.560),
        (-0.260 + dx, 0.560),
        (-0.260 + dx, 0.455),
        (+0.225 + dx, 0.455),
    ]
    move_one(mw, "left", (waypoints[0][0], waypoints[0][1], z_glide + 0.05), ql90, sec=0.50)
    move_one(mw, "left", (waypoints[0][0], waypoints[0][1], z_glide), ql90, sec=0.40)
    mw.wait(0.25)
    for wx, wy in waypoints[1:]:
        move_one(mw, "left", (wx, wy, z_glide), ql90, sec=0.80)
        mw.wait(0.20)
    # Lift straight UP (ql90 is only 3 cm thin along X -> ZERO MazeRoof edge hooking!)
    move_one(mw, "left", (waypoints[-1][0], 0.455, TABLE_Z + 0.28), ql90, sec=0.55)
    mw.wait(0.20)
    move_one(mw, "left", (-0.42, 0.34, TABLE_Z + 0.24), ql90, sec=0.65)
    grip(mw, "left", 0.08, 0.25)
    park_arm(mw, "left")

    # 4. Right arm picks exited SilverToken with rz=90 (3 cm thin along X -> zero MazeRoof clip!) -> GoalPad!
    qr90 = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)
    tp = body_pos(task.target)
    pick_and_place(
        mw, "right",
        (float(tp[0]), float(tp[1]), TABLE_Z + 0.032),
        (task.goal_xy[0], task.goal_xy[1], TABLE_Z + 0.048),
        lift_z=TABLE_Z + 0.18, src_quat=qr90, dst_quat=qr90,
    )
    park_arm(mw, "right")
    mw.wait(0.5)


def oracle_yielding_bridge_family(mw: MurphyWorld, task: MurphyTask):
    yl = task.y_lane
    zd = task.z_deck
    z_br_seat = zd + task.bridge_t / 2.0

    def _move_bridge(dst_x: float):
        # Grasp SteelBridge's protruding front-side orange HandleKnob (local y=-0.074, z=+0.028) with plain down_quat!
        bp = body_pos(task.bridge)
        hx, hy, hz = float(bp[0]), float(bp[1]) - 0.074, float(bp[2]) + 0.028
        src_side = "right" if hx > 0.05 else "left"
        dst_side = "right" if dst_x > 0.05 else "left"
        lz = zd + 0.16
        dhz = z_br_seat + 0.036
        if src_side == dst_side:
            pick_and_place(mw, src_side, (hx, hy, hz), (dst_x, yl - 0.074, dhz), lift_z=lz, grip_close=0.0, grip_open=0.078, sec=0.68)
            park_arm(mw, src_side)
        else:
            mid_xy = (0.0, 0.30)
            pick_and_place(mw, src_side, (hx, hy, hz), (mid_xy[0], mid_xy[1] - 0.074, TABLE_Z + task.bridge_t / 2.0 + 0.036), lift_z=lz, grip_close=0.0, grip_open=0.078, sec=0.68)
            park_arm(mw, src_side)
            bp2 = body_pos(task.bridge)
            pick_and_place(mw, dst_side, (float(bp2[0]), float(bp2[1]) - 0.074, float(bp2[2]) + 0.028), (dst_x, yl - 0.074, dhz), lift_z=lz, grip_close=0.0, grip_open=0.078, sec=0.68)
            park_arm(mw, dst_side)

    if not task.is_trap:
        # Normal: seamless flat DeckFull -> straight two-stage push tracking crate Y cleanly
        _push_retract(mw, "left", (-0.435, yl), (-0.04, yl), zd + 0.036, lift_z=zd + 0.16, sec=1.7, retract_xy=(-0.04, 0.0))
        park_arm(mw, "left")
        cp = body_pos(task.crate)
        cy = float(np.clip(cp[1], yl - 0.012, yl + 0.012))
        _push_retract(mw, "right", (float(cp[0]) - 0.066, cy), (+0.405, yl), zd + 0.034, lift_z=zd + 0.16, sec=2.4, retract_xy=(-0.04, 0.0))
        park_arm(mw, "right")
        mw.wait(1.6)
        return

    # 1. Optional ElectromagneticChuck OFF to release SteelBridge (M24, H24, P24)
    if task.use_chuck:
        flip_rocker(mw, "right", (task.chuck_sw_xy[0], task.chuck_sw_xy[1], TABLE_Z), dir_y=+1.0)
        park_arm(mw, "right")
        mw.wait(0.25)

    # 2. Move SteelBridge from RightGap (+0.18) -> LeftGap (-0.18)
    _move_bridge(-0.18)

    # 3. Push HeavyCrate across SteelBridge onto center of DeckMid (x ~ -0.02 -> 5 cm clear of +0.073 RightGap bridge edge!)
    _push_retract(mw, "left", (-0.435, yl), (-0.090, yl), zd + 0.032, lift_z=zd + 0.15, sec=1.9, retract_xy=(-0.04, 0.0))
    park_arm(mw, "left")

    # 4. Move SteelBridge from LeftGap (-0.18) back to RightGap (+0.18)
    _move_bridge(+0.18)

    # 5. Optional DovetailSlideBox + RubberStopper placement on tilted slick ice DeckRight (H24, P24)
    if task.use_stopper_latch:
        _slide_dovetail(mw, "right", task.objects["stopper_lid"], dx=+0.150)
    if task.use_ice_stopper:
        ps = body_pos(task.stopper)
        pick_and_place(
            mw, "right",
            (float(ps[0]), float(ps[1]), float(ps[2]) + 0.002),
            (+0.435, yl, zd + 0.032),
            lift_z=zd + 0.15, sec=0.68,
        )
        park_arm(mw, "right")

    # 6. Push HeavyCrate from DeckMid across SteelBridge onto DeckRight target zone!
    cp = body_pos(task.crate)
    push_end_x = +0.305 if task.use_ice_stopper else +0.355
    _push_retract(mw, "right", (float(cp[0]) - 0.068, yl), (push_end_x, yl), zd + 0.032, lift_z=zd + 0.16, sec=2.1, retract_xy=(-0.04, 0.0))
    park_arm(mw, "right")
    mw.wait(1.8)


def oracle_elevating_beam_family(mw: MurphyWorld, task: MurphyTask):
    yr = task.y_rail
    q_l = rot_down_quat(down_quat(mw, "left"), rz_deg=90.0)
    q_r = rot_down_quat(down_quat(mw, "right"), rz_deg=90.0)

    # 1. Optional DovetailSlideBox -> FuseModule -> FuseDock -> releases CarriageBrake (M25, H25, P25)
    if task.use_fuse_dovetail and task.is_trap:
        _slide_dovetail(mw, "left", task.objects["dovetail_lid"], dx=-0.150)
    if task.use_fuse_brake and task.is_trap:
        pf = body_pos(task.objects["fuse"])
        pick_and_place(
            mw, "left",
            (float(pf[0]), float(pf[1]), float(pf[2]) + 0.002),
            (task.fuse_xy[0], task.fuse_xy[1], TABLE_Z + 0.046),
            lift_z=TABLE_Z + 0.22,
        )
        park_arm(mw, "left")
        mw.wait(0.45)

    # 2. Optional IronKeyWeight -> WeightPad -> hoists DockGate (P25)
    if task.use_dock_gate and task.is_trap:
        pw = body_pos(task.iron_weight)
        pick_and_place(
            mw, "right",
            (float(pw[0]), float(pw[1]), float(pw[2]) + 0.002),
            (task.wpad_xy[0], task.wpad_xy[1], TABLE_Z + 0.052),
            lift_z=TABLE_Z + 0.22,
        )
        park_arm(mw, "right")
        mw.wait(1.0)

    def _grab_handle(side: str, x_off: float):
        pl = body_pos(task.lift.body)
        hx, hy, hz = float(pl[0]) + x_off, float(pl[1]) - 0.082, float(pl[2]) + 0.020
        q = q_l if side == "left" else q_r
        grip(mw, side, 0.072, 0.18)
        move_one(mw, side, (hx, hy, hz + 0.14), q, sec=0.45)
        move_one(mw, side, (hx, hy, hz), q, sec=0.45)
        grip(mw, side, 0.0, 0.35)
        return hx, hy, hz

    if not task.is_trap:
        # Normal: high 240 mm clearance -> push Cargo directly + pull HandleR to RightDock!
        push_linear(mw, "left", (-0.34, yr), (+0.02, yr), TABLE_Z + 0.145, lift_z=TABLE_Z + 0.30, sec=1.3, quat=q_l)
        park_arm(mw, "left")
        pl = body_pos(task.lift.body)
        hx2, hy2, hz2 = float(pl[0]) + 0.080, float(pl[1]) - 0.082, float(pl[2]) + 0.026
        grip(mw, "right", 0.072, 0.18)
        move_one(mw, "right", (hx2, hy2, hz2 + 0.14), q_r, sec=0.45)
        move_one(mw, "right", (hx2, hy2, hz2), q_r, sec=0.45)
        grip(mw, "right", 0.0, 0.35)
        move_one(mw, "right", (+0.26 + 0.080, hy2, hz2 + 0.006), q_r, sec=0.95)
        grip(mw, "right", 0.072, 0.22)
        move_one(mw, "right", (+0.26 + 0.080, hy2, hz2 + 0.14), q_r, sec=0.40)
        park_arm(mw, "right")
    else:
        # Trap: lower LiftPlatform -58 mm via HandleL, push under 135 mm beam, pull & raise back to 100 mm via HandleR!
        hx, hy, hz = _grab_handle("left", x_off=-0.058)
        move_one(mw, "left", (hx, hy, hz - 0.058), q_l, sec=0.70)
        move_one(mw, "left", (-0.11, hy, hz - 0.058), q_l, sec=0.75)
        grip(mw, "left", 0.072, 0.22)
        move_one(mw, "left", (-0.11, hy, hz + 0.14), q_l, sec=0.40)
        park_arm(mw, "left")
        push_linear(mw, "left", (-0.17, yr), (-0.01, yr), TABLE_Z + 0.072, lift_z=TABLE_Z + 0.26, sec=0.95, quat=q_l)
        park_arm(mw, "left")
        hx2, hy2, hz2 = _grab_handle("right", x_off=+0.080)
        move_one(mw, "right", (+0.26 + 0.080, hy2, hz2), q_r, sec=0.95)
        move_one(mw, "right", (+0.26 + 0.080, hy2, TABLE_Z + task.dock_h + 0.026), q_r, sec=1.20)
        mw.wait(0.20)
        grip(mw, "right", 0.072, 0.22)
        move_one(mw, "right", (+0.26 + 0.080, hy2, TABLE_Z + 0.25), q_r, sec=0.40)
        park_arm(mw, "right")
    mw.wait(1.3)
