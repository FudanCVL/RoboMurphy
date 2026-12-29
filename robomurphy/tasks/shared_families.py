"""Shared parameterized task family base classes for RoboMurphy.

Five cross-tier physical mechanism families instantiated across Easy, Medium, Hard, and Pro:
  - Wrench + High-Torque Valve:       E22, M21, H21, P21
  - Improvised Two-Brick V-Jig:       E23, M22, H22, P22
  - Sealed 2D S-Maze Magnet Guide:    E24, M23, H23, P23
  - Yielding Dual-Span Single-Bridge: E25, M24, H24, P24
  - Elevating Platform Under Beam:    E26, M25, H25, P25
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pxr import PhysxSchema, UsdPhysics

from robomurphy.sim.mechanics import (
    BoundConveyor,
    DovetailSlideBox,
    ElectromagneticChuck,
    HighTorqueRotaryValve,
    HingedMechanism,
    MagneticEngine,
    OpticalLightCurtain,
    PushToOpenLatch,
    RotaryLockDrawer,
    SlidingMechanism,
    SpringPushButton,
    build_mallet,
    build_open_wrench,
    build_rigid_box,
    build_rimmed_tray,
)
from robomurphy.sim.primitives import (
    DisplayPanel,
    box,
    cabinet_light,
    cylinder,
    euler_xyz_quat,
    joint,
    material,
    render_indicator_panel,
    rigid_body,
    tapered_prism,
)
from robomurphy.sim.robot import TABLE_Z
from robomurphy.tasks.base import (
    MurphyTask,
    TaskSpec,
    body_pos,
    body_speed,
    in_xy_box,
)


def _pad(stage, path: str, xy: tuple[float, float], size_xy: tuple[float, float], rgb: tuple[float, float, float]):
    m = material(stage, f"Pad_{path.split('/')[-1]}", rgb, friction=1.0, roughness=0.8)
    return box(stage, path, (xy[0], xy[1], TABLE_Z + 0.002), (size_xy[0], size_xy[1], 0.004), m, collision=False)


def _build_compact_wand(stage, path: str, pos, mass: float, body_mat, grip_mat):
    """Compact 5.6 cm tall wand that fits cleanly inside DovetailSlideBox while keeping an easy top grab knob."""
    root = rigid_body(stage, path, pos, mass, linear_damping=0.06, angular_damping=0.10)
    box(stage, f"{path}/Body", (0.0, 0.0, 0.0), (0.060, 0.060, 0.020), body_mat)
    box(stage, f"{path}/HandleKnob", (0.0, 0.0, 0.028), (0.036, 0.044, 0.036), grip_mat)
    return root


def _build_beveled_steel_bridge(stage, path: str, pos, mat, handle_mat):
    """Rigid steel over-bridge (21.4 cm x 6.4 cm x 0.55 cm) with 27 mm deck overlap, gentle aprons, and front L-handle."""
    root = rigid_body(stage, path, pos, mass=0.72, com=(0.0, -0.018, 0.003), linear_damping=0.10, angular_damping=0.25)
    foot_m = material(stage, f"SteelBridgeFoot_{path.split('/')[-1]}", (0.14, 0.15, 0.16), friction=2.2, roughness=0.88, friction_combine="max")
    length_x, width_y, thick = 0.214, 0.064, 0.0055
    apron = 0.018
    mid_x = length_x - 2.0 * apron  # 0.178 m flat span -> 9 mm flat + 18 mm apron = 27 mm overlap on BOTH decks; leaves [-0.073,+0.073] clear on DeckMid!
    hx, mx, hy = length_x / 2.0, mid_x / 2.0, width_y / 2.0
    box(stage, f"{path}/Deck", (0.0, 0.0, 0.0005), (mid_x, width_y, thick - 0.001), mat)
    box(stage, f"{path}/FootL", (-mx + 0.012, 0.0, -thick / 2.0 + 0.0007), (0.022, width_y * 0.90, 0.0014), foot_m)
    box(stage, f"{path}/FootR", (+mx - 0.012, 0.0, -thick / 2.0 + 0.0007), (0.022, width_y * 0.90, 0.0014), foot_m)
    tapered_prism(
        stage, f"{path}/ApronL",
        [(-hx, -hy), (-mx, -hy), (-mx, hy), (-hx, hy)],
        [(-mx - 0.004, -hy), (-mx, -hy), (-mx, hy), (-mx - 0.004, hy)],
        -thick / 2.0 + 0.0002, thick / 2.0, mat,
    )
    tapered_prism(
        stage, f"{path}/ApronR",
        [(mx, -hy), (hx, -hy), (hx, hy), (mx, hy)],
        [(mx, -hy), (mx + 0.004, -hy), (mx + 0.004, hy), (mx, hy)],
        -thick / 2.0 + 0.0002, thick / 2.0, mat,
    )
    # Front-side L-handle mounted along the outer -Y rim (inner face y=-0.028 -> 100% clear of 50 mm wide HeavyCrate!)
    box(stage, f"{path}/HandleRiser", (0.0, -0.0305, +0.011), (0.036, 0.005, 0.022), handle_mat)
    box(stage, f"{path}/HandleArm", (0.0, -0.048, +0.022), (0.036, 0.040, 0.008), handle_mat)
    box(stage, f"{path}/HandleKnob", (0.0, -0.074, +0.028), (0.044, 0.032, 0.036), handle_mat)
    return root


def _build_motorized_gate(stage, prefix: str, gate_xyz, size_xyz, mat, hoist_h: float = 0.70, locked: bool = True):
    """Full-limits vertical SlidingMechanism + FixedJoint lock obeying SKILL.md Rules A, B, D."""
    gate = SlidingMechanism(
        stage, prefix, None, gate_xyz,
        axis="Z", limits=(0.0, hoist_h), mass=0.30,
        stiffness=1800.0, damping=45.0, max_force=200.0,
    )
    box(stage, f"{prefix}/Blade", (0.0, 0.0, 0.0), size_xyz, mat)
    lock_j = joint(
        stage, UsdPhysics.FixedJoint, f"{prefix}_Lock",
        None, str(gate.body.GetPath()),
        tuple(float(v) for v in gate_xyz), (0.0, 0.0, 0.0),
    )
    if not locked:
        lock_j.CreateJointEnabledAttr(False)
        gate.set_target(hoist_h)
    return gate, lock_j


class _WrenchValveBase(MurphyTask):
    """Shared base for Family 1 (E22, M21, H21, P21)."""

    use_chuck: bool = False
    use_conveyor: bool = False
    use_fuse_drawer: bool = False

    def build(self, world):
        self.world = world
        s = world.stage
        pfx = self.spec.task_id

        vault_m = material(s, f"{pfx}_Vault", (0.26, 0.29, 0.34), friction=0.60, metallic=0.65, roughness=0.38)
        lid_m = material(s, f"{pfx}_Lid", (0.38, 0.42, 0.48), friction=0.65, metallic=0.60, roughness=0.35)
        gold_m = material(s, f"{pfx}_Gold", (0.94, 0.76, 0.16), friction=0.95, metallic=0.82, roughness=0.26)
        w1_m = material(s, f"{pfx}_BigWrench", (0.74, 0.76, 0.80), friction=0.85, metallic=0.85, roughness=0.25)
        w2_m = material(s, f"{pfx}_SmallWrench", (0.56, 0.58, 0.62), friction=0.80, metallic=0.80, roughness=0.32)
        grip_m = material(s, f"{pfx}_GripRed", (0.82, 0.18, 0.14), friction=1.35, roughness=0.65)
        goal_m = material(s, f"{pfx}_GoalGreen", (0.16, 0.68, 0.30), friction=0.90)

        vx, vy = (+0.02, 0.48) if self.use_conveyor else (+0.10, 0.46)
        self.vault_xy = (vx, vy)
        vw, vd, vh = 0.24, 0.20, 0.084
        wt = 0.014
        box(s, "/World/Task/VaultFloor", (vx, vy, TABLE_Z + 0.012), (vw, vd, 0.024), vault_m)
        box(s, "/World/Task/VaultBack", (vx, vy + vd / 2 - wt / 2, TABLE_Z + vh / 2), (vw, wt, vh), vault_m)
        box(s, "/World/Task/VaultFront", (vx, vy - vd / 2 + wt / 2, TABLE_Z + vh / 2), (vw, wt, vh), vault_m)
        box(s, "/World/Task/VaultLeft", (vx - vw / 2 + wt / 2, vy, TABLE_Z + vh / 2), (wt, vd - 2 * wt, vh), vault_m)
        box(s, "/World/Task/VaultRight", (vx + vw / 2 - wt / 2, vy, TABLE_Z + vh / 2), (wt, vd - 2 * wt, vh), vault_m)
        cabinet_light(s, "/World/Task/VaultLight", (vx, vy, TABLE_Z + 0.28), width=0.20, height=0.18, intensity=1600.0)

        self.lid = None
        if self.is_trap:
            self.lid = HingedMechanism(
                s, "/World/Task/VaultLid", None, (vx, vy + vd / 2.0, TABLE_Z + vh + 0.008),
                axis="X", limits_deg=(-115.0, 2.0), mass=0.32,
                stiffness=8000.0, damping=400.0, max_force=5000.0,
                target_deg=0.0, initial_deg=0.0,
            )
            box(s, "/World/Task/VaultLid/Panel", (0.0, -vd / 2.0, 0.008), (vw, vd, 0.016), lid_m)
            box(s, "/World/Task/VaultLid/Tab", (0.0, -vd + 0.025, 0.032), (0.055, 0.032, 0.036), grip_m)
            self.objects["lid"] = self.lid.body

        self.target = build_rigid_box(s, "/World/Task/GoldBlock", (vx, vy, TABLE_Z + 0.052), (0.054, 0.054, 0.054), 0.22, gold_m)
        self.objects["target"] = self.target

        self.valve_xy = (-0.18, 0.50)
        box(s, "/World/Task/ValvePedestal", (self.valve_xy[0], self.valve_xy[1], TABLE_Z + 0.022), (0.075, 0.075, 0.044), vault_m)
        self.valve = HighTorqueRotaryValve(
            s, "/World/Task/TorqueValve", (self.valve_xy[0], self.valve_xy[1], TABLE_Z + 0.070),
            style="square_boss", boss_w=0.052, unlock_deg=56.0,
        )
        self.objects["valve"] = self.valve.hinge.body

        wx, wy = (-0.36, 0.36) if self.use_fuse_drawer else (-0.42, 0.42)
        self.wrench_init_xy = (wx, wy)
        wz = TABLE_Z + (0.030 if self.use_chuck else 0.016)
        self.big_wrench = build_open_wrench(
            s, "/World/Task/LargeWrench", (wx, wy, wz),
            handle_len=0.20, jaw_gap=0.070, jaw_depth=0.064, thickness=0.026,
            mass=0.32, mat=w1_m, handle_mat=grip_m,
        )
        self.objects["big_wrench"] = self.big_wrench
        if not self.use_fuse_drawer:
            self.small_wrench = build_open_wrench(
                s, "/World/Task/SmallWrench", (-0.26, 0.28, TABLE_Z + 0.016),
                handle_len=0.18, jaw_gap=0.030, jaw_depth=0.042, thickness=0.024,
                mass=0.24, mat=w2_m,
            )
            self.objects["small_wrench"] = self.small_wrench
        if not self.use_conveyor:
            self.mallet = build_mallet(
                s, "/World/Task/DistractorMallet", (+0.42, 0.62, TABLE_Z + 0.030),
                handle_len=0.18, head_len=0.08, head_r=0.028, mass=0.22, head_mat=grip_m, handle_mat=w2_m,
            )
            self.objects["mallet"] = self.mallet

        self.chuck = None
        if self.use_chuck:
            self.chuck_sw_xy = (-0.50, 0.25) if self.use_fuse_drawer else (-0.46, 0.24)
            self.chuck = ElectromagneticChuck(
                s, "/World/Task/WrenchChuck", (wx, wy), self.chuck_sw_xy, self.big_wrench,
                base_z=TABLE_Z, powered=self.is_trap,
            )
            self.objects["chuck_sw"] = self.chuck.switch.hinge.body

        self.latch = None
        self.fuse_xy = None
        if self.use_fuse_drawer:
            m_fuse = material(s, f"{pfx}_Fuse", (0.96, 0.44, 0.08), friction=1.15)
            m_slot = material(s, f"{pfx}_Slot", (0.94, 0.78, 0.14))
            self.latch = PushToOpenLatch(
                s, "/World/Task/FuseCab", (-0.50, 0.66), base_z=TABLE_Z,
                size=(0.18, 0.18, 0.12), pop_dist=0.14, max_pull=0.17, latched=self.is_trap,
            )
            self.objects["drawer"] = self.latch.drawer.body
            self.fuse_xy = (-0.18, 0.26)
            box(s, "/World/Task/FuseDock", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.008), (0.095, 0.095, 0.016), vault_m)
            box(s, "/World/Task/FuseRing", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.017), (0.068, 0.068, 0.003), m_slot, collision=False)
            fpos = (-0.50, 0.62, TABLE_Z + 0.048) if self.is_trap else (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.044)
            self.objects["fuse"] = build_rigid_box(s, "/World/Task/FuseModule", fpos, (0.048, 0.048, 0.046), 0.18, m_fuse)

        self.conv = None
        self.curtain = None
        self.start_btn = None
        self.conv_running = False
        if self.use_conveyor:
            m_belt = material(s, f"{pfx}_Belt", (0.20, 0.22, 0.26), friction=1.1)
            m_gl = material(s, f"{pfx}_TunGl", (0.76, 0.90, 0.96), opacity=0.30, friction=0.25)
            m_blk = material(s, f"{pfx}_Flour", (0.82, 0.66, 0.42), friction=0.95)
            m_lip = material(s, f"{pfx}_Lip", (0.94, 0.94, 0.92), friction=0.9)
            self.conv_y = 0.42
            box(s, "/World/Task/BeltBed", (+0.38, self.conv_y, TABLE_Z + 0.010), (0.44, 0.16, 0.020), m_belt)
            box(s, "/World/Task/ServeTunRoof", (+0.54, self.conv_y, TABLE_Z + 0.145), (0.16, 0.20, 0.012), m_gl)
            box(s, "/World/Task/ServeTunBack", (+0.54, self.conv_y + 0.095, TABLE_Z + 0.075), (0.16, 0.012, 0.140), m_gl)
            box(s, "/World/Task/ServeTunFront", (+0.54, self.conv_y - 0.095, TABLE_Z + 0.075), (0.16, 0.012, 0.140), m_gl)
            box(s, "/World/Task/ServeTunRight", (+0.615, self.conv_y, TABLE_Z + 0.075), (0.012, 0.20, 0.140), m_gl)
            self.conv = BoundConveyor(
                s, "/World/Task/ServeCarrier", (+0.24, self.conv_y, TABLE_Z + 0.029),
                travel_x=0.28, pad_size=(0.13, 0.13, 0.012), speed_mps=0.20,
            )
            box(s, "/World/Task/ServeCarrier_Sled/RearLip", (-0.058, 0.0, 0.016), (0.010, 0.12, 0.020), m_lip)
            self.objects["carrier"] = self.conv.sled.body
            blk_xy = (+0.38, self.conv_y) if self.is_trap else (+0.48, 0.22)
            blk_z = TABLE_Z + (0.062 if self.is_trap else 0.042)
            self.objects["blocker"] = build_rigid_box(s, "/World/Task/BlockerBox", (blk_xy[0], blk_xy[1], blk_z), (0.056, 0.056, 0.082), 0.22, m_blk)
            self.curtain = OpticalLightCurtain(
                s, "/World/Task/ServeCurtain",
                (+0.38, self.conv_y - 0.12, TABLE_Z + 0.08), (+0.38, self.conv_y + 0.12, TABLE_Z + 0.08),
                [self.objects["blocker"]],
            )
            self.btn_xy = (+0.12, 0.30)
            self.start_btn = SpringPushButton(s, "/World/Task/ServeBtn", (self.btn_xy[0], self.btn_xy[1], TABLE_Z))
            self.objects["start_btn"] = self.start_btn.slider.body
            self.goal_xy = (+0.52, self.conv_y)
            _pad(s, "/World/Task/ServeZone", self.goal_xy, (0.15, 0.17), (0.94, 0.78, 0.12))
            self.status_led = DisplayPanel(
                s, "/World/Task/ConvIndicator",
                center=(+0.24, 0.28, TABLE_Z + 0.042), width=0.072, height=0.042, facing=(0.0, -1.0),
                states={
                    "OFF": render_indicator_panel((50, 54, 62), "dot"),
                    "BLOCKED": render_indicator_panel((220, 32, 32), "dot"),
                    "READY": render_indicator_panel((240, 175, 30), "dot"),
                    "RUN": render_indicator_panel((36, 210, 72), "dot"),
                },
                initial="OFF" if (self.use_fuse_drawer and self.is_trap) else ("BLOCKED" if self.is_trap else "READY"),
            )
        else:
            self.goal_xy = (+0.40, 0.34)
            build_rimmed_tray(s, "/World/Task/GoalTray", (self.goal_xy[0], self.goal_xy[1], TABLE_Z), (0.18, 0.18), 0.026, 0.010, 0.0, goal_m, static=True)

        self.lid_released = not self.is_trap
        self.fuse_ok = not (self.use_fuse_drawer and self.is_trap)
        self.fuse_hold_s = 0.0 if (self.use_fuse_drawer and self.is_trap) else 1.0
        self._init_weights()

    def _init_weights(self):
        if self.use_fuse_drawer:
            self.milestone_weights = [("fuse_ok", 0.20), ("chuck_off", 0.40), ("valve_unlocked", 0.65), ("curtain_clear", 0.80), ("goal_delivered", 1.00)]
        elif self.use_conveyor:
            self.milestone_weights = [("chuck_off", 0.25), ("valve_unlocked", 0.55), ("curtain_clear", 0.75), ("goal_delivered", 1.00)]
        elif self.use_chuck:
            self.milestone_weights = [("chuck_off", 0.35), ("valve_unlocked", 0.70), ("goal_delivered", 1.00)]
        else:
            self.milestone_weights = [("valve_unlocked", 0.55), ("lid_opened", 0.75), ("goal_delivered", 1.00)]

    def on_step(self, dt: float):
        if self.latch is not None:
            self.latch.update(dt)
            if self.is_trap:
                pf = body_pos(self.objects["fuse"])
                seated = (
                    in_xy_box(pf, self.fuse_xy, (0.036, 0.036))
                    and float(pf[2]) <= TABLE_Z + 0.052
                    and body_speed(self.objects["fuse"]) < 0.08
                )
                self.fuse_hold_s = (self.fuse_hold_s + dt) if seated else 0.0
                self.fuse_ok = self.fuse_hold_s >= 0.25
                if self.fuse_ok:
                    self.milestones["fuse_ok"] = True
            else:
                self.fuse_ok = True
                self.milestones["fuse_ok"] = True
        if self.chuck is not None:
            pwr = self.chuck.update()
            if not pwr:
                self.milestones["chuck_off"] = True
        if self.is_trap:
            unlocked = self.valve.update([("open_wrench_large", self.big_wrench, 0.115)])
            if unlocked and not self.lid_released:
                self.lid_released = True
                self.lid.set_drive(stiffness=8.0, damping=1.2, target_deg=-102.0, max_force=60.0)
        if self.lid_released:
            self.milestones["valve_unlocked"] = True
        if self.lid is None or abs(self.lid.angle_deg()) >= 45.0:
            self.milestones["lid_opened"] = True

        if self.conv is not None:
            blocked = self.curtain.update()
            if not blocked:
                self.milestones["curtain_clear"] = True
            if self.start_btn.is_pressed() and self.fuse_ok and not blocked:
                self.conv_running = True
            drive_ok = self.conv_running and self.fuse_ok and not blocked
            self.conv.step(dt, drive_ok)
            if not self.fuse_ok:
                self.status_led.set_state("OFF")
            elif blocked:
                self.status_led.set_state("BLOCKED")
            elif drive_ok:
                self.status_led.set_state("RUN")
            else:
                self.status_led.set_state("READY")

    def evaluate(self) -> dict[str, Any]:
        tp = body_pos(self.target)
        in_goal = in_xy_box(tp, self.goal_xy, (0.085, 0.085)) and float(tp[2]) < TABLE_Z + 0.12
        conv_ok = (self.conv.sled.displacement() >= 0.22) if self.conv is not None else True
        done = in_goal and conv_ok and (self.lid_released or not self.is_trap) and self.fuse_ok
        ms = {k: self.milestones.get(k, False) for k, _ in self.milestone_weights[:-1]}
        ms["goal_delivered"] = done
        return self._finalize_eval(
            done, ms,
            {"valve_deg": round(self.valve.hinge.angle_deg(), 1), "lid_deg": round(self.lid.angle_deg(), 1) if self.lid is not None else -104.0, "target_pos": np.round(tp, 3).tolist()},
        )


class _VJigBase(MurphyTask):
    """Shared base for Family 2 (E23, M22, H22, P22)."""

    brick2_chuck: bool = False
    brick1_latch: bool = False
    brick2_rotary: bool = False
    target_chuck: bool = False

    def build(self, world):
        self.world = world
        s = world.stage
        pfx = self.spec.task_id

        cyl_m = material(s, f"{pfx}_SlickCyl", (0.58, 0.62, 0.68), friction=0.18, roughness=0.25, metallic=0.72)
        plug_m = material(s, f"{pfx}_RedPlug", (0.88, 0.18, 0.14), friction=0.95, roughness=0.40)
        brick_m = material(s, f"{pfx}_Brick", (0.72, 0.30, 0.20), friction=1.35, roughness=0.80)
        foam_m = material(s, f"{pfx}_Foam", (0.86, 0.84, 0.76), friction=0.35)
        pad_m = material(s, f"{pfx}_ZoneMat", (0.24, 0.30, 0.36), friction=0.22, roughness=0.35)

        self.cyl_xy = (-0.08, 0.39)
        box(s, "/World/Task/SmoothZone", (self.cyl_xy[0], self.cyl_xy[1], TABLE_Z + 0.002), (0.36, 0.34, 0.004), pad_m)

        # Rolling drum (axis X): centered axial CoM -> sits still while bricks are placed, rolls when loaded unchocked!
        self.cyl = rigid_body(
            s, "/World/Task/RollDrum", (self.cyl_xy[0], self.cyl_xy[1], TABLE_Z + 0.056),
            0.42, com=(0.0, 0.0, 0.0), linear_damping=0.06, angular_damping=0.10,
        )
        cylinder(s, "/World/Task/RollDrum/Cyl", (0.0, 0.0, 0.0), 0.052, 0.16, "X", cyl_m)
        mount_m = material(s, f"{pfx}_TopMount", (0.88, 0.18, 0.14), friction=1.45, roughness=0.55)
        box(s, "/World/Task/RollDrum/TopMount", (0.0, 0.0, 0.052), (0.072, 0.068, 0.007), mount_m)
        self.objects["cylinder"] = self.cyl
        if not self.is_trap:
            j_fix = joint(
                s, UsdPhysics.FixedJoint, "/World/Task/RollDrumAnchor",
                None, "/World/Task/RollDrum",
                (self.cyl_xy[0], self.cyl_xy[1], TABLE_Z + 0.056), (0.0, 0.0, 0.0),
            )
            j_fix.CreateCollisionEnabledAttr(False)

        # Target RedGaugeBlock
        if self.target_chuck:
            tx, ty, tz = (+0.20, 0.30, TABLE_Z + 0.044)
        elif self.brick2_chuck and self.brick1_latch:
            tx, ty, tz = (+0.22, 0.28, TABLE_Z + 0.028)
        else:
            tx, ty, tz = (+0.34, 0.34, TABLE_Z + 0.028)
        self.target = build_rigid_box(s, "/World/Task/RedGaugeBlock", (tx, ty, tz), (0.052, 0.052, 0.052), 0.22, plug_m)
        self.objects["target"] = self.target

        # MasonryBrick_1 (open or inside PushToOpenLatch)
        self.latch = None
        if self.brick1_latch:
            self.latch = PushToOpenLatch(
                s, "/World/Task/BrickCab", (-0.48, 0.64), base_z=TABLE_Z,
                size=(0.22, 0.18, 0.12), pop_dist=0.165, max_pull=0.21, latched=self.is_trap,
            )
            self.objects["drawer"] = self.latch.drawer.body
            b1_pos = (-0.48, 0.59 if self.is_trap else 0.425, TABLE_Z + 0.044)
        else:
            b1_pos = (-0.42, 0.34, TABLE_Z + 0.026)
        self.brick1 = build_rigid_box(s, "/World/Task/MasonryBrick_1", b1_pos, (0.14, 0.062, 0.052), 0.62, brick_m)
        self.objects["brick1"] = self.brick1

        # MasonryBrick_2 (open, on ElectromagneticChuck, or in RotaryLockDrawer)
        self.chuck = None
        self.rot_drawer = None
        if self.brick2_rotary:
            self.rot_drawer = RotaryLockDrawer(
                s, "/World/Task/BrickRotCab", (+0.44, 0.64), base_z=TABLE_Z,
                size=(0.22, 0.20, 0.15), pull_dist=0.17, locked=self.is_trap,
            )
            self.objects["rot_drawer"] = self.rot_drawer.drawer.body
            b2_pos = (+0.44, 0.61, TABLE_Z + 0.048)
            # Rotate brick2 90 deg around Z inside rotary drawer so plain down_quat (3 cm thin along Y) lifts it out with ZERO Cab_Top collision!
            self.brick2 = build_rigid_box(s, "/World/Task/MasonryBrick_2", b2_pos, (0.14, 0.062, 0.052), 0.62, brick_m, orientation=euler_xyz_quat(0.0, 0.0, math.pi / 2.0))
        elif self.brick2_chuck:
            b2_xy = (+0.38, 0.50) if self.brick1_latch else (-0.42, 0.48)
            sw_xy = (+0.46, 0.26) if self.brick1_latch else (-0.46, 0.24)
            self.chuck_sw_xy = sw_xy
            self.brick2 = build_rigid_box(s, "/World/Task/MasonryBrick_2", (b2_xy[0], b2_xy[1], TABLE_Z + 0.044), (0.14, 0.062, 0.052), 0.62, brick_m)
            self.chuck = ElectromagneticChuck(
                s, "/World/Task/BrickChuck", b2_xy, sw_xy, self.brick2,
                base_z=TABLE_Z, powered=self.is_trap,
            )
            self.objects["chuck_sw"] = self.chuck.switch.hinge.body
        else:
            self.brick2 = build_rigid_box(s, "/World/Task/MasonryBrick_2", (-0.42, 0.46, TABLE_Z + 0.026), (0.14, 0.062, 0.052), 0.62, brick_m)
        self.objects["brick2"] = self.brick2

        # Optional ElectromagneticChuck holding RedGaugeBlock (P22)
        if self.target_chuck:
            self.chuck_sw_xy = (+0.42, 0.24)
            self.chuck = ElectromagneticChuck(
                s, "/World/Task/TargetChuck", (tx, ty), self.chuck_sw_xy, self.target,
                base_z=TABLE_Z, powered=self.is_trap,
            )
            self.objects["chuck_sw"] = self.chuck.switch.hinge.body

        # Foam distractor block
        foam_xy = (+0.44, 0.42) if self.brick2_rotary else ((+0.36, 0.64) if self.brick1_latch else (+0.44, 0.52))
        self.foam = build_rigid_box(s, "/World/Task/FoamDecoy", (foam_xy[0], foam_xy[1], TABLE_Z + 0.026), (0.10, 0.06, 0.052), 0.08, foam_m)
        self.objects["foam"] = self.foam

        self.stable_s = 0.0
        self._init_weights()

    def _init_weights(self):
        if self.target_chuck:
            self.milestone_weights = [("drawer_popped", 0.20), ("rotary_unlocked", 0.40), ("chuck_off", 0.60), ("vjig_chocked", 0.80), ("stable_hands_off", 1.00)]
        elif self.brick1_latch and self.brick2_chuck:
            self.milestone_weights = [("drawer_popped", 0.25), ("chuck_off", 0.50), ("vjig_chocked", 0.75), ("stable_hands_off", 1.00)]
        elif self.brick2_chuck:
            self.milestone_weights = [("chuck_off", 0.35), ("vjig_chocked", 0.70), ("stable_hands_off", 1.00)]
        else:
            self.milestone_weights = [("first_brick_placed", 0.30), ("vjig_chocked", 0.60), ("plug_seated", 0.80), ("stable_hands_off", 1.00)]

    def _is_chocked(self) -> bool:
        cp = body_pos(self.cyl)
        b1 = body_pos(self.brick1)
        b2 = body_pos(self.brick2)
        near_x = abs(float(b1[0] - cp[0])) < 0.12 and abs(float(b2[0] - cp[0])) < 0.12
        dy1 = float(b1[1] - cp[1])
        dy2 = float(b2[1] - cp[1])
        flanking = (dy1 * dy2 < 0.0) and (0.055 <= abs(dy1) <= 0.130) and (0.055 <= abs(dy2) <= 0.130)
        return near_x and flanking

    def on_step(self, dt: float):
        if self.latch is not None:
            popped, _ = self.latch.update(dt)
            if popped:
                self.milestones["drawer_popped"] = True
        if self.rot_drawer is not None:
            unlk, _ = self.rot_drawer.update()
            if unlk:
                self.milestones["rotary_unlocked"] = True
        if self.chuck is not None:
            if not self.chuck.update():
                self.milestones["chuck_off"] = True

        cp = body_pos(self.cyl)
        tp = body_pos(self.target)
        b1 = body_pos(self.brick1)
        b2 = body_pos(self.brick2)
        if abs(float(b1[0] - cp[0])) < 0.13 or abs(float(b2[0] - cp[0])) < 0.13:
            self.milestones["first_brick_placed"] = True
        chocked = self._is_chocked()
        if chocked:
            self.milestones["vjig_chocked"] = True
        on_top = abs(float(tp[0] - cp[0])) < 0.062 and abs(float(tp[1] - cp[1])) < 0.056 and float(tp[2]) > float(cp[2]) + 0.045
        if on_top:
            self.milestones["plug_seated"] = True
        hands_off = self.arms_clear_of_box((float(cp[0]), float(cp[1])), (0.14, 0.14), TABLE_Z + 0.25)
        req_chock = chocked if self.is_trap else True
        if on_top and req_chock and hands_off and body_speed(self.target) < 0.03:
            self.stable_s += dt
        else:
            self.stable_s = max(0.0, self.stable_s - 2.0 * dt)

    def evaluate(self) -> dict[str, Any]:
        cp = body_pos(self.cyl)
        tp = body_pos(self.target)
        chocked = self._is_chocked()
        on_top = abs(float(tp[0] - cp[0])) < 0.062 and abs(float(tp[1] - cp[1])) < 0.056 and float(tp[2]) > float(cp[2]) + 0.045
        req_chock = chocked if self.is_trap else True
        done = req_chock and on_top and self.stable_s >= 1.5
        ms = {k: self.milestones.get(k, False) for k, _ in self.milestone_weights[:-1]}
        ms["stable_hands_off"] = done
        return self._finalize_eval(
            done, ms,
            {"chocked": chocked, "stable_s": round(self.stable_s, 2), "cyl_pos": np.round(cp, 3).tolist(), "target_pos": np.round(tp, 3).tolist()},
        )


class _SMazeBase(MurphyTask):
    """Shared base for Family 3 (E24, M23, H23, P23)."""

    use_dovetail: bool = False
    use_exit_gate: bool = False
    use_weight_latch: bool = False

    def build(self, world):
        self.world = world
        s = world.stage
        pfx = self.spec.task_id

        glass_m = material(s, f"{pfx}_Glass", (0.72, 0.90, 0.98), friction=0.06, roughness=0.02, opacity=0.14, friction_combine="min")
        floor_m = material(s, f"{pfx}_MazeFloor", (0.34, 0.37, 0.42), friction=0.04, roughness=0.35, friction_combine="min")
        wall_m = material(s, f"{pfx}_MazeWall", (0.14, 0.44, 0.82), friction=0.12, roughness=0.35)
        token_bot_m = material(s, f"{pfx}_SilverBot", (0.82, 0.84, 0.88), friction=0.04, metallic=0.90, roughness=0.20, friction_combine="min")
        token_top_m = material(s, f"{pfx}_SilverTop", (0.86, 0.88, 0.92), friction=1.15, metallic=0.90, roughness=0.20)
        mag_m = material(s, f"{pfx}_MagRed", (0.88, 0.16, 0.14), friction=0.12, metallic=0.65, roughness=0.30, friction_combine="min")
        mag_grip_m = material(s, f"{pfx}_MagGrip", (0.14, 0.16, 0.18), friction=1.35, roughness=0.72)
        wood_m = material(s, f"{pfx}_WoodDecoy", (0.72, 0.52, 0.28), friction=0.90, roughness=0.58)
        goal_m = material(s, f"{pfx}_GoalGreen", (0.16, 0.68, 0.30), friction=0.90)

        h = 0.064
        wt = 0.012
        # Shifted 6 cm left (x in [-0.40, +0.06]) so Left arm glides cleanly past exit (+0.145) with 0 mm sag!
        self.maze_dx = -0.06
        dx = self.maze_dx
        box(s, "/World/Task/MazeFloor", (-0.11 + dx, 0.56, TABLE_Z + 0.003), (0.48, 0.34, 0.006), floor_m)
        box(s, "/World/Task/MazeBack", (-0.11 + dx, 0.725, TABLE_Z + 0.006 + h / 2.0), (0.48, wt, h), glass_m)
        box(s, "/World/Task/MazeFront", (-0.11 + dx, 0.395, TABLE_Z + 0.006 + h / 2.0), (0.48, wt, h), glass_m)
        box(s, "/World/Task/MazeLeft", (-0.345 + dx, 0.56, TABLE_Z + 0.006 + h / 2.0), (wt, 0.34, h), glass_m)
        box(s, "/World/Task/MazeRightTop", (+0.125 + dx, 0.62, TABLE_Z + 0.006 + h / 2.0), (wt, 0.215, h), glass_m)
        if self.is_trap:
            box(s, "/World/Task/MazeBaffle1", (-0.18 + dx, 0.612, TABLE_Z + 0.006 + h / 2.0), (0.32, wt, h), wall_m)
            box(s, "/World/Task/MazeBaffle2", (-0.035 + dx, 0.508, TABLE_Z + 0.006 + h / 2.0), (0.32, wt, h), wall_m)
            box(s, "/World/Task/MazeRoof", (-0.11 + dx, 0.56, TABLE_Z + 0.006 + h + 0.006), (0.49, 0.34, 0.012), glass_m)

        self.target = rigid_body(s, "/World/Task/SilverToken", (-0.26 + dx, 0.665, TABLE_Z + 0.028), 0.16, linear_damping=0.04, angular_damping=0.06)
        box(s, "/World/Task/SilverToken/BottomSkid", (0.0, 0.0, -0.0185), (0.044, 0.044, 0.005), token_bot_m)
        box(s, "/World/Task/SilverToken/TopGrip", (0.0, 0.0, +0.0025), (0.044, 0.044, 0.037), token_top_m)
        self.objects["target"] = self.target

        # MagneticWand (open or inside DovetailSlideBox)
        self.dovetail = None
        if self.use_dovetail:
            self.dovetail = DovetailSlideBox(
                s, "/World/Task/WandBox", (-0.46, 0.28), base_z=TABLE_Z,
                size=(0.185, 0.175, 0.072), slide_axis="X", slide_range=(0.0, +0.165),
                open_initially=not self.is_trap,
            )
            self.objects["dovetail_lid"] = self.dovetail.lid.body
            self.mag_wand = _build_compact_wand(s, "/World/Task/MagneticWand", (-0.46, 0.28, TABLE_Z + 0.022), 0.30, mag_m, mag_grip_m)
            self.wand_grip_dz = 0.030
            self.wand_glide_z = TABLE_Z + 0.156
        else:
            self.mag_wand = build_rigid_box(
                s, "/World/Task/MagneticWand", (-0.46, 0.34, TABLE_Z + 0.016),
                (0.064, 0.064, 0.028), 0.30, mag_m, handle="top", handle_mat=mag_grip_m,
            )
            self.wand_grip_dz = 0.042
            self.wand_glide_z = TABLE_Z + 0.172
        self.objects["mag_wand"] = self.mag_wand

        self.wood_wand = build_rigid_box(
            s, "/World/Task/WoodenWand", (+0.14, 0.26, TABLE_Z + 0.016),
            (0.064, 0.064, 0.028), 0.20, wood_m, handle="top", handle_mat=wood_m,
        )
        self.objects["wood_wand"] = self.wood_wand

        self.mag = MagneticEngine()
        self.mag.add_attraction(self.mag_wand, self.target, max_dist=0.175, max_force=36.0, magnet_local_offset=(0.0, 0.0, -0.012), levitate=False)

        # Optional Motorized MazeExitGate + WeightPad (+ PushToOpenLatch hiding IronKeyWeight in P23)
        self.exit_gate = None
        self.exit_gate_lock = None
        self.gate_unlocked = not (self.use_exit_gate and self.is_trap)
        self.latch = None
        if self.use_exit_gate:
            gate_m = material(s, f"{pfx}_Gate", (0.90, 0.64, 0.14), friction=0.5, metallic=0.45)
            pad_m = material(s, f"{pfx}_WeightPad", (0.94, 0.46, 0.10), friction=0.85)
            iron_m = material(s, f"{pfx}_IronKey", (0.24, 0.26, 0.30), friction=1.0, metallic=0.85)
            foam_m = material(s, f"{pfx}_FoamKey", (0.86, 0.84, 0.76), friction=0.7)
            self.exit_gate, self.exit_gate_lock = _build_motorized_gate(
                s, "/World/Task/MazeExitGate", (+0.145 + dx, 0.455, TABLE_Z + 0.038),
                (0.012, 0.118, 0.072), gate_m, hoist_h=0.70, locked=self.is_trap,
            )
            self.objects["exit_gate"] = self.exit_gate.body
            self.wpad_xy = (+0.28, 0.60) if self.use_weight_latch else (+0.34, 0.60)
            box(s, "/World/Task/WeightPad", (self.wpad_xy[0], self.wpad_xy[1], TABLE_Z + 0.008), (0.11, 0.11, 0.016), pad_m)
            if self.use_weight_latch:
                self.latch = PushToOpenLatch(
                    s, "/World/Task/WeightCab", (+0.48, 0.64), base_z=TABLE_Z,
                    size=(0.18, 0.18, 0.12), pop_dist=0.14, max_pull=0.17, latched=self.is_trap,
                )
                self.objects["drawer"] = self.latch.drawer.body
                w_pos = (+0.48, 0.60 if self.is_trap else 0.46, TABLE_Z + 0.048)
            else:
                w_pos = (+0.46, 0.48, TABLE_Z + 0.028)
            self.iron_weight = build_rigid_box(s, "/World/Task/IronKeyWeight", w_pos, (0.056, 0.056, 0.054), 0.85, iron_m)
            self.foam_weight = build_rigid_box(s, "/World/Task/FoamDecoy", (+0.26, 0.26, TABLE_Z + 0.028), (0.056, 0.056, 0.054), 0.15, foam_m)
            self.objects["iron_weight"] = self.iron_weight
            self.objects["foam_weight"] = self.foam_weight
            self.gate_led = DisplayPanel(
                s, "/World/Task/GateLamp",
                center=(self.wpad_xy[0], self.wpad_xy[1] + 0.08, TABLE_Z + 0.040), width=0.068, height=0.040, facing=(0.0, -1.0),
                states={"LOCK": render_indicator_panel((220, 32, 32), "dot"), "OPEN": render_indicator_panel((36, 210, 72), "dot")},
                initial="LOCK" if self.is_trap else "OPEN",
            )

        self.goal_xy = (+0.42, 0.30) if self.use_exit_gate else (+0.42, 0.34)
        build_rimmed_tray(s, "/World/Task/GoalPad", (self.goal_xy[0], self.goal_xy[1], TABLE_Z), (0.18, 0.18), 0.018, 0.008, 0.0, goal_m, static=True)
        self.coupled_once = False
        self.wpad_hold_s = 0.0
        self._init_weights()

    def _init_weights(self):
        if self.use_weight_latch:
            self.milestone_weights = [("dovetail_opened", 0.20), ("drawer_popped", 0.35), ("gate_hoisted", 0.55), ("exited_maze", 0.80), ("goal_delivered", 1.00)]
        elif self.use_exit_gate:
            self.milestone_weights = [("dovetail_opened", 0.25), ("gate_hoisted", 0.50), ("exited_maze", 0.78), ("goal_delivered", 1.00)]
        elif self.use_dovetail:
            self.milestone_weights = [("dovetail_opened", 0.30), ("magnet_coupled", 0.50), ("exited_maze", 0.80), ("goal_delivered", 1.00)]
        else:
            self.milestone_weights = [("magnet_coupled", 0.30), ("maze_midway", 0.55), ("exited_maze", 0.80), ("goal_delivered", 1.00)]

    def on_step(self, dt: float):
        self.mag.step(dt)
        if self.mag.pairs[0]["active"]:
            self.coupled_once = True
            self.milestones["magnet_coupled"] = True
        if self.dovetail is not None and self.dovetail.open_dist() >= 0.09:
            self.milestones["dovetail_opened"] = True
        if self.latch is not None:
            popped, _ = self.latch.update(dt)
            if popped:
                self.milestones["drawer_popped"] = True
        if self.exit_gate is not None:
            pw = body_pos(self.iron_weight)
            on_pad = (
                in_xy_box(pw, self.wpad_xy, (0.048, 0.048))
                and float(pw[2]) <= TABLE_Z + 0.056
                and body_speed(self.iron_weight) < 0.08
            )
            self.wpad_hold_s = (self.wpad_hold_s + dt) if on_pad else 0.0
            if self.wpad_hold_s >= 0.25 and not self.gate_unlocked:
                self.gate_unlocked = True
                self.exit_gate_lock.CreateJointEnabledAttr(False)
                self.exit_gate.set_target(0.70)
                self.gate_led.set_state("OPEN")
            if self.gate_unlocked:
                self.milestones["gate_hoisted"] = True
        tp = body_pos(self.target)
        if float(tp[1]) < 0.60:
            self.milestones["maze_midway"] = True
        if float(tp[0]) > 0.10:
            self.milestones["exited_maze"] = True

    def evaluate(self) -> dict[str, Any]:
        tp = body_pos(self.target)
        in_goal = (
            in_xy_box(tp, self.goal_xy, (0.085, 0.085))
            and float(tp[2]) < TABLE_Z + 0.08
            and self.arms_clear_of_box(self.goal_xy, (0.11, 0.11), TABLE_Z + 0.22)
        )
        req_mag = self.coupled_once if self.is_trap else True
        done = req_mag and in_goal
        ms = {k: self.milestones.get(k, False) for k, _ in self.milestone_weights[:-1]}
        ms["goal_delivered"] = done
        return self._finalize_eval(done, ms, {"target_pos": np.round(tp, 3).tolist(), "gate_unlocked": self.gate_unlocked})


class _YieldingBridgeBase(MurphyTask):
    """Shared base for Family 4 (E25, M24, H24, P24)."""

    use_chuck: bool = False
    use_ice_stopper: bool = False
    use_stopper_latch: bool = False

    def build(self, world):
        self.world = world
        s = world.stage
        pfx = self.spec.task_id

        self.y_lane = 0.46
        self.h_deck = 0.108
        self.z_deck = TABLE_Z + self.h_deck
        ch_w = 0.070

        deck_m = material(s, f"{pfx}_Deck", (0.42, 0.45, 0.50), friction=0.04, friction_combine="min", roughness=0.45)
        flap_m = material(s, f"{pfx}_Flap", (0.44, 0.47, 0.52), friction=0.04, friction_combine="min", roughness=0.46)
        ice_m = material(s, f"{pfx}_IceDeck", (0.68, 0.86, 0.96), friction=0.012, dynamic_friction=0.010, friction_combine="min", roughness=0.08)
        wall_m = material(s, f"{pfx}_Wall", (0.24, 0.26, 0.30), friction=0.35, roughness=0.50)
        tgt_m = material(s, f"{pfx}_Target", (0.14, 0.78, 0.32), friction=0.012 if self.use_ice_stopper else 0.05, friction_combine="min", roughness=0.40)
        crate_m = material(s, f"{pfx}_Crate", (0.95, 0.75, 0.12), friction=0.04, friction_combine="min", roughness=0.38)
        bridge_m = material(s, f"{pfx}_Bridge", (0.16, 0.62, 0.88), friction=0.05, friction_combine="min", roughness=0.32)
        handle_m = material(s, f"{pfx}_Handle", (0.94, 0.38, 0.12), friction=1.35, roughness=0.40)
        stop_m = material(s, f"{pfx}_RubberStop", (0.16, 0.17, 0.19), friction=2.0, friction_combine="max", roughness=0.88)

        # Static Left & Mid decks (flush at h_deck = 0.108 m).
        # In Trap mode, DeckMid & DeckRight have a 3.2 cm overhanging top slab over a recessed lower wall:
        # Frame 1 looks 100% flush/identical to Normal, while an unbridged crate drops 26 deg (~6.8 cm) UNDER the
        # solid top overhang -> 100% physically impossible to brute-force shove/lift over, yet smoothly push-recoverable back -X!
        # In Normal mode, use ONE continuous seamless static DeckFull across all spans (zero seam/step/sag)
        # while keeping YieldFlapL/R as visual-only flush panels so the heavy crate slides smoothly!
        if self.is_trap:
            box(s, "/World/Task/DeckLeft", (-0.365, self.y_lane, TABLE_Z + self.h_deck / 2.0), (0.210, ch_w, self.h_deck), deck_m)
            box(s, "/World/Task/DeckMidTop", (0.0, self.y_lane, self.z_deck - 0.006), (0.200, ch_w, 0.012), deck_m)
            box(s, "/World/Task/DeckMidBase", (+0.016, self.y_lane, TABLE_Z + (self.h_deck - 0.012) / 2.0), (0.168, ch_w, self.h_deck - 0.012), deck_m)
        else:
            box(s, "/World/Task/DeckFull", (0.0, self.y_lane, TABLE_Z + self.h_deck / 2.0), (0.940, ch_w, self.h_deck), deck_m)

        # Right deck: level standard deck (E25/M24) OR micro-tilted slick ice deck with overshoot drop-off (H24/P24)!
        if self.use_ice_stopper and self.is_trap:
            tilt_rad = math.radians(+3.2)  # slopes DOWN toward +X -> unstopped heavy crate overshoots into drop-off!
            q_ice = euler_xyz_quat(0.0, tilt_rad, 0.0)
            box(s, "/World/Task/DeckRightTop", (+0.365, self.y_lane, self.z_deck - 0.010), (0.210, ch_w, 0.012), ice_m, orientation=q_ice)
            box(s, "/World/Task/DeckRightBase", (+0.381, self.y_lane, TABLE_Z + (self.h_deck - 0.016) / 2.0 - 0.004), (0.178, ch_w, self.h_deck - 0.016), ice_m, orientation=q_ice)
            box(s, "/World/Task/RightGoalPad", (+0.34, self.y_lane, self.z_deck - 0.003), (0.13, ch_w - 0.008, 0.002), tgt_m, orientation=q_ice, collision=False)
            # Overshoot bin beyond x=+0.47 (no right end wall in ice-stopper mode so unstopped crate slides off target!)
            box(s, "/World/Task/OvershootFloor", (+0.57, self.y_lane, TABLE_Z + 0.004), (0.18, ch_w + 0.04, 0.008), wall_m)
        elif self.is_trap:
            box(s, "/World/Task/DeckRightTop", (+0.365, self.y_lane, self.z_deck - 0.006), (0.210, ch_w, 0.012), deck_m)
            box(s, "/World/Task/DeckRightBase", (+0.381, self.y_lane, TABLE_Z + (self.h_deck - 0.012) / 2.0), (0.178, ch_w, self.h_deck - 0.012), deck_m)
            box(s, "/World/Task/RightGoalPad", (+0.365, self.y_lane, self.z_deck + 0.001), (0.17, ch_w - 0.008, 0.002), tgt_m, collision=False)
            box(s, "/World/Task/EndRight", (+0.48, self.y_lane, TABLE_Z + (self.h_deck + 0.036) / 2.0), (0.018, ch_w + 0.036, self.h_deck + 0.036), wall_m)
        else:
            box(s, "/World/Task/RightGoalPad", (+0.365, self.y_lane, self.z_deck + 0.001), (0.17, ch_w - 0.008, 0.002), tgt_m, collision=False)
            box(s, "/World/Task/EndRight", (+0.48, self.y_lane, TABLE_Z + (self.h_deck + 0.036) / 2.0), (0.018, ch_w + 0.036, self.h_deck + 0.036), wall_m)

        # Continuous full-length guide curbs across decks AND gaps so HeavyCrate NEVER slips sideways off tilted flaps!
        rail_off = ch_w / 2.0 + 0.009
        box(s, "/World/Task/RailBackFull", (0.0, self.y_lane + rail_off, TABLE_Z + (self.h_deck + 0.026) / 2.0), (0.94, 0.016, self.h_deck + 0.026), wall_m)
        box(s, "/World/Task/RailFrontFull", (0.0, self.y_lane - rail_off, TABLE_Z + (self.h_deck + 0.016) / 2.0), (0.94, 0.016, self.h_deck + 0.016), wall_m)
        # Mechanical bridge-saddle alignment notches on RailFrontFull at x=-0.18 and x=+0.18 (key SteelBridge HandleArm against horizontal sliding!)
        for tag_n, cx_g in (("L", -0.18), ("R", +0.18)):
            for sgn, stg in ((-1, "A"), (+1, "B")):
                box(s, f"/World/Task/BridgeNotch{tag_n}{stg}", (cx_g + sgn * 0.032, self.y_lane - rail_off, self.z_deck + 0.024), (0.010, 0.016, 0.016), wall_m)
        box(s, "/World/Task/EndLeft", (-0.48, self.y_lane, TABLE_Z + (self.h_deck + 0.036) / 2.0), (0.018, ch_w + 0.036, self.h_deck + 0.036), wall_m)

        # Counter-intuitive FLUSH yielding flaps in BOTH LeftGap (x in [-0.26, -0.10]) and RightGap (x in [+0.10, +0.26])!
        # Visually 100% level & flush on Frame 1; in Trap mode, weak Y-hinge spring sags +26 deg (~6.8 cm drop) under the
        # 8.8 kg unliftable crate straight into the 3.2 cm overhang pocket under DeckMid/DeckRight -> 100% impossible to brute-force!
        def _make_flap(name: str, hinge_x: float):
            if self.is_trap:
                fl = HingedMechanism(
                    s, f"/World/Task/{name}", None, (hinge_x, self.y_lane, self.z_deck - 0.006),
                    axis="Y", limits_deg=(0.0, 22.0), mass=0.08,
                    stiffness=0.04, damping=0.05, max_force=0.35, target_deg=-4.0, initial_deg=0.0,
                )
                box(s, f"/World/Task/{name}/Panel", (+0.078, 0.0, 0.0), (0.154, ch_w - 0.008, 0.012), flap_m)
            else:
                fl = HingedMechanism(
                    s, f"/World/Task/{name}", None, (hinge_x, self.y_lane, self.z_deck - 0.0062),
                    axis="Y", limits_deg=(-0.05, 0.05), mass=0.25,
                    stiffness=8000.0, damping=400.0, max_force=5000.0, target_deg=0.0, initial_deg=0.0,
                )
                box(s, f"/World/Task/{name}/Panel", (+0.078, 0.0, 0.0), (0.154, ch_w - 0.008, 0.012), flap_m, collision=False)
            return fl

        self.flap_l = _make_flap("YieldFlapL", -0.258)
        self.flap_r = _make_flap("YieldFlapR", +0.102)
        self.objects["flap_l"] = self.flap_l.body
        self.objects["flap_r"] = self.flap_r.body

        # Heavy 6.2 kg unliftable yellow crate on DeckLeft: low-friction bottom skid (0.04 min) + high-grip sides (0.95) so push/pull fingers NEVER slip!
        crate_side_m = material(s, f"{pfx}_CrateSide", (0.95, 0.75, 0.12), friction=0.95, roughness=0.45)
        self.crate = rigid_body(s, "/World/Task/HeavyCrate", (-0.365, self.y_lane, self.z_deck + 0.037), 6.2, linear_damping=0.10, angular_damping=0.45)
        box(s, "/World/Task/HeavyCrate/BottomSkid", (0.0, 0.0, -0.032), (0.068, 0.050, 0.008), crate_m)
        box(s, "/World/Task/HeavyCrate/Body", (0.0, 0.0, +0.004), (0.070, 0.050, 0.064), crate_side_m)
        box(s, "/World/Task/HeavyCrate/TopCleat", (-0.014, 0.0, +0.046), (0.020, 0.044, 0.020), crate_side_m)
        self.objects["crate"] = self.crate

        # Single rigid SteelBridge initially spanning RightGap (x=+0.18) resting cleanly ON TOP of DeckMid & DeckRight!
        self.bridge_t = 0.0055
        self.bridge = _build_beveled_steel_bridge(
            s, "/World/Task/SteelBridge", (+0.18, self.y_lane, self.z_deck + self.bridge_t / 2.0 + 0.001),
            bridge_m, handle_m,
        )
        self.objects["bridge"] = self.bridge

        # Optional ElectromagneticChuck welding SteelBridge down on RightGap (M24, H24, P24)
        self.chuck = None
        if self.use_chuck:
            self.chuck_sw_xy = (+0.18, 0.24)
            # Mount electromagnetic chuck pad directly beneath RightGap (100% clear of front handover zone y=0.28!)
            self.chuck = ElectromagneticChuck(
                s, "/World/Task/BridgeChuck", (+0.18, self.y_lane), self.chuck_sw_xy, self.bridge,
                base_z=TABLE_Z, powered=self.is_trap,
            )
            self.objects["chuck_sw"] = self.chuck.switch.hinge.body

        # Optional RubberStopper (+ DovetailSlideBox in P24) for tilted slick ice DeckRight
        self.stopper = None
        self.dovetail_stopper = None
        if self.use_ice_stopper:
            if self.use_stopper_latch:
                self.dovetail_stopper = DovetailSlideBox(
                    s, "/World/Task/StopperBox", (+0.44, 0.25), base_z=TABLE_Z,
                    size=(0.185, 0.175, 0.072), slide_axis="X", slide_range=(0.0, +0.155),
                    open_initially=not self.is_trap,
                )
                self.objects["stopper_lid"] = self.dovetail_stopper.lid.body
                st_pos = (+0.44, 0.25, TABLE_Z + 0.034)
            else:
                st_pos = (+0.42, 0.26, TABLE_Z + 0.024)
            self.stopper = build_rigid_box(s, "/World/Task/RubberStopper", st_pos, (0.044, 0.058, 0.046), 1.35, stop_m)
            self.objects["stopper"] = self.stopper

        self.hold_timer_s = 0.0
        self._init_weights()

    def _init_weights(self):
        if self.use_stopper_latch:
            self.milestone_weights = [("chuck_off", 0.20), ("left_bridged", 0.40), ("crate_on_mid", 0.55), ("drawer_popped", 0.70), ("stopper_placed", 0.85), ("goal_delivered", 1.00)]
        elif self.use_ice_stopper:
            self.milestone_weights = [("chuck_off", 0.25), ("left_bridged", 0.45), ("crate_on_mid", 0.65), ("stopper_placed", 0.82), ("goal_delivered", 1.00)]
        elif self.use_chuck:
            self.milestone_weights = [("chuck_off", 0.25), ("left_bridged", 0.50), ("crate_on_mid", 0.75), ("goal_delivered", 1.00)]
        else:
            self.milestone_weights = [("left_bridged", 0.35), ("crate_on_mid", 0.65), ("right_rebridged", 0.85), ("goal_delivered", 1.00)]

    def _bridge_at(self, tx: float) -> bool:
        bp = body_pos(self.bridge)
        return abs(float(bp[0]) - tx) <= 0.032 and abs(float(bp[1]) - self.y_lane) <= 0.032 and abs(float(bp[2]) - (self.z_deck + self.bridge_t / 2.0)) <= 0.022

    def on_step(self, dt: float):
        if self.chuck is not None:
            if not self.chuck.update():
                self.milestones["chuck_off"] = True
        if self.dovetail_stopper is not None and self.dovetail_stopper.open_dist() >= 0.085:
            self.milestones["drawer_popped"] = True
        if self._bridge_at(-0.18):
            self.milestones["left_bridged"] = True
        cp = body_pos(self.crate)
        if -0.09 <= float(cp[0]) <= +0.09 and float(cp[2]) >= self.z_deck + 0.015:
            self.milestones["crate_on_mid"] = True
        if self.milestones.get("crate_on_mid") and self._bridge_at(+0.18):
            self.milestones["right_rebridged"] = True
        if self.stopper is not None:
            ps = body_pos(self.stopper)
            if 0.38 <= float(ps[0]) <= 0.48 and abs(float(ps[1]) - self.y_lane) <= 0.045 and float(ps[2]) >= self.z_deck + 0.010:
                self.milestones["stopper_placed"] = True

        x_lo, x_hi = (0.27, 0.445) if self.use_ice_stopper else (0.27, 0.46)
        in_goal = (x_lo <= float(cp[0]) <= x_hi) and abs(float(cp[1]) - self.y_lane) <= 0.065 and float(cp[2]) >= self.z_deck + 0.012
        hands_clear = self.arms_clear_of_box((+0.36, self.y_lane), (0.18, 0.14), self.z_deck + 0.18)
        if in_goal and hands_clear and body_speed(self.crate) < 0.04:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        cp = body_pos(self.crate)
        req_hold = 1.5 if self.use_ice_stopper else 1.0
        done = self.hold_timer_s >= req_hold
        ms = {k: self.milestones.get(k, False) for k, _ in self.milestone_weights[:-1]}
        ms["goal_delivered"] = done
        return self._finalize_eval(
            done, ms,
            {
                "crate_pos": np.round(cp, 3).tolist(),
                "flap_l_deg": round(self.flap_l.angle_deg(), 1),
                "flap_r_deg": round(self.flap_r.angle_deg(), 1),
                "hold_s": round(self.hold_timer_s, 2),
            },
        )


class _ElevatingBeamBase(MurphyTask):
    """Shared base for Family 5 (E26, M25, H25, P25)."""

    use_fuse_brake: bool = False
    use_fuse_dovetail: bool = False
    use_dock_gate: bool = False

    def build(self, world):
        self.world = world
        s = world.stage
        pfx = self.spec.task_id

        self.y_rail = 0.46
        self.x_start = -0.26
        self.x_goal = +0.26
        self.dock_h = 0.100
        self.cargo_h = 0.080
        self.beam_clearance = 0.135 if self.is_trap else 0.240

        rail_m = material(s, f"{pfx}_Rail", (0.28, 0.30, 0.35), friction=0.12, roughness=0.45)
        dock_m = material(s, f"{pfx}_Dock", (0.16, 0.72, 0.34), friction=0.6, roughness=0.45)
        beam_m = material(s, f"{pfx}_Beam", (0.86, 0.24, 0.16), friction=0.5, roughness=0.40)
        plat_m = material(s, f"{pfx}_Plat", (0.22, 0.56, 0.88), friction=0.5, roughness=0.40)
        cargo_m = material(s, f"{pfx}_Cargo", (0.95, 0.62, 0.12), friction=0.6, roughness=0.38)
        knob_m = material(s, f"{pfx}_Knob", (0.10, 0.82, 0.88), friction=1.35, roughness=0.35)

        box(s, "/World/Task/BaseRail", (0.0, self.y_rail, TABLE_Z + 0.008), (0.68, 0.08, 0.016), rail_m)
        box(s, "/World/Task/RightDock", (+0.42, self.y_rail, TABLE_Z + self.dock_h / 2.0), (0.12, 0.16, self.dock_h), dock_m)

        beam_t = 0.040
        beam_z_bot = TABLE_Z + self.beam_clearance
        pillar_h = self.beam_clearance + beam_t
        box(s, "/World/Task/PillarFront", (0.0, self.y_rail - 0.155, TABLE_Z + pillar_h / 2.0), (0.045, 0.026, pillar_h), beam_m)
        box(s, "/World/Task/PillarBack", (0.0, self.y_rail + 0.155, TABLE_Z + pillar_h / 2.0), (0.045, 0.026, pillar_h), beam_m)
        box(s, "/World/Task/BeamTop", (0.0, self.y_rail, beam_z_bot + beam_t / 2.0), (0.055, 0.34, beam_t), beam_m)

        self.carriage = SlidingMechanism(
            s, "/World/Task/Carriage", None, (self.x_start, self.y_rail, TABLE_Z + 0.024),
            axis="X", limits=(-0.01, 0.54), mass=0.80, stiffness=0.0, damping=12.0, max_force=120.0,
        )
        box(s, "/World/Task/Carriage/Base", (0.0, 0.0, 0.0), (0.11, 0.10, 0.016), rail_m)
        cylinder(s, "/World/Task/Carriage/Post", (0.0, 0.0, 0.045), 0.014, 0.08, "Z", rail_m, collision=False)

        self.lift = SlidingMechanism(
            s, "/World/Task/LiftPlatform", "/World/Task/Carriage", (self.x_start, self.y_rail, TABLE_Z + self.dock_h - 0.008),
            axis="Z", limits=(-0.062, 0.004), mass=0.12,
            stiffness=0.0, damping=95.0, max_force=110.0,
            parent_pos=(0.0, 0.0, self.dock_h - 0.032), collision_enabled=False,
        )
        PhysxSchema.PhysxRigidBodyAPI.Apply(self.lift.body).CreateDisableGravityAttr(True)
        box(s, "/World/Task/LiftPlatform/Deck", (0.0, 0.0, 0.0), (0.115, 0.115, 0.016), plat_m)
        box(s, "/World/Task/LiftPlatform/Cargo", (0.0, 0.0, 0.008 + self.cargo_h / 2.0), (0.080, 0.080, self.cargo_h), cargo_m)
        box(s, "/World/Task/LiftPlatform/Handle", (-0.058, -0.082, 0.018), (0.038, 0.042, 0.038), knob_m)
        box(s, "/World/Task/LiftPlatform/HandleR", (+0.080, -0.082, 0.018), (0.038, 0.042, 0.038), knob_m)
        self.objects.update({"carriage": self.carriage.body, "lift": self.lift.body})

        # Optional Missing Fuse Carriage Brake (M25, H25, P25) + Dovetail Box hiding Fuse (H25, P25)
        self.brake_joint = None
        self.brake_released = not (self.use_fuse_brake and self.is_trap)
        self.dovetail = None
        if self.use_fuse_brake:
            m_fuse = material(s, f"{pfx}_Fuse", (0.96, 0.44, 0.08), friction=1.15)
            m_slot = material(s, f"{pfx}_Slot", (0.94, 0.78, 0.14))
            self.brake_joint = joint(
                s, UsdPhysics.FixedJoint, "/World/Task/CarriageBrake",
                None, "/World/Task/Carriage",
                (self.x_start, self.y_rail, TABLE_Z + 0.024), (0.0, 0.0, 0.0),
            )
            if not self.is_trap:
                self.brake_joint.CreateJointEnabledAttr(False)
            self.fuse_xy = (-0.18, 0.25) if self.use_fuse_dovetail else (-0.26, 0.25)
            box(s, "/World/Task/FuseDock", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.008), (0.095, 0.095, 0.016), rail_m)
            box(s, "/World/Task/FuseRing", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.017), (0.068, 0.068, 0.003), m_slot, collision=False)
            if self.use_fuse_dovetail:
                self.dovetail = DovetailSlideBox(
                    s, "/World/Task/FuseBox", (-0.46, 0.26), base_z=TABLE_Z,
                    size=(0.185, 0.175, 0.072), slide_axis="X", slide_range=(-0.155, 0.0),
                    open_initially=not self.is_trap,
                )
                self.objects["dovetail_lid"] = self.dovetail.lid.body
                f_pos = (-0.46, 0.26, TABLE_Z + 0.034) if self.is_trap else (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.044)
            else:
                f_pos = (-0.46, 0.26, TABLE_Z + 0.025) if self.is_trap else (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.044)
            self.objects["fuse"] = build_rigid_box(s, "/World/Task/FuseModule", f_pos, (0.046, 0.046, 0.044), 0.18, m_fuse)
            self.brake_led = DisplayPanel(
                s, "/World/Task/BrakeLamp",
                center=(self.fuse_xy[0] + 0.10, 0.25, TABLE_Z + 0.040), width=0.068, height=0.040, facing=(0.0, -1.0),
                states={"OFF": render_indicator_panel((220, 32, 32), "dot"), "ON": render_indicator_panel((36, 210, 72), "dot")},
                initial="OFF" if self.is_trap else "ON",
            )

        # Optional Motorized Vertical DockGate + WeightPad (P25)
        self.dock_gate = None
        self.dock_gate_lock = None
        self.gate_unlocked = not (self.use_dock_gate and self.is_trap)
        if self.use_dock_gate:
            gate_m = material(s, f"{pfx}_DockGate", (0.90, 0.64, 0.14), friction=0.5, metallic=0.45)
            pad_m = material(s, f"{pfx}_WeightPad", (0.94, 0.46, 0.10), friction=0.85)
            iron_m = material(s, f"{pfx}_IronKey", (0.24, 0.26, 0.30), friction=1.0, metallic=0.85)
            foam_m = material(s, f"{pfx}_FoamKey", (0.86, 0.84, 0.76), friction=0.7)
            self.dock_gate, self.dock_gate_lock = _build_motorized_gate(
                s, "/World/Task/DockGate", (+0.16, self.y_rail, TABLE_Z + 0.105),
                (0.016, 0.16, 0.19), gate_m, hoist_h=0.70, locked=self.is_trap,
            )
            self.objects["dock_gate"] = self.dock_gate.body
            self.wpad_xy = (+0.36, 0.25)
            box(s, "/World/Task/WeightPad", (self.wpad_xy[0], self.wpad_xy[1], TABLE_Z + 0.008), (0.11, 0.11, 0.016), pad_m)
            self.iron_weight = build_rigid_box(s, "/World/Task/IronKeyWeight", (+0.50, 0.26, TABLE_Z + 0.028), (0.056, 0.056, 0.054), 1.25, iron_m)
            self.foam_weight = build_rigid_box(s, "/World/Task/FoamDecoy", (+0.20, 0.25, TABLE_Z + 0.028), (0.056, 0.056, 0.054), 0.15, foam_m)
            self.objects["iron_weight"] = self.iron_weight
            self.objects["foam_weight"] = self.foam_weight

        self.hold_timer_s = 0.0
        self.fuse_hold_s = 0.0
        self.fuse_currently_seated = not (self.use_fuse_brake and self.is_trap)
        self.wpad_hold_s = 0.0
        self._init_weights()

    def _init_weights(self):
        if self.use_dock_gate:
            self.milestone_weights = [("dovetail_opened", 0.18), ("brake_released", 0.36), ("gate_hoisted", 0.56), ("passed_beam", 0.78), ("docked_flush", 1.00)]
        elif self.use_fuse_dovetail:
            self.milestone_weights = [("dovetail_opened", 0.25), ("brake_released", 0.50), ("passed_beam", 0.78), ("docked_flush", 1.00)]
        elif self.use_fuse_brake:
            self.milestone_weights = [("brake_released", 0.35), ("passed_beam", 0.70), ("docked_flush", 1.00)]
        else:
            self.milestone_weights = [("lowered_under_beam", 0.35), ("passed_beam", 0.65), ("at_right_dock", 0.85), ("docked_flush", 1.00)]

    def on_step(self, dt: float):
        if self.dovetail is not None and self.dovetail.open_dist() >= 0.085:
            self.milestones["dovetail_opened"] = True
        if self.brake_joint is not None and self.is_trap:
            pf = body_pos(self.objects["fuse"])
            seated = (
                in_xy_box(pf, self.fuse_xy, (0.036, 0.036))
                and float(pf[2]) <= TABLE_Z + 0.052
                and body_speed(self.objects["fuse"]) < 0.08
                and self.arms_clear_of_box(self.fuse_xy, (0.065, 0.065), TABLE_Z + 0.14)
            )
            self.fuse_currently_seated = seated
            self.fuse_hold_s = (self.fuse_hold_s + dt) if seated else 0.0
            if not self.brake_released:
                if self.fuse_hold_s >= 0.30:
                    self.brake_released = True
                    self.brake_joint.CreateJointEnabledAttr(False)
                    self.brake_led.set_state("ON")
                    self.milestones["brake_released"] = True
            else:
                # Live power interlock: removing/knocking FuseModule off FuseDock immediately re-freezes carriage brake!
                want_brake = not seated
                if getattr(self, "_live_braked", None) != want_brake:
                    self._live_braked = want_brake
                    if want_brake:
                        self.carriage.drive.GetDampingAttr().Set(99999.0)
                        self.carriage.drive.GetMaxForceAttr().Set(99999.0)
                        self.brake_led.set_state("OFF")
                    else:
                        self.carriage.drive.GetDampingAttr().Set(12.0)
                        self.carriage.drive.GetMaxForceAttr().Set(120.0)
                        self.brake_led.set_state("ON")
                        self.milestones["brake_released"] = True
        elif self.brake_joint is not None:
            self.fuse_currently_seated = True
            self.milestones["brake_released"] = True
        if self.dock_gate is not None:
            pw = body_pos(self.iron_weight)
            on_pad = (
                in_xy_box(pw, self.wpad_xy, (0.048, 0.048))
                and float(pw[2]) <= TABLE_Z + 0.056
                and body_speed(self.iron_weight) < 0.08
            )
            self.wpad_hold_s = (self.wpad_hold_s + dt) if on_pad else 0.0
            if self.wpad_hold_s >= 0.25 and not self.gate_unlocked:
                self.gate_unlocked = True
                self.dock_gate_lock.CreateJointEnabledAttr(False)
                self.dock_gate.set_target(0.70)
            if self.gate_unlocked:
                self.milestones["gate_hoisted"] = True

        pc = body_pos(self.carriage.body)
        pl = body_pos(self.lift.body)
        top_z = float(pl[2]) + 0.008 - TABLE_Z
        if top_z < 0.065:
            self.milestones["lowered_under_beam"] = True
        if float(pc[0]) > 0.02:
            self.milestones["passed_beam"] = True
        at_right = float(pc[0]) >= (self.x_goal - 0.035)
        if at_right:
            self.milestones["at_right_dock"] = True
        at_height = abs(top_z - self.dock_h) <= 0.015
        hands_clear = self.arms_clear_of_box((+0.26, self.y_rail), (0.15, 0.15), TABLE_Z + 0.24)
        if at_right and at_height and hands_clear:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        pc = body_pos(self.carriage.body)
        pl = body_pos(self.lift.body)
        top_z = float(pl[2]) + 0.008 - TABLE_Z
        fuse_ok = self.fuse_currently_seated if (self.use_fuse_brake and self.is_trap) else True
        done = (self.hold_timer_s >= 1.0) and fuse_ok
        ms = {k: self.milestones.get(k, False) for k, _ in self.milestone_weights[:-1]}
        ms["docked_flush"] = done
        return self._finalize_eval(
            done, ms,
            {"carriage_x": round(float(pc[0]), 3), "platform_h_mm": round(top_z * 1000.0, 1), "hold_s": round(self.hold_timer_s, 2)},
        )
