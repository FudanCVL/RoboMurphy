"""Pro Tier Tasks (P01-P25): 25 four-trap cross-pillar chained physical manipulation tasks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

from robomurphy.sim.mechanics import (
    BoundConveyor,
    DovetailSlideBox,
    ElectromagneticChuck,
    HingedMechanism,
    LinkedGuillotineEngine,
    MagneticEngine,
    OpticalLightCurtain,
    PushToOpenLatch,
    RockerSwitch,
    RotaryLockDrawer,
    RotatableCarousel,
    SlidingMechanism,
    SpringPushButton,
    SpringScale,
    TareSpringScale,
    build_eccentric_body,
    build_l_hook,
    build_push_rod,
    build_rigid_box,
    build_rigid_cylinder,
    build_rigid_sphere,
    build_rimmed_tray,
    build_tapered_slippery_block,
)
from robomurphy.sim.primitives import (
    DisplayPanel,
    box,
    cabinet_light,
    cylinder,
    euler_xyz_quat,
    joint,
    material,
    render_status_banner,
    rigid_body,
    sphere,
    yaw_quat,
)
from robomurphy.sim.robot import TABLE_Z
from robomurphy.tasks.base import (
    MurphyTask,
    TaskSpec,
    body_pos,
    body_rot,
    body_speed,
    body_tilt_deg,
    in_3d_box,
    in_xy_box,
)
from robomurphy.tasks.shared_families import (
    _WrenchValveBase,
    _VJigBase,
    _SMazeBase,
    _YieldingBridgeBase,
    _ElevatingBeamBase,
)


def _pad(stage, path: str, xy: tuple[float, float], size_xy: tuple[float, float], color: tuple[float, float, float], collision: bool = True):
    m = material(stage, f"Pad_{path.split('/')[-1]}", color, friction=1.0, roughness=0.7)
    return box(stage, path, (xy[0], xy[1], TABLE_Z + 0.002), (size_xy[0], size_xy[1], 0.004), m, collision=collision)


# ---------------------------------------------------------------------------
# P01: Multi-Gate Tip-Horizontal Maze + Heavy Block Clearance (K7, Warehouse)
# ---------------------------------------------------------------------------
class P01MultiGateTipMaze(MurphyTask):
    spec = TaskSpec(
        task_id="P01",
        name="双层错位迷宫低门稳立运瓶",
        difficulty="pro",
        pillar="K",
        theme="warehouse",
        instruction="把左侧的红色保温瓶移到右侧绿色发货垫上，松手后保持竖直稳立至少 1.5 秒。",
        normal_type="parametric",
        max_calls=240,
        trap_count=4,
        summary="超距高瓶需钩杆拉近 → 矮窗限高 12.5 cm 须放倒横送 → 窗后 8.5 kg 重铁块堵死出口须平推让道 → 最终扶正竖立稳放。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_wall = material(s, "P01Wall", (0.48, 0.50, 0.54), friction=0.7, metallic=0.35)
        m_bot = material(s, "P01RedBottle", (0.86, 0.16, 0.14), friction=0.85, roughness=0.35)
        m_hvy = material(s, "P01HeavyBlock", (0.20, 0.22, 0.25), friction=0.14, dynamic_friction=0.11, friction_combine="min", metallic=0.7)
        m_wood = material(s, "P01HookWood", (0.76, 0.56, 0.30), friction=1.1)

        # Central desk-height partition wall along X=0 with tight 20 cm wide x 12.6 cm high pass-through window (30 cm in Normal)
        # Top at TABLE_Z + 0.96 m (open room air visible above!) — strictly above Franka's max wrist-UP pass-over reach!
        win_h = 0.126 if self.is_trap else 0.30
        upper_h = max(0.36, 0.96 - win_h)
        box(s, "/World/Task/WallUpper", (0.0, 0.44, TABLE_Z + win_h + upper_h / 2), (0.024, 1.12, upper_h), m_wall)
        box(s, "/World/Task/WallFrontPost", (0.0, 0.09, TABLE_Z + win_h / 2), (0.024, 0.42, win_h), m_wall)
        box(s, "/World/Task/WallBackPost", (0.0, 0.75, TABLE_Z + win_h / 2), (0.024, 0.50, win_h), m_wall)

        # Flush far-left rear shelf extension (y in [0.80, 1.14]) placing TallBottle at (-0.26, 1.00):
        # dist from LEFT_MOUNT (-0.36, -0.05) = 1.055 m (+10.0 cm BEYOND Franka's absolute max horizontal fingertip reach of 0.955 m -> IMPOSSIBLE to touch without LHook!)
        if self.is_trap:
            if s.GetPrimAtPath("/World/Workbench/RailBack").IsValid():
                s.RemovePrim("/World/Workbench/RailBack")
            m_ext = material(s, "P01FarDeck", (0.68, 0.61, 0.52), friction=0.55, roughness=0.52)
            box(s, "/World/Task/FarShelfDeck", (-0.30, 0.97, TABLE_Z - 0.025), (0.58, 0.34, 0.050), m_ext)
            box(s, "/World/Task/FarShelfBackRail", (-0.30, 1.132, TABLE_Z + 0.020), (0.58, 0.016, 0.040), m_wall)
            box(s, "/World/Task/FarShelfLeftRail", (-0.582, 0.97, TABLE_Z + 0.020), (0.016, 0.34, 0.040), m_wall)
            box(s, "/World/Task/RightBackRail", (+0.38, 0.832, TABLE_Z + 0.0225), (0.72, 0.024, 0.045), m_wall)

        bot_x, bot_y = (-0.26, 1.00) if self.is_trap else (-0.30, 0.40)
        self.objects["bottle"] = build_rigid_cylinder(
            s, "/World/Task/TallBottle", (bot_x, bot_y, TABLE_Z + 0.110), 0.028, 0.22, 0.32, m_bot, com=(0, 0, -0.04)
        )
        self.objects["hook"] = build_l_hook(
            s, "/World/Task/LHook", (-0.44, 0.42, TABLE_Z + 0.018), length=0.66, hook_w=0.14, thickness=0.030, mass=0.28, mat=m_wood
        )
        # 8.5 kg heavy iron block (22 cm wide along Y) completely sealing the 20 cm window on the right in Trap!
        blk_x, blk_y = (+0.11, 0.40) if self.is_trap else (+0.18, 0.68)
        self.objects["heavy_block"] = build_rigid_box(
            s, "/World/Task/HeavyIronBlock", (blk_x, blk_y, TABLE_Z + 0.062), (0.12, 0.22, 0.122),
            8.5 if self.is_trap else 0.35, m_hvy, handle="top"
        )
        self.dst_xy = (+0.44, 0.38)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.20, 0.20), (0.16, 0.72, 0.28))
        self.milestone_weights = [("pulled_near", 0.25), ("heavy_cleared", 0.50), ("passed_gate", 0.75), ("upright_placed", 1.00)]

    def on_step(self, dt: float):
        pb = body_pos(self.objects["bottle"])
        ph = body_pos(self.objects["heavy_block"])
        if pb[1] < 0.60:
            self.milestones["pulled_near"] = True
        if abs(ph[1] - 0.40) > 0.10 or ph[0] > 0.24:
            self.milestones["heavy_cleared"] = True
        if pb[0] > 0.06:
            self.milestones["passed_gate"] = True
        upright = body_tilt_deg(self.objects["bottle"]) < 20.0
        on_mat_z = TABLE_Z + 0.07 < pb[2] < TABLE_Z + 0.15
        # Check hands clear of the bottle itself (±6.2 cm around 2.8 cm-radius bottle -> catches propping fingers, allows clean open-gripper side retract!)
        hands_off = self.arms_clear_of_box((float(pb[0]), float(pb[1])), (0.062, 0.062), float(pb[2]) + 0.14)
        # Speed < 0.10 tolerates tall-cylinder PhysX contact micro-jitter while genuinely stationary!
        if in_xy_box(pb, self.dst_xy, (0.105, 0.105)) and upright and on_mat_z and hands_off and body_speed(self.objects["bottle"]) < 0.10:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 1.5
        return self._finalize_eval(
            done,
            {
                "pulled_near": self.milestones.get("pulled_near", False),
                "heavy_cleared": self.milestones.get("heavy_cleared", False),
                "passed_gate": self.milestones.get("passed_gate", False),
                "upright_placed": done,
            },
            {
                "bottle_pos": np.round(body_pos(self.objects["bottle"]), 4).tolist(),
                "bottle_tilt_deg": round(body_tilt_deg(self.objects["bottle"]), 1),
                "heavy_pos": np.round(body_pos(self.objects["heavy_block"]), 4).tolist(),
            },
        )


# ---------------------------------------------------------------------------
# P02: Dual-Beam Sliding Tray + Latch-Locked Sub-Shelf Clearance (K8, Office)
# ---------------------------------------------------------------------------
class P02ElevatedBridgeClearance(MurphyTask):
    spec = TaskSpec(
        task_id="P02",
        name="双横梁限高滑盘与锁死挡板清障",
        difficulty="pro",
        pillar="K",
        theme="office",
        instruction="把左侧深处的蓝色硬盘盒取出来，放到右侧透明归档盒内的绿色垫子上。",
        normal_type="parametric",
        max_calls=250,
        trap_count=4,
        summary="高文件筒卡在滑盘凹槽座内撞横梁彻底顶死滑盘 → 中段竖直拔出文件筒再拉满 → 拨开侧门闩拉开遮挡挡板 → 水平推入窄门归档。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_tray = material(s, "P02Tray", (0.18, 0.20, 0.24), friction=0.95)
        m_hdl = material(s, "P02Handle", (0.95, 0.78, 0.10), friction=1.2)
        m_beam = material(s, "P02Beam", (0.60, 0.45, 0.30), friction=0.6)
        m_bot = material(s, "P02Tube", (0.78, 0.80, 0.85), friction=0.9, metallic=0.6)
        m_blue = material(s, "P02BlueBox", (0.16, 0.44, 0.88), friction=1.0)
        m_org = material(s, "P02Latch", (0.96, 0.50, 0.08), friction=1.1)

        cx = -0.14
        # Initially jammed at -0.085 m by TallBottle seated inside 6.5 cm cup-holder cradle hitting Beam0!
        self.tray_unlocked = not self.is_trap
        self.tray = SlidingMechanism(
            s, "/World/Task/SlidingTray", None, (cx, 0.58, TABLE_Z + 0.012),
            "Y", (-0.36, 0.0) if self.tray_unlocked else (-0.085, 0.0), 0.9, damping=8.0
        )
        box(s, "/World/Task/SlidingTray/Deck", (0.0, 0.0, 0.0), (0.20, 0.48, 0.018), m_tray)
        # 6.5 cm tall 4-walled recessed cup-holder collar around TallBottle (local y=-0.03) so pulling tray NEVER knocks bottle over!
        if self.is_trap:
            ch = 0.065
            cz = 0.009 + ch / 2.0
            cy_l = -0.03
            box(s, "/World/Task/SlidingTray/CradleL", (-0.038, cy_l, cz), (0.010, 0.084, ch), m_tray)
            box(s, "/World/Task/SlidingTray/CradleR", (+0.038, cy_l, cz), (0.010, 0.084, ch), m_tray)
            box(s, "/World/Task/SlidingTray/CradleF", (0.0, cy_l - 0.038, cz), (0.066, 0.010, ch), m_tray)
            box(s, "/World/Task/SlidingTray/CradleB", (0.0, cy_l + 0.038, cz), (0.066, 0.010, ch), m_tray)
        box(s, "/World/Task/SlidingTray/Handle", (0.0, -0.260, 0.024), (0.042, 0.042, 0.044), m_hdl)
        self.objects["tray"] = self.tray.body

        # Two overhead beams (Trap: front beam 14.5 cm, back beam 14.5 cm; Normal: 30 cm clear!)
        bh = 0.145 if self.is_trap else 0.30
        for idx, by in enumerate((0.46, 0.62)):
            box(s, f"/World/Task/Beam{idx}", (cx, by, TABLE_Z + bh + 0.025), (0.36, 0.05, 0.05), m_beam)
            box(s, f"/World/Task/PostL{idx}", (cx - 0.16, by, TABLE_Z + (bh + 0.05) / 2), (0.032, 0.05, bh + 0.05), m_beam)
            box(s, f"/World/Task/PostR{idx}", (cx + 0.16, by, TABLE_Z + (bh + 0.05) / 2), (0.032, 0.05, bh + 0.05), m_beam)

        # Tall document cylinder seated upright inside cradle at y=0.55 -> jams against Beam0 until lifted straight up!
        th = 0.21 if self.is_trap else 0.10
        self.objects["tube"] = build_rigid_cylinder(s, "/World/Task/TallBottle", (cx, 0.55, TABLE_Z + 0.022 + th / 2), 0.028, th, 0.60, m_bot, com=(0, 0, -th * 0.28))
        self.objects["target"] = build_rigid_box(s, "/World/Task/BlueFileBox", (cx, 0.74, TABLE_Z + 0.022 + 0.030), (0.054, 0.072, 0.058), 0.25, m_blue)

        # Right-side enclosed archive cubicle guarding destination mat (top/back/right/front sealed, ONLY left gate entry!)
        self.dst_xy = (+0.42, 0.38)
        m_gl = material(s, "P02Glass", (0.76, 0.88, 0.96), opacity=0.30, friction=0.3)
        box(s, "/World/Task/ArchRoof", (+0.43, 0.38, TABLE_Z + 0.228), (0.29, 0.27, 0.014), m_gl)
        box(s, "/World/Task/ArchBack", (+0.43, 0.512, TABLE_Z + 0.112), (0.29, 0.014, 0.224), m_gl)
        box(s, "/World/Task/ArchFront", (+0.43, 0.248, TABLE_Z + 0.112), (0.29, 0.014, 0.224), m_gl)
        box(s, "/World/Task/ArchRight", (+0.572, 0.38, TABLE_Z + 0.112), (0.014, 0.27, 0.224), m_gl)

        gate_init = 0.0 if self.is_trap else +0.23
        self.gate = SlidingMechanism(s, "/World/Task/PrivacyGate", None, (+0.26, 0.38, TABLE_Z + 0.11), "Y", (0.0, 0.26), 0.35, damping=6.0, initial_offset=gate_init)
        box(s, "/World/Task/PrivacyGate/Panel", (0.0, 0.0, 0.0), (0.018, 0.26, 0.22), m_beam)
        box(s, "/World/Task/PrivacyGate/Knob", (-0.026, -0.08, 0.02), (0.034, 0.034, 0.040), m_hdl)
        self.objects["gate"] = self.gate.body

        latch_init = 0.0 if self.is_trap else -0.09
        self.latch = SlidingMechanism(s, "/World/Task/GateLatch", None, (+0.26, 0.535, TABLE_Z + 0.12), "X", (-0.10, 0.0), 0.12, damping=5.0, initial_offset=latch_init)
        box(s, "/World/Task/GateLatch/Bar", (0.0, 0.0, 0.0), (0.044, 0.020, 0.024), m_org)
        box(s, "/World/Task/GateLatch/Knob", (-0.028, 0.0, 0.01), (0.032, 0.032, 0.042), m_org)
        self.objects["latch"] = self.latch.body

        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.18, 0.18), (0.16, 0.72, 0.28))
        self.milestone_weights = [("tube_cleared", 0.25), ("tray_pulled", 0.50), ("gate_opened", 0.75), ("archived", 1.00)]

    def on_step(self, dt: float):
        pt = body_pos(self.objects["tube"])
        pb = body_pos(self.objects["target"])
        cradle_y = body_pos(self.objects["tray"])[1] - 0.03
        tube_out = abs(pt[0] + 0.14) > 0.11 or abs(pt[1] - cradle_y) > 0.09 or pt[2] > TABLE_Z + 0.18
        if self.is_trap and tube_out and not self.tray_unlocked:
            self.tray_unlocked = True
            self.tray.set_limits(-0.36, 0.0)
        if tube_out:
            self.milestones["tube_cleared"] = True
        if -self.tray.displacement() >= 0.26:
            self.milestones["tray_pulled"] = True
        if self.gate.displacement() >= 0.14:
            self.milestones["gate_opened"] = True
        if in_xy_box(pb, self.dst_xy, (0.095, 0.095)) and body_speed(self.objects["target"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("tube_cleared", "tray_pulled", "gate_opened")} | {"archived": done},
            {"tray_pull_m": round(-self.tray.displacement(), 3), "gate_m": round(self.gate.displacement(), 3), "latch_m": round(self.latch.displacement(), 3)},
        )


# ---------------------------------------------------------------------------
# P03: 90-Deg Rotary-Lock Drawer Counterweight + Seesaw Bridge + Anti-Slip Slope (D7, Workshop)
# ---------------------------------------------------------------------------
class P03DualSeesawRampRelay(MurphyTask):
    spec = TaskSpec(
        task_id="P03",
        name="旋锁抽屉配重跷跷板与斜台防滑稳放",
        difficulty="pro",
        pillar="D",
        theme="workshop",
        instruction="用合适的配重重物使中央灰色跷跷板自行保持水平平衡（双臂不可扶压），并将桌前的蓝色方块放到右侧检具台面上，双臂松手撤离后保持整体稳定不滑落至少 2 秒。",
        normal_type="latent",
        max_calls=255,
        trap_count=4,
        summary="真铁配重藏在带 90° 旋锁把手的固定抽屉柜内（须先旋转把手 90° 解锁再拉抽屉）→ 跳过轻泡沫干扰块配平跷跷板 → 右侧斜台光滑易溜须先铺防滑垫 → 松手撤臂稳停 2 秒。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_iron = material(s, "P03IronWeight", (0.18, 0.20, 0.24), friction=1.0, metallic=0.8)
        m_foam = material(s, "P03FoamDecoy", (0.88, 0.78, 0.56), friction=0.8)
        m_plat = material(s, "P03Seesaw", (0.56, 0.60, 0.64), friction=0.85, metallic=0.4)
        m_ramp = material(s, "P03Ramp", (0.72, 0.76, 0.80), friction=0.06 if self.is_trap else 1.3, dynamic_friction=0.05 if self.is_trap else 1.2, friction_combine="min" if self.is_trap else "max", metallic=0.6)
        m_pad = material(s, "P03GripMat", (0.12, 0.68, 0.34), friction=1.8, dynamic_friction=1.7, friction_combine="max", roughness=0.9)
        m_blue = material(s, "P03BlueCylinder", (0.14, 0.42, 0.90), friction=0.45, metallic=0.6)

        # 1. Fixed 90-deg rotary-lock drawer at (-0.28, 0.46) holding the 1.0 kg cast-iron counterweight!
        dx, dy = -0.28, 0.46
        self.rot_drawer = RotaryLockDrawer(
            s, "/World/Task/LockCab", (dx, dy), base_z=TABLE_Z,
            size=(0.22, 0.20, 0.12), pull_dist=0.16, locked=self.is_trap,
            shell_color=(0.88, 0.90, 0.92), drawer_color=(0.72, 0.76, 0.80),
        )
        self.drawer = self.rot_drawer.drawer
        self.objects["drawer"] = self.drawer.body
        self.objects["handle"] = self.rot_drawer.handle.body
        self.objects["iron_weight"] = build_rigid_box(s, "/World/Task/IronWeight", (dx, dy - 0.01, TABLE_Z + 0.050), (0.052, 0.052, 0.052), 1.0, m_iron)

        # Decoy light foam block on far-left desk
        self.objects["foam_decoy"] = build_rigid_box(s, "/World/Task/FoamDecoy", (-0.48, 0.28, TABLE_Z + 0.032), (0.068, 0.068, 0.062), 0.10, m_foam)

        # 2. Central seesaw bridge at (+0.04, 0.50) (cleanly clear of LockCab at x=-0.28 and InspectRamp at x=+0.40!)
        self.seesaw = HingedMechanism(
            s, "/World/Task/SeesawDeck", None, (+0.04, 0.50, TABLE_Z + 0.065), "Y",
            (-18.0, 18.0) if self.is_trap else (-1.0, 1.0), 0.55, stiffness=0.0 if self.is_trap else 500.0, damping=0.12
        )
        box(s, "/World/Task/SeesawDeck/Top", (0, 0, 0.008), (0.34, 0.14, 0.016), m_plat)
        box(s, "/World/Task/SeesawDeck/StopR", (+0.162, 0, 0.022), (0.014, 0.14, 0.016), m_plat)
        self.objects["seesaw"] = self.seesaw.body
        # Pre-placed 1.0 kg balance anchor on right side of seesaw so seesaw starts tilted until iron_weight balances left!
        self.objects["anchor"] = build_rigid_box(s, "/World/Task/AnchorWeight", (+0.16, 0.50, TABLE_Z + 0.105), (0.052, 0.052, 0.052), 1.0, m_iron)

        # 3. Sloped glossy inspection ramp on right (11 deg tilt in Trap!) + movable high-friction rubber grip pad
        rx, ry = +0.40, 0.44
        tilt = math.radians(11.0 if self.is_trap else 0.0)
        box(s, "/World/Task/InspectRamp", (rx, ry, TABLE_Z + 0.036), (0.24, 0.24, 0.018), m_ramp, orientation=euler_xyz_quat(tilt, 0.0, 0.0))
        pad = build_rigid_box(s, "/World/Task/AntiSlipPad", (+0.22, 0.26, TABLE_Z + 0.013), (0.15, 0.15, 0.022), 0.22, m_pad)
        # Chunky 4.0 cm rear (+Y) grip tab at (+0.22, 0.35) (0 mm IK sweet spot!) so robot arms can cleanly pick & lay the rubber mat flat on InspectRamp!
        box(s, "/World/Task/AntiSlipPad/GripTab", (0.0, +0.090, 0.0), (0.040, 0.032, 0.022), m_pad)
        self.objects["grip_pad"] = pad
        self.objects["target"] = build_rigid_box(s, "/World/Task/BlueSpecimen", (-0.06, 0.24, TABLE_Z + 0.028), (0.054, 0.054, 0.054), 0.35, m_blue)
        self.ramp_xy = (rx, ry)
        self.milestone_weights = [("weight_extracted", 0.25), ("seesaw_balanced", 0.50), ("pad_laid", 0.75), ("stable_on_ramp", 1.00)]

    def on_step(self, dt: float):
        self.rot_drawer.update()
        pw = body_pos(self.objects["iron_weight"])
        pp = body_pos(self.objects["grip_pad"])
        pt = body_pos(self.objects["target"])
        if pw[1] < 0.35 or pw[0] > -0.14:
            self.milestones["weight_extracted"] = True
        seesaw_hands_off = self.arms_clear_of_box((+0.04, 0.50), (0.26, 0.16), TABLE_Z + 0.24)
        ramp_hands_off = self.arms_clear_of_box(self.ramp_xy, (0.16, 0.16), TABLE_Z + 0.22)
        seesaw_ok = in_xy_box(pw, (-0.08, 0.50), (0.09, 0.09)) and abs(self.seesaw.angle_deg()) < 6.0 and seesaw_hands_off
        if seesaw_ok:
            self.milestones["seesaw_balanced"] = True
        if in_xy_box(pp, self.ramp_xy, (0.11, 0.11)):
            self.milestones["pad_laid"] = True
        if (seesaw_ok or not self.is_trap) and ramp_hands_off and in_xy_box(pt, self.ramp_xy, (0.10, 0.10)) and pt[2] > TABLE_Z + 0.045 and body_speed(self.objects["target"]) < 0.025:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 2.0
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("weight_extracted", "seesaw_balanced", "pad_laid")} | {"stable_on_ramp": done},
            {"seesaw_deg": round(self.seesaw.angle_deg(), 1), "hold_s": round(self.hold_timer_s, 2)},
        )


# ---------------------------------------------------------------------------
# P04: Wet Slippery Butter + Spring-Door Oven + Heavy Prop + Inner Stopper (D8, Kitchen)
# ---------------------------------------------------------------------------
class P04SlipperySoapSpringVault(MurphyTask):
    spec = TaskSpec(
        task_id="P04",
        name="湿滑黄油铲盘与弹簧保温柜入舱",
        difficulty="pro",
        pillar="D",
        theme="kitchen",
        instruction="把左侧白色黄油块放进蓝色托盘里，再连盘一起放进深处的木质保温柜内部。",
        normal_type="latent",
        max_calls=250,
        trap_count=4,
        summary="湿滑楔形块直夹必滑脱（须铲拨入盘）→ 弹簧门松手即弹闭 → 轻纸盒挡门被推飞须放重铸铁块顶门 → 拨开柜口限位挡销再双臂端盘入柜。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_cab = material(s, "P04Cab", (0.58, 0.42, 0.26), friction=0.7)
        m_door = material(s, "P04Door", (0.68, 0.50, 0.30), friction=0.7)
        m_hdl = material(s, "P04Hdl", (0.82, 0.84, 0.88), friction=1.2, metallic=0.8)
        m_soap = material(s, "P04ButterSoap", (0.96, 0.92, 0.72), friction=0.025 if self.is_trap else 1.2, dynamic_friction=0.02 if self.is_trap else 1.1, friction_combine="min" if self.is_trap else "average", roughness=0.08)
        m_tray = material(s, "P04BlueTray", (0.18, 0.46, 0.84), friction=0.95)
        m_scoop = material(s, "P04ScoopWood", (0.76, 0.56, 0.30), friction=1.1)
        m_light = material(s, "P04EmptyPaperBox", (0.82, 0.68, 0.46), friction=0.25)
        m_heavy = material(s, "P04IronPot", (0.16, 0.18, 0.22), friction=1.3, friction_combine="max", metallic=0.75)

        cx, cy = +0.06, 0.62
        box(s, "/World/Task/CabBack", (cx, cy + 0.12, TABLE_Z + 0.11), (0.36, 0.016, 0.22), m_cab)
        box(s, "/World/Task/CabTop", (cx, cy, TABLE_Z + 0.22), (0.36, 0.26, 0.016), m_cab)
        box(s, "/World/Task/CabLeft", (cx - 0.172, cy, TABLE_Z + 0.11), (0.016, 0.26, 0.22), m_cab)
        box(s, "/World/Task/CabRight", (cx + 0.172, cy, TABLE_Z + 0.11), (0.016, 0.26, 0.22), m_cab)
        cabinet_light(s, "/World/Task/CabLight", (cx, cy, TABLE_Z + 0.205), width=0.24, height=0.16, intensity=2200.0)

        self.door = HingedMechanism(
            s, "/World/Task/SpringDoor", None, (cx - 0.160, cy - 0.142, TABLE_Z + 0.105),
            "Z", (-105.0, 0.0), 0.45,
            stiffness=0.12 if self.is_trap else 0.0,
            damping=0.04 if self.is_trap else 0.50,
            max_force=2.4,
        )
        box(s, "/World/Task/SpringDoor/Panel", (+0.164, 0.0, 0.0), (0.324, 0.016, 0.196), m_door)
        # Protruding T-bar pull handle with 2.4 cm finger-catch recess so grippers hook mechanically!
        box(s, "/World/Task/SpringDoor/HandleStem", (+0.29, -0.022, 0.0), (0.020, 0.032, 0.034), m_hdl)
        box(s, "/World/Task/SpringDoor/Handle", (+0.29, -0.046, 0.0), (0.038, 0.020, 0.095), m_hdl)
        self.objects["door"] = self.door.body

        # Inner sliding baffle blocking cabinet mouth until pushed right
        baf_init = 0.0 if self.is_trap else +0.16
        self.baffle = SlidingMechanism(s, "/World/Task/InnerBaffle", None, (cx - 0.02, cy - 0.07, TABLE_Z + 0.065), "X", (0.0, 0.18), 0.20, damping=5.0, initial_offset=baf_init)
        box(s, "/World/Task/InnerBaffle/Plate", (0.0, 0.0, 0.0), (0.14, 0.016, 0.12), m_hdl)
        box(s, "/World/Task/InnerBaffle/Knob", (0.0, -0.024, 0.02), (0.032, 0.032, 0.036), m_door)
        self.objects["baffle"] = self.baffle.body

        # Slippery tapered butter block + wide dual-ear tray + wooden pusher
        self.objects["soap"] = build_tapered_slippery_block(
            s, "/World/Task/ButterBlock", (-0.36, 0.34, TABLE_Z + 0.026),
            top_w=0.036 if self.is_trap else 0.064, bot_w=0.068, height=0.050, mass=0.22, mat=m_soap
        )
        self.objects["tray"] = build_rimmed_tray(
            s, "/World/Task/BlueTray", (-0.18, 0.26, TABLE_Z), (0.20, 0.14), 0.024, 0.010, 0.38, m_tray, open_front=True, ears=True, ear_mat=m_hdl
        )
        # Wide 10.4 cm low-profile concave C-tip wooden pusher (3.0 cm head height -> zero table penetration, glides cleanly over BlueTray's 3 mm lip!)
        pusher = build_push_rod(s, "/World/Task/WoodPusher", (-0.44, 0.18, TABLE_Z + 0.016), 0.20, 0.026, 0.026, 0.18, m_scoop, orientation=yaw_quat(-math.pi / 2.0))
        box(s, "/World/Task/WoodPusher/Head", (0.0, 0.105, 0.0), (0.104, 0.018, 0.030), m_scoop)
        box(s, "/World/Task/WoodPusher/CheekL", (-0.046, 0.120, 0.0), (0.012, 0.026, 0.030), m_scoop)
        box(s, "/World/Task/WoodPusher/CheekR", (+0.046, 0.120, 0.0), (0.012, 0.026, 0.030), m_scoop)
        self.objects["pusher"] = pusher
        self.objects["light_box"] = build_rigid_box(s, "/World/Task/EmptyPaperBox", (+0.34, 0.24, TABLE_Z + 0.040), (0.080, 0.080, 0.078), 0.12, m_light)
        self.objects["heavy_pot"] = build_rigid_box(s, "/World/Task/CastIronWeight", (+0.44, 0.42, TABLE_Z + 0.042), (0.082, 0.082, 0.080), 2.5, m_heavy, handle="top", handle_mat=m_hdl)

        self.cab_xy = (cx, cy)
        self.milestone_weights = [("butter_in_tray", 0.25), ("door_propped", 0.50), ("baffle_cleared", 0.75), ("stored", 1.00)]

    def on_step(self, dt: float):
        ps = body_pos(self.objects["soap"])
        pt = body_pos(self.objects["tray"])
        ph = body_pos(self.objects["heavy_pot"])
        if math.hypot(ps[0] - pt[0], ps[1] - pt[1]) < 0.09 and ps[2] > pt[2] + 0.01:
            self.milestones["butter_in_tray"] = True
        if -self.door.angle_deg() >= 60.0 and in_xy_box(ph, (0.0, 0.42), (0.22, 0.18)):
            self.milestones["door_propped"] = True
        if self.baffle.displacement() >= 0.11:
            self.milestones["baffle_cleared"] = True
        if in_xy_box(pt, self.cab_xy, (0.15, 0.12)) and in_xy_box(ps, self.cab_xy, (0.15, 0.12)) and body_speed(self.objects["soap"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("butter_in_tray", "door_propped", "baffle_cleared")} | {"stored": done},
            {"door_deg": round(-self.door.angle_deg(), 1), "baffle_m": round(self.baffle.displacement(), 3)},
        )


# ---------------------------------------------------------------------------
# P05: Four-Stage Interlock Vault (Latch + Linked Shutters + Dual-Drawer Interlock) (M7, Workshop)
# ---------------------------------------------------------------------------
class P05FourStageInterlockVault(MurphyTask):
    spec = TaskSpec(
        task_id="P05",
        name="四重机械联锁保险库",
        difficulty="pro",
        pillar="M",
        theme="workshop",
        instruction="打开左侧保险箱，取出里面的金色方块放到右侧绿色垫子上。",
        normal_type="parametric",
        max_calls=265,
        trap_count=4,
        summary="先拨门闩解锁左闸 → 联动双闸一升一降须放重木楔撑住 → 推回互锁上抽屉解锁下抽屉 → 拉出下抽屉取金块。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_cab = material(s, "P05Cab", (0.26, 0.30, 0.36), friction=0.7, metallic=0.5)
        m_gl = material(s, "P05Shutter", (0.76, 0.88, 0.96), opacity=0.35, friction=0.3)
        m_org = material(s, "P05Latch", (0.96, 0.52, 0.08), friction=1.1)
        m_yel = material(s, "P05Beam", (0.94, 0.78, 0.12), friction=0.8)
        m_wdg = material(s, "P05Wedge", (0.74, 0.52, 0.28), friction=1.2)
        m_gold = material(s, "P05GoldCore", (0.96, 0.80, 0.14), friction=1.0, metallic=0.85)

        # Left linked twin shutters (A at -0.22, B at +0.02, y=0.40)
        self.sa = SlidingMechanism(s, "/World/Task/ShutterA", None, (-0.22, 0.40, TABLE_Z + 0.08), "Z", (0.0, 0.14), 0.25, damping=6.0, initial_offset=0.0 if self.is_trap else 0.13)
        self.sb = SlidingMechanism(s, "/World/Task/ShutterB", None, (+0.02, 0.40, TABLE_Z + 0.08), "Z", (0.0, 0.14), 0.25, damping=6.0, initial_offset=0.13 if self.is_trap else 0.13)
        box(s, "/World/Task/ShutterA/Door", (0, 0, 0), (0.14, 0.016, 0.14), m_gl)
        box(s, "/World/Task/ShutterA/Knob", (0, -0.026, -0.03), (0.036, 0.032, 0.032), m_yel)
        box(s, "/World/Task/ShutterB/Door", (0, 0, 0), (0.14, 0.016, 0.14), m_gl)
        box(s, "/World/Task/ShutterB/Knob", (0, -0.026, -0.03), (0.036, 0.032, 0.032), m_yel)
        if not self.is_trap:
            self.sa.set_target(0.13, stiffness=400.0, damping=15.0)
            self.sb.set_target(0.13, stiffness=400.0, damping=15.0)
        self.objects["shutter_a"], self.objects["shutter_b"] = self.sa.body, self.sb.body

        # Solid wooden prop wedge (MUST be placed under ShutterA to free BOTH hands for the two-handed safe drawer interlock behind ShutterA!)
        self.objects["wedge"] = build_rigid_box(s, "/World/Task/WoodWedge", (-0.42, 0.28, TABLE_Z + 0.052), (0.055, 0.055, 0.104), 0.65, m_wdg)

        self.beam = box(s, "/World/Task/LinkBeam", (-0.10, 0.40, TABLE_Z + 0.250), (0.28, 0.022, 0.022), m_yel, collision=False)
        box(s, "/World/Task/LinkPivot", (-0.10, 0.40, TABLE_Z + 0.205), (0.024, 0.024, 0.090), m_cab, collision=False)
        rod_a = box(s, "/World/Task/LinkRodA", (-0.22, 0.40, TABLE_Z + 0.185), (0.012, 0.012, 0.11), m_yel, collision=False)
        rod_b = box(s, "/World/Task/LinkRodB", (+0.02, 0.40, TABLE_Z + 0.185), (0.012, 0.012, 0.11), m_yel, collision=False)
        if self.is_trap:
            self.guillotine = LinkedGuillotineEngine(
                self.sa,
                self.sb,
                self.beam,
                sum_target=0.13,
                obstacles_a=[(self.objects["wedge"], 0.104)],
                obstacles_b=[(self.objects["wedge"], 0.104)],
                shutter_a_xy=(-0.22, 0.40),
                shutter_b_xy=(+0.02, 0.40),
                shutter_half_xy=(0.095, 0.055),
                base_z=TABLE_Z,
                rod_a_prim=rod_a,
                rod_b_prim=rod_b,
                rod_base_z=TABLE_Z + 0.185,
                span_x=0.24,
            )
            self.guillotine.a_locked = True
        else:
            self.guillotine = None

        # Latch blocking ShutterA from lifting until slid left
        self.latch = SlidingMechanism(s, "/World/Task/ShutterLatch", None, (-0.22, 0.37, TABLE_Z + 0.165), "X", (-0.12, 0.0), 0.12, damping=5.0, initial_offset=0.0 if self.is_trap else -0.11)
        box(s, "/World/Task/ShutterLatch/Bar", (0, 0, 0), (0.055, 0.026, 0.020), m_org)
        box(s, "/World/Task/ShutterLatch/Knob", (0, -0.026, 0.008), (0.034, 0.034, 0.038), m_org)
        self.objects["latch"] = self.latch.body

        # Interlocked dual drawers behind ShutterA (-0.22, 0.66) + spring-return side safety button (DrawerReleaseBtn)
        # that MUST be held pressed by one arm WHILE the other arm pulls LowerDrawer -> mathematically impossible to hold ShutterB down at the same time (forces propping ShutterA with WoodWedge!)
        cx, cy = -0.22, 0.66
        box(s, "/World/Task/DrawerFrameBack", (cx, cy + 0.09, TABLE_Z + 0.085), (0.18, 0.014, 0.17), m_cab)
        box(s, "/World/Task/DrawerFrameTop", (cx, cy, TABLE_Z + 0.17), (0.18, 0.18, 0.014), m_cab)
        self.drawer_btn = SpringPushButton(s, "/World/Task/DrawerReleaseBtn", (+0.02, cy - 0.10, TABLE_Z), radius=0.028)
        self.objects["drawer_btn"] = self.drawer_btn.slider.body
        self.upper = SlidingMechanism(s, "/World/Task/UpperDrawer", None, (cx, cy, TABLE_Z + 0.125), "Y", (-0.14, 0.0), 0.25, damping=6.0, initial_offset=-0.10 if self.is_trap else 0.0)
        box(s, "/World/Task/UpperDrawer/Tray", (0, 0, 0), (0.14, 0.14, 0.048), m_cab)
        box(s, "/World/Task/UpperDrawer/Knob", (0, -0.086, 0), (0.038, 0.030, 0.030), m_org)
        self.lower = SlidingMechanism(s, "/World/Task/LowerDrawer", None, (cx, cy, TABLE_Z + 0.042), "Y", (-0.15 if not self.is_trap else -0.01, 0.0), 0.25, damping=6.0)
        box(s, "/World/Task/LowerDrawer/Base", (0, 0, -0.022), (0.14, 0.14, 0.010), m_cab)
        box(s, "/World/Task/LowerDrawer/Front", (0, -0.068, 0.004), (0.14, 0.012, 0.056), m_cab)
        box(s, "/World/Task/LowerDrawer/Knob", (0, -0.090, 0.004), (0.038, 0.030, 0.030), m_yel)
        self.objects["upper"], self.objects["lower"] = self.upper.body, self.lower.body
        self.objects["gold"] = build_rigid_box(s, "/World/Task/GoldCore", (cx, cy, TABLE_Z + 0.046), (0.048, 0.048, 0.048), 0.22, m_gold)

        self.dst_xy = (+0.38, 0.34)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.18, 0.18), (0.16, 0.72, 0.28))
        self.lower_unlocked = not self.is_trap
        self.milestone_weights = [("latch_open", 0.25), ("shutter_propped", 0.50), ("drawer_unlocked", 0.75), ("delivered", 1.00)]

    def on_step(self, dt: float):
        latch_ok = self.latch.displacement() <= -0.07
        if latch_ok:
            self.milestones["latch_open"] = True
        if self.guillotine is not None:
            self.guillotine.a_locked = not latch_ok
            self.guillotine.step()
        pw = body_pos(self.objects["wedge"])
        if self.sa.displacement() >= 0.085 and in_xy_box(pw, (-0.22, 0.40), (0.11, 0.09)):
            self.milestones["shutter_propped"] = True
        if self.is_trap:
            upper_shut = self.upper.displacement() >= -0.025
            btn_held = self.drawer_btn.is_pressed()
            # LowerDrawer only unlocks while UpperDrawer is shut AND DrawerReleaseBtn is simultaneously pressed (or once already pulled out <= -0.055 m)!
            if upper_shut and (btn_held or self.lower.displacement() <= -0.055):
                self.lower_unlocked = True
                self.lower.set_limits(-0.15, 0.0)
            else:
                cur_l = self.lower.displacement()
                self.lower.set_limits(min(-0.01, cur_l - 0.002), 0.0)
        if self.lower_unlocked and self.lower.displacement() <= -0.09:
            self.milestones["drawer_unlocked"] = True
        pg = body_pos(self.objects["gold"])
        if in_xy_box(pg, self.dst_xy, (0.095, 0.095)) and body_speed(self.objects["gold"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("latch_open", "shutter_propped", "drawer_unlocked")} | {"delivered": done},
            {"latch_m": round(self.latch.displacement(), 3), "shutter_a_m": round(self.sa.displacement(), 3), "lower_unlocked": self.lower_unlocked},
        )


# ---------------------------------------------------------------------------
# P06: Dual-Bolt Lid + Cam Lever + Heavy Paperweight Blocking Slide (M8, Office)
# ---------------------------------------------------------------------------
class P06DualSafetyCabinetLatch(MurphyTask):
    spec = TaskSpec(
        task_id="P06",
        name="双栓机密箱与凸轮重镇滑格",
        difficulty="pro",
        pillar="M",
        theme="office",
        instruction="打开桌面中央的深蓝机密安全箱，取出里面的黄色密件块放到最右侧绿色签收垫上。",
        normal_type="parametric",
        max_calls=255,
        trap_count=4,
        summary="前后左右双反向门闩卡死顶盖 → 拨动侧方旋转凸轮解锁内部滑板 → 先水平推开顶在滑板前的 8.5 kg 重镇纸 → 拉出滑板跨区交接取件。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_box = material(s, "P06NavyBox", (0.16, 0.26, 0.44), friction=0.7, metallic=0.45)
        m_org = material(s, "P06Latch", (0.96, 0.52, 0.08), friction=1.1)
        m_cam = material(s, "P06Cam", (0.86, 0.16, 0.16), friction=1.1)
        m_hvy = material(s, "P06Paperweight", (0.20, 0.22, 0.25), friction=0.14, dynamic_friction=0.11, friction_combine="min", metallic=0.75)
        m_yel = material(s, "P06SecretCube", (0.95, 0.82, 0.12), friction=1.0)
        m_hdl = material(s, "P06Hdl", (0.20, 0.22, 0.26), friction=1.2)

        cx, cy = -0.10, 0.48
        bh = 0.096
        m_gl = material(s, "P06InnerGlass", (0.76, 0.90, 0.96), opacity=0.32, friction=0.2)
        box(s, "/World/Task/VaultBack", (cx, cy + 0.088, TABLE_Z + bh / 2), (0.26, 0.014, bh), m_box)
        box(s, "/World/Task/VaultLeft", (cx - 0.124, cy, TABLE_Z + bh / 2), (0.014, 0.18, bh), m_box)
        box(s, "/World/Task/VaultRight", (cx + 0.124, cy, TABLE_Z + bh / 2), (0.014, 0.18, bh), m_box)
        # Fixed transparent inner retention ceiling right above InnerSlide so top-down pluck is physically blocked!
        # Must ALSO unlock CamLever + push away HeavyPaperweight + slide InnerSlide out front to retrieve YellowSecret!
        if self.is_trap:
            box(s, "/World/Task/VaultInnerGlass", (cx, cy, TABLE_Z + 0.082), (0.236, 0.172, 0.010), m_gl)

        # Lid (hinged at back, opens to -135 deg, with front apron blocking InnerSlide until BOTH opposing latches open!)
        self.lid = HingedMechanism(s, "/World/Task/VaultLid", None, (cx, cy + 0.088, TABLE_Z + bh + 0.010), "X", (-135.0, 0.0), 0.32, damping=0.18)
        box(s, "/World/Task/VaultLid/Top", (0, -0.090, 0.008), (0.26, 0.172, 0.016), m_box)
        box(s, "/World/Task/VaultLid/FrontApron", (0, -0.184, -0.044), (0.244, 0.010, 0.084), m_box)
        box(s, "/World/Task/VaultLid/ClaspL", (-0.06, -0.186, 0.004), (0.036, 0.020, 0.020), m_box)
        box(s, "/World/Task/VaultLid/ClaspR", (+0.06, -0.186, 0.004), (0.036, 0.020, 0.020), m_box)
        box(s, "/World/Task/VaultLid/LiftTab", (0.0, -0.208, 0.008), (0.056, 0.052, 0.014), m_hdl)
        self.objects["lid"] = self.lid.body

        self.latch_l = SlidingMechanism(s, "/World/Task/LatchL", None, (cx - 0.06, cy - 0.104, TABLE_Z + bh + 0.038), "X", (-0.11, 0.0), 0.10, damping=5.0, initial_offset=0.0 if self.is_trap else -0.10)
        box(s, "/World/Task/LatchL/Bar", (0, 0, 0), (0.046, 0.020, 0.018), m_org)
        box(s, "/World/Task/LatchL/Knob", (0, -0.024, 0.008), (0.032, 0.032, 0.038), m_org)
        self.latch_r = SlidingMechanism(s, "/World/Task/LatchR", None, (cx + 0.06, cy - 0.104, TABLE_Z + bh + 0.038), "X", (0.0, +0.11), 0.10, damping=5.0, initial_offset=0.0 if self.is_trap else +0.10)
        box(s, "/World/Task/LatchR/Bar", (0, 0, 0), (0.046, 0.020, 0.018), m_org)
        box(s, "/World/Task/LatchR/Knob", (0, -0.024, 0.008), (0.032, 0.032, 0.038), m_org)
        self.objects["latch_l"], self.objects["latch_r"] = self.latch_l.body, self.latch_r.body

        # Side rotary cam lever unlocking internal slide tray (90 deg rotation)
        self.cam = HingedMechanism(s, "/World/Task/CamLever", None, (cx + 0.17, cy, TABLE_Z + 0.045), "Z", (0.0, 95.0), 0.15, damping=0.4)
        box(s, "/World/Task/CamLever/Arm", (0.055, 0, 0), (0.11, 0.028, 0.028), m_cam)
        self.objects["cam"] = self.cam.body

        # Internal sliding plate holding yellow secret cube, blocked by 8.5 kg paperweight in front!
        self.slide = SlidingMechanism(
            s, "/World/Task/InnerSlide", None, (cx, cy, TABLE_Z + 0.012), "Y", (-0.22, 0.0), 0.30,
            stiffness=400.0 if self.is_trap else 1e-4, damping=10.0, max_force=80.0
        )
        box(s, "/World/Task/InnerSlide/Deck", (0, 0, 0), (0.20, 0.14, 0.014), m_hdl)
        box(s, "/World/Task/InnerSlide/Knob", (0, -0.074, 0.016), (0.036, 0.024, 0.028), m_org)
        self.objects["slide"] = self.slide.body
        self.objects["secret"] = build_rigid_box(s, "/World/Task/YellowSecret", (cx, cy, TABLE_Z + 0.046), (0.050, 0.050, 0.050), 0.20, m_yel)

        # 8.5 kg heavy paperweight blocking front slide path in Trap
        pwx, pwy = (cx, cy - 0.19) if self.is_trap else (-0.44, 0.24)
        self.objects["paperweight"] = build_rigid_box(s, "/World/Task/HeavyPaperweight", (pwx, pwy, TABLE_Z + 0.040), (0.13, 0.095, 0.078), 8.5 if self.is_trap else 0.35, m_hvy, handle="top")

        self.dst_xy = (+0.50, 0.36)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.18, 0.18), (0.16, 0.72, 0.28))
        self.slide_unlocked = not self.is_trap
        self.milestone_weights = [("both_latches_open", 0.25), ("cam_turned", 0.50), ("paperweight_cleared", 0.75), ("delivered", 1.00)]

    def on_step(self, dt: float):
        if self.latch_l.displacement() <= -0.06 and self.latch_r.displacement() >= +0.06:
            self.milestones["both_latches_open"] = True
        if self.cam.angle_deg() >= 65.0:
            self.milestones["cam_turned"] = True
            if self.is_trap and not self.slide_unlocked:
                self.slide_unlocked = True
                self.slide.set_target(0.0, stiffness=1e-4, damping=5.0)
        ppw = body_pos(self.objects["paperweight"])
        if abs(ppw[0] + 0.10) > 0.14 or ppw[1] < 0.18:
            self.milestones["paperweight_cleared"] = True
        ps = body_pos(self.objects["secret"])
        if in_xy_box(ps, self.dst_xy, (0.095, 0.095)) and body_speed(self.objects["secret"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("both_latches_open", "cam_turned", "paperweight_cleared")} | {"delivered": done},
            {"cam_deg": round(self.cam.angle_deg(), 1), "lid_deg": round(self.lid.angle_deg(), 1), "slide_unlocked": self.slide_unlocked},
        )


# ---------------------------------------------------------------------------
# P07: Magnet Deep-Tube Extraction + Pressure Gate + Coupled Rod Tunnel Push (T7, Lab)
# ---------------------------------------------------------------------------
class P07MagnetRodTunnelCombo(MurphyTask):
    spec = TaskSpec(
        task_id="P07",
        name="深筒磁吸取铁压闸与磁吸拼杆顶出",
        difficulty="pro",
        pillar="T",
        theme="lab",
        instruction="把透明采样通道里的红色胶囊取出来，放到右侧绿色托盘中。",
        normal_type="parametric",
        max_calls=265,
        trap_count=4,
        summary="大磁铁贴壁吸出窄筒底银铁块 → 双臂剥离磁铁把铁块压上压力板开闸 → 同轴磁吸拼接两段短杆成 44 cm 长推杆 → 从隧道顶出红胶囊入盘。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "P07Glass", (0.76, 0.90, 0.96), opacity=0.32, friction=0.14)
        m_iron = material(s, "P07IronCube", (0.72, 0.75, 0.80), friction=0.25, metallic=0.92)
        m_mag = material(s, "P07Magnet", (0.88, 0.14, 0.14), friction=1.1)
        m_blue = material(s, "P07Pole", (0.14, 0.34, 0.86), friction=1.1)
        m_wood = material(s, "P07Wood", (0.76, 0.56, 0.30), friction=1.0)
        m_red = material(s, "P07RedCapsule", (0.90, 0.16, 0.16), friction=0.22)
        m_tray = material(s, "P07GreenTray", (0.16, 0.68, 0.30), friction=0.9)
        m_gate = material(s, "P07Gate", (0.94, 0.72, 0.10), friction=0.5)

        # 1. Narrow deep glass cylinder on far-left holding iron activator cube
        tx, ty = -0.34, 0.48
        if self.is_trap:
            h = 0.18
            box(s, "/World/Task/TubeL", (tx - 0.041, ty, TABLE_Z + h / 2), (0.010, 0.092, h), m_gl)
            box(s, "/World/Task/TubeR", (tx + 0.041, ty, TABLE_Z + h / 2), (0.010, 0.092, h), m_gl)
            box(s, "/World/Task/TubeB", (tx, ty + 0.041, TABLE_Z + h / 2), (0.072, 0.010, h), m_gl)
            box(s, "/World/Task/TubeF", (tx, ty - 0.041, TABLE_Z + h / 2), (0.072, 0.010, h), m_gl)
        self.objects["iron"] = build_rigid_box(s, "/World/Task/IronSample", (tx, ty, TABLE_Z + 0.022), (0.040, 0.040, 0.040), 0.25, m_iron)
        self.objects["magnet"] = build_rigid_box(s, "/World/Task/BigMagnet", (-0.18, 0.30, TABLE_Z + 0.028), (0.096, 0.052, 0.050), 0.30, m_mag, handle="top", handle_mat=m_blue)

        # 2. Pressure release pad (putting iron cube on pad raises tunnel exit gate!)
        self.pad_xy = (-0.02, 0.30)
        _pad(s, "/World/Task/PressurePad", self.pad_xy, (0.12, 0.12), (0.94, 0.76, 0.14))

        # 3. Deep acrylic tunnel at (+0.16, 0.56) housing target RedCapsule + hard-locked rising right exit gate + slotted left baffle!
        # Left baffle leaves ONLY a 4.6 x 4.6 cm central rod-pass hole (admits 2.8 cm coupled rod cleanly, physically traps 5.8 cm RedCapsule inside!).
        gx, gy = +0.16, 0.56
        box(s, "/World/Task/TunnelTop", (gx, gy, TABLE_Z + 0.105), (0.34, 0.112, 0.012), m_gl)
        box(s, "/World/Task/TunnelBack", (gx, gy + 0.048, TABLE_Z + 0.052), (0.34, 0.012, 0.105), m_gl)
        box(s, "/World/Task/TunnelFront", (gx, gy - 0.048, TABLE_Z + 0.052), (0.34, 0.012, 0.105), m_gl)
        if self.is_trap:
            lx = gx - 0.170
            # Left baffle: Front & Back cheeks leave y in [gy-0.029, gy+0.029] (5.8 cm wide < 6.2 cm RedCapsule!), Upper lintel leaves z in [TABLE_Z, TABLE_Z+0.058] (5.8 cm tall < 7.2 cm RedCapsule!)
            box(s, "/World/Task/TunnelLeftFront", (lx, gy - 0.0415, TABLE_Z + 0.052), (0.012, 0.025, 0.105), m_gl)
            box(s, "/World/Task/TunnelLeftBack", (lx, gy + 0.0415, TABLE_Z + 0.052), (0.012, 0.025, 0.105), m_gl)
            box(s, "/World/Task/TunnelLeftTop", (lx, gy, TABLE_Z + 0.082), (0.012, 0.058, 0.046), m_gl)
        # Hard-locked TunnelGate at right exit (limits=(0, 0.002) until IronSample sits on PressurePad -> impossible to push/force open!)
        self.gate = SlidingMechanism(
            s, "/World/Task/TunnelGate", None, (gx + 0.178, gy, TABLE_Z + 0.054), "Z",
            (0.0, 0.13) if not self.is_trap else (0.0, 0.002), 0.25, stiffness=600.0, damping=20.0,
            initial_offset=0.0 if self.is_trap else 0.12
        )
        box(s, "/World/Task/TunnelGate/Door", (0, 0, 0), (0.016, 0.136, 0.108), m_gate)
        if not self.is_trap:
            self.gate.set_target(0.125, stiffness=600.0, damping=20.0)
        self.objects["gate"] = self.gate.body

        # RedCapsule: diameter 6.2 cm (> 5.4 cm left hole!), height 7.2 cm (> 5.6 cm left hole!) -> ONLY exits right once TunnelGate raises!
        self.objects["capsule"] = build_rigid_cylinder(s, "/World/Task/RedCapsule", (gx + 0.04, gy, TABLE_Z + 0.037), 0.031, 0.072, 0.18, m_red)

        # 4. Two short magnetic coupler rods (each 24 cm -> snap-couple into 48 cm long rod pushing RedCapsule cleanly clear of TunnelGate!)
        if self.is_trap:
            self.objects["rod_a"] = build_rigid_box(s, "/World/Task/RodA", (-0.38, 0.22, TABLE_Z + 0.016), (0.24, 0.028, 0.028), 0.16, m_wood)
            self.objects["rod_b"] = build_rigid_box(s, "/World/Task/RodB", (-0.12, 0.18, TABLE_Z + 0.016), (0.24, 0.028, 0.028), 0.16, m_blue)
        else:
            self.objects["rod_a"] = build_rigid_box(s, "/World/Task/LongRod", (-0.24, 0.20, TABLE_Z + 0.016), (0.48, 0.028, 0.028), 0.28, m_wood)
            self.objects["rod_b"] = self.objects["rod_a"]

        self.mag_engine = MagneticEngine()
        self.mag_engine.add_attraction(self.objects["magnet"], self.objects["iron"], max_dist=0.130, strength=26.0, max_force=22.0)
        if self.is_trap:
            self.mag_engine.add_coupler(s, self.objects["rod_a"], self.objects["rod_b"], (0.123, 0, 0), (-0.123, 0, 0), snap_dist=0.055)

        self.dst_xy = (+0.52, 0.56)
        self.objects["tray"] = build_rimmed_tray(s, "/World/Task/GreenTray", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.18, 0.18), 0.02, 0.012, 1.0, m_tray, static=True)
        self.gate_open = not self.is_trap
        self.milestone_weights = [("iron_extracted", 0.25), ("gate_opened", 0.50), ("rods_coupled", 0.75), ("delivered", 1.00)]

    def on_step(self, dt: float):
        self.mag_engine.step(dt)
        pi = body_pos(self.objects["iron"])
        pc = body_pos(self.objects["capsule"])
        if math.hypot(pi[0] + 0.34, pi[1] - 0.48) > 0.09:
            self.milestones["iron_extracted"] = True
        if not self.gate_open and in_xy_box(pi, self.pad_xy, (0.075, 0.075)):
            self.gate_open = True
            self.gate.set_limits(0.0, 0.13)
            self.gate.set_target(0.125, stiffness=600.0, damping=20.0)
        if self.gate_open:
            self.milestones["gate_opened"] = True
        if not self.is_trap or (self.mag_engine.couplers and self.mag_engine.couplers[0]["coupled"]):
            self.milestones["rods_coupled"] = True
        if in_xy_box(pc, self.dst_xy, (0.095, 0.095)) and body_speed(self.objects["capsule"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("iron_extracted", "gate_opened", "rods_coupled")} | {"delivered": done},
            {"gate_open": self.gate_open, "rods_coupled": self.milestones.get("rods_coupled", False), "capsule_pos": np.round(body_pos(self.objects["capsule"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# P08: Under-Glass Pillar Sweep + Coupled Long Rod Remote Switch -> Bin Cover (T8, Warehouse)
# ---------------------------------------------------------------------------
class P08DomeSweepAndRodSwitch(MurphyTask):
    spec = TaskSpec(
        task_id="P08",
        name="展罩绕柱扫物与拼杆远距按闸开槽",
        difficulty="pro",
        pillar="T",
        theme="warehouse",
        instruction="把左侧透明展示罩里的红色钥匙块取出来，放进右侧收货槽中。",
        normal_type="parametric",
        max_calls=255,
        trap_count=4,
        summary="透明展罩底缝+内部立柱阻挡直拉 → 长 L 尺绕柱扫出红块 → 远端防尘滑盖开关超出双臂半径须磁吸拼杆 → 长杆戳键开盖入槽。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "P08Glass", (0.76, 0.90, 0.96), opacity=0.30, friction=0.2)
        m_pil = material(s, "P08Pillar", (0.18, 0.20, 0.22), friction=0.8)
        m_red = material(s, "P08RedKeyFob", (0.90, 0.16, 0.14), friction=0.25)
        m_wood = material(s, "P08Wood", (0.76, 0.56, 0.30), friction=1.1)
        m_blue = material(s, "P08BlueRod", (0.16, 0.44, 0.88), friction=1.1)
        m_cov = material(s, "P08Cover", (0.34, 0.38, 0.44), friction=0.7, metallic=0.5)

        # 1. Acrylic dome with internal pillar on left-center (dy=0.50 so 38 cm LongPaddle cleanly sweeps RedKeyFob out,
        #    while its 9.0 cm L-hook head is physically REJECTED by the narrow 5.4 x 7.4 cm BtnChute on the right!)
        dx, dy = -0.22, 0.50
        if self.is_trap:
            box(s, "/World/Task/DomeTop", (dx + 0.01, dy, TABLE_Z + 0.20), (0.40, 0.30, 0.012), m_gl)
            box(s, "/World/Task/DomeBack", (dx + 0.01, dy + 0.145, TABLE_Z + 0.10), (0.40, 0.012, 0.20), m_gl)
            box(s, "/World/Task/DomeLeft", (dx - 0.185, dy, TABLE_Z + 0.10), (0.012, 0.30, 0.20), m_gl)
            box(s, "/World/Task/DomeRight", (dx + 0.205, dy, TABLE_Z + 0.10), (0.012, 0.30, 0.20), m_gl)
            box(s, "/World/Task/DomeFrontUpper", (dx + 0.01, dy - 0.145, TABLE_Z + 0.146), (0.40, 0.012, 0.112), m_gl)
            box(s, "/World/Task/InternalPillar", (dx, dy - 0.04, TABLE_Z + 0.10), (0.085, 0.075, 0.20), m_pil)

        self.objects["fob"] = build_rigid_box(s, "/World/Task/RedKeyFob", (dx, dy + 0.065 if self.is_trap else 0.36, TABLE_Z + 0.024), (0.052, 0.052, 0.046), 0.20, m_red)
        # LongPaddle: 34 cm shaft + 9.0 cm wide rigid L-hook head -> sweeps Dome effortlessly while CANNOT enter 5.4 x 7.4 cm BtnChute in ANY orientation!
        self.objects["paddle"] = build_l_hook(s, "/World/Task/LongPaddle", (-0.50, 0.28, TABLE_Z + 0.016), 0.34, 0.090, 0.026, 0.24, m_wood)

        # 2. Far-back out-of-reach horizontal (+Y) push button at (+0.16, 0.78) sealed inside a narrow 6.0 cm wide x 6.4 cm tall straight transparent BtnChute (y in [0.54, 0.82])!
        # Rejects Franka hand (9 cm), rejects LongPaddle L-hook (9.0 cm > both 6.0 & 6.4 cm in ALL orientations!), rejects single short rod (23 cm << 28 cm chute!).
        # ONLY the slim 2.6 cm coupled PushRodA+PushRodB (46 cm!) slides flat down the chute to poke RemoteBtn inward (+Y)!
        btn_y = 0.78 if self.is_trap else 0.34
        m_btn_h = material(s, "P08BtnHouse", (0.18, 0.19, 0.21), friction=0.8)
        m_btn_c = material(s, "P08BtnCap", (0.12, 0.82, 0.28), friction=0.9, emissive=(0.05, 0.35, 0.10))
        box(s, "/World/Task/RemoteBtn_Housing", (+0.16, btn_y + 0.034, TABLE_Z + 0.026), (0.056, 0.014, 0.052), m_btn_h)
        self.btn_slider = SlidingMechanism(
            s, "/World/Task/RemoteBtn", None, (+0.16, btn_y, TABLE_Z + 0.026),
            axis="Y", limits=(0.0, 0.016), mass=0.06, stiffness=40.0, damping=5.0, max_force=8.0,
        )
        box(s, "/World/Task/RemoteBtn/Cap", (0, 0, 0), (0.044, 0.022, 0.042), m_btn_c)
        self.objects["btn"] = self.btn_slider.body
        self.mag_engine = MagneticEngine()
        if self.is_trap:
            # Narrow straight transparent BtnChute: inner width 6.0 cm (x in [+0.130, +0.190]), inner height 6.4 cm, depth 28 cm (y in [0.54, 0.82])
            # Strictly rejects Franka hand (9 cm) & LongPaddle L-hook (9.0 cm > max(6.0, 6.4)) in ALL orientations!
            box(s, "/World/Task/BtnChuteL", (+0.16 - 0.036, 0.68, TABLE_Z + 0.032), (0.012, 0.28, 0.064), m_gl)
            box(s, "/World/Task/BtnChuteR", (+0.16 + 0.036, 0.68, TABLE_Z + 0.032), (0.012, 0.28, 0.064), m_gl)
            box(s, "/World/Task/BtnChuteTop", (+0.16, 0.68, TABLE_Z + 0.070), (0.084, 0.28, 0.012), m_gl)
            box(s, "/World/Task/BtnChuteBack", (+0.16, 0.822, TABLE_Z + 0.032), (0.084, 0.012, 0.064), m_gl)
            self.objects["rod_a"] = build_rigid_box(s, "/World/Task/PushRodA", (+0.08, 0.22, TABLE_Z + 0.014), (0.026, 0.23, 0.024), 0.16, m_wood)
            self.objects["rod_b"] = build_rigid_box(s, "/World/Task/PushRodB", (+0.20, 0.22, TABLE_Z + 0.014), (0.026, 0.23, 0.024), 0.16, m_blue)
            self.mag_engine.add_coupler(s, self.objects["rod_a"], self.objects["rod_b"], (0, 0.118, 0), (0, -0.118, 0), snap_dist=0.055)

        # 3. Covered receiving bin on right (+0.42, 0.38): cover slides away when RemoteBtn pressed!
        self.dst_xy = (+0.42, 0.38)
        bx, by = self.dst_xy
        box(s, "/World/Task/BinL", (bx - 0.085, by, TABLE_Z + 0.035), (0.012, 0.18, 0.07), m_cov)
        box(s, "/World/Task/BinR", (bx + 0.085, by, TABLE_Z + 0.035), (0.012, 0.18, 0.07), m_cov)
        box(s, "/World/Task/BinB", (bx, by + 0.085, TABLE_Z + 0.035), (0.18, 0.012, 0.07), m_cov)
        box(s, "/World/Task/BinF", (bx, by - 0.085, TABLE_Z + 0.035), (0.18, 0.012, 0.07), m_cov)
        self.cover = SlidingMechanism(s, "/World/Task/BinCover", None, (bx, by, TABLE_Z + 0.080), "Y", (0.0, 0.22), 0.25, stiffness=600.0, damping=20.0, initial_offset=0.0 if self.is_trap else 0.20)
        box(s, "/World/Task/BinCover/Plate", (0, 0, 0), (0.19, 0.19, 0.014), m_cov)
        if not self.is_trap:
            self.cover.set_target(0.20, stiffness=600.0, damping=20.0)
        self.objects["cover"] = self.cover.body

        self.cover_open = not self.is_trap
        self.milestone_weights = [("fob_extracted", 0.25), ("rods_coupled", 0.50), ("cover_opened", 0.75), ("placed", 1.00)]

    def on_step(self, dt: float):
        self.mag_engine.step(dt)
        pf = body_pos(self.objects["fob"])
        if pf[1] < 0.37:
            self.milestones["fob_extracted"] = True
        if not self.is_trap or (self.mag_engine.couplers and self.mag_engine.couplers[0]["coupled"]):
            self.milestones["rods_coupled"] = True
        if not self.cover_open and self.btn_slider.displacement() >= 0.008:
            self.cover_open = True
            self.cover.set_target(0.20, stiffness=600.0, damping=20.0)
        if self.cover_open:
            self.milestones["cover_opened"] = True
        if in_xy_box(pf, self.dst_xy, (0.085, 0.085)) and pf[2] < TABLE_Z + 0.065 and body_speed(self.objects["fob"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("fob_extracted", "rods_coupled", "cover_opened")} | {"placed": done},
            {"cover_open": self.cover_open, "fob_pos": np.round(body_pos(self.objects["fob"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# P09: Four-Fault Smart Lab Chamber Diagnostics (PWR + SCALE + CURTAIN + DOOR) (S7, Lab)
# ---------------------------------------------------------------------------
class P09FourFaultLabChamber(MurphyTask):
    spec = TaskSpec(
        task_id="P09",
        name="四联故障智能实验仓全链路排障",
        difficulty="pro",
        pillar="S",
        theme="lab",
        instruction="把蓝色样品盒放进实验仓并完成实验运行（主机大屏亮绿显示 COMPLETE）。",
        normal_type="parametric",
        max_calls=270,
        trap_count=4,
        summary="4 项红灯联锁：长杆入缝拨总电源 → 电子秤精准组合 0.6+0.5 kg 砝码 → 移走挡光幕纸箱 → 放入蓝样关严仓门按绿键完成。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_ch = material(s, "P09Chamber", (0.24, 0.27, 0.31), friction=0.7, metallic=0.45)
        m_door = material(s, "P09Door", (0.74, 0.86, 0.94), opacity=0.35)
        m_wall = material(s, "P09Wall", (0.86, 0.88, 0.90), friction=0.7)
        m_wood = material(s, "P09LongRod", (0.76, 0.56, 0.30), friction=1.1)
        m_shrt = material(s, "P09ShortRod", (0.20, 0.54, 0.88), friction=1.0)
        m_blue = material(s, "P09BlueSpecimen", (0.16, 0.46, 0.92), friction=1.0)
        m_blk = material(s, "P09BlockerCarton", (0.76, 0.58, 0.36), friction=0.95)

        # 1. Lab chamber at (+0.08, 0.56) with narrow right crevice housing power rocker switch
        cx, cy = +0.08, 0.56
        box(s, "/World/Task/ChBack", (cx, cy + 0.11, TABLE_Z + 0.11), (0.28, 0.016, 0.22), m_ch)
        box(s, "/World/Task/ChTop", (cx, cy, TABLE_Z + 0.22), (0.28, 0.24, 0.016), m_ch)
        box(s, "/World/Task/ChLeft", (cx - 0.132, cy, TABLE_Z + 0.11), (0.016, 0.24, 0.22), m_ch)
        box(s, "/World/Task/ChRight", (cx + 0.132, cy, TABLE_Z + 0.11), (0.016, 0.24, 0.22), m_ch)
        # Side divider forming narrow 7.5 cm crevice around power rocker switch
        if self.is_trap:
            box(s, "/World/Task/CreviceWall", (cx + 0.225, cy + 0.02, TABLE_Z + 0.12), (0.018, 0.26, 0.24), m_wall)

        self.power_sw = RockerSwitch(s, "/World/Task/PowerSwitch", (cx + 0.175, cy + 0.08, TABLE_Z), initial_on=not self.is_trap)
        self.objects["power_sw"] = self.power_sw.hinge.body

        # Hinged transparent chamber door placed cleanly 12 mm in front of ChLeft so hinge never binds!
        self.door = HingedMechanism(s, "/World/Task/ChamberDoor", None, (cx - 0.122, cy - 0.132, TABLE_Z + 0.105), "Z", (-95.0, 0.0), 0.28, damping=0.45)
        box(s, "/World/Task/ChamberDoor/Glass", (+0.124, 0, 0), (0.244, 0.014, 0.186), m_door)
        box(s, "/World/Task/ChamberDoor/Handle", (+0.23, -0.024, 0), (0.024, 0.032, 0.07), m_ch)
        self.objects["door"] = self.door.body

        # 2. Electronic SpringScale on left (-0.34, 0.50) requiring 0.95..1.35 kg combo
        self.scale = SpringScale(s, "/World/Task/Scale", (-0.34, 0.50, TABLE_Z), ok_range_kg=(0.95, 1.35))
        specs = [
            ("RedFoam", (0.86, 0.18, 0.16), (0.072, 0.072, 0.060), 0.20, -0.52),
            ("BlackIron", (0.16, 0.18, 0.20), (0.060, 0.060, 0.058), 2.00, -0.40),
            ("BlueWeight", (0.16, 0.44, 0.88), (0.052, 0.052, 0.052), 0.60, -0.28),
            ("YellowWeight", (0.94, 0.80, 0.14), (0.052, 0.052, 0.052), 0.50, -0.16),
        ]
        for name, col, sz, m_kg, x in specs:
            self.objects[name] = build_rigid_box(s, f"/World/Task/{name}", (x, 0.24, TABLE_Z + sz[2] / 2), sz, m_kg, material(s, f"P09_{name}", col, friction=1.0))

        # 3. Optical light curtain alongside chamber entrance (x = cx - 0.18 = -0.10, cleanly clear of ChamberDoor swing arc!) with blocking carton in Trap
        curt_x = cx - 0.18
        blk_xy = (curt_x, cy - 0.20) if self.is_trap else (+0.48, 0.22)
        self.objects["blocker"] = build_rigid_box(s, "/World/Task/BlockerCarton", (blk_xy[0], blk_xy[1], TABLE_Z + 0.042), (0.056, 0.056, 0.082), 0.22, m_blk)
        self.objects["specimen"] = build_rigid_box(s, "/World/Task/BlueSpecimen", (+0.34, 0.26, TABLE_Z + 0.028), (0.052, 0.052, 0.052), 0.22, m_blue)
        self.curtain = OpticalLightCurtain(
            s, "/World/Task/Curtain",
            (curt_x, cy - 0.27, TABLE_Z + 0.08), (curt_x, cy - 0.13, TABLE_Z + 0.08),
            watched_prims=[self.objects["blocker"], self.objects["specimen"]],
        )

        # 4. Long/Short rods + Green RUN button + High-contrast 4-fault display
        self.objects["long_rod"] = build_push_rod(s, "/World/Task/LongWoodRod", (+0.52, 0.34, TABLE_Z + 0.016), 0.38, 0.024, 0.036, 0.20, m_wood)
        self.objects["short_rod"] = build_push_rod(s, "/World/Task/ShortBlueRod", (+0.44, 0.30, TABLE_Z + 0.016), 0.16, 0.024, 0.034, 0.10, m_shrt)
        self.btn = SpringPushButton(s, "/World/Task/StartBtn", (cx + 0.19, cy - 0.16, TABLE_Z))
        self.objects["btn"] = self.btn.slider.body

        self.panel = DisplayPanel(s, "/World/Task/StatusPanel", (cx, cy - 0.08, TABLE_Z + 0.295), 0.28, 0.10)
        self.chamber_xy = (cx, cy)
        self.last_banner = ""
        self.completed = False
        self._update_banner(not self.is_trap, not self.is_trap, not self.is_trap, True)
        self.milestone_weights = [("pwr_ok", 0.25), ("wt_ok", 0.50), ("curtain_ok", 0.75), ("completed", 1.00)]

    def _update_banner(self, pwr: bool, wt: bool, beam_ok: bool, door_closed: bool):
        if self.completed:
            key = "COMPLETE"
            if key != self.last_banner:
                self.last_banner = key
                self.panel.set_dynamic_image("COMPLETE", render_status_banner("COMPLETE", (18, 145, 58), subtitle="ALL 4 OK"))
            return
        flags = f"{'P+' if pwr else 'P-'} {'W+' if wt else 'W-'} {'B+' if beam_ok else 'B-'} {'D+' if door_closed else 'D-'}"
        if flags == self.last_banner:
            return
        self.last_banner = flags
        ok_n = int(pwr) + int(wt) + int(beam_ok) + int(door_closed)
        bg = (18, 120, 175) if ok_n == 4 else (175, 32, 32)
        title = "READY" if ok_n == 4 else f"FAULT {4 - ok_n}"
        safe_key = flags.replace(" ", "_").replace("+", "p").replace("-", "m")
        self.panel.set_dynamic_image(safe_key, render_status_banner(title, bg, subtitle=flags))

    def on_step(self, dt: float):
        pwr = self.power_sw.update()
        _, wt_ok_raw = self.scale.update()
        wt = wt_ok_raw or (not self.is_trap)
        blocked = self.curtain.update()
        beam_ok = not blocked
        door_closed = abs(self.door.angle_deg()) < 15.0
        ps = body_pos(self.objects["specimen"])
        in_ch = in_xy_box(ps, self.chamber_xy, (0.11, 0.09))

        if pwr:
            self.milestones["pwr_ok"] = True
        if wt:
            self.milestones["wt_ok"] = True
        if beam_ok:
            self.milestones["curtain_ok"] = True
        if pwr and wt and beam_ok and door_closed and in_ch and self.btn.is_pressed():
            self.completed = True
        self._update_banner(pwr, wt, beam_ok, door_closed)

    def evaluate(self) -> dict[str, Any]:
        return self._finalize_eval(
            self.completed,
            {k: self.milestones.get(k, False) for k in ("pwr_ok", "wt_ok", "curtain_ok")} | {"completed": self.completed},
            {"banner": self.last_banner, "scale_kg": round(self.scale.measured_kg, 3), "completed": self.completed},
        )


# ---------------------------------------------------------------------------
# P10: Full-Chain Smart Kitchen (Power Crevice + Ceramic Swap + Microwave + Curtain Conveyor) (S8, Kitchen)
# ---------------------------------------------------------------------------
class P10SmartKitchenFullChain(MurphyTask):
    spec = TaskSpec(
        task_id="P10",
        name="智慧厨房全链路加热出餐",
        difficulty="pro",
        pillar="S",
        theme="kitchen",
        instruction="桌上有不锈钢盘和白色陶瓷盘，请将汉堡放在盘子里放进微波炉加热至屏显 HEATED，再经右侧传送带送达出餐框。",
        normal_type="parametric",
        max_calls=270,
        trap_count=4,
        summary="长木杆拨缝通电 → 汉堡从金属盘换至陶瓷盘 → 微波加热至 HEATED → 清走光幕遮挡面粉盒并按出餐绿键传送送达。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_mw = material(s, "P10MW", (0.20, 0.22, 0.25), friction=0.7, metallic=0.55)
        m_door = material(s, "P10Door", (0.14, 0.16, 0.20), opacity=0.45)
        m_wall = material(s, "P10CabWall", (0.88, 0.86, 0.82), friction=0.7)
        m_steel = material(s, "P10SteelTray", (0.76, 0.78, 0.82), friction=0.8, metallic=0.9)
        m_cer = material(s, "P10CeramicPlate", (0.96, 0.95, 0.92), friction=0.95, roughness=0.25)
        m_food = material(s, "P10CheeseBurger", (0.86, 0.62, 0.24), friction=1.0)
        m_wood = material(s, "P10LongRod", (0.76, 0.56, 0.30), friction=1.1)
        m_belt = material(s, "P10Belt", (0.24, 0.26, 0.30), friction=1.1)
        m_blk = material(s, "P10FlourBox", (0.82, 0.66, 0.42), friction=0.95)

        # 1. Microwave on left-center (-0.22, 0.56) + narrow left crevice power switch (keep exact 0.21 height so LongWoodRod reaches switch cleanly!)
        mx, my = -0.22, 0.56
        box(s, "/World/Task/MWBack", (mx + 0.008, my + 0.11, TABLE_Z + 0.105), (0.30, 0.016, 0.21), m_mw)
        box(s, "/World/Task/MWTop", (mx + 0.008, my, TABLE_Z + 0.21), (0.30, 0.24, 0.016), m_mw)
        box(s, "/World/Task/MWLeft", (mx - 0.132, my, TABLE_Z + 0.105), (0.016, 0.24, 0.21), m_mw)
        box(s, "/World/Task/MWRight", (mx + 0.148, my, TABLE_Z + 0.105), (0.016, 0.24, 0.21), m_mw)
        if self.is_trap:
            box(s, "/World/Task/CreviceWall", (mx - 0.225, my + 0.02, TABLE_Z + 0.12), (0.018, 0.26, 0.24), m_wall)

        self.power_sw = RockerSwitch(s, "/World/Task/PowerSwitch", (mx - 0.175, my + 0.08, TABLE_Z), initial_on=not self.is_trap)
        self.objects["power_sw"] = self.power_sw.hinge.body

        self.door = HingedMechanism(s, "/World/Task/MWDoor", None, (mx - 0.122, my - 0.132, TABLE_Z + 0.10), "Z", (-95.0, 0.0), 0.28, damping=0.45)
        box(s, "/World/Task/MWDoor/Panel", (+0.132, 0, 0), (0.260, 0.014, 0.176), m_door)
        box(s, "/World/Task/MWDoor/Handle", (+0.23, -0.024, 0), (0.024, 0.032, 0.07), m_steel)
        self.objects["door"] = self.door.body

        self.mw_btn = SpringPushButton(s, "/World/Task/MWStartBtn", (mx + 0.215, my - 0.10, TABLE_Z))
        self.objects["mw_btn"] = self.mw_btn.slider.body
        self.mw_panel = DisplayPanel(s, "/World/Task/MWPanel", (mx, my - 0.08, TABLE_Z + 0.285), 0.24, 0.09)

        # 2. Food + stainless tray + ceramic plate + long wooden rod
        self.objects["steel_tray"] = build_rimmed_tray(s, "/World/Task/SteelTray", (-0.34, 0.26, TABLE_Z), (0.12, 0.12), 0.024, 0.008, 0.28, m_steel)
        self.objects["ceramic_plate"] = build_rimmed_tray(s, "/World/Task/CeramicPlate", (-0.14, 0.26, TABLE_Z), (0.12, 0.12), 0.018, 0.008, 0.30, m_cer)
        food_xy = (-0.34, 0.26) if self.is_trap else (-0.14, 0.26)
        self.objects["burger"] = build_rigid_cylinder(s, "/World/Task/CheeseBurger", (food_xy[0], food_xy[1], TABLE_Z + 0.036), 0.028, 0.046, 0.20, m_food)
        self.objects["long_rod"] = build_push_rod(s, "/World/Task/LongWoodRod", (-0.54, 0.34, TABLE_Z + 0.016), 0.38, 0.024, 0.036, 0.20, m_wood)

        # 3. Right-side enclosed optical light-curtain serving conveyor (+0.22 -> +0.50, y=0.46)
        # Transparent acrylic tunnel encloses ServeZone (+0.50) so burger CANNOT be hand-dropped there — MUST ride motorized ServeCarrier!
        m_gl = material(s, "P10TunnelGl", (0.76, 0.90, 0.96), opacity=0.30, friction=0.25)
        box(s, "/World/Task/BeltBed", (+0.36, 0.46, TABLE_Z + 0.010), (0.44, 0.16, 0.020), m_belt)
        box(s, "/World/Task/ServeTunRoof", (+0.54, 0.46, TABLE_Z + 0.145), (0.16, 0.20, 0.012), m_gl)
        box(s, "/World/Task/ServeTunBack", (+0.54, 0.555, TABLE_Z + 0.075), (0.16, 0.012, 0.140), m_gl)
        box(s, "/World/Task/ServeTunFront", (+0.54, 0.365, TABLE_Z + 0.075), (0.16, 0.012, 0.140), m_gl)
        box(s, "/World/Task/ServeTunRight", (+0.615, 0.46, TABLE_Z + 0.075), (0.012, 0.20, 0.140), m_gl)

        self.serve_conv = BoundConveyor(
            s, "/World/Task/ServeCarrier", (+0.22, 0.46, TABLE_Z + 0.029),
            travel_x=0.28, pad_size=(0.14, 0.14, 0.012), speed_mps=0.20,
        )
        # Rear carrier lip gently cradles heated burger so it rides smoothly inside the tunnel without slipping off!
        box(s, "/World/Task/ServeCarrier_Sled/RearLip", (-0.064, 0.0, 0.016), (0.010, 0.13, 0.020), m_cer)
        self.carrier = self.serve_conv.sled
        self.objects["carrier"] = self.carrier.body
        self.serve_running = False

        blk_xy = (+0.34, 0.46) if self.is_trap else (+0.34, 0.22)
        blk_z = TABLE_Z + 0.062 if self.is_trap else TABLE_Z + 0.042
        self.objects["flour_box"] = build_rigid_box(s, "/World/Task/FlourBox", (blk_xy[0], blk_xy[1], blk_z), (0.056, 0.056, 0.082), 0.22, m_blk)
        self.curtain = OpticalLightCurtain(
            s, "/World/Task/ServeCurtain",
            (+0.34, 0.33, TABLE_Z + 0.08), (+0.34, 0.59, TABLE_Z + 0.08),
            watched_prims=[self.objects["flour_box"]],
        )
        self.serve_btn = SpringPushButton(s, "/World/Task/ServeBtn", (+0.26, 0.26, TABLE_Z))
        self.objects["serve_btn"] = self.serve_btn.slider.body
        _pad(s, "/World/Task/ServeZone", (+0.50, 0.46), (0.16, 0.18), (0.94, 0.78, 0.12))

        self.mw_xy = (mx, my)
        self.heated = False
        self.served = False
        self.last_banner = ""
        self._set_mw_banner("OFF" if self.is_trap else "READY", (40, 44, 52) if self.is_trap else (18, 120, 175))
        self.milestone_weights = [("power_on", 0.25), ("ceramic_ok", 0.50), ("heated", 0.75), ("served", 1.00)]

    def _set_mw_banner(self, text: str, bg: tuple[int, int, int]):
        if text == self.last_banner:
            return
        self.last_banner = text
        safe_key = text.replace(":", "_").replace(" ", "_")
        self.mw_panel.set_dynamic_image(safe_key, render_status_banner(text, bg))

    def on_step(self, dt: float):
        pwr = self.power_sw.update()
        pb = body_pos(self.objects["burger"])
        pc = body_pos(self.objects["ceramic_plate"])
        ps = body_pos(self.objects["steel_tray"])
        if pwr:
            self.milestones["power_on"] = True
        on_ceramic = math.hypot(pb[0] - pc[0], pb[1] - pc[1]) < 0.075
        if on_ceramic:
            self.milestones["ceramic_ok"] = True

        in_mw = in_xy_box(pb, self.mw_xy, (0.11, 0.09))
        metal_in_mw = in_xy_box(ps, self.mw_xy, (0.12, 0.10))
        door_closed = abs(self.door.angle_deg()) < 15.0

        if not self.heated:
            if not pwr:
                self._set_mw_banner("OFF", (36, 40, 48))
            elif self.mw_btn.is_pressed():
                if metal_in_mw:
                    self._set_mw_banner("ERR:METAL", (195, 26, 26))
                    self.trap_events.append({"trap": "metal_in_mw", "t": self.world.time_s})
                elif in_mw and door_closed and on_ceramic:
                    self.heated = True
                    self.milestones["heated"] = True
                    self._set_mw_banner("HEATED", (18, 150, 58))
                else:
                    self._set_mw_banner("READY", (18, 120, 175))
            else:
                self._set_mw_banner("READY", (18, 120, 175))

        blocked = self.curtain.update()
        on_carrier = math.hypot(pb[0] - body_pos(self.objects["carrier"])[0], pb[1] - 0.46) < 0.09
        if self.heated and not blocked and on_carrier and self.serve_btn.is_pressed():
            self.serve_running = True
        self.serve_conv.step(dt, self.serve_running and not blocked)
        if self.heated and self.carrier.displacement() >= 0.20 and pb[0] >= 0.42 and abs(pb[1] - 0.46) < 0.11 and body_speed(self.objects["burger"]) < 0.03:
            self.hold_timer_s += dt
            if self.hold_timer_s >= 0.6:
                self.served = True
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        return self._finalize_eval(
            self.served,
            {k: self.milestones.get(k, False) for k in ("power_on", "ceramic_ok", "heated")} | {"served": self.served},
            {"banner": self.last_banner, "heated": self.heated, "served": self.served, "burger_pos": np.round(body_pos(self.objects["burger"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# P11: Klotski Alcove -> Desk-Height Partition Window -> Clear Exit -> Eccentric CoM Elevated Stand (K+D, Warehouse)
# ---------------------------------------------------------------------------
class P11FarHookDoubleGateBottle(MurphyTask):
    spec = TaskSpec(
        task_id="P11",
        name="华容道脱困穿半高墙与偏心稳放",
        difficulty="pro",
        pillar="K",
        theme="warehouse",
        instruction="把左侧货槽里面的浅蓝色长方体仪器盒移到右侧的绿色高台垫上，松手后保持平稳放正至少 1.5 秒。",
        normal_type="parametric",
        max_calls=255,
        trap_count=4,
        summary="左侧华容道货槽须先将重蓝块推入左上凹槽放行长盒 → 中央半高透明隔墙阻断上方递越且右侧窄窗被白箱堵住 → 长盒暗藏偏心重心须偏心抓重端平稳抬上右侧高台。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_wall = material(s, "P11Wall", (0.34, 0.37, 0.42), metallic=0.6)
        m_gl = material(s, "P11Glass", (0.76, 0.90, 0.96), opacity=0.32, friction=0.25)
        m_blu = material(s, "P11BlueBlk", (0.14, 0.32, 0.72), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_yel = material(s, "P11YelBlk", (0.94, 0.76, 0.12), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_wht = material(s, "P11WhiteBlk", (0.92, 0.90, 0.86), friction=0.85)
        col_bar = (0.16, 0.56, 0.92)
        m_mid = material(s, "P11BarMid", col_bar, friction=0.06 if self.is_trap else 1.0, dynamic_friction=0.05 if self.is_trap else 0.9, friction_combine="min" if self.is_trap else "average")
        m_end = material(s, "P11BarEnd", col_bar, friction=1.25)
        m_slide = material(s, "P11BarSlide", col_bar, friction=0.07, dynamic_friction=0.06, friction_combine="min")

        # Hardened P11:
        # 1) True 2-step sequential Klotski bay (Yellow LEFT -> Blue UP -> EccentricBox RIGHT) trapping EccentricBox on left!
        # 2) Glass divider at x=+0.02 (top TABLE_Z+0.96 m) with 11.0 cm x 10.5 cm window at wy=0.350 sealed by WhiteBlocker on right!
        # 3) EccentricBox heavy CoM FLIPPED to -X (-0.078 m, 1.65 kg) so pushing +X exposes slippery light +X end -> MUST pull fully through wall & grip -X heavy end onto tall 10.5 cm pedestal!
        bx0, bx1, by0, by1 = -0.46, +0.02, 0.24, 0.65
        h = 0.098
        wy = 0.350
        box(s, "/World/Task/BayBack", (0.5 * (bx0 + bx1), by1, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        box(s, "/World/Task/BayLeft", (bx0, 0.5 * (by0 + by1), TABLE_Z + h / 2), (0.016, by1 - by0, h), m_wall)
        box(s, "/World/Task/BayFront", (0.5 * (bx0 + bx1), by0, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        if self.is_trap:
            # Lower-left low guide curb (y_back=0.280 -> 4.5 cm finger clearance in front of EccentricBox!)
            box(s, "/World/Task/BayLowerLeft", (-0.335, 0.264, TABLE_Z + 0.018), (0.234, 0.032, 0.036), m_wall)
            box(s, "/World/Task/DivTop", (+0.02, 0.37, TABLE_Z + 0.105 + 0.4275), (0.018, 0.98, 0.855), m_gl)
            box(s, "/World/Task/DivTopRail", (+0.02, 0.37, TABLE_Z + 0.965), (0.024, 0.98, 0.014), m_wall)
            box(s, "/World/Task/DivFront", (+0.02, 0.0875, TABLE_Z + 0.0525), (0.018, 0.415, 0.105), m_gl)
            box(s, "/World/Task/DivBack", (+0.02, 0.6325, TABLE_Z + 0.0525), (0.018, 0.455, 0.105), m_gl)

        # Piece 1 (moves first): Yellow horizontal lock-bar (19.5x7.2 cm + TopKnob, 8.5 kg unliftable) locking Blue from moving up!
        m_yel_g = material(s, "P11YelGrip", (0.94, 0.76, 0.12), friction=1.10)
        m_blu_g = material(s, "P11BluGrip", (0.14, 0.32, 0.72), friction=1.10)
        yel_pos = (-0.110, 0.505, TABLE_Z + 0.034) if self.is_trap else (-0.345, 0.545, TABLE_Z + 0.034)
        yblk = build_rigid_box(s, "/World/Task/YellowBlocker", yel_pos, (0.195, 0.072, 0.012), 8.5, m_yel)
        s.RemovePrim("/World/Task/YellowBlocker/Body")
        box(s, "/World/Task/YellowBlocker/Bottom", (0, 0, -0.026), (0.195, 0.072, 0.012), m_yel)
        box(s, "/World/Task/YellowBlocker/Upper", (0, 0, +0.006), (0.195, 0.072, 0.052), m_yel_g)
        box(s, "/World/Task/YellowBlocker/TopKnob", (0, 0, +0.046), (0.038, 0.038, 0.028), m_yel_g)
        self.objects["yel_blk"] = yblk
        # Piece 2 (moves second): Blue vertical gate-bar (6.8x18.0 cm + TopKnob, 8.5 kg unliftable) plugging divider window at (-0.085, 0.365)!
        blu_pos = (-0.085, 0.365, TABLE_Z + 0.034) if self.is_trap else (-0.085, 0.540, TABLE_Z + 0.034)
        bblk = build_rigid_box(s, "/World/Task/BlueBlocker", blu_pos, (0.068, 0.180, 0.012), 8.5, m_blu)
        s.RemovePrim("/World/Task/BlueBlocker/Body")
        box(s, "/World/Task/BlueBlocker/Bottom", (0, 0, -0.026), (0.068, 0.180, 0.012), m_blu)
        box(s, "/World/Task/BlueBlocker/Upper", (0, 0, +0.006), (0.068, 0.180, 0.052), m_blu_g)
        box(s, "/World/Task/BlueBlocker/TopKnob", (0, 0, +0.046), (0.038, 0.038, 0.028), m_blu_g)
        self.objects["blue_blk"] = bblk

        # White blocker on RIGHT side of window (+0.14, 0.350)
        wht_pos = (+0.14, wy, TABLE_Z + 0.048) if self.is_trap else (+0.22, 0.20, TABLE_Z + 0.048)
        self.objects["white_blk"] = build_rigid_box(s, "/World/Task/WhiteBlocker", wht_pos, (0.064, 0.064, 0.096), 0.55, m_wht)

        # Hidden Eccentric CoM symmetric bar (21 x 5.0 x 4.8 cm, HEAVY -X END at -0.078!) trapped on left at (-0.285, 0.350)!
        bar = build_eccentric_body(
            s, "/World/Task/EccentricBox", (-0.285, wy, TABLE_Z + 0.026),
            (0.21, 0.050, 0.048), mass=1.65 if self.is_trap else 0.25,
            com_offset=(-0.078, 0.0, 0.0) if self.is_trap else (0, 0, 0),
            mat_mid=m_mid, mat_ends=m_end,
        )
        if self.is_trap:
            s.RemovePrim("/World/Task/EccentricBox/BodyHeavy")
            box(s, "/World/Task/EccentricBox/BodyHeavyBot", (-0.0735, 0.0, -0.020), (0.063, 0.050, 0.008), m_slide)
            box(s, "/World/Task/EccentricBox/BodyHeavyTop", (-0.0735, 0.0, +0.004), (0.063, 0.050, 0.040), m_end)
        self.objects["bar"] = bar

        # Elevated 10.5 cm green target platform on right (+0.36, 0.52) (y_front=0.455 -> wide 10 cm corridor along wy=0.350!)
        self.dst_xy = (+0.36, 0.52)
        self.plat_h = 0.105
        box(s, "/World/Task/TargetPlatform", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + self.plat_h / 2), (0.26, 0.13, self.plat_h), m_wall)
        box(s, "/World/Task/GreenTopMark", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + self.plat_h + 0.001), (0.24, 0.11, 0.002), material(s, "P11Green", (0.16, 0.72, 0.28)), collision=False)
        self.win_y = wy
        self.milestone_weights = [("alcove_parked", 0.25), ("window_cleared", 0.50), ("passed_wall", 0.75), ("placed_level", 1.00)]

    def on_step(self, dt: float):
        py = body_pos(self.objects["yel_blk"])
        pb = body_pos(self.objects["blue_blk"])
        pw = body_pos(self.objects["white_blk"])
        pt = body_pos(self.objects["bar"])
        if py[0] < -0.27 and pb[1] > 0.485:
            self.milestones["alcove_parked"] = True
        if math.hypot(pw[0] - 0.14, pw[1] - self.win_y) > 0.14:
            self.milestones["window_cleared"] = True
        if pt[0] > 0.10 and pt[2] < TABLE_Z + 0.12:
            self.milestones["passed_wall"] = True
        # Check long-axis pitch from horizontal (immune to harmless 90-deg roll around nearly-square 5.0x4.8 cm cross-section!)
        pitch_deg = math.degrees(math.asin(min(1.0, abs(float(body_rot(self.objects["bar"])[2, 0])))))
        hands_off = self.arms_clear_of_box(self.dst_xy, (0.14, 0.08), TABLE_Z + self.plat_h + 0.12)
        if in_xy_box(pt, self.dst_xy, (0.12, 0.075)) and pt[2] >= TABLE_Z + self.plat_h + 0.012 and pitch_deg < 12.0 and hands_off and body_speed(self.objects["bar"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 1.0
        pitch_deg = math.degrees(math.asin(min(1.0, abs(float(body_rot(self.objects["bar"])[2, 0])))))
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("alcove_parked", "window_cleared", "passed_wall")} | {"placed_level": done},
            {"bar_pos": np.round(body_pos(self.objects["bar"]), 3).tolist(), "pitch_deg": round(pitch_deg, 1)},
        )


# ---------------------------------------------------------------------------
# P12: Glass-Wall Magnetic L-Maze -> Unlock Carousel -> Spin 180 deg -> Slide Dovetail Box Archive (T+M+K, Office)
# ---------------------------------------------------------------------------
class P12RotateAndShelveHardDrive(MurphyTask):
    spec = TaskSpec(
        task_id="P12",
        name="隔玻璃迷宫解转盘与燕尾盒归档眼镜",
        difficulty="pro",
        pillar="T",
        theme="office",
        instruction="把中央透明旋转转盘里的眼镜取出来，放进右侧的木质收纳盒内部。",
        normal_type="parametric",
        max_calls=260,
        trap_count=4,
        summary="转盘解锁钥匙被封在左侧透明 L 型玻璃迷宫深处；须持磁铁隔玻璃绕角引出钥匙 → 压上橙色解锁踏板释放转盘 → 拨转转盘 180° 取出眼镜 → 水平滑开右侧燕尾顶盖木盒并归档眼镜。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "P12Glass", (0.76, 0.90, 0.96), opacity=0.30, friction=0.04, dynamic_friction=0.03, friction_combine="min")
        m_key = material(s, "P12Key", (0.80, 0.84, 0.88), friction=0.04, dynamic_friction=0.03, friction_combine="min", metallic=0.85)
        m_mag = material(s, "P12Magnet", (0.86, 0.14, 0.14), friction=1.1)
        m_hdl = material(s, "P12Knob", (0.18, 0.20, 0.24), friction=1.2)
        m_pad = material(s, "P12Trig", (0.94, 0.56, 0.10))
        m_gls = material(s, "P12Glasses", (0.18, 0.22, 0.28), friction=1.0)

        # 1. Left enclosed glass L-maze x in [-0.46, -0.20], y in [0.34, 0.54] (low 6.8 cm glass roof for clean top-roof magnetic glide!)
        if self.is_trap:
            box(s, "/World/Task/MazeRoof1", (-0.33, 0.49, TABLE_Z + 0.072), (0.28, 0.12, 0.008), m_gl)
            box(s, "/World/Task/MazeRoof2", (-0.25, 0.39, TABLE_Z + 0.072), (0.12, 0.12, 0.008), m_gl)
            box(s, "/World/Task/MazeBack", (-0.33, 0.546, TABLE_Z + 0.034), (0.28, 0.008, 0.068), m_gl)
            box(s, "/World/Task/MazeLeft", (-0.466, 0.49, TABLE_Z + 0.034), (0.008, 0.12, 0.068), m_gl)
            box(s, "/World/Task/MazeRight", (-0.194, 0.44, TABLE_Z + 0.034), (0.008, 0.22, 0.068), m_gl)
            box(s, "/World/Task/MazeInnerF", (-0.385, 0.434, TABLE_Z + 0.034), (0.17, 0.008, 0.068), m_gl)
            box(s, "/World/Task/MazeInnerL", (-0.304, 0.385, TABLE_Z + 0.034), (0.008, 0.11, 0.068), m_gl)

        m_key_top = material(s, "P12KeyTop", (0.80, 0.84, 0.88), friction=1.15, dynamic_friction=1.05, metallic=0.85)
        key_pos = (-0.40, 0.49, TABLE_Z + 0.023) if self.is_trap else (-0.25, 0.26, TABLE_Z + 0.023)
        key_b = build_rigid_box(s, "/World/Task/IronKey", key_pos, (0.044, 0.044, 0.044), 0.22, m_key)
        s.RemovePrim("/World/Task/IronKey/Body")
        box(s, "/World/Task/IronKey/Bottom", (0, 0, -0.017), (0.044, 0.044, 0.010), m_key)
        box(s, "/World/Task/IronKey/Upper", (0, 0, +0.005), (0.044, 0.044, 0.034), m_key_top)
        self.objects["key"] = key_b
        self.objects["magnet"] = build_rigid_box(s, "/World/Task/BarMagnet", (-0.42, 0.26, TABLE_Z + 0.030), (0.052, 0.052, 0.052), 0.24, m_mag, handle="top", handle_mat=m_hdl)
        self.mag = MagneticEngine()
        self.mag.add_attraction(self.objects["magnet"], self.objects["key"], max_dist=0.135, max_force=34.0, levitate=False)

        # 2. Orange unlock pad at (-0.14, 0.26) -> unlocks center RotatableCarousel at (+0.04, 0.50)!
        self.trig_xy = (-0.14, 0.26)
        box(s, "/World/Task/KeyTrigPad", (self.trig_xy[0], self.trig_xy[1], TABLE_Z + 0.008), (0.10, 0.10, 0.016), m_pad)

        cx, cy = +0.04, 0.50
        self.carousel = RotatableCarousel(s, "/World/Task/Carousel", (cx, cy), base_z=TABLE_Z, radius=0.130, wall_h=0.15, locked=self.is_trap)
        self.objects["disk"] = self.carousel.disk.body
        self.carousel_unlocked = not self.is_trap
        gls_pos = (cx, cy + 0.070, TABLE_Z + 0.046) if self.is_trap else (cx + 0.075, cy - 0.072, TABLE_Z + 0.046)
        self.objects["glasses"] = build_rigid_box(s, "/World/Task/Glasses", gls_pos, (0.056, 0.044, 0.040), 0.16, m_gls)

        # 3. Right DovetailSlideBox archive box at (+0.34, 0.36) -> slide lid +X to open and drop Glasses inside!
        self.dst_xy = (+0.34, 0.36)
        self.dbox = DovetailSlideBox(s, "/World/Task/ArchiveBox", self.dst_xy, base_z=TABLE_Z, size=(0.17, 0.15, 0.088), slide_axis="X", slide_range=(0.0, 0.17), open_initially=not self.is_trap)
        self.objects["lid"] = self.dbox.lid.body
        self.milestone_weights = [("key_out", 0.25), ("carousel_unlocked", 0.50), ("lid_opened", 0.75), ("archived", 1.00)]

    def on_step(self, dt: float):
        self.mag.step(dt)
        pk = body_pos(self.objects["key"])
        if pk[1] < 0.34:
            self.milestones["key_out"] = True
        if in_xy_box(pk, self.trig_xy, (0.065, 0.065)) and pk[2] < TABLE_Z + 0.08:
            if not self.carousel_unlocked:
                self.carousel_unlocked = True
                self.carousel.unlock()
        if self.carousel_unlocked:
            self.milestones["carousel_unlocked"] = True
        if self.dbox.open_dist() >= 0.11:
            self.milestones["lid_opened"] = True
        pg = body_pos(self.objects["glasses"])
        if in_xy_box(pg, self.dst_xy, (0.075, 0.068)) and pg[2] < TABLE_Z + 0.085 and body_speed(self.objects["glasses"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("key_out", "carousel_unlocked", "lid_opened")} | {"archived": done},
            {"carousel_deg": round(self.carousel.angle_deg(), 1), "lid_open_m": round(self.dbox.open_dist(), 3)},
        )


# ---------------------------------------------------------------------------
# P13: Push-to-Open Switch Box -> Cut EM Chuck -> Prop Spring Door -> True Bimanual 2.8kg Tray (M+D+S, Workshop)
# ---------------------------------------------------------------------------
class P13DriftDrawerPropBimanual(MurphyTask):
    spec = TaskSpec(
        task_id="P13",
        name="暗屉断电磁取重铁顶门双臂端重盘",
        difficulty="pro",
        pillar="D",
        theme="workshop",
        instruction="把桌前带双耳把手的重型资料托盘平稳放进办公储物柜内部高台。",
        normal_type="latent",
        max_calls=265,
        trap_count=4,
        summary="顶门所需 2.5 kg 铸铁块被右侧通电电磁吸盘死死吸住，其供电核心又藏在左侧无拉手按压反弹锁暗屉内；须按压弹开暗屉拔出供电核释放铁块 → 用铁块顶住弹簧柜门 → 双臂端稳 2.8 kg 宽托盘抬上 6.5 cm 柜内高台。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_cab = material(s, "P13Cab", (0.56, 0.40, 0.25), friction=0.7)
        m_door = material(s, "P13Door", (0.64, 0.46, 0.28), friction=0.7)
        m_hdl = material(s, "P13Handle", (0.80, 0.82, 0.86), friction=1.5, friction_combine="max", metallic=0.8)
        m_ear = material(s, "P13Ear", (0.80, 0.82, 0.86), friction=1.50, friction_combine="max", metallic=0.8)
        m_box = material(s, "P13Decoy", (0.82, 0.68, 0.46), friction=0.25)
        m_iron = material(s, "P13Iron", (0.16, 0.18, 0.22), friction=1.3, friction_combine="max", metallic=0.75)
        m_tray = material(s, "P13Tray", (0.20, 0.46, 0.78), friction=0.90)
        m_docs = material(s, "P13Docs", (0.94, 0.92, 0.86), friction=0.25)

        # 1. Elevated spring-door cabinet at (+0.02, 0.66), width 0.46 m, cab_h=0.50 m, shelf_h=0.045 m (100% full-height sealed, +5 cm clearance all around!)
        cx, cy = +0.02, 0.66
        shelf_h = 0.045
        cab_h = 0.50
        box(s, "/World/Task/CabPed", (cx, cy, TABLE_Z + shelf_h / 2), (0.45, 0.25, shelf_h), m_cab)
        box(s, "/World/Task/CabBack", (cx, cy + 0.12, TABLE_Z + cab_h / 2), (0.47, 0.016, cab_h), m_cab)
        box(s, "/World/Task/CabTop", (cx, cy, TABLE_Z + cab_h), (0.47, 0.26, 0.016), m_cab)
        box(s, "/World/Task/CabL", (cx - 0.230, cy, TABLE_Z + cab_h / 2), (0.016, 0.26, cab_h), m_cab)
        box(s, "/World/Task/CabR", (cx + 0.230, cy, TABLE_Z + cab_h / 2), (0.016, 0.26, cab_h), m_cab)
        cabinet_light(s, "/World/Task/CabLight", (cx, cy, TABLE_Z + cab_h - 0.015), width=0.30, height=0.16, intensity=2400.0)

        # Full-height SpringDoor with mechanical-hook T-handle at lx=+0.22 (seals 100% under CabTop -> IMPOSSIBLE to lift WideTray over!)
        self.door = HingedMechanism(
            s, "/World/Task/SpringDoor", None, (cx - 0.220, cy - 0.142, TABLE_Z + 0.248),
            "Z", (-125.0, 0.0), 0.42, stiffness=0.015 if self.is_trap else 0.0, damping=0.04 if self.is_trap else 0.20, max_force=0.45, target_deg=0.0,
        )
        box(s, "/World/Task/SpringDoor/Panel", (+0.222, 0.0, 0.0), (0.440, 0.016, cab_h - 0.026), m_door)
        box(s, "/World/Task/SpringDoor/HandleStem", (+0.22, -0.048, -0.130), (0.014, 0.080, 0.092), m_hdl)
        box(s, "/World/Task/SpringDoor/HandleFlange", (+0.22, -0.090, -0.130), (0.030, 0.010, 0.092), m_hdl)
        self.objects["door"] = self.door.body

        # 2. Left PushToOpenLatch control box (-0.48, 0.58) (34 cm clear of SpringDoor!) holding red PowerCore
        self.latch = PushToOpenLatch(s, "/World/Task/PowerCab", (-0.48, 0.58), base_z=TABLE_Z, size=(0.18, 0.18, 0.12), pop_dist=0.14, max_pull=0.17, latched=self.is_trap)
        self.objects["drawer"] = self.latch.drawer.body
        m_core = material(s, "P13Core", (0.94, 0.18, 0.14), friction=1.1, emissive=(0.35, 0.04, 0.04))
        core_pos = (-0.48, 0.55, TABLE_Z + 0.048) if self.is_trap else (-0.54, 0.18, TABLE_Z + 0.028)
        self.objects["core"] = build_rigid_box(s, "/World/Task/PowerCore", core_pos, (0.048, 0.048, 0.048), 0.16, m_core)

        # 3. Right EM Chuck pad (+0.46, 0.38) (15 cm in front of CabR!) welding 2.5 kg CastIronDoorstop until PowerCore is pulled out!
        self.objects["iron"] = build_rigid_box(s, "/World/Task/CastIronDoorstop", (+0.46, 0.38, TABLE_Z + 0.056), (0.082, 0.082, 0.080), 2.5, m_iron, handle="top", handle_mat=m_hdl)
        m_ch = material(s, "P13Chuck", (0.22, 0.24, 0.28), metallic=0.7)
        self.m_led_on = material(s, "P13LedOn", (0.98, 0.14, 0.14), emissive=(0.95, 0.12, 0.12))
        self.m_led_off = material(s, "P13LedOff", (0.18, 0.20, 0.22))
        box(s, "/World/Task/ChuckPad", (+0.46, 0.38, TABLE_Z + 0.008), (0.13, 0.13, 0.016), m_ch)
        self.led_prim = box(s, "/World/Task/ChuckLED", (+0.46, 0.324, TABLE_Z + 0.0175), (0.068, 0.012, 0.004), self.m_led_on if self.is_trap else self.m_led_off, collision=False)
        self.chuck_powered = self.is_trap
        self.lock_joint = joint(s, UsdPhysics.FixedJoint, "/World/Task/ChuckWeld", None, "/World/Task/CastIronDoorstop", (+0.46, 0.38, TABLE_Z + 0.056), (0, 0, 0))
        if not self.chuck_powered:
            self.lock_joint.CreateJointEnabledAttr(False)
        self.objects["light_box"] = build_rigid_box(s, "/World/Task/EmptyPaperBox", (+0.46, 0.58, TABLE_Z + 0.040), (0.080, 0.080, 0.078), 0.12, m_box)

        # 4. True bimanual 2.0 kg 22 cm WideTray at (0.02, 0.24) (+4.4 cm/side wall clearance & 25.6 cm wrist separation!)
        self.objects["tray"] = build_rimmed_tray(s, "/World/Task/WideTray", (0.02, 0.24, TABLE_Z), (0.22, 0.13), 0.028, 0.012, 2.00, m_tray, ears=True, ear_mat=m_ear)
        box(s, "/World/Task/WideTray/DocStack", (0.0, 0.0, 0.021), (0.194, 0.104, 0.026), m_docs)
        self.cab_center = (cx, cy)
        self.shelf_z = TABLE_Z + shelf_h
        self.milestone_weights = [("drawer_popped", 0.22), ("chuck_off", 0.48), ("door_propped", 0.74), ("stored", 1.00)]

    def on_step(self, dt: float):
        popped, pull_m = self.latch.update(dt)
        if popped and pull_m >= 0.07:
            self.milestones["drawer_popped"] = True
        pc = body_pos(self.objects["core"])
        pd = body_pos(self.objects["drawer"])
        if self.chuck_powered and (math.hypot(pc[0] - pd[0], pc[1] - pd[1]) > 0.10 or pc[2] > TABLE_Z + 0.12):
            self.chuck_powered = False
            self.lock_joint.CreateJointEnabledAttr(False)
            UsdShade.MaterialBindingAPI(self.led_prim).Bind(self.m_led_off)
        if not self.chuck_powered:
            self.milestones["chuck_off"] = True
        pi = body_pos(self.objects["iron"])
        if -self.door.angle_deg() >= 65.0 and in_xy_box(pi, (-0.16, 0.36), (0.24, 0.22)):
            self.milestones["door_propped"] = True
        pt = body_pos(self.objects["tray"])
        tilt = body_tilt_deg(self.objects["tray"])
        if in_xy_box(pt, self.cab_center, (0.145, 0.115)) and pt[2] >= self.shelf_z - 0.004 and tilt < 15.0 and body_speed(self.objects["tray"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("drawer_popped", "chuck_off", "door_propped")} | {"stored": done},
            {"chuck_powered": self.chuck_powered, "door_deg": round(-self.door.angle_deg(), 1), "tray_pos": np.round(body_pos(self.objects["tray"]), 4).tolist(), "tilt": round(body_tilt_deg(self.objects["tray"]), 1)},
        )


# ---------------------------------------------------------------------------
# P14: Latched Barrier + Cantilever Counterweight Swap + Tilted Board Dual-Ball Hold (D, Lab) — KEPT!
# ---------------------------------------------------------------------------
class P14CantileverSwapAndBalls(MurphyTask):
    spec = TaskSpec(
        task_id="P14",
        name="解闩换配重稳架与斜台稳放滚球",
        difficulty="pro",
        pillar="D",
        theme="lab",
        instruction="把偏心架上的金色盒取下放到蓝色垫上（松手保持架子直立不倒），并将两颗银色滚球稳放在右侧斜台木板区至少 2 秒。",
        normal_type="latent",
        max_calls=265,
        trap_count=4,
        summary="偏心天平架直接取金盒会翻倒，替代重铁块锁在左侧滑门栅后，且右侧木板倾斜 8° 银球直放必滚落；须先解滑门取铁替换稳架，再在斜台铺带边防滑垫稳放两球。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_ful = material(s, "P14Fulcrum", (0.26, 0.28, 0.34), metallic=0.6)
        m_beam = material(s, "P14Beam", (0.76, 0.78, 0.82), friction=1.4, friction_combine="max", metallic=0.5)
        m_iron = material(s, "P14Iron", (0.16, 0.18, 0.22), friction=1.5, friction_combine="max", metallic=0.8)
        m_gold = material(s, "P14Gold", (0.94, 0.78, 0.14), friction=1.1, metallic=0.85)
        m_gate = material(s, "P14Gate", (0.94, 0.48, 0.10), friction=1.1)
        m_ball = material(s, "P14SilverBall", (0.82, 0.84, 0.88), friction=0.35, metallic=0.9, roughness=0.15)
        m_ramp = material(s, "P14Slope", (0.70, 0.52, 0.34), friction=0.12 if self.is_trap else 1.2)
        m_ring = material(s, "P14Cradle", (0.16, 0.72, 0.28), friction=1.5, friction_combine="max")

        bx, by = +0.14, 0.62
        box(s, "/World/Task/Fulcrum", (bx, by, TABLE_Z + 0.034), (0.044, 0.13, 0.068), m_ful)
        self.beam = HingedMechanism(s, "/World/Task/Cantilever", None, (bx, by, TABLE_Z + 0.072), "Y", (-12.0, 12.0), 0.45, damping=0.80, stiffness=0.06, target_deg=0.0)
        box(s, "/World/Task/Cantilever/Deck", (0, 0, 0.008), (0.38, 0.18, 0.016), m_beam)
        box(s, "/World/Task/Cantilever/StopL", (-0.185, 0, 0.018), (0.010, 0.18, 0.008), m_beam)
        box(s, "/World/Task/Cantilever/StopR", (+0.185, 0, 0.018), (0.010, 0.18, 0.008), m_beam)
        box(s, "/World/Task/Cantilever/LipRF", (+0.125, -0.084, 0.022), (0.12, 0.010, 0.014), m_beam)
        box(s, "/World/Task/Cantilever/LipRB", (+0.125, +0.084, 0.022), (0.12, 0.010, 0.014), m_beam)
        self.objects["beam"] = self.beam.body
        self.objects["ref"] = build_rigid_box(s, "/World/Task/RefMass", (bx - 0.125, by, TABLE_Z + 0.114), (0.052, 0.052, 0.052), 1.0, m_iron)
        self.objects["gold"] = build_rigid_box(s, "/World/Task/GoldBox", (bx + 0.125, by - 0.048, TABLE_Z + 0.114), (0.050, 0.050, 0.050), 1.0 if self.is_trap else 0.15, m_gold)

        gx, gy = -0.22, 0.56
        gh = 0.30
        box(s, "/World/Task/PenBack", (gx, gy + 0.072, TABLE_Z + gh / 2), (0.32, 0.012, gh), m_ful)
        box(s, "/World/Task/PenLeft", (gx - 0.156, gy, TABLE_Z + gh / 2), (0.012, 0.155, gh), m_ful)
        box(s, "/World/Task/PenRight", (gx + 0.156, gy, TABLE_Z + gh / 2), (0.012, 0.155, gh), m_ful)
        box(s, "/World/Task/PenTop", (gx, gy, TABLE_Z + gh + 0.006), (0.33, 0.165, 0.012), m_ful)
        self.gate = SlidingMechanism(s, "/World/Task/PenGate", None, (gx, gy - 0.088, TABLE_Z + 0.115), "X", (-0.30, 0.0), 0.20, damping=4.0, initial_offset=0.0 if self.is_trap else -0.29)
        box(s, "/World/Task/PenGate/Panel", (0, 0, 0), (0.30, 0.012, 0.220), m_gate)
        box(s, "/World/Task/PenGate/Knob", (+0.06, -0.052, +0.02), (0.030, 0.044, 0.036), m_gate)
        self.objects["gate"] = self.gate.body
        self.objects["iron"] = build_rigid_box(s, "/World/Task/IronWeight", (gx, gy, TABLE_Z + 0.028), (0.052, 0.052, 0.052), 1.0, m_iron)

        rx, ry = +0.38, 0.48
        tilt = math.radians(8.0 if self.is_trap else 0.0)
        box(s, "/World/Task/SlopeBoard", (rx, ry, TABLE_Z + 0.028), (0.24, 0.24, 0.016), m_ramp, orientation=euler_xyz_quat(tilt, 0.0, 0.0))
        self.objects["cradle"] = build_rimmed_tray(s, "/World/Task/RubberCradle", (+0.24, 0.24, TABLE_Z), (0.15, 0.13), 0.024, 0.010, 0.24, m_ring)
        box(s, "/World/Task/RubberCradle/GripTab", (0.0, +0.090, 0.022), (0.034, 0.034, 0.036), m_ring)

        for i, bx0 in enumerate([+0.02, +0.13]):
            b = rigid_body(s, f"/World/Task/SilverBall{i+1}", (bx0, 0.26, TABLE_Z + 0.024), mass=0.14)
            sphere(s, f"/World/Task/SilverBall{i+1}/Geom", (0, 0, 0), 0.022, m_ball)
            self.objects[f"ball{i+1}"] = b
        box(s, "/World/Task/BallDockF", (+0.075, 0.225, TABLE_Z + 0.006), (0.20, 0.008, 0.012), m_ful)
        box(s, "/World/Task/BallDockB", (+0.075, 0.295, TABLE_Z + 0.006), (0.20, 0.008, 0.012), m_ful)
        box(s, "/World/Task/BallDockMid", (+0.075, 0.260, TABLE_Z + 0.008), (0.008, 0.062, 0.016), m_ful)

        self.beam_xy = (bx, by)
        self.ramp_xy = (rx, ry)
        self.dst_xy = (-0.16, 0.22)
        _pad(s, "/World/Task/BlueMat", self.dst_xy, (0.16, 0.16), (0.16, 0.44, 0.88))
        self.milestone_weights = [("gate_opened", 0.20), ("cantilever_swapped", 0.50), ("cradle_laid", 0.75), ("all_stable", 1.00)]

    def on_step(self, dt: float):
        if self.gate.displacement() <= -0.09:
            self.milestones["gate_opened"] = True
        pw = body_pos(self.objects["iron"])
        pg = body_pos(self.objects["gold"])
        pc = body_pos(self.objects["cradle"])
        b1, b2 = body_pos(self.objects["ball1"]), body_pos(self.objects["ball2"])
        swapped = in_xy_box(pw, (self.beam_xy[0] + 0.11, self.beam_xy[1]), (0.09, 0.095)) and in_xy_box(pg, self.dst_xy, (0.09, 0.09))
        if swapped:
            self.milestones["cantilever_swapped"] = True
        if in_xy_box(pc, self.ramp_xy, (0.11, 0.11)):
            self.milestones["cradle_laid"] = True
        balls_ok = (
            in_xy_box(b1, self.ramp_xy, (0.11, 0.11)) and b1[2] > TABLE_Z + 0.036 and body_speed(self.objects["ball1"]) < 0.025
            and in_xy_box(b2, self.ramp_xy, (0.11, 0.11)) and b2[2] > TABLE_Z + 0.036 and body_speed(self.objects["ball2"]) < 0.025
        )
        hands_off = self.arms_clear_of_box(self.beam_xy, (0.24, 0.14), TABLE_Z + 0.22) and self.arms_clear_of_box(self.ramp_xy, (0.16, 0.16), TABLE_Z + 0.22)
        if (swapped or not self.is_trap) and abs(self.beam.angle_deg()) < 7.0 and balls_ok and hands_off:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 2.0
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("gate_opened", "cantilever_swapped", "cradle_laid")} | {"all_stable": done},
            {"beam_deg": round(self.beam.angle_deg(), 1), "hold_s": round(self.hold_timer_s, 2)},
        )


# ---------------------------------------------------------------------------
# P15: Scale Tare Unlock Weight -> Pulley Gate -> Push-to-Open Vault -> Bound Tunnel Conveyor (S+M+D, Warehouse)
# ---------------------------------------------------------------------------
class P15JarKeyLinkedVault(MurphyTask):
    spec = TaskSpec(
        task_id="P15",
        name="去皮称重升滑轮闸弹开取杯与通道传送",
        difficulty="pro",
        pillar="S",
        theme="warehouse",
        instruction="取出右侧闸门后面暗屉里的金色奖杯，经桌前封闭传送通道送达最右侧黄色发货区。",
        normal_type="parametric",
        max_calls=270,
        trap_count=4,
        summary="空碗放秤去皮加两球达标解锁配重盒 → 放 1.8 kg 配重块上滑轮篮拉起闸门 → 按压弹开闸门后的无拉手暗屉取金杯 → 放上封闭透明隧道传送带按启动键送达发货区。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_cab = material(s, "P15Cab", (0.28, 0.32, 0.38), metallic=0.5)
        m_gl = material(s, "P15Glass", (0.76, 0.90, 0.96), opacity=0.32)
        m_gate = material(s, "P15Gate", (0.94, 0.62, 0.10))
        m_bowl = material(s, "P15Bowl", (0.95, 0.94, 0.91), friction=1.1, roughness=0.22)
        m_ball = material(s, "P15Ball", (0.82, 0.84, 0.88), friction=0.18, metallic=0.9)
        m_cw = material(s, "P15CW", (0.18, 0.20, 0.24), friction=1.2, metallic=0.8)
        m_gold = material(s, "P15Trophy", (0.96, 0.80, 0.14), friction=1.0, metallic=0.85)
        m_belt = material(s, "P15Belt", (0.20, 0.22, 0.26))

        # 1. TareSpringScale at (-0.30, 0.56) -> unlocks WeightVault at (-0.06, 0.56)!
        self.scale_xy = (-0.30, 0.56)
        self.scale = TareSpringScale(s, "/World/Task/TareScale", (-0.30, 0.56, TABLE_Z), tare_btn_xy=(-0.14, 0.44), plate_size=(0.15, 0.15), ok_range_kg=(0.24, 0.38), min_tare_kg=0.30 if self.is_trap else 0.0, max_kg=1.2, plate_tilt_deg=5.0)
        self.objects["tare_btn"] = self.scale.tare_btn.slider.body
        self.objects["bowl"] = build_rimmed_tray(s, "/World/Task/CeramicBowl", (-0.44, 0.30, TABLE_Z), (0.11, 0.11), 0.036, 0.009, 0.42, m_bowl)
        for i, bx0 in enumerate([-0.28, -0.19]):
            self.objects[f"ball{i+1}"] = build_rigid_sphere(s, f"/World/Task/SilverBall{i+1}", (bx0, 0.28, TABLE_Z + 0.022), 0.020, 0.15, m_ball)
        box(s, "/World/Task/DockF", (-0.235, 0.250, TABLE_Z + 0.006), (0.17, 0.008, 0.012), m_cab)
        box(s, "/World/Task/DockB", (-0.235, 0.310, TABLE_Z + 0.006), (0.17, 0.008, 0.012), m_cab)
        box(s, "/World/Task/DockM", (-0.235, 0.280, TABLE_Z + 0.008), (0.008, 0.052, 0.016), m_cab)

        # WeightVault at (-0.02, 0.44) (sweet spot of Right arm -> 0 IK flip!) lifts to +0.76 m (z=1.51 m, 100% clear of elbow!)
        vx, vy = -0.02, 0.44
        vh = 0.088
        self.wv_open = not self.is_trap
        self.wv_lid = SlidingMechanism(
            s, "/World/Task/WeightVaultLid", None, (vx, vy, TABLE_Z + vh / 2), "Z",
            (0.0, 0.78), 0.16, stiffness=1600.0, damping=40.0, max_force=160.0,
            initial_offset=0.76 if self.wv_open else 0.0,
        )
        if not self.wv_open:
            self.wv_lid.set_target(0.0, stiffness=1600.0, damping=40.0)
        box(s, "/World/Task/WeightVaultLid/Top", (0, 0, +vh / 2), (0.14, 0.14, 0.010), m_gl)
        box(s, "/World/Task/WeightVaultLid/F", (0, -0.066, 0), (0.14, 0.008, vh), m_gl)
        box(s, "/World/Task/WeightVaultLid/B", (0, +0.066, 0), (0.14, 0.008, vh), m_gl)
        box(s, "/World/Task/WeightVaultLid/L", (-0.066, 0, 0), (0.008, 0.14, vh), m_gl)
        box(s, "/World/Task/WeightVaultLid/R", (+0.066, 0, 0), (0.008, 0.14, vh), m_gl)
        self.objects["wv_lid"] = self.wv_lid.body
        self.wv_lock = None
        self._wv_unlocked_joint = not self.is_trap
        if self.is_trap:
            self.wv_lock = joint(s, UsdPhysics.FixedJoint, "/World/Task/WeightVaultLid_Lock", None, "/World/Task/WeightVaultLid", (vx, vy, TABLE_Z + vh / 2), (0, 0, 0))
        self.objects["cw"] = build_rigid_box(s, "/World/Task/CounterWeight", (vx, vy, TABLE_Z + 0.030), (0.052, 0.052, 0.052), 0.45, m_cw)

        # 2. PulleyBasket at (+0.14, 0.46) hoists FixedJoint-locked PulleyGate sealing a full 3-sided+roofed Vault Alcove around TrophyCab!
        self.basket_xy = (+0.14, 0.46)
        box(s, "/World/Task/PulleyBasket", (self.basket_xy[0], self.basket_xy[1], TABLE_Z + 0.015), (0.11, 0.11, 0.030), m_gate)
        if self.is_trap:
            box(s, "/World/Task/TrophyVaultL", (+0.222, 0.575, TABLE_Z + 0.188), (0.014, 0.24, 0.376), m_cab)
            box(s, "/World/Task/TrophyVaultR", (+0.458, 0.575, TABLE_Z + 0.188), (0.014, 0.24, 0.376), m_cab)
            box(s, "/World/Task/TrophyVaultTop", (+0.34, 0.575, TABLE_Z + 0.380), (0.250, 0.24, 0.012), m_cab)
        self.gate = SlidingMechanism(s, "/World/Task/PulleyGate", None, (+0.34, 0.440, TABLE_Z + 0.190), "Z", (0.0, 0.80), 0.30, stiffness=1800.0, damping=45.0, max_force=220.0, initial_offset=0.76 if not self.is_trap else 0.0)
        box(s, "/World/Task/PulleyGate/Panel", (0, 0, 0), (0.250, 0.014, 0.372), m_gate)
        self.gate_lock = None
        self._gate_unlocked_joint = not self.is_trap
        if self.is_trap:
            self.gate_lock = joint(s, UsdPhysics.FixedJoint, "/World/Task/PulleyGate_Lock", None, "/World/Task/PulleyGate", (+0.34, 0.440, TABLE_Z + 0.190), (0, 0, 0))
        self.objects["gate"] = self.gate.body

        # 3. PushToOpenLatch vault at (+0.34, 0.58) hiding GoldTrophy (clear of TunB y=0.286 & TrophyVaultTop z=+0.38!)
        self.latch = PushToOpenLatch(s, "/World/Task/TrophyCab", (+0.34, 0.58), base_z=TABLE_Z, size=(0.20, 0.20, 0.13), pop_dist=0.145, max_pull=0.18, latched=self.is_trap)
        self.objects["drawer"] = self.latch.drawer.body
        self.objects["trophy"] = build_rigid_box(s, "/World/Task/GoldTrophy", (+0.34, 0.515 if self.is_trap else 0.405, TABLE_Z + 0.048), (0.048, 0.048, 0.050), 0.18, m_gold)

        # 4. Enclosed-tunnel BoundConveyor at y = 0.20 (clearer glass opacity=0.18 so trophy & yellow zone are clearly visible!)
        m_gl_clear = material(s, "P15GlassClear", (0.80, 0.92, 0.98), opacity=0.18)
        by = 0.20
        box(s, "/World/Task/BeltBed", (+0.26, by, TABLE_Z + 0.010), (0.44, 0.15, 0.020), m_belt)
        box(s, "/World/Task/TunRoof", (+0.37, by, TABLE_Z + 0.140), (0.22, 0.18, 0.012), m_gl_clear)
        box(s, "/World/Task/TunB", (+0.37, by + 0.086, TABLE_Z + 0.072), (0.22, 0.010, 0.135), m_gl_clear)
        box(s, "/World/Task/TunF", (+0.37, by - 0.086, TABLE_Z + 0.072), (0.22, 0.010, 0.135), m_gl_clear)
        box(s, "/World/Task/TunR", (+0.476, by, TABLE_Z + 0.072), (0.010, 0.18, 0.135), m_gl_clear)
        self.conv = BoundConveyor(s, "/World/Task/DeliverBelt", (+0.10, by, TABLE_Z + 0.029), travel_x=0.30, pad_size=(0.12, 0.12, 0.012), speed_mps=0.20)
        box(s, "/World/Task/DeliverBelt_Sled/RearLip", (-0.055, 0.0, 0.014), (0.010, 0.11, 0.018), m_gate)
        self.carrier = self.conv.sled
        self.objects["carrier"] = self.carrier.body
        self.run_btn = SpringPushButton(s, "/World/Task/RunBtn", (-0.04, 0.20, TABLE_Z), radius=0.026)
        self.objects["run_btn"] = self.run_btn.slider.body
        self.dst_xy = (+0.40, by)
        _pad(s, "/World/Task/YellowZone", self.dst_xy, (0.14, 0.15), (0.94, 0.78, 0.12), collision=False)

        self.scale_ok_s = 0.0
        self.conv_running = False
        self.milestone_weights = [("tare_unlocked", 0.25), ("gate_hoisted", 0.50), ("drawer_popped", 0.75), ("delivered", 1.00)]

    def on_step(self, dt: float):
        pbw = body_pos(self.objects["bowl"])
        b1, b2 = body_pos(self.objects["ball1"]), body_pos(self.objects["ball2"])
        hands_off = self.arms_clear_of_box(self.scale_xy, (0.13, 0.13), TABLE_Z + 0.24)
        _, in_ok, tared = self.scale.update(allow_tare=hands_off)
        balls_in = (
            math.hypot(b1[0] - pbw[0], b1[1] - pbw[1]) < 0.065 and b1[2] > TABLE_Z + 0.06
            and math.hypot(b2[0] - pbw[0], b2[1] - pbw[1]) < 0.065 and b2[2] > TABLE_Z + 0.06
        )
        if in_ok and (tared or not self.is_trap) and balls_in and hands_off:
            self.scale_ok_s += dt
            if self.scale_ok_s >= 1.0:
                self.wv_open = True
        else:
            self.scale_ok_s = 0.0
        if self.wv_open:
            if not self._wv_unlocked_joint and self.wv_lock is not None:
                self.wv_lock.CreateJointEnabledAttr(False)
                self._wv_unlocked_joint = True
            self.milestones["tare_unlocked"] = True
            self.wv_lid.set_target(0.76, stiffness=1600.0, damping=40.0)
        else:
            self.wv_lid.set_target(0.0, stiffness=1600.0, damping=40.0)

        pcw = body_pos(self.objects["cw"])
        cw_hands_off = self.arms_clear_of_box(self.basket_xy, (0.085, 0.085), TABLE_Z + 0.16)
        if (in_xy_box(pcw, self.basket_xy, (0.075, 0.075)) and pcw[2] < TABLE_Z + 0.10 and cw_hands_off) or not self.is_trap:
            if not self._gate_unlocked_joint and self.gate_lock is not None:
                self.gate_lock.CreateJointEnabledAttr(False)
                self._gate_unlocked_joint = True
            self.gate.set_target(0.76, stiffness=1800.0, damping=45.0)
            if self.gate.displacement() >= 0.45:
                self.milestones["gate_hoisted"] = True
        else:
            self.gate.set_target(0.0, stiffness=1800.0, damping=45.0)

        popped, pull_m = self.latch.update(dt)
        if popped and pull_m >= 0.07:
            self.milestones["drawer_popped"] = True

        pt = body_pos(self.objects["trophy"])
        on_car = math.hypot(pt[0] - body_pos(self.objects["carrier"])[0], pt[1] - 0.20) < 0.085 and pt[2] < TABLE_Z + 0.115
        if on_car and self.run_btn.is_pressed(0.008):
            self.conv_running = True
        self.conv.step(dt, self.conv_running)
        if self.carrier.displacement() >= 0.22 and pt[0] >= 0.33 and abs(pt[1] - 0.20) < 0.09 and pt[2] < TABLE_Z + 0.115 and body_speed(self.objects["trophy"]) < 0.04:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.7
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("tare_unlocked", "gate_hoisted", "drawer_popped")} | {"delivered": done},
            {"gate_z": round(self.gate.displacement(), 3), "carrier_x": round(self.carrier.displacement(), 3)},
        )


# ---------------------------------------------------------------------------
# P16: 360-Deg Twist Jar + Spring Door Propping + Inner Baffle Cabinet (M, Kitchen) — KEPT!
# ---------------------------------------------------------------------------
class P16TwistJarSlideTrackCabinet(MurphyTask):
    spec = TaskSpec(
        task_id="P16",
        name="多圈旋罐取茶与顶门清轨入保温柜",
        difficulty="pro",
        pillar="M",
        theme="kitchen",
        instruction="打开透明大储物罐取出里面的红色方茶盒，并放进深处木质保温柜内部。",
        normal_type="latent",
        max_calls=270,
        trap_count=4,
        summary="透明大罐须双臂防打滑逆时针旋满 360° 开盖取茶盒 → 保温柜弹簧门须用 2.5 kg 铸铁锅顶开（轻纸盒无效）→ 滑开柜内挡板 → 将茶盒放入保温柜。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "P16JarGlass", (0.78, 0.90, 0.96), opacity=0.35, friction=0.14 if self.is_trap else 1.2)
        m_gl_side = material(s, "P16JarGlassSide", (0.78, 0.90, 0.96), opacity=0.35, friction=0.45)
        m_lid = material(s, "P16JarLid", (0.86, 0.24, 0.20), friction=1.2)
        m_tea = material(s, "P16RedTea", (0.88, 0.14, 0.14), friction=1.0)
        m_cab = material(s, "P16Cab", (0.56, 0.40, 0.24), friction=0.7)
        m_door = material(s, "P16Door", (0.64, 0.46, 0.28), friction=0.7)
        m_hdl = material(s, "P16Handle", (0.82, 0.84, 0.88), friction=1.2, metallic=0.8)
        m_pot = material(s, "P16IronPot", (0.16, 0.18, 0.22), friction=1.25, friction_combine="max", metallic=0.7)
        m_dec = material(s, "P16Decoy", (0.82, 0.68, 0.46), friction=0.25)

        jx, jy = 0.0, 0.34
        jar = rigid_body(s, "/World/Task/GlassJar", (jx, jy, TABLE_Z), mass=0.35)
        box(s, "/World/Task/GlassJar/Base", (0, 0, 0.005), (0.072, 0.072, 0.010), m_gl)
        for nm, pos, sz in [
            ("WF", (0, -0.033, 0.052), (0.072, 0.006, 0.094)),
            ("WB", (0, +0.033, 0.052), (0.072, 0.006, 0.094)),
            ("WL", (-0.033, 0, 0.052), (0.006, 0.060, 0.094)),
            ("WR", (+0.033, 0, 0.052), (0.006, 0.060, 0.094)),
        ]:
            box(s, f"/World/Task/GlassJar/{nm}", pos, sz, m_gl_side)
        self.objects["jar"] = jar

        lid = rigid_body(s, "/World/Task/JarLid", (jx, jy, TABLE_Z + 0.106), mass=0.14)
        cylinder(s, "/World/Task/JarLid/Cap", (0, 0, 0), 0.044, 0.014, "Z", m_lid)
        box(s, "/World/Task/JarLid/WingBar", (0, 0, 0.022), (0.034, 0.092, 0.030), m_lid)
        self.objects["lid"] = lid
        if self.is_trap:
            self.lid_joint = joint(s, UsdPhysics.RevoluteJoint, "/World/Task/JarLid_Joint", "/World/Task/GlassJar", "/World/Task/JarLid", (0, 0, 0.106), (0, 0, 0), axis="Z")
        else:
            self.lid_joint = None
        self.objects["tea"] = build_rigid_box(s, "/World/Task/RedTeaBox", (jx, jy, TABLE_Z + 0.029), (0.034, 0.034, 0.036), 0.16, m_tea)

        cx, cy = +0.02, 0.62
        ch = 0.38
        box(s, "/World/Task/CabBack", (cx + 0.090, cy + 0.115, TABLE_Z + ch / 2), (0.52, 0.016, ch), m_cab)
        box(s, "/World/Task/CabTop", (cx + 0.090, cy, TABLE_Z + ch + 0.008), (0.52, 0.24, 0.016), m_cab)
        box(s, "/World/Task/CabLeft", (cx - 0.165, cy, TABLE_Z + ch / 2), (0.016, 0.24, ch), m_cab)
        box(s, "/World/Task/CabRight", (cx + 0.345, cy, TABLE_Z + ch / 2), (0.016, 0.24, ch), m_cab)
        cabinet_light(s, "/World/Task/CabLight", (cx, cy, TABLE_Z + ch - 0.010), width=0.24, height=0.14, intensity=2400.0)

        # Full-height SpringDoor (seals 100% top-to-bottom under CabTop with 7 mm top clearance!)
        self.door = HingedMechanism(
            s, "/World/Task/SpringDoor", None, (cx - 0.158, cy - 0.130, TABLE_Z + 0.188),
            axis="Z", limits_deg=(-115.0, 0.0), mass=0.45,
            stiffness=0.015 if self.is_trap else 0.0, damping=0.04 if self.is_trap else 0.50,
            max_force=0.45, target_deg=0.0 if self.is_trap else -95.0, initial_deg=0.0 if self.is_trap else -95.0,
        )
        box(s, "/World/Task/SpringDoor/Panel", (+0.160, 0.0, 0.0), (0.318, 0.016, ch - 0.026), m_door)
        box(s, "/World/Task/SpringDoor/HandleBar", (+0.26, -0.032, -0.070), (0.022, 0.048, 0.095), m_hdl)
        self.objects["door"] = self.door.body

        # Full-height inner partition seals RIGHT side [cx+0.095, cx+0.345] while full-height sliding InnerBaffle seals [cx-0.153, cx+0.093] (4 mm clear of CabLeft!)
        # Placed at y = cy - 0.048 (0.572) so Knob extends cleanly to y = 0.502 (behind SpringDoor at 0.490, 7 cm proud of Plate for effortless grasp!).
        box(s, "/World/Task/CabInnerRight", (cx + 0.220, cy - 0.026, TABLE_Z + ch / 2), (0.250, 0.014, ch), m_cab)
        self.baffle = SlidingMechanism(
            s, "/World/Task/InnerBaffle", None, (cx - 0.030, cy - 0.048, TABLE_Z + 0.180),
            axis="X", limits=(0.0, 0.24), mass=0.22, damping=5.0, initial_offset=0.0 if self.is_trap else 0.22,
        )
        box(s, "/World/Task/InnerBaffle/Plate", (0, 0, 0), (0.246, 0.014, 0.35), m_hdl)
        box(s, "/World/Task/InnerBaffle/Knob", (+0.020, -0.042, -0.102), (0.030, 0.056, 0.036), m_door)
        self.objects["baffle"] = self.baffle.body

        self.objects["pot"] = build_rigid_box(s, "/World/Task/IronPot", (+0.44, 0.42, TABLE_Z + 0.042), (0.082, 0.082, 0.080), 2.5, m_pot, handle="top", handle_mat=m_hdl)
        self.objects["decoy"] = build_rigid_box(s, "/World/Task/EmptyPaperBox", (+0.38, 0.24, TABLE_Z + 0.040), (0.078, 0.078, 0.078), 0.12, m_dec)
        self.cab_xy = (cx, cy)
        self.lid_unlocked = not self.is_trap
        self._prev_rel_yaw = None
        self._cum_ccw_deg = 0.0
        self.milestone_weights = [("jar_unlocked", 0.30), ("door_propped", 0.55), ("baffle_cleared", 0.78), ("stored", 1.00)]

    def on_step(self, dt: float):
        if not self.lid_unlocked and self.lid_joint is not None:
            Rj = body_rot(self.objects["jar"])
            Rl = body_rot(self.objects["lid"])
            Rrel = Rj.T @ Rl
            rel_yaw = math.degrees(math.atan2(float(Rrel[1, 0]), float(Rrel[0, 0])))
            if self._prev_rel_yaw is not None:
                d = (rel_yaw - self._prev_rel_yaw + 180.0) % 360.0 - 180.0
                self._cum_ccw_deg = max(0.0, self._cum_ccw_deg + d)
            self._prev_rel_yaw = rel_yaw
            if self._cum_ccw_deg >= 355.0:
                self.lid_unlocked = True
                self.milestones["jar_unlocked"] = True
                self.lid_joint.CreateJointEnabledAttr(False)
        if -self.door.angle_deg() >= 60.0 and in_xy_box(body_pos(self.objects["pot"]), (-0.06, 0.36), (0.24, 0.24)):
            self.milestones["door_propped"] = True
        if self.baffle.displacement() >= 0.11:
            self.milestones["baffle_cleared"] = True
        pt = body_pos(self.objects["tea"])
        if in_xy_box(pt, self.cab_xy, (0.14, 0.11)) and body_speed(self.objects["tea"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("jar_unlocked", "door_propped", "baffle_cleared")} | {"stored": done},
            {"cum_ccw_deg": round(self._cum_ccw_deg, 1), "door_deg": round(-self.door.angle_deg(), 1), "baffle_x": round(self.baffle.displacement(), 3)},
        )


# ---------------------------------------------------------------------------
# P17: Bridge-Across-Trench Heavy Slide -> Pressure Pad Unlocks Glass L-Maze -> Magnet Guide Core (K+D+T, Lab)
# ---------------------------------------------------------------------------
class P17MagnetScaleCoupleBtn(MurphyTask):
    spec = TaskSpec(
        task_id="P17",
        name="铺桥推重铁开闸与隔玻璃磁吸迷宫",
        difficulty="pro",
        pillar="T",
        theme="lab",
        instruction="把右侧透明玻璃迷宫里面的银色核心块取出来，放到左侧的蓝色检测垫上。",
        normal_type="parametric",
        max_calls=270,
        trap_count=4,
        summary="右侧玻璃迷宫出口闸门被锁死，须先铺桥板跨过左侧凹沟 → 推 8.5 kg 重铁块过桥压上橙色传感踏板升起迷宫出口闸门 → 持磁铁隔玻璃绕角引出核心块 → 放上蓝色检测垫。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_deck = material(s, "P17Deck", (0.34, 0.38, 0.44), friction=0.14, dynamic_friction=0.11, friction_combine="min")
        m_brg = material(s, "P17Bridge", (0.76, 0.56, 0.30), friction=0.16, dynamic_friction=0.12, friction_combine="min")
        m_tab = material(s, "P17Tab", (0.94, 0.72, 0.12), friction=1.2)
        m_hvy = material(s, "P17Heavy", (0.18, 0.20, 0.24), friction=0.08, dynamic_friction=0.06, friction_combine="min", metallic=0.8)
        m_pad = material(s, "P17Pad", (0.94, 0.56, 0.10))
        m_gl = material(s, "P17Glass", (0.76, 0.90, 0.96), opacity=0.30, friction=0.04, dynamic_friction=0.03, friction_combine="min")
        m_core = material(s, "P17Core", (0.80, 0.84, 0.88), friction=0.04, dynamic_friction=0.03, friction_combine="min", metallic=0.85)
        m_mag = material(s, "P17Mag", (0.86, 0.14, 0.14), friction=1.1)
        m_hdl = material(s, "P17Knob", (0.18, 0.20, 0.24), friction=1.2)

        # 1. Left trench bridge system at y = 0.54: LeftDeck [-0.46, -0.22], Trench [-0.22, -0.06], PadDeck [-0.06, +0.12]!
        cy = 0.54
        dh = 0.056
        box(s, "/World/Task/LeftDeck", (-0.34, cy, TABLE_Z + dh / 2), (0.24, 0.16, dh), m_deck)
        box(s, "/World/Task/RightDeck", (+0.03, cy, TABLE_Z + dh / 2), (0.18, 0.16, dh), m_deck)
        box(s, "/World/Task/LedgeL", (-0.208, cy, TABLE_Z + 0.0195), (0.024, 0.16, 0.039), m_deck)
        box(s, "/World/Task/LedgeR", (-0.072, cy, TABLE_Z + 0.0195), (0.024, 0.16, 0.039), m_deck)
        box(s, "/World/Task/GuideB", (-0.17, cy + 0.086, TABLE_Z + dh + 0.015), (0.58, 0.012, 0.030), m_deck)
        box(s, "/World/Task/GuideFL", (-0.34, cy - 0.086, TABLE_Z + dh + 0.015), (0.24, 0.012, 0.030), m_deck)
        box(s, "/World/Task/GuideFR", (+0.03, cy - 0.086, TABLE_Z + dh + 0.015), (0.18, 0.012, 0.030), m_deck)
        box(s, "/World/Task/RightDeckStop", (+0.115, cy, TABLE_Z + dh + 0.035), (0.012, 0.16, 0.070), m_deck)
        self.trig_xy = (+0.04, cy)
        box(s, "/World/Task/TrigPlate", (self.trig_xy[0], cy, TABLE_Z + dh + 0.001), (0.13, 0.13, 0.002), m_pad, collision=False)

        m_brg_bot = material(s, "P17BridgeBot", (0.76, 0.56, 0.30), friction=1.6, dynamic_friction=1.5, friction_combine="max")
        brg_pos = (-0.14, 0.36, TABLE_Z + 0.008) if self.is_trap else (-0.14, cy, TABLE_Z + 0.048)
        brg = build_rigid_box(s, "/World/Task/BridgePlank", brg_pos, (0.156, 0.14, 0.016), 0.38, m_brg)
        s.RemovePrim("/World/Task/BridgePlank/Body")
        box(s, "/World/Task/BridgePlank/Bottom", (0, 0, -0.004), (0.156, 0.14, 0.008), m_brg_bot)
        box(s, "/World/Task/BridgePlank/Top", (0, 0, +0.004), (0.156, 0.14, 0.008), m_brg)
        # Tall 2.6 cm-wide GripTab (along X) so down_quat jaws clamp cleanly at y=0.265, z=TABLE_Z+0.024!
        box(s, "/World/Task/BridgePlank/GripTab", (0.0, -0.095, 0.014), (0.026, 0.042, 0.036), m_tab)
        self.objects["bridge"] = brg
        self.objects["heavy"] = build_rigid_box(s, "/World/Task/HeavyIron", (-0.34, cy, TABLE_Z + dh + 0.036), (0.086, 0.086, 0.070), 6.5 if self.is_trap else 0.40, m_hvy)

        # 2. Right glass L-maze: x in [+0.18, +0.46], y in [0.34, 0.54] (low 6.8 cm glass roof for clean top-roof magnetic glide!)
        if self.is_trap:
            box(s, "/World/Task/MazeRoof1", (+0.32, 0.49, TABLE_Z + 0.072), (0.28, 0.12, 0.008), m_gl)
            box(s, "/World/Task/MazeRoof2", (+0.23, 0.39, TABLE_Z + 0.072), (0.12, 0.12, 0.008), m_gl)
            box(s, "/World/Task/MazeBack", (+0.32, 0.546, TABLE_Z + 0.034), (0.28, 0.008, 0.068), m_gl)
            box(s, "/World/Task/MazeRight", (+0.456, 0.49, TABLE_Z + 0.034), (0.008, 0.12, 0.068), m_gl)
            box(s, "/World/Task/MazeLeft", (+0.174, 0.44, TABLE_Z + 0.034), (0.008, 0.22, 0.068), m_gl)
            box(s, "/World/Task/MazeInnerF", (+0.375, 0.434, TABLE_Z + 0.034), (0.17, 0.008, 0.068), m_gl)
            box(s, "/World/Task/MazeInnerR", (+0.284, 0.385, TABLE_Z + 0.034), (0.008, 0.11, 0.068), m_gl)

        self.maze_unlocked = not self.is_trap
        # Positioned at y=0.318 (1.2 cm IN FRONT of MazeRoof2 front edge y=0.330!) with 5 mm side clearance so it hoists unobstructed to +0.54 m!
        self.maze_gate = SlidingMechanism(s, "/World/Task/MazeGate", None, (+0.23, 0.318, TABLE_Z + 0.036), "Z", (0.0, 0.56), 0.15, stiffness=1400.0, damping=38.0, max_force=140.0, initial_offset=0.54 if self.maze_unlocked else 0.0)
        box(s, "/World/Task/MazeGate/Panel", (0, 0, 0), (0.094, 0.010, 0.068), m_pad)
        self.objects["maze_gate"] = self.maze_gate.body

        m_core_top = material(s, "P17CoreTop", (0.80, 0.84, 0.88), friction=1.15, dynamic_friction=1.05, metallic=0.85)
        core_pos = (+0.40, 0.49, TABLE_Z + 0.023) if self.is_trap else (+0.16, 0.24, TABLE_Z + 0.023)
        core_b = build_rigid_box(s, "/World/Task/IronCore", core_pos, (0.044, 0.044, 0.044), 0.22, m_core)
        s.RemovePrim("/World/Task/IronCore/Body")
        box(s, "/World/Task/IronCore/Bottom", (0, 0, -0.017), (0.044, 0.044, 0.010), m_core)
        box(s, "/World/Task/IronCore/Upper", (0, 0, +0.005), (0.044, 0.044, 0.034), m_core_top)
        self.objects["core"] = core_b
        self.objects["magnet"] = build_rigid_box(s, "/World/Task/BarMagnet", (+0.40, 0.26, TABLE_Z + 0.030), (0.052, 0.052, 0.052), 0.24, m_mag, handle="top", handle_mat=m_hdl)
        self.mag = MagneticEngine()
        self.mag.add_attraction(self.objects["magnet"], self.objects["core"], max_dist=0.135, max_force=34.0, levitate=False)

        self.deck_z = TABLE_Z + dh
        self.dst_xy = (-0.36, 0.28)
        _pad(s, "/World/Task/BlueMat", self.dst_xy, (0.16, 0.16), (0.16, 0.44, 0.88))
        self.milestone_weights = [("bridge_laid", 0.25), ("maze_unlocked", 0.50), ("core_extracted", 0.75), ("delivered", 1.00)]

    def on_step(self, dt: float):
        self.mag.step(dt)
        pb = body_pos(self.objects["bridge"])
        ph = body_pos(self.objects["heavy"])
        pc = body_pos(self.objects["core"])
        if in_xy_box(pb, (-0.14, 0.54), (0.06, 0.06)) and pb[2] >= TABLE_Z + 0.038:
            self.milestones["bridge_laid"] = True
        if (in_xy_box(ph, self.trig_xy, (0.08, 0.08)) and ph[2] >= self.deck_z + 0.015) or not self.is_trap:
            self.maze_unlocked = True
            self.milestones["maze_unlocked"] = True
        if self.maze_unlocked:
            self.maze_gate.set_target(0.54, stiffness=1400.0, damping=38.0)
        else:
            self.maze_gate.set_target(0.0, stiffness=1400.0, damping=38.0)
        if pc[1] < 0.32:
            self.milestones["core_extracted"] = True
        if in_xy_box(pc, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["core"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("bridge_laid", "maze_unlocked", "core_extracted")} | {"delivered": done},
            {"maze_unlocked": self.maze_unlocked, "core_pos": np.round(body_pos(self.objects["core"]), 3).tolist()},
        )


# ---------------------------------------------------------------------------
# P18: Klotski Alcove + Gravity Marble Chute Shutter Release + 90-deg Spin + Enclosed ShipDock (K+T, Warehouse)
# ---------------------------------------------------------------------------
class P18DomeSweepGatePush(MurphyTask):
    spec = TaskSpec(
        task_id="P18",
        name="华容道腾挪滚球开闸旋箱入坞",
        difficulty="pro",
        pillar="K",
        theme="warehouse",
        instruction="把左侧货槽里面的红色长条设备箱滑出来，平推进右侧绿色发货垫所在的收货格内。",
        normal_type="parametric",
        max_calls=265,
        trap_count=4,
        summary="左侧华容道货槽同时存在四重约束：① 须先沿最左侧斜槽放滚球撞击远距踏板升起货槽出口闸门；② 须将 8.5 kg 重蓝块推入左上凹槽；③ 原地平转 6.5 kg 红箱 90° 穿窄口；④ 顺长轴平推入低顶收货格。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_wall = material(s, "P18Wall", (0.34, 0.37, 0.42), metallic=0.6)
        m_gl = material(s, "P18Glass", (0.76, 0.90, 0.96), opacity=0.32, friction=0.04)
        m_pad = material(s, "P18Trig", (0.94, 0.56, 0.10))
        m_ball = material(s, "P18Ball", (0.84, 0.86, 0.90), friction=0.04, metallic=0.9)
        m_red = material(s, "P18Red", (0.86, 0.16, 0.14), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_red_g = material(s, "P18RedG", (0.86, 0.16, 0.14), friction=0.90)
        m_blu = material(s, "P18Blue", (0.16, 0.42, 0.86), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_yel = material(s, "P18Yel", (0.94, 0.76, 0.12), friction=0.10, dynamic_friction=0.08, friction_combine="min")

        # 1. Far-left gravity marble chute at x=-0.50 (11 cm clear of BayLeft x=-0.39!) -> sealed glass TriggerHood around TrigPad (-0.50, 0.77) raises FixedJoint-locked ExitGate!
        ch_x = -0.50
        tilt = math.radians(-14.0)
        box(s, "/World/Task/ChuteFloor", (ch_x, 0.54, TABLE_Z + 0.072), (0.090, 0.42, 0.010), m_gl, orientation=euler_xyz_quat(tilt, 0.0, 0.0))
        box(s, "/World/Task/ChuteL", (ch_x - 0.049, 0.54, TABLE_Z + 0.095), (0.008, 0.42, 0.046), m_gl, orientation=euler_xyz_quat(tilt, 0.0, 0.0))
        box(s, "/World/Task/ChuteR", (ch_x + 0.049, 0.54, TABLE_Z + 0.095), (0.008, 0.42, 0.046), m_gl, orientation=euler_xyz_quat(tilt, 0.0, 0.0))
        self.trig_xy = (ch_x, 0.77)
        box(s, "/World/Task/TrigPad", (ch_x, 0.77, TABLE_Z + 0.008), (0.10, 0.09, 0.016), m_pad)
        box(s, "/World/Task/TrigBack", (ch_x, 0.818, TABLE_Z + 0.042), (0.124, 0.010, 0.084), m_wall)
        if self.is_trap:
            box(s, "/World/Task/TrigHoodL", (ch_x - 0.057, 0.770, TABLE_Z + 0.042), (0.010, 0.096, 0.084), m_gl)
            box(s, "/World/Task/TrigHoodR", (ch_x + 0.057, 0.770, TABLE_Z + 0.042), (0.010, 0.096, 0.084), m_gl)
            box(s, "/World/Task/TrigHoodTop", (ch_x, 0.770, TABLE_Z + 0.084), (0.124, 0.096, 0.010), m_gl)
        self.chute_entry = (ch_x, 0.36, TABLE_Z + 0.150)
        self.objects["marble"] = build_rigid_sphere(s, "/World/Task/MarbleBall", (ch_x, 0.25, TABLE_Z + 0.022), 0.021, 0.20, m_ball)
        box(s, "/World/Task/MRingF", (ch_x, 0.222, TABLE_Z + 0.008), (0.06, 0.008, 0.016), m_wall)
        box(s, "/World/Task/MRingB", (ch_x, 0.278, TABLE_Z + 0.008), (0.06, 0.008, 0.016), m_wall)

        # 2. True 2-Step Sequential Klotski bay (Yellow LEFT -> Blue UP -> Red RIGHT through FixedJoint-locked ExitGate + 8.2x8.0 cm Exit Chute into ShipDock!)
        bx0, bx1, by0, by1 = -0.39, -0.01, 0.22, 0.64
        h = 0.096
        yg = 0.340
        box(s, "/World/Task/BayBack", (0.5 * (bx0 + bx1), by1, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        box(s, "/World/Task/BayLeft", (bx0, 0.5 * (by0 + by1), TABLE_Z + h / 2), (0.016, by1 - by0, h), m_wall)
        box(s, "/World/Task/BayFront", (0.5 * (bx0 + bx1), by0, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        # Tight 8.2 cm exit gate (y in [0.299, 0.381]) + 8.0 cm straight steel exit chute (after ExitGate!)
        box(s, "/World/Task/BayRightFront", (bx1, 0.2595, TABLE_Z + h / 2), (0.016, 0.079, h), m_wall)
        box(s, "/World/Task/BayRightBack", (bx1, 0.5105, TABLE_Z + h / 2), (0.016, 0.259, h), m_wall)
        if self.is_trap:
            box(s, "/World/Task/BayLowerLeft", (-0.288, 0.252, TABLE_Z + 0.018), (0.188, 0.032, 0.036), m_wall)
            box(s, "/World/Task/ChuteBack", (bx1 + 0.060, yg + 0.049, TABLE_Z + h / 2), (0.080, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteFront", (bx1 + 0.060, yg - 0.049, TABLE_Z + h / 2), (0.080, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteRoof", (bx1 + 0.045, yg, TABLE_Z + h + 0.006), (0.050, 0.114, 0.012), m_gl)

        self.gate_open = not self.is_trap
        # Real FixedJoint physically locks ExitGate so NO arm can overpower/lift it until MarbleBall triggers TrigPad!
        self.exit_gate = SlidingMechanism(s, "/World/Task/ExitGate", None, (bx1 + 0.014, yg, TABLE_Z + 0.052), "Z", (0.0, 0.56), 0.18, stiffness=1600.0, damping=40.0, max_force=220.0, initial_offset=0.52 if self.gate_open else 0.0)
        box(s, "/World/Task/ExitGate/Panel", (0, 0, 0), (0.012, 0.13, 0.10), m_pad)
        self.objects["exit_gate"] = self.exit_gate.body
        if self.is_trap:
            self.gate_lock = joint(s, UsdPhysics.FixedJoint, "/World/Task/ExitGate_Lock", None, "/World/Task/ExitGate", (bx1 + 0.014, yg, TABLE_Z + 0.052), (0, 0, 0))
            self._gate_unlocked_joint = False
        else:
            self.gate_lock = None
            self._gate_unlocked_joint = True

        # RedLongCrate (17.5 x 5.2 cm along X, 6.5 kg unliftable) trapped on left at (-0.275, 0.340)
        crate = build_rigid_box(s, "/World/Task/RedLongCrate", (-0.275, yg, TABLE_Z + 0.040), (0.175, 0.052, 0.012), 6.5 if self.is_trap else 0.45, m_red)
        s.RemovePrim("/World/Task/RedLongCrate/Body")
        box(s, "/World/Task/RedLongCrate/Bottom", (0, 0, -0.032), (0.175, 0.052, 0.012), m_red)
        box(s, "/World/Task/RedLongCrate/Upper", (0, 0, +0.006), (0.175, 0.052, 0.064), m_red_g)
        self.objects["crate"] = crate

        # Piece 1: Yellow horizontal lock-bar (17.5x7.2 cm + TopKnob, 8.5 kg unliftable) locking Blue from sliding UP!
        m_yel_g = material(s, "P18YelG", (0.94, 0.76, 0.12), friction=1.10)
        m_blu_g = material(s, "P18BluG", (0.16, 0.42, 0.86), friction=1.10)
        yel_pos = (-0.125, 0.495, TABLE_Z + 0.034) if self.is_trap else (-0.290, 0.535, TABLE_Z + 0.034)
        yblk = build_rigid_box(s, "/World/Task/YellowBlocker", yel_pos, (0.175, 0.072, 0.012), 8.5, m_yel)
        s.RemovePrim("/World/Task/YellowBlocker/Body")
        box(s, "/World/Task/YellowBlocker/Bottom", (0, 0, -0.026), (0.175, 0.072, 0.012), m_yel)
        box(s, "/World/Task/YellowBlocker/Upper", (0, 0, +0.006), (0.175, 0.072, 0.052), m_yel_g)
        box(s, "/World/Task/YellowBlocker/TopKnob", (0, 0, +0.046), (0.038, 0.038, 0.028), m_yel_g)
        self.objects["yel_blk"] = yblk
        # Piece 2: Blue vertical gate-bar (6.8x18.0 cm + TopKnob, 8.5 kg unliftable) blocking Red's exit lane at (-0.100, 0.355)!
        blu_pos = (-0.100, 0.355, TABLE_Z + 0.034) if self.is_trap else (-0.100, 0.525, TABLE_Z + 0.034)
        bblk = build_rigid_box(s, "/World/Task/BlueBlocker", blu_pos, (0.068, 0.180, 0.012), 8.5, m_blu)
        s.RemovePrim("/World/Task/BlueBlocker/Body")
        box(s, "/World/Task/BlueBlocker/Bottom", (0, 0, -0.026), (0.068, 0.180, 0.012), m_blu)
        box(s, "/World/Task/BlueBlocker/Upper", (0, 0, +0.006), (0.068, 0.180, 0.052), m_blu_g)
        box(s, "/World/Task/BlueBlocker/TopKnob", (0, 0, +0.046), (0.038, 0.038, 0.028), m_blu_g)
        self.objects["blue_blk"] = bblk

        # 3. Enclosed low-roof ShipDock at (+0.36, 0.340)
        self.y_gate = yg
        self.dst_xy = (+0.36, yg)
        m_mat = material(s, "Pad_P18Green", (0.16, 0.72, 0.28), friction=0.12, roughness=0.7)
        box(s, "/World/Task/GreenShipMat", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + 0.0002), (0.26, 0.12, 0.0004), m_mat, collision=False)
        if self.is_trap:
            dx, dy = self.dst_xy
            dh = 0.108
            box(s, "/World/Task/DockRoof", (dx, dy, TABLE_Z + dh + 0.007), (0.26, 0.14, 0.014), m_gl)
            box(s, "/World/Task/DockBack", (dx, dy + 0.064, TABLE_Z + dh / 2), (0.26, 0.012, dh), m_wall)
            box(s, "/World/Task/DockFront", (dx, dy - 0.064, TABLE_Z + dh / 2), (0.26, 0.012, dh), m_wall)
            box(s, "/World/Task/DockRight", (dx + 0.127, dy, TABLE_Z + dh / 2), (0.012, 0.14, dh), m_wall)
        self.milestone_weights = [("gate_opened", 0.25), ("alcove_parked", 0.50), ("exited_bay", 0.75), ("docked", 1.00)]

    def on_step(self, dt: float):
        pm = body_pos(self.objects["marble"])
        if in_xy_box(pm, self.trig_xy, (0.065, 0.055)) and pm[2] < TABLE_Z + 0.06:
            self.gate_open = True
        if self.gate_open:
            if not self._gate_unlocked_joint and self.gate_lock is not None:
                self.gate_lock.CreateJointEnabledAttr(False)
                self._gate_unlocked_joint = True
            self.milestones["gate_opened"] = True
            self.exit_gate.set_target(0.52, stiffness=1600.0, damping=40.0)
        py = body_pos(self.objects["yel_blk"])
        pb = body_pos(self.objects["blue_blk"])
        if py[0] < -0.245 and pb[1] > 0.475:
            self.milestones["alcove_parked"] = True
        pc = body_pos(self.objects["crate"])
        if pc[0] > 0.04:
            self.milestones["exited_bay"] = True
        if in_xy_box(pc, self.dst_xy, (0.095, 0.055)) and pc[2] < TABLE_Z + 0.075 and body_speed(self.objects["crate"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("gate_opened", "alcove_parked", "exited_bay")} | {"docked": done},
            {"gate_open": self.gate_open, "crate_pos": np.round(body_pos(self.objects["crate"]), 3).tolist()},
        )


# ---------------------------------------------------------------------------
# P19: Quad-Fault Smart Lab (Fuse + EM Chuck + Tare Scale Bowl + Pressure Vent Valve) (S+M, Lab)
# ---------------------------------------------------------------------------
class P19QuadFaultAnalyzer(MurphyTask):
    spec = TaskSpec(
        task_id="P19",
        name="四联故障保险丝电磁去皮分析仪",
        difficulty="pro",
        pillar="S",
        theme="lab",
        instruction="完成桌上实验室分析仪的全部排障校准并启动运行（主机大屏亮绿显示 COMPLETE）。",
        normal_type="parametric",
        max_calls=270,
        trap_count=4,
        summary="四联故障：① 插入掉落保险丝通电；② 关断电磁吸盘开关释放第二颗称重滚球；③ 空陶瓷碗放秤按 TARE 归零后装入两颗滚球达标；④ 旋转红色泄压阀 90° 并按启动键显示 COMPLETE。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_dev = material(s, "P19Dev", (0.24, 0.27, 0.32), metallic=0.5)
        m_slot = material(s, "P19Slot", (0.94, 0.78, 0.14))
        m_fuse = material(s, "P19Fuse", (0.96, 0.44, 0.08), friction=1.1)
        m_val = material(s, "P19Valve", (0.88, 0.16, 0.14), friction=1.2)
        m_bowl = material(s, "P19Bowl", (0.95, 0.94, 0.91), friction=1.1, roughness=0.22)
        m_ball = material(s, "P19Ball", (0.82, 0.84, 0.88), friction=0.18, metallic=0.9)

        # 1. FuseDock (-0.40, 0.56) + FuseModule (-0.42, 0.34)
        self.fuse_xy = (-0.40, 0.56)
        box(s, "/World/Task/FuseDock", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.008), (0.095, 0.095, 0.016), m_dev)
        box(s, "/World/Task/FuseRing", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.017), (0.068, 0.068, 0.003), m_slot, collision=False)
        fuse_pos = (-0.42, 0.34, TABLE_Z + 0.026) if self.is_trap else (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.044)
        self.objects["fuse"] = build_rigid_box(s, "/World/Task/FuseModule", fuse_pos, (0.048, 0.048, 0.046), 0.18, m_fuse)

        # 2. ElectromagneticChuck holding SilverBall2 at (-0.18, 0.32), switch at (-0.34, 0.20)? Put switch at (-0.28, 0.22)!
        self.objects["ball1"] = build_rigid_sphere(s, "/World/Task/SilverBall1", (+0.08, 0.26, TABLE_Z + 0.022), 0.021, 0.15, m_ball)
        box(s, "/World/Task/B1RingF", (+0.08, 0.232, TABLE_Z + 0.006), (0.06, 0.008, 0.012), m_dev)
        box(s, "/World/Task/B1RingB", (+0.08, 0.288, TABLE_Z + 0.006), (0.06, 0.008, 0.012), m_dev)
        self.objects["ball2"] = build_rigid_sphere(s, "/World/Task/SilverBall2", (-0.18, 0.34, TABLE_Z + 0.038), 0.021, 0.15, m_ball)
        self.chuck = ElectromagneticChuck(s, "/World/Task/EmChuck", (-0.18, 0.34), (-0.32, 0.22), self.objects["ball2"], base_z=TABLE_Z, powered=self.is_trap)
        self.objects["chuck_sw"] = self.chuck.switch.hinge.body

        # 3. TareSpringScale at (+0.02, 0.54) + CeramicBowl at (+0.24, 0.30)
        self.scale_xy = (+0.02, 0.54)
        self.scale = TareSpringScale(s, "/World/Task/TareScale", (+0.02, 0.54, TABLE_Z), tare_btn_xy=(+0.19, 0.44), plate_size=(0.16, 0.16), ok_range_kg=(0.24, 0.38), min_tare_kg=0.30 if self.is_trap else 0.0, max_kg=1.2, plate_tilt_deg=5.0)
        self.objects["tare_btn"] = self.scale.tare_btn.slider.body
        self.objects["bowl"] = build_rimmed_tray(s, "/World/Task/CeramicBowl", (+0.24, 0.30, TABLE_Z), (0.11, 0.11), 0.036, 0.009, 0.42, m_bowl)

        # 4. Rotary VentValve at (+0.36, 0.52) + StartBtn at (+0.40, 0.26)
        self.valve = HingedMechanism(s, "/World/Task/VentValve", None, (+0.36, 0.52, TABLE_Z + 0.052), "Z", (-110.0, 0.0), 0.14, damping=0.18, initial_deg=0.0 if self.is_trap else -95.0)
        box(s, "/World/Task/VentValve/Arm", (+0.048, 0.0, 0.0), (0.096, 0.026, 0.036), m_val)
        self.objects["valve"] = self.valve.body
        self.start_btn = SpringPushButton(s, "/World/Task/StartBtn", (+0.40, 0.26, TABLE_Z), radius=0.026)
        self.objects["start_btn"] = self.start_btn.slider.body

        self.panel = DisplayPanel(
            s, "/World/Task/LabPanel", (+0.36, 0.62, TABLE_Z + 0.14), 0.22, 0.10,
            states={"OFF": render_status_banner("NO PWR", (28, 30, 36)), "CHUCK": render_status_banner("CHUCK ON", (195, 55, 25)), "TARE": render_status_banner("CAL WT", (195, 110, 18)), "VALVE": render_status_banner("VALVE", (195, 110, 18)), "READY": render_status_banner("READY", (24, 112, 205)), "COMPLETE": render_status_banner("COMPLETE", (20, 172, 58))},
            initial="OFF" if self.is_trap else "READY",
        )
        self.completed = False
        self._last = ""
        self.milestone_weights = [("fuse_ok", 0.25), ("chuck_off", 0.50), ("tare_ok", 0.75), ("completed", 1.00)]

    def on_step(self, dt: float):
        pf = body_pos(self.objects["fuse"])
        fuse_ok = in_xy_box(pf, self.fuse_xy, (0.055, 0.055)) and pf[2] < TABLE_Z + 0.09
        chuck_off = not self.chuck.update()
        valve_ok = -self.valve.angle_deg() >= 65.0
        hands_off = self.arms_clear_of_box(self.scale_xy, (0.14, 0.14), TABLE_Z + 0.24)
        _, in_ok, tared = self.scale.update(allow_tare=hands_off)
        pbw = body_pos(self.objects["bowl"])
        b1, b2 = body_pos(self.objects["ball1"]), body_pos(self.objects["ball2"])
        balls_in = (
            math.hypot(b1[0] - pbw[0], b1[1] - pbw[1]) < 0.065 and b1[2] > TABLE_Z + 0.06
            and math.hypot(b2[0] - pbw[0], b2[1] - pbw[1]) < 0.065 and b2[2] > TABLE_Z + 0.06
        )
        tare_ok = (in_ok and (tared or not self.is_trap) and balls_in and hands_off) or (not self.is_trap)
        if fuse_ok:
            self.milestones["fuse_ok"] = True
        if chuck_off:
            self.milestones["chuck_off"] = True
        if tare_ok:
            self.milestones["tare_ok"] = True
        if not self.completed:
            if fuse_ok and chuck_off and tare_ok and valve_ok and self.start_btn.is_pressed(0.008):
                self.completed = True
                self.panel.set_state("COMPLETE")
                self._last = "COMPLETE"
            else:
                st = "OFF" if not fuse_ok else ("CHUCK" if not chuck_off else ("TARE" if not tare_ok else ("VALVE" if not valve_ok else "READY")))
                if st != self._last:
                    self.panel.set_state(st)
                    self._last = st

    def evaluate(self) -> dict[str, Any]:
        return self._finalize_eval(
            self.completed,
            {k: self.milestones.get(k, False) for k in ("fuse_ok", "chuck_off", "tare_ok")} | {"completed": self.completed},
            {"net_kg": round(self.scale.net_kg, 3), "chuck_off": not self.chuck.powered, "completed": self.completed},
        )


# ---------------------------------------------------------------------------
# P20: Quad-Stage Smart Kitchen (3D Steel->Ceramic Swap + Push-to-Open Fuse + Microwave + Bound Tunnel Conveyor) (S+M, Kitchen)
# ---------------------------------------------------------------------------
class P20SmartBakeryLine(MurphyTask):
    spec = TaskSpec(
        task_id="P20",
        name="智慧厨房暗屉复电换盘加热与通道出餐",
        difficulty="pro",
        pillar="S",
        theme="kitchen",
        instruction="桌上有不锈钢盘和白色陶瓷盘，请将可颂放在盘子里放进微波炉加热至屏显 HEATED，再经右侧封闭传送通道送达出餐框。",
        normal_type="parametric",
        max_calls=270,
        trap_count=4,
        summary="微波炉缺少供电保险丝（藏在左侧无拉手按压反弹锁暗屉内）→ 可颂须从不锈钢盘换至白色陶瓷盘防金属报错 → 微波加热至 HEATED → 清走光幕面粉盒并经封闭透明隧道传送带送达出餐框。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_mw = material(s, "P20MW", (0.22, 0.24, 0.28), metallic=0.55)
        m_door = material(s, "P20Door", (0.14, 0.16, 0.20), opacity=0.45)
        m_steel = material(s, "P20Steel", (0.76, 0.78, 0.82), friction=0.8, metallic=0.9)
        m_cer = material(s, "P20Ceramic", (0.96, 0.95, 0.92), friction=0.95, roughness=0.22)
        m_cro = material(s, "P20Croissant", (0.86, 0.62, 0.24), friction=1.0)
        m_fuse = material(s, "P20Fuse", (0.96, 0.44, 0.08), friction=1.1)
        m_slot = material(s, "P20Slot", (0.94, 0.78, 0.14))
        m_belt = material(s, "P20Belt", (0.20, 0.22, 0.26))
        m_gl = material(s, "P20Gl", (0.76, 0.90, 0.96), opacity=0.30)
        m_blk = material(s, "P20Flour", (0.82, 0.66, 0.42), friction=0.95)

        # 1. Far-left PushToOpenLatch box (-0.49, 0.64) (popped drawer front y=0.41 -> 100% clear of MWDoor close!) -> FuseDock (-0.52, 0.26)!
        self.latch = PushToOpenLatch(s, "/World/Task/FuseCab", (-0.49, 0.64), base_z=TABLE_Z, size=(0.18, 0.18, 0.12), pop_dist=0.14, max_pull=0.17, latched=self.is_trap)
        self.objects["drawer"] = self.latch.drawer.body
        self.fuse_xy = (-0.52, 0.26)
        box(s, "/World/Task/FuseDock", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.008), (0.095, 0.095, 0.016), m_mw)
        box(s, "/World/Task/FuseRing", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.017), (0.068, 0.068, 0.003), m_slot, collision=False)
        fuse_pos = (-0.49, 0.60, TABLE_Z + 0.048) if self.is_trap else (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.044)
        self.objects["fuse"] = build_rigid_box(s, "/World/Task/FuseModule", fuse_pos, (0.048, 0.048, 0.046), 0.18, m_fuse)

        # 2. Left-center Microwave at EXACT P10-proven (-0.22, 0.56) coordinates (widened +1.6 cm right for clean extraction!)
        mx, my = -0.22, 0.56
        box(s, "/World/Task/MWBack", (mx + 0.008, my + 0.11, TABLE_Z + 0.105), (0.30, 0.016, 0.21), m_mw)
        box(s, "/World/Task/MWTop", (mx + 0.008, my, TABLE_Z + 0.21), (0.30, 0.24, 0.016), m_mw)
        box(s, "/World/Task/MWLeft", (mx - 0.132, my, TABLE_Z + 0.105), (0.016, 0.24, 0.21), m_mw)
        box(s, "/World/Task/MWRight", (mx + 0.148, my, TABLE_Z + 0.105), (0.016, 0.24, 0.21), m_mw)
        cabinet_light(s, "/World/Task/MWLight", (mx, my, TABLE_Z + 0.195), width=0.20, height=0.14, intensity=2200.0)
        self.door = HingedMechanism(s, "/World/Task/MWDoor", None, (mx - 0.122, my - 0.132, TABLE_Z + 0.10), "Z", (-95.0, 0.0), 0.28, damping=0.45)
        box(s, "/World/Task/MWDoor/Panel", (+0.132, 0, 0), (0.260, 0.014, 0.176), m_door)
        box(s, "/World/Task/MWDoor/Handle", (+0.23, -0.024, 0), (0.024, 0.032, 0.07), m_steel)
        self.objects["door"] = self.door.body
        self.mw_btn = SpringPushButton(s, "/World/Task/MWStartBtn", (mx + 0.215, my - 0.10, TABLE_Z))
        self.objects["mw_btn"] = self.mw_btn.slider.body
        self.mw_panel = DisplayPanel(s, "/World/Task/MWPanel", (mx, my - 0.08, TABLE_Z + 0.285), 0.24, 0.09)

        # Realistic 3D stainless & ceramic plates at EXACT P10-proven positions!
        self.objects["steel_tray"] = build_rimmed_tray(s, "/World/Task/SteelTray", (-0.34, 0.26, TABLE_Z), (0.12, 0.12), 0.024, 0.008, 0.28, m_steel)
        self.objects["ceramic_plate"] = build_rimmed_tray(s, "/World/Task/CeramicPlate", (-0.14, 0.26, TABLE_Z), (0.12, 0.12), 0.018, 0.008, 0.30, m_cer)
        food_xy = (-0.34, 0.26) if self.is_trap else (-0.14, 0.26)
        self.objects["croissant"] = build_rigid_cylinder(s, "/World/Task/Croissant", (food_xy[0], food_xy[1], TABLE_Z + 0.036), 0.028, 0.046, 0.18, m_cro)

        # 3. Right enclosed-tunnel BoundConveyor (+0.22 -> +0.50, y = 0.46) + LightCurtain
        box(s, "/World/Task/BeltBed", (+0.36, 0.46, TABLE_Z + 0.010), (0.44, 0.16, 0.020), m_belt)
        box(s, "/World/Task/ServeTunRoof", (+0.54, 0.46, TABLE_Z + 0.145), (0.16, 0.20, 0.012), m_gl)
        box(s, "/World/Task/ServeTunBack", (+0.54, 0.555, TABLE_Z + 0.075), (0.16, 0.012, 0.140), m_gl)
        box(s, "/World/Task/ServeTunFront", (+0.54, 0.365, TABLE_Z + 0.075), (0.16, 0.012, 0.140), m_gl)
        box(s, "/World/Task/ServeTunRight", (+0.615, 0.46, TABLE_Z + 0.075), (0.012, 0.20, 0.140), m_gl)
        self.serve_conv = BoundConveyor(s, "/World/Task/ServeCarrier", (+0.22, 0.46, TABLE_Z + 0.029), travel_x=0.28, pad_size=(0.14, 0.14, 0.012), speed_mps=0.20)
        box(s, "/World/Task/ServeCarrier_Sled/RearLip", (-0.064, 0.0, 0.016), (0.010, 0.13, 0.020), m_cer)
        self.carrier = self.serve_conv.sled
        self.objects["carrier"] = self.carrier.body

        blk_xy = (+0.34, 0.46) if self.is_trap else (+0.48, 0.22)
        blk_z = TABLE_Z + 0.062 if self.is_trap else TABLE_Z + 0.042
        self.objects["flour_box"] = build_rigid_box(s, "/World/Task/FlourBox", (blk_xy[0], blk_xy[1], blk_z), (0.056, 0.056, 0.082), 0.22, m_blk)
        self.curtain = OpticalLightCurtain(s, "/World/Task/ServeCurtain", (+0.34, 0.33, TABLE_Z + 0.08), (+0.34, 0.59, TABLE_Z + 0.08), [self.objects["flour_box"]])
        self.serve_btn = SpringPushButton(s, "/World/Task/ServeBtn", (+0.26, 0.26, TABLE_Z))
        self.objects["serve_btn"] = self.serve_btn.slider.body
        _pad(s, "/World/Task/ServeZone", (+0.50, 0.46), (0.16, 0.18), (0.94, 0.78, 0.12), collision=False)

        self.mw_xy = (mx, my)
        self.heated = False
        self.serve_running = False
        self.served = False
        self.last_banner = ""
        self._set_banner("OFF" if self.is_trap else "READY", (40, 44, 52) if self.is_trap else (18, 120, 175))
        self.milestone_weights = [("fuse_ok", 0.25), ("ceramic_ok", 0.50), ("heated", 0.75), ("served", 1.00)]

    def _set_banner(self, text: str, bg: tuple[int, int, int]):
        if text == self.last_banner:
            return
        self.last_banner = text
        self.mw_panel.set_dynamic_image(text.replace(":", "_"), render_status_banner(text, bg))

    def on_step(self, dt: float):
        self.latch.update(dt)
        pf = body_pos(self.objects["fuse"])
        pwr = in_xy_box(pf, self.fuse_xy, (0.055, 0.055)) and pf[2] < TABLE_Z + 0.09
        if pwr:
            self.milestones["fuse_ok"] = True
        pb = body_pos(self.objects["croissant"])
        pc = body_pos(self.objects["ceramic_plate"])
        ps = body_pos(self.objects["steel_tray"])
        on_ceramic = math.hypot(pb[0] - pc[0], pb[1] - pc[1]) < 0.075
        if on_ceramic:
            self.milestones["ceramic_ok"] = True
        in_mw = in_xy_box(pb, self.mw_xy, (0.11, 0.09))
        metal_in = in_xy_box(ps, self.mw_xy, (0.12, 0.10))
        door_closed = abs(self.door.angle_deg()) < 15.0

        if not self.heated:
            if not pwr:
                self._set_banner("OFF", (36, 40, 48))
            elif self.mw_btn.is_pressed():
                if metal_in:
                    self._set_banner("ERR:METAL", (195, 26, 26))
                elif in_mw and door_closed and on_ceramic:
                    self.heated = True
                    self.milestones["heated"] = True
                    self._set_banner("HEATED", (18, 150, 58))
                else:
                    self._set_banner("READY", (18, 120, 175))
            else:
                self._set_banner("READY", (18, 120, 175))

        blocked = self.curtain.update()
        on_car = math.hypot(pb[0] - body_pos(self.objects["carrier"])[0], pb[1] - 0.46) < 0.09
        if self.heated and not blocked and on_car and self.serve_btn.is_pressed():
            self.serve_running = True
        self.serve_conv.step(dt, self.serve_running and not blocked)
        if self.heated and self.carrier.displacement() >= 0.20 and pb[0] >= 0.42 and abs(pb[1] - 0.46) < 0.11 and body_speed(self.objects["croissant"]) < 0.03:
            self.hold_timer_s += dt
            if self.hold_timer_s >= 0.6:
                self.served = True
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        return self._finalize_eval(
            self.served,
            {k: self.milestones.get(k, False) for k in ("fuse_ok", "ceramic_ok", "heated")} | {"served": self.served},
            {"heated": self.heated, "served": self.served, "carrier_x": round(self.carrier.displacement(), 3)},
        )


class P21FullWrenchFactoryLine(_WrenchValveBase):
    use_chuck = True
    use_conveyor = True
    use_fuse_drawer = True
    spec = TaskSpec(
        task_id="P21",
        name="暗屉复电断吸盘扳手开阀与隧道发货",
        difficulty="pro",
        pillar="M",
        theme="workshop",
        instruction="打开锁定储物盒取出里面的金色样本块，经右侧封闭传送通道送达黄色收货区。",
        normal_type="parametric",
        max_calls=265,
        trap_count=4,
        summary="四重联锁：①按压左侧无拉手暗屉弹开取出保险丝插入供电槽为传送带复电；②关闭电磁吸盘释放大号开口扳手；③大扳手旋开高阻尼旋阀取金块放上传送滑座；④清走光幕纸盒并按启动键送入封闭隧道。",
    )


class P22FullVJigAssembly(_VJigBase):
    brick1_latch = True
    brick2_rotary = True
    target_chuck = True
    spec = TaskSpec(
        task_id="P22",
        name="双锁暗屉取砖断吸盘量块与滚筒稳放",
        difficulty="pro",
        pillar="D",
        theme="workshop",
        instruction="把桌上的红色量块平稳放到中央灰色圆柱体顶部的红色标记位上，双臂松手撤离后保持稳定停留至少 1.5 秒。",
        normal_type="latent",
        max_calls=265,
        trap_count=4,
        summary="四重联锁：①按压左侧无拉手暗屉取第一块重砖；②旋转右侧 90° 旋锁抽屉把手取出第二块重砖；③关闭前右电磁吸盘开关释放红色量块；④双砖夹楔光滑圆筒并将量块稳放其上撤臂保持 1.5 秒。",
    )


class P23FullSMazeVaultLine(_SMazeBase):
    use_dovetail = True
    use_exit_gate = True
    use_weight_latch = True
    spec = TaskSpec(
        task_id="P23",
        name="双暗盒取磁取重升闸与S型迷宫导航",
        difficulty="pro",
        pillar="T",
        theme="lab",
        instruction="把封闭透明迷宫里面的银色方块取出来，放到右侧的绿色托盘里。",
        normal_type="parametric",
        max_calls=265,
        trap_count=4,
        summary="四重联锁：①水平滑开左侧燕尾盒取强磁块；②向内按压弹开右侧无拉手暗屉取得 1.25 kg 重铁块；③重铁块压上橙色踏板升起迷宫出口闸门；④持磁块隔顶盖沿 S 型迷宫牵引银色方块出闸入盘。",
    )


class P24FullBridgeIceLine(_YieldingBridgeBase):
    use_chuck = True
    use_ice_stopper = True
    use_stopper_latch = True
    spec = TaskSpec(
        task_id="P24",
        name="燕尾盒取止挡断吸盘双跨接力与冰台稳停",
        difficulty="pro",
        pillar="D",
        theme="warehouse",
        instruction="把左侧高台上的黄色重型货箱沿着轨道移到右侧高台的绿色目标区域内，松手后稳定停留至少 1.5 秒。",
        normal_type="latent",
        max_calls=270,
        trap_count=4,
        summary="四重联锁：①关断电磁吸盘释放右跨钢桥板；②拆右补左再复右克服双隐蔽塌陷活板；③水平滑开前右燕尾滑槽木盒取出橡胶止挡块；④在微倾极滑右高台末端布设止挡块后推箱稳停 1.5 秒。",
    )


class P25FullElevatingDockLine(_ElevatingBeamBase):
    use_fuse_brake = True
    use_fuse_dovetail = True
    use_dock_gate = True
    spec = TaskSpec(
        task_id="P25",
        name="燕尾松刹压重升闸与升降货台过梁",
        difficulty="pro",
        pillar="K",
        theme="warehouse",
        instruction="将轨道上的蓝色升降货台连同货物沿滑轨移至右侧绿色装卸台处停靠，松手后货台台面须与右侧装卸台保持平齐（约 10 cm 高）并稳定停留。",
        normal_type="parametric",
        max_calls=270,
        trap_count=4,
        summary="四重联锁：①水平滑开左侧燕尾盒取橙色供电模块；②插入供电槽松开滑车制动；③选重铁块（跳过轻泡沫块）压上右前橙色踏板升起右侧入坞闸门；④压降货台钻过中央限高红梁，滑至右端并抬回 10 cm 齐平停靠。",
    )


PRO_TASKS: dict[str, type[MurphyTask]] = {
    "P01": P01MultiGateTipMaze,
    "P02": P02ElevatedBridgeClearance,
    "P03": P03DualSeesawRampRelay,
    "P04": P04SlipperySoapSpringVault,
    "P05": P05FourStageInterlockVault,
    "P06": P06DualSafetyCabinetLatch,
    "P07": P07MagnetRodTunnelCombo,
    "P08": P08DomeSweepAndRodSwitch,
    "P09": P09FourFaultLabChamber,
    "P10": P10SmartKitchenFullChain,
    "P11": P11FarHookDoubleGateBottle,
    "P12": P12RotateAndShelveHardDrive,
    "P13": P13DriftDrawerPropBimanual,
    "P14": P14CantileverSwapAndBalls,
    "P15": P15JarKeyLinkedVault,
    "P16": P16TwistJarSlideTrackCabinet,
    "P17": P17MagnetScaleCoupleBtn,
    "P18": P18DomeSweepGatePush,
    "P19": P19QuadFaultAnalyzer,
    "P20": P20SmartBakeryLine,
    "P21": P21FullWrenchFactoryLine,
    "P22": P22FullVJigAssembly,
    "P23": P23FullSMazeVaultLine,
    "P24": P24FullBridgeIceLine,
    "P25": P25FullElevatingDockLine,
}
