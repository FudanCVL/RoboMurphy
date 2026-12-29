"""Medium Tier Tasks (M01-M25): 25 two-trap chained physical manipulation tasks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pxr import UsdGeom, UsdPhysics, UsdShade

from robomurphy.sim.mechanics import (
    BoundConveyor,
    ElectromagneticChuck,
    HingedMechanism,
    MagneticEngine,
    OpticalLightCurtain,
    PushToOpenLatch,
    RockerSwitch,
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
    render_status_banner,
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
# M01: Height-Limited Sliding Tray (K3, Kitchen — Original Task 1 Upgraded)
# ---------------------------------------------------------------------------
class M01HeightLimitedSlidingTray(MurphyTask):
    spec = TaskSpec(
        task_id="M01",
        name="限高滑盘取物",
        difficulty="medium",
        pillar="K",
        theme="kitchen",
        instruction="把深处架子后面的红色罐头拿到面前的绿色杯垫上。",
        normal_type="parametric",
        max_calls=145,
        trap_count=2,
        summary="超距目标 → 高水瓶卡在滑盘凹槽座内撞上横梁彻底顶死滑盘 → 拉至中段先竖直取出高水瓶再拉满取罐。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_tray = material(s, "M01Tray", (0.14, 0.15, 0.17), friction=0.95, roughness=0.45)
        m_handle = material(s, "M01Handle", (0.95, 0.78, 0.10), friction=1.2)
        m_beam = material(s, "M01Beam", (0.62, 0.48, 0.34), friction=0.6)
        m_bottle = material(s, "M01Bottle", (0.76, 0.80, 0.86), friction=0.95, metallic=0.75)
        m_can = material(s, "M01Can", (0.88, 0.16, 0.14), friction=1.0)

        # Sliding tray along -Y; initially jammed tightly at -0.025 m by TallBottle seated inside its 6.5 cm cup-holder cradle hitting OverheadBeam!
        # Moving only 2.5 cm gives crisp jam feedback while keeping RedCan completely sealed inside the rear canopy!
        self.tray_unlocked = not self.is_trap
        self.tray = SlidingMechanism(
            s, "/World/Task/SlidingTray", None, (0.0, 0.58, TABLE_Z + 0.012),
            axis="Y", limits=(-0.38, 0.0) if self.tray_unlocked else (-0.025, 0.0), mass=0.9, damping=7.0
        )
        box(s, "/World/Task/SlidingTray/Deck", (0.0, 0.0, 0.0), (0.22, 0.48, 0.018), m_tray)
        # Tall 5.5 cm rear & side containment rails on tray back end so RedCan rides cleanly forward with the tray (never hops over or slips off!)
        box(s, "/World/Task/SlidingTray/BackRail", (0.0, +0.232, 0.036), (0.22, 0.014, 0.055), m_tray)
        box(s, "/World/Task/SlidingTray/SideRailL", (-0.103, +0.16, 0.036), (0.014, 0.14, 0.055), m_tray)
        box(s, "/World/Task/SlidingTray/SideRailR", (+0.103, +0.16, 0.036), (0.014, 0.14, 0.055), m_tray)
        # 6.5 cm tall 4-walled recessed cup-holder collar around TallBottle (local y=-0.04 -> world y=0.54, right behind OverheadBeam at y=0.47!)
        if self.is_trap:
            m_cradle = material(s, "M01Cradle", (0.14, 0.15, 0.17), friction=0.12, dynamic_friction=0.10, roughness=0.45)
            ch = 0.065
            cz = 0.009 + ch / 2.0
            cy_l = -0.04
            box(s, "/World/Task/SlidingTray/CradleL", (-0.046, cy_l, cz), (0.010, 0.100, ch), m_cradle)
            box(s, "/World/Task/SlidingTray/CradleR", (+0.046, cy_l, cz), (0.010, 0.100, ch), m_cradle)
            box(s, "/World/Task/SlidingTray/CradleF", (0.0, cy_l - 0.046, cz), (0.082, 0.010, ch), m_cradle)
            box(s, "/World/Task/SlidingTray/CradleB", (0.0, cy_l + 0.046, cz), (0.082, 0.010, ch), m_cradle)
        # Front yellow pull knob at y = 0.58 - 0.262 = 0.318 (4.2 cm wide so down-facing parallel jaws grip cleanly!)
        box(s, "/World/Task/SlidingTray/Handle", (0.0, -0.262, 0.024), (0.042, 0.042, 0.044), m_handle)
        self.objects["tray"] = self.tray.body

        # Overhead kitchen shelf beam at y=0.47 (clearance 15.5 cm in Trap, 29 cm in Normal)
        beam_h = 0.155 if self.is_trap else 0.29
        box(s, "/World/Task/OverheadBeam", (0.0, 0.47, TABLE_Z + beam_h + 0.03), (0.56, 0.044, 0.06), m_beam)
        box(s, "/World/Task/BeamPostL", (-0.26, 0.47, TABLE_Z + (beam_h + 0.06) / 2), (0.04, 0.044, beam_h + 0.06), m_beam)
        box(s, "/World/Task/BeamPostR", (+0.26, 0.47, TABLE_Z + (beam_h + 0.06) / 2), (0.04, 0.044, beam_h + 0.06), m_beam)
        # Enclosed transparent rear hood over y in [0.64, 0.84] sealing RedCan from direct arm reach until TallBottle is removed and tray is pulled all the way out!
        # Leaves open 14.8 cm skylight gap (y in [0.492, 0.640]) directly above TallBottle (y=0.54) so lifting TallBottle straight up is completely unobstructed!
        if self.is_trap:
            m_hood = material(s, "M01RearHood", (0.76, 0.90, 0.96), opacity=0.30, friction=0.3)
            box(s, "/World/Task/CanopyTop", (0.0, 0.74, TABLE_Z + beam_h + 0.008), (0.48, 0.21, 0.016), m_hood)
            box(s, "/World/Task/CanopyBack", (0.0, 0.84, TABLE_Z + beam_h / 2), (0.48, 0.016, beam_h), m_hood)
            box(s, "/World/Task/CanopyLeft", (-0.232, 0.74, TABLE_Z + beam_h / 2), (0.016, 0.21, beam_h), m_hood)
            box(s, "/World/Task/CanopyRight", (+0.232, 0.74, TABLE_Z + beam_h / 2), (0.016, 0.21, beam_h), m_hood)

        # Tall upright thermos bottle seated inside the cradle at y=0.54 (0.21 m tall -> jams rigidly against 0.155 m beam!)
        bottle_h = 0.21 if self.is_trap else 0.11
        bottle = build_rigid_cylinder(
            s, "/World/Task/TallBottle", (0.0, 0.54, TABLE_Z + 0.022 + bottle_h / 2), 0.028, bottle_h, 0.28, m_bottle, com=(0, 0, -bottle_h * 0.25)
        )
        if self.is_trap:
            box(s, "/World/Task/TallBottle/CapKnob", (0.0, 0.0, bottle_h / 2 + 0.015), (0.034, 0.034, 0.032), m_handle)
        self.objects["bottle"] = bottle
        # Red target can deep inside the rear canopy at y=0.76 -> 100% unreachable until bottle is removed & tray pulled full!
        # Heavy-bottomed soup can (r=3.0 cm, h=8.0 cm, low CoM) rides upright smoothly on the tray without tipping!
        self.objects["can"] = build_rigid_cylinder(
            s, "/World/Task/RedCan", (0.0, 0.76, TABLE_Z + 0.022 + 0.040), 0.030, 0.080, 0.32, m_can, com=(0, 0, -0.022)
        )
        self.dst_xy = (+0.32, 0.26)
        _pad(s, "/World/Task/GreenCoaster", self.dst_xy, (0.16, 0.16), (0.16, 0.72, 0.28))
        self.milestone_weights = [("tray_pulled_mid", 0.25), ("bottle_cleared", 0.50), ("tray_pulled_full", 0.75), ("placed", 1.00)]

    def on_step(self, dt: float):
        td = -self.tray.displacement()
        pb = body_pos(self.objects["bottle"])
        pc = body_pos(self.objects["can"])
        cradle_y = body_pos(self.objects["tray"])[1] - 0.04
        bottle_out = abs(pb[0]) > 0.11 or abs(pb[1] - cradle_y) > 0.09 or pb[2] > TABLE_Z + 0.18
        if self.is_trap and bottle_out and not self.tray_unlocked:
            self.tray_unlocked = True
            self.tray.set_limits(-0.38, 0.0)
        if td >= 0.018:
            self.milestones["tray_pulled_mid"] = True
        if bottle_out:
            self.milestones["bottle_cleared"] = True
        if td >= 0.26 or pc[1] <= 0.52:
            self.milestones["tray_pulled_full"] = True
        if in_xy_box(pc, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["can"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {
                "tray_pulled_mid": self.milestones.get("tray_pulled_mid", False),
                "bottle_cleared": self.milestones.get("bottle_cleared", False),
                "tray_pulled_full": self.milestones.get("tray_pulled_full", False),
                "placed": done,
            },
            {"tray_pull_m": round(-self.tray.displacement(), 4), "can_pos": np.round(body_pos(self.objects["can"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# M02: Partitioned Window Clearance & Handover (K4, Warehouse)
# ---------------------------------------------------------------------------
class M02PartitionWindowClearance(MurphyTask):
    spec = TaskSpec(
        task_id="M02",
        name="高隔板窄窗越槛清障",
        difficulty="medium",
        pillar="K",
        theme="warehouse",
        instruction="把左侧分拣区里的蓝色零件盒放到右侧的黄色发货框里。",
        normal_type="parametric",
        max_calls=145,
        trap_count=2,
        summary="半高透明桌面隔板刚好超过机械臂上方递越高度 → 左侧水平顶推堵窗箱被右侧门槛卡死 → 右臂先竖提清窗再经底部窄窗送过。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "M02Glass", (0.76, 0.90, 0.96), opacity=0.32, friction=0.3)
        m_lip = material(s, "M02Lip", (0.28, 0.30, 0.34), metallic=0.6)
        m_blue = material(s, "M02BluePart", (0.14, 0.44, 0.90), friction=1.0)
        m_white = material(s, "M02BlockerBox", (0.92, 0.90, 0.86), friction=0.8)
        m_yel = material(s, "M02Bin", (0.94, 0.78, 0.12), friction=0.9)

        # Realistic open-top partition at x=0 (top z = TABLE_Z + 0.96 m — strictly above Franka wrist-UP reach ~TABLE_Z+0.87 m!)
        # Only pass-through window is y in [0.28, 0.46], z in [TABLE_Z, TABLE_Z+0.15].
        box(s, "/World/Task/DivTop", (0.0, 0.37, TABLE_Z + 0.15 + 0.405), (0.018, 0.98, 0.81), m_gl)
        box(s, "/World/Task/DivTopRail", (0.0, 0.37, TABLE_Z + 0.965), (0.024, 0.98, 0.014), m_lip)
        box(s, "/World/Task/DivBack", (0.0, 0.66, TABLE_Z + 0.075), (0.018, 0.40, 0.15), m_gl)
        box(s, "/World/Task/DivFront", (0.0, 0.08, TABLE_Z + 0.075), (0.018, 0.40, 0.15), m_gl)

        # Raised 3.5 cm retention lip on RIGHT side of window stopping left-to-right pushing of blocker!
        box(s, "/World/Task/RightLip", (+0.155, 0.37, TABLE_Z + 0.018), (0.018, 0.18, 0.036), m_lip)

        blk_pos = (+0.085, 0.37, TABLE_Z + 0.052) if self.is_trap else (+0.34, 0.56, TABLE_Z + 0.052)
        self.objects["blocker"] = build_rigid_box(
            s, "/World/Task/WhiteBlocker", blk_pos, (0.11, 0.12, 0.104), 0.35, m_white
        )
        self.objects["target"] = build_rigid_box(
            s, "/World/Task/BluePart", (-0.30, 0.37, TABLE_Z + 0.032), (0.064, 0.064, 0.060), 0.25, m_blue
        )
        self.dst_xy = (+0.36, 0.34)
        self.objects["bin"] = build_rimmed_tray(
            s, "/World/Task/YellowBin", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.20, 0.20), 0.025, 0.012, 1.0, m_yel, static=True
        )
        self.milestone_weights = [("window_cleared", 0.40), ("passed_window", 0.72), ("placed", 1.00)]

    def on_step(self, dt: float):
        pb = body_pos(self.objects["blocker"])
        pt = body_pos(self.objects["target"])
        if math.hypot(pb[0] - 0.085, pb[1] - 0.37) > 0.16:
            self.milestones["window_cleared"] = True
        if pt[0] > 0.06 and 0.24 <= pt[1] <= 0.50 and pt[2] < TABLE_Z + 0.16:
            self.milestones["passed_window"] = True
        if in_xy_box(pt, self.dst_xy, (0.095, 0.095)) and body_speed(self.objects["target"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"window_cleared": self.milestones.get("window_cleared", False), "passed_window": self.milestones.get("passed_window", False), "placed": done},
            {"blocker_pos": np.round(body_pos(self.objects["blocker"]), 4).tolist(), "target_pos": np.round(body_pos(self.objects["target"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# M03: Unstable Seesaw Platform Counterbalance (D3, Lab)
# ---------------------------------------------------------------------------
class M03SeesawCounterbalance(MurphyTask):
    spec = TaskSpec(
        task_id="M03",
        name="隐蔽跷跷板实验台配重稳放",
        difficulty="medium",
        pillar="D",
        theme="lab",
        instruction="把桌前的蓝色标本块放到灰色台板右侧红色目标框内，并用合适的配重重物维持台板平衡，双臂松手撤离后保持台面水平稳定至少 3 秒。",
        normal_type="latent",
        max_calls=145,
        trap_count=2,
        summary="放右侧触发隐蔽支点翘翻 → 左侧放轻质大泡沫砖仍翻倒 → 改用铸铁校准砝码配平且松手撤臂稳停 3 秒。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_plat = material(s, "M03Plat", (0.64, 0.67, 0.71), friction=0.35, metallic=0.5)
        m_base = material(s, "M03Base", (0.24, 0.26, 0.30), metallic=0.4)
        m_blue = material(s, "M03BlueBlock", (0.14, 0.42, 0.88), friction=0.85)
        m_foam = material(s, "M03Foam", (0.90, 0.90, 0.92), friction=0.85)
        m_iron = material(s, "M03IronWeight", (0.18, 0.20, 0.22), friction=0.95, metallic=0.8)

        # Low concealed base skirt under seesaw fulcrum
        box(s, "/World/Task/FulcrumBase", (0.0, 0.44, TABLE_Z + 0.025), (0.08, 0.14, 0.050), m_base)
        limits = (-18.0, 18.0) if self.is_trap else (-0.2, 0.2)
        self.seesaw = HingedMechanism(
            s, "/World/Task/SeesawDeck", None, (0.0, 0.44, TABLE_Z + 0.068),
            axis="Y", limits_deg=limits, mass=0.6, stiffness=0.0 if self.is_trap else 500.0, damping=0.12, max_force=20.0
        )
        box(s, "/World/Task/SeesawDeck/Top", (0.0, 0.0, 0.008), (0.42, 0.16, 0.016), m_plat)
        # Visual target patch on right, counterweight patch on left
        box(s, "/World/Task/SeesawDeck/RightMark", (+0.14, 0.0, 0.017), (0.11, 0.12, 0.002), material(s, "M03Red", (0.86, 0.20, 0.18)), collision=False)
        box(s, "/World/Task/SeesawDeck/LeftMark", (-0.14, 0.0, 0.017), (0.11, 0.12, 0.002), material(s, "M03Wht", (0.92, 0.92, 0.94)), collision=False)
        self.objects["seesaw"] = self.seesaw.body

        self.objects["target"] = build_rigid_box(s, "/World/Task/BlueSpecimen", (+0.26, 0.24, TABLE_Z + 0.032), (0.060, 0.060, 0.060), 1.0, m_blue)
        self.objects["foam_decoy"] = build_rigid_box(s, "/World/Task/FoamDecoy", (-0.16, 0.24, TABLE_Z + 0.035), (0.075, 0.075, 0.068), 0.10, m_foam)
        self.objects["iron_weight"] = build_rigid_box(s, "/World/Task/IronWeight", (-0.34, 0.24, TABLE_Z + 0.032), (0.058, 0.058, 0.060), 1.0, m_iron)
        self.milestone_weights = [("tipped_once", 0.25), ("counterweight_placed", 0.55), ("balanced", 0.80), ("held_3s", 1.00)]

    def on_step(self, dt: float):
        ang = abs(self.seesaw.angle_deg())
        pt = body_pos(self.objects["target"])
        pw = body_pos(self.objects["iron_weight"])
        if ang > 10.0:
            self.milestones["tipped_once"] = True
            if not self.trap_events:
                self.trap_events.append({"trap": "seesaw_tipped", "t": self.world.time_s})
        cw_on_left = in_xy_box(pw, (-0.14, 0.44), (0.09, 0.09)) and pw[2] > TABLE_Z + 0.065
        t_on_right = in_xy_box(pt, (+0.14, 0.44), (0.09, 0.09)) and pt[2] > TABLE_Z + 0.065
        # Strictly require BOTH robot arms clear of the seesaw deck so propping it with an arm NEVER counts!
        hands_off = self.arms_clear_of_box((0.0, 0.44), (0.30, 0.16), TABLE_Z + 0.24)
        if cw_on_left:
            self.milestones["counterweight_placed"] = True
        if t_on_right and (cw_on_left or not self.is_trap) and hands_off and ang < 6.0 and body_speed(self.objects["target"]) < 0.03:
            self.milestones["balanced"] = True
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 3.0
        return self._finalize_eval(
            done,
            {
                "tipped_once": self.milestones.get("tipped_once", False),
                "counterweight_placed": self.milestones.get("counterweight_placed", False),
                "balanced": self.milestones.get("balanced", False),
                "held_3s": done,
            },
            {"tilt_deg": round(self.seesaw.angle_deg(), 2), "hold_s": round(self.hold_timer_s, 2)},
        )


# ---------------------------------------------------------------------------
# M04: Spring-Loaded Cabinet Door Propping (D4, Office — Original Task 4 Bimanual Upgrade)
# ---------------------------------------------------------------------------
class M04SpringDoorCabinet(MurphyTask):
    spec = TaskSpec(
        task_id="M04",
        name="自动回弹弹簧门存物",
        difficulty="medium",
        pillar="D",
        theme="office",
        instruction="把桌上带双耳把手的宽资料托盘平稳放进办公桌储物柜内部。",
        normal_type="latent",
        max_calls=160,
        trap_count=2,
        summary="弹簧柜门松手即弹闭 → 轻质空纸盒挡门被推飞 → 左臂拉稳门+右臂放重铸铁哑铃顶门，再双臂端盘入柜。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_cab = material(s, "M04Cab", (0.56, 0.40, 0.25), friction=0.7)
        m_door = material(s, "M04Door", (0.64, 0.46, 0.28), friction=0.7)
        m_handle = material(s, "M04Handle", (0.80, 0.82, 0.86), friction=1.5, friction_combine="max", metallic=0.8)
        m_box = material(s, "M04EmptyBox", (0.82, 0.68, 0.46), friction=0.25)
        m_dumb = material(s, "M04Dumbbell", (0.16, 0.18, 0.22), friction=1.25, friction_combine="max", metallic=0.7)
        m_tray = material(s, "M04Tray", (0.20, 0.46, 0.78), friction=0.90)
        m_docs = material(s, "M04Docs", (0.94, 0.92, 0.86), friction=0.25)
        m_bind = material(s, "M04DocBand", (0.80, 0.22, 0.18), friction=0.25)

        # Cabinet centered at (0.0, 0.66) with a 6.5 cm ELEVATED inner shelf pedestal so pushing WideTray along the table hits the solid cabinet sill!
        # Full-height 0.48 m cabinet & door (seals 100% top-to-bottom under CabTop -> IMPOSSIBLE to lift tray over!), swings to -122 deg completely clear of Left base!
        # Cabinet centered at (+0.02, 0.66), width 0.46 m, cab_h=0.50 m, shelf_h=0.045 m (100% full-height sealed, +5 cm clearance in all 6 directions!)
        cx, cy = +0.02, 0.66
        shelf_h = 0.045
        cab_h = 0.50
        box(s, "/World/Task/CabPedestal", (cx, cy, TABLE_Z + shelf_h / 2), (0.45, 0.25, shelf_h), m_cab)
        box(s, "/World/Task/CabBack", (cx, cy + 0.12, TABLE_Z + cab_h / 2), (0.47, 0.016, cab_h), m_cab)
        box(s, "/World/Task/CabTop", (cx, cy, TABLE_Z + cab_h), (0.47, 0.26, 0.016), m_cab)
        box(s, "/World/Task/CabLeft", (cx - 0.230, cy, TABLE_Z + cab_h / 2), (0.016, 0.26, cab_h), m_cab)
        box(s, "/World/Task/CabRight", (cx + 0.230, cy, TABLE_Z + cab_h / 2), (0.016, 0.26, cab_h), m_cab)
        cabinet_light(s, "/World/Task/CabLight", (cx, cy, TABLE_Z + cab_h - 0.015), width=0.30, height=0.16, intensity=2400.0)

        # Full-height outward-pulling left-hinged spring door (seals 100% from TABLE_Z+0.011 to TABLE_Z+0.485 under CabTop -> IMPOSSIBLE to lift tray over!)
        stiff = 0.015 if self.is_trap else 0.0
        damp = 0.04 if self.is_trap else 0.20
        self.door = HingedMechanism(
            s, "/World/Task/SpringDoor", None, (cx - 0.220, cy - 0.142, TABLE_Z + 0.248),
            axis="Z", limits_deg=(-125.0, 0.0), mass=0.42, stiffness=stiff, damping=damp, max_force=0.45, target_deg=0.0
        )
        box(s, "/World/Task/SpringDoor/Panel", (+0.222, 0.0, 0.0), (0.440, 0.016, cab_h - 0.026), m_door)
        # Mechanical-hook T-handle at world z = TABLE_Z + 0.118, lx=+0.22 (stem protrudes 8.0 cm forward -> wrist 5.8 cm clear of Panel & 0% slip!)
        box(s, "/World/Task/SpringDoor/HandleStem", (+0.22, -0.048, -0.130), (0.014, 0.080, 0.092), m_handle)
        box(s, "/World/Task/SpringDoor/HandleFlange", (+0.22, -0.090, -0.130), (0.030, 0.010, 0.092), m_handle)
        self.objects["door"] = self.door.body

        # Decoy empty box (0.12 kg — swept aside by spring!) and Heavy cast-iron dumbbell (2.5 kg — 15 cm in front of CabRight!)
        self.objects["light_box"] = build_rigid_box(s, "/World/Task/EmptyPaperBox", (+0.46, 0.58, TABLE_Z + 0.042), (0.085, 0.085, 0.084), 0.12, m_box)
        self.objects["dumbbell"] = build_rigid_box(s, "/World/Task/CastIronDumbbell", (+0.46, 0.38, TABLE_Z + 0.042), (0.085, 0.085, 0.082), 2.5, m_dumb, handle="top", handle_mat=m_handle)

        # Wide heavy dual-ear archive tray (22 x 13 cm, 2.00 kg -> +4.4 cm/side wall clearance & 25.6 cm wrist separation!)
        m_ear = material(s, "M04EarGrip", (0.80, 0.82, 0.86), friction=1.50, friction_combine="max", metallic=0.8)
        self.objects["tray"] = build_rimmed_tray(
            s, "/World/Task/WideTray", (0.02, 0.24, TABLE_Z), (0.22, 0.13), 0.028, 0.012, 2.00, m_tray, ears=True, ear_mat=m_ear
        )
        box(s, "/World/Task/WideTray/DocStack", (0.0, 0.0, 0.021), (0.194, 0.104, 0.026), m_docs)
        box(s, "/World/Task/WideTray/DocBand", (0.0, 0.0, 0.035), (0.045, 0.106, 0.003), m_bind, collision=False)
        self.cab_center = (cx, cy)
        self.shelf_z = TABLE_Z + shelf_h
        self.door_propped_s = 0.0
        self.milestone_weights = [("door_opened_once", 0.25), ("door_propped", 0.55), ("tray_lifted", 0.78), ("stored", 1.00)]

    def on_step(self, dt: float):
        ang = -self.door.angle_deg()  # positive when open outward
        if ang >= 60.0:
            self.milestones["door_opened_once"] = True
        pd = body_pos(self.objects["dumbbell"])
        if ang >= 65.0 and in_xy_box(pd, (-0.16, 0.36), (0.24, 0.20)):
            self.door_propped_s += dt
            if self.door_propped_s >= 0.8:
                self.milestones["door_propped"] = True
        else:
            self.door_propped_s = 0.0
        pt = body_pos(self.objects["tray"])
        tilt = body_tilt_deg(self.objects["tray"])
        if pt[2] > TABLE_Z + 0.075 and tilt < 20.0:
            self.milestones["tray_lifted"] = True
        # Must rest cleanly ON TOP of the 6.5 cm elevated cabinet shelf (impossible by pushing along the table!)
        if in_xy_box(pt, self.cab_center, (0.145, 0.115)) and pt[2] >= self.shelf_z - 0.004 and tilt < 15.0 and body_speed(self.objects["tray"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {
                "door_opened_once": self.milestones.get("door_opened_once", False),
                "door_propped": self.milestones.get("door_propped", False),
                "tray_lifted": self.milestones.get("tray_lifted", False),
                "stored": done,
            },
            {"door_open_deg": round(-self.door.angle_deg(), 1), "tray_pos": np.round(body_pos(self.objects["tray"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# M05: Interlocking Anti-Tip Tool Drawers (M3, Workshop)
# ---------------------------------------------------------------------------
class M05InterlockingDrawers(MurphyTask):
    spec = TaskSpec(
        task_id="M05",
        name="互锁双抽屉防倾倒工具柜",
        difficulty="medium",
        pillar="M",
        theme="workshop",
        instruction="取出双层红色工具柜下层抽屉里的蓝色零件盒，放到桌前的绿色垫子上。",
        normal_type="latent",
        max_calls=145,
        trap_count=2,
        summary="半开上屉触发防倾互锁锁死下屉 → 推关上屉却被内部竖立高油罐顶撞卡死 → 取出/放倒油罐关严上屉解锁下屉。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_cab = material(s, "M05Cab", (0.78, 0.14, 0.14), metallic=0.45)
        m_drw = material(s, "M05Drw", (0.22, 0.24, 0.28), metallic=0.5)
        m_hdl = material(s, "M05Hdl", (0.86, 0.88, 0.90), friction=1.2, metallic=0.8)
        m_oil = material(s, "M05OilCan", (0.94, 0.45, 0.08), friction=0.95)
        m_blu = material(s, "M05BluePart", (0.14, 0.44, 0.90), friction=1.0)
        self.m_lock_r = material(s, "M05FlagR", (0.95, 0.12, 0.12), emissive=(0.8, 0.1, 0.1))
        self.m_lock_g = material(s, "M05FlagG", (0.12, 0.92, 0.25), emissive=(0.1, 0.8, 0.2))

        cx, cy = -0.04, 0.56
        # Cabinet shell (28 x 22 x 24 cm)
        box(s, "/World/Task/CabBack", (cx, cy + 0.11, TABLE_Z + 0.12), (0.28, 0.016, 0.24), m_cab)
        box(s, "/World/Task/CabTop", (cx, cy, TABLE_Z + 0.24), (0.28, 0.23, 0.016), m_cab)
        box(s, "/World/Task/CabLeft", (cx - 0.132, cy, TABLE_Z + 0.12), (0.016, 0.23, 0.24), m_cab)
        box(s, "/World/Task/CabRight", (cx + 0.132, cy, TABLE_Z + 0.12), (0.016, 0.23, 0.24), m_cab)
        self.flag_prim = box(s, "/World/Task/InterlockFlag", (cx + 0.145, cy - 0.06, TABLE_Z + 0.12), (0.016, 0.045, 0.065), self.m_lock_r if self.is_trap else self.m_lock_g, collision=False)

        # Upper drawer starts half-open (-0.12 m) in Trap, closed (0.0) in Normal
        up_init = -0.13 if self.is_trap else 0.0
        self.upper = SlidingMechanism(
            s, "/World/Task/UpperDrawer", None, (cx, cy, TABLE_Z + 0.165),
            axis="Y", limits=(-0.18, 0.0), mass=0.35, damping=10.0, initial_offset=up_init
        )
        box(s, "/World/Task/UpperDrawer/Base", (0, 0, -0.036), (0.23, 0.20, 0.012), m_drw)
        box(s, "/World/Task/UpperDrawer/Front", (0, -0.095, 0.0), (0.23, 0.014, 0.084), m_drw)
        box(s, "/World/Task/UpperDrawer/Left", (-0.108, 0, 0), (0.012, 0.20, 0.075), m_drw)
        box(s, "/World/Task/UpperDrawer/Right", (+0.108, 0, 0), (0.012, 0.20, 0.075), m_drw)
        box(s, "/World/Task/UpperDrawer/Handle", (0, -0.118, 0.0), (0.062, 0.030, 0.026), m_hdl)
        self.objects["upper"] = self.upper.body

        # Tall oil bottle standing in upper drawer (sticks 6 cm ABOVE cabinet top rim -> jams upper drawer!)
        if self.is_trap:
            self.objects["oil_can"] = build_rigid_cylinder(
                s, "/World/Task/TallOilCan", (cx, cy - 0.14, TABLE_Z + 0.135 + 0.08), 0.028, 0.16, 0.30, m_oil, com=(0, 0, -0.04)
            )

        # Lower drawer locked while upper drawer is open > 2 cm; protruding T-knob clears UpperDrawer & hooks cleanly!
        low_lim = (-0.012, 0.0) if self.is_trap else (-0.19, 0.0)
        self.lower = SlidingMechanism(
            s, "/World/Task/LowerDrawer", None, (cx, cy, TABLE_Z + 0.055),
            axis="Y", limits=low_lim, mass=0.35, damping=4.0
        )
        box(s, "/World/Task/LowerDrawer/Base", (0, 0, -0.036), (0.23, 0.20, 0.012), m_drw)
        box(s, "/World/Task/LowerDrawer/Front", (0, -0.095, 0.0), (0.23, 0.014, 0.084), m_drw)
        box(s, "/World/Task/LowerDrawer/Left", (-0.108, 0, 0), (0.012, 0.20, 0.075), m_drw)
        box(s, "/World/Task/LowerDrawer/Right", (+0.108, 0, 0), (0.012, 0.20, 0.075), m_drw)
        box(s, "/World/Task/LowerDrawer/HandleStem", (0, -0.118, 0.0), (0.024, 0.034, 0.024), m_hdl)
        box(s, "/World/Task/LowerDrawer/Handle", (0, -0.142, 0.0), (0.044, 0.022, 0.036), m_hdl)
        self.objects["lower"] = self.lower.body

        self.objects["part"] = build_rigid_box(s, "/World/Task/BluePart", (cx, cy - 0.02, TABLE_Z + 0.055), (0.056, 0.056, 0.052), 0.22, m_blu)
        self.dst_xy = (+0.32, 0.30)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.16, 0.16), (0.16, 0.72, 0.28))
        self.unlocked = not self.is_trap
        self.milestone_weights = [("oil_cleared", 0.30), ("interlock_released", 0.55), ("lower_opened", 0.78), ("placed", 1.00)]

    def on_step(self, dt: float):
        if "oil_can" in self.objects:
            po = body_pos(self.objects["oil_can"])
            if abs(po[0] + 0.04) > 0.15 or body_tilt_deg(self.objects["oil_can"]) > 60.0 or po[2] < TABLE_Z + 0.11:
                self.milestones["oil_cleared"] = True
        else:
            self.milestones["oil_cleared"] = True

        up_open = -self.upper.displacement()
        if self.is_trap:
            now_unlocked = up_open <= 0.020
            if now_unlocked != self.unlocked:
                self.unlocked = now_unlocked
                self.lower.set_limits(-0.19 if now_unlocked else -0.012, 0.0)
                UsdShade.MaterialBindingAPI(self.flag_prim).Bind(self.m_lock_g if now_unlocked else self.m_lock_r)
        if self.unlocked:
            self.milestones["interlock_released"] = True
        if -self.lower.displacement() >= 0.13:
            self.milestones["lower_opened"] = True
        pp = body_pos(self.objects["part"])
        if in_xy_box(pp, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["part"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {
                "oil_cleared": self.milestones.get("oil_cleared", False),
                "interlock_released": self.milestones.get("interlock_released", False),
                "lower_opened": self.milestones.get("lower_opened", False),
                "placed": done,
            },
            {"upper_open_m": round(-self.upper.displacement(), 4), "lower_open_m": round(-self.lower.displacement(), 4), "unlocked": self.unlocked},
        )


# ---------------------------------------------------------------------------
# M06: Bayonet-Lock Jar (Twist-Before-Lift + Spinning Base) (M4, Kitchen)
# ---------------------------------------------------------------------------
class M06BayonetLockJar(MurphyTask):
    spec = TaskSpec(
        task_id="M06",
        name="旋转卡口罐双臂防打滑开盖",
        difficulty="medium",
        pillar="M",
        theme="kitchen",
        instruction="打开台面上的透明大储物罐，取出里面的红色方茶盒放到蓝色垫子上。",
        normal_type="latent",
        max_calls=145,
        trap_count=2,
        summary="螺纹旋盖直拔锁死且需累计逆时针旋满整圈（360°）→ 单手拧盖使光滑台面上的整罐空转 → 左臂夹稳 7.2 cm 罐身+右臂多圈换手旋开提盖。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        jar_mu = 0.03 if self.is_trap else 1.2
        m_jar_base = material(s, "M06JarBase", (0.78, 0.90, 0.96), friction=jar_mu, dynamic_friction=jar_mu, friction_combine="min" if self.is_trap else "max", opacity=0.45)
        m_jar = material(s, "M06Jar", (0.78, 0.90, 0.96), friction=0.85, dynamic_friction=0.80, opacity=0.45)
        m_lid = material(s, "M06Lid", (0.20, 0.22, 0.26), friction=1.2)
        m_red = material(s, "M06Tea", (0.86, 0.16, 0.14), friction=1.0)
        m_grn = material(s, "M06Arrow", (0.16, 0.85, 0.30))

        cx, cy = -0.02, 0.38
        # Graspable hollow square glass jar: 7.2 x 7.2 x 11.5 cm (< 8.0 cm max Franka gripper opening!)
        # Slippery Base ONLY (mu=0.03 -> single-hand twist spins jar helplessly!) + normal grip Walls (mu=0.85 -> arm can hold & pour!).
        jar = build_rigid_box(s, "/World/Task/GlassJar", (cx, cy, TABLE_Z + 0.058), (0.072, 0.072, 0.010), 0.50, m_jar_base)
        s.RemovePrim("/World/Task/GlassJar/Body")
        box(s, "/World/Task/GlassJar/Base", (0, 0, -0.053), (0.072, 0.072, 0.010), m_jar_base)
        box(s, "/World/Task/GlassJar/W1", (-0.032, 0, 0), (0.008, 0.072, 0.106), m_jar)
        box(s, "/World/Task/GlassJar/W2", (+0.032, 0, 0), (0.008, 0.072, 0.106), m_jar)
        box(s, "/World/Task/GlassJar/W3", (0, -0.032, 0), (0.056, 0.008, 0.106), m_jar)
        box(s, "/World/Task/GlassJar/W4", (0, +0.032, 0), (0.056, 0.008, 0.106), m_jar)
        box(s, "/World/Task/GlassJar/Mark", (0, -0.037, 0.038), (0.018, 0.004, 0.014), m_grn, collision=False)
        self.objects["jar"] = jar

        # Multi-turn screw lid attached via continuous revolute joint until cumulatively unscrewed >= 360 deg (full revolution)!
        if self.is_trap:
            self.lid_joint = HingedMechanism(
                s, "/World/Task/JarLid", str(jar.GetPath()), (cx, cy, TABLE_Z + 0.120),
                axis="Z", limits_deg=None, mass=0.16, stiffness=0.0, damping=0.18, max_force=10.0
            )
            lid = self.lid_joint.body
        else:
            self.lid_joint = None
            lid = build_rigid_box(s, "/World/Task/JarLid", (cx, cy, TABLE_Z + 0.120), (0.076, 0.076, 0.014), 0.16, m_lid)
            s.RemovePrim("/World/Task/JarLid/Body")
        box(s, "/World/Task/JarLid/Cap", (0, 0, 0), (0.076, 0.076, 0.014), m_lid)
        # Graspable from ANY angle: 3.4 cm along X (default down_quat clamps immediately!), 6.6 cm along Y (< 8.0 cm!)
        box(s, "/World/Task/JarLid/WingBar", (0, 0, 0.025), (0.034, 0.066, 0.036), m_lid)
        box(s, "/World/Task/JarLid/Arrow", (0.026, -0.026, 0.009), (0.016, 0.016, 0.004), m_grn, collision=False)
        self.objects["lid"] = lid

        self.objects["tea"] = build_rigid_box(s, "/World/Task/RedTeaBox", (cx, cy, TABLE_Z + 0.038), (0.044, 0.044, 0.044), 0.16, m_red)
        self.dst_xy = (+0.32, 0.30)
        _pad(s, "/World/Task/BlueMat", self.dst_xy, (0.16, 0.16), (0.16, 0.44, 0.88))
        self.bayonet_released = not self.is_trap
        self.cum_twist_deg = 0.0
        self._prev_rel_ang = None
        self.milestone_weights = [("twisted_unlocked", 0.45), ("lid_removed", 0.72), ("placed", 1.00)]

    def _rel_twist_deg(self) -> float:
        Rj = body_rot(self.objects["jar"])
        Rl = body_rot(self.objects["lid"])
        Rrel = Rj.T @ Rl
        return math.degrees(math.atan2(Rrel[1, 0], Rrel[0, 0]))

    def on_step(self, dt: float):
        if self.is_trap and not self.bayonet_released:
            ang = self._rel_twist_deg()
            if self._prev_rel_ang is not None:
                delta = (ang - self._prev_rel_ang + 180.0) % 360.0 - 180.0
                # Accumulate multi-turn CCW unscrewing (clamp >= 0 so tightening doesn't go negative)
                self.cum_twist_deg = max(0.0, self.cum_twist_deg + delta)
            self._prev_rel_ang = ang
            if self.cum_twist_deg >= 360.0:
                # Release screw thread joint after a full 360 deg revolution so lid lifts straight off cleanly!
                self.lid_joint.joint.CreateJointEnabledAttr(False)
                self.bayonet_released = True
                self.milestones["twisted_unlocked"] = True
        else:
            self.milestones["twisted_unlocked"] = True

        pl = body_pos(self.objects["lid"])
        pj = body_pos(self.objects["jar"])
        if math.hypot(pl[0] - pj[0], pl[1] - pj[1]) > 0.10 or (pl[2] - pj[2]) > 0.11:
            self.milestones["lid_removed"] = True
        pt = body_pos(self.objects["tea"])
        if in_xy_box(pt, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["tea"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"twisted_unlocked": self.milestones.get("twisted_unlocked", False), "lid_removed": self.milestones.get("lid_removed", False), "placed": done},
            {"cum_twist_deg": round(self.cum_twist_deg, 1), "rel_twist_deg": round(self._rel_twist_deg(), 1), "bayonet_released": self.bayonet_released},
        )


# ---------------------------------------------------------------------------
# M07: Deep Narrow Cylinder Magnetic Extraction (T3, Lab — Original Task 2 VLA Upgrade)
# ---------------------------------------------------------------------------
class M07DeepCylinderMagnet(MurphyTask):
    spec = TaskSpec(
        task_id="M07",
        name="窄口深筒隔空磁吸",
        difficulty="medium",
        pillar="T",
        theme="lab",
        instruction="把透明采样筒底部的银色采样块取出来，放到绿色托盘里。",
        normal_type="parametric",
        max_calls=145,
        trap_count=2,
        summary="筒口窄于夹爪外宽 → 筒身锁死且木棒/短钩均失效 → 粗柄大磁铁贴透明外壁向上隔空吸提翻出。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "M07Glass", (0.78, 0.91, 0.97), friction=0.14, opacity=0.32, roughness=0.12)
        m_iron = material(s, "M07Iron", (0.72, 0.75, 0.80), friction=0.22, metallic=0.92, roughness=0.25)
        m_mag = material(s, "M07Magnet", (0.88, 0.14, 0.14), friction=1.1)
        m_blue = material(s, "M07MagPole", (0.14, 0.32, 0.86), friction=1.1)
        m_wood = material(s, "M07Stick", (0.76, 0.56, 0.30), friction=1.0)
        m_tray = material(s, "M07Tray", (0.16, 0.68, 0.30), friction=0.9)

        cx, cy = -0.10, 0.44
        if self.is_trap:
            # Tall narrow anchored transparent square cylinder (inner 7.2 cm, height 19 cm) + flared catch rim
            h = 0.19
            box(s, "/World/Task/TubeL", (cx - 0.041, cy, TABLE_Z + h / 2), (0.010, 0.092, h), m_gl)
            box(s, "/World/Task/TubeR", (cx + 0.041, cy, TABLE_Z + h / 2), (0.010, 0.092, h), m_gl)
            box(s, "/World/Task/TubeB", (cx, cy + 0.041, TABLE_Z + h / 2), (0.072, 0.010, h), m_gl)
            box(s, "/World/Task/TubeF", (cx, cy - 0.041, TABLE_Z + h / 2), (0.072, 0.010, h), m_gl)
        else:
            # Normal: wide shallow dish (inner 22 cm > 20.6 cm panda_hand, height 4.5 cm) directly graspable!
            h = 0.045
            box(s, "/World/Task/TubeL", (cx - 0.115, cy, TABLE_Z + h / 2), (0.010, 0.24, h), m_gl)
            box(s, "/World/Task/TubeR", (cx + 0.115, cy, TABLE_Z + h / 2), (0.010, 0.24, h), m_gl)
            box(s, "/World/Task/TubeB", (cx, cy + 0.115, TABLE_Z + h / 2), (0.22, 0.010, h), m_gl)
            box(s, "/World/Task/TubeF", (cx, cy - 0.115, TABLE_Z + h / 2), (0.22, 0.010, h), m_gl)

        self.objects["iron"] = build_rigid_box(s, "/World/Task/IronSample", (cx, cy, TABLE_Z + 0.022), (0.040, 0.040, 0.040), 0.18, m_iron)
        # Oversized magnet block (10 cm wide > 7.2 cm tube opening!) with solid chunky top knob
        mag = build_rigid_box(s, "/World/Task/BigMagnet", (+0.14, 0.34, TABLE_Z + 0.028), (0.098, 0.054, 0.052), 0.30, m_mag, handle="top", handle_mat=m_blue)
        self.objects["magnet"] = mag
        # Decoy tools: wooden stir rod & short hook
        self.objects["decoy_stick"] = build_push_rod(s, "/World/Task/WoodStick", (-0.34, 0.34, TABLE_Z + 0.016), 0.28, 0.026, 0.026, 0.14, m_wood)
        self.objects["decoy_hook"] = build_l_hook(s, "/World/Task/ShortHook", (-0.24, 0.26, TABLE_Z + 0.016), 0.13, 0.06, 0.024, 0.10, m_blue)

        self.mag_engine = MagneticEngine()
        self.mag_engine.add_attraction(mag, self.objects["iron"], max_dist=0.130, strength=26.0, max_force=22.0)

        self.dst_xy = (+0.34, 0.28)
        self.objects["tray"] = build_rimmed_tray(s, "/World/Task/GreenTray", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.18, 0.18), 0.02, 0.012, 1.0, m_tray, static=True)
        self.tube_xy = (cx, cy)
        self.milestone_weights = [("magnet_grabbed", 0.25), ("iron_lifted_wall", 0.55), ("iron_extracted", 0.78), ("placed", 1.00)]

    def on_step(self, dt: float):
        self.mag_engine.step(dt)
        pm = body_pos(self.objects["magnet"])
        pi = body_pos(self.objects["iron"])
        if pm[2] > TABLE_Z + 0.05:
            self.milestones["magnet_grabbed"] = True
        if pi[2] > TABLE_Z + 0.10:
            self.milestones["iron_lifted_wall"] = True
        if math.hypot(pi[0] - self.tube_xy[0], pi[1] - self.tube_xy[1]) > 0.085:
            self.milestones["iron_extracted"] = True
        if in_xy_box(pi, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["iron"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {
                "magnet_grabbed": self.milestones.get("magnet_grabbed", False),
                "iron_lifted_wall": self.milestones.get("iron_lifted_wall", False),
                "iron_extracted": self.milestones.get("iron_extracted", False),
                "placed": done,
            },
            {"iron_pos": np.round(body_pos(self.objects["iron"]), 4).tolist(), "magnet_active": self.mag_engine.pairs[0]["active"]},
        )


# ---------------------------------------------------------------------------
# M08: Under-Glass Sweep Around Internal Pillar (T4, Office)
# ---------------------------------------------------------------------------
class M08UnderGlassSweepPillar(MurphyTask):
    spec = TaskSpec(
        task_id="M08",
        name="玻璃罩底缝长尺绕柱扫物",
        difficulty="medium",
        pillar="T",
        theme="office",
        instruction="把透明展示罩里面的红色钥匙牌方块取出来，放到面前的绿色垫子上。",
        normal_type="parametric",
        max_calls=145,
        trap_count=2,
        summary="透明展罩底缝撞腕且短尺够不到 → 长 L 尺直拉撞上罩内固定立柱 → 先横向绕柱拨入侧道再直拉出缝。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "M08Glass", (0.76, 0.90, 0.96), opacity=0.30, friction=0.2)
        m_pil = material(s, "M08Pillar", (0.16, 0.18, 0.20), friction=0.8)
        m_red = material(s, "M08KeyFob", (0.88, 0.16, 0.14), friction=0.25)
        m_wood = material(s, "M08LongPaddle", (0.76, 0.56, 0.30), friction=1.1)
        m_short = material(s, "M08ShortRuler", (0.20, 0.56, 0.88), friction=1.0)

        cy = 0.54
        if self.is_trap:
            # Fixed acrylic display dome with 7.8 cm front bottom slot
            box(s, "/World/Task/DomeTop", (0.0, cy, TABLE_Z + 0.22), (0.44, 0.34, 0.012), m_gl)
            box(s, "/World/Task/DomeBack", (0.0, cy + 0.165, TABLE_Z + 0.11), (0.44, 0.012, 0.22), m_gl)
            box(s, "/World/Task/DomeLeft", (-0.215, cy, TABLE_Z + 0.11), (0.012, 0.34, 0.22), m_gl)
            box(s, "/World/Task/DomeRight", (+0.215, cy, TABLE_Z + 0.11), (0.012, 0.34, 0.22), m_gl)
            box(s, "/World/Task/DomeFrontUpper", (0.0, cy - 0.165, TABLE_Z + 0.15), (0.44, 0.012, 0.142), m_gl)
            # Fixed internal pillar directly in front of red fob block!
            box(s, "/World/Task/InternalPillar", (0.0, cy - 0.05, TABLE_Z + 0.11), (0.10, 0.09, 0.22), m_pil)

        fob_y = (cy + 0.08) if self.is_trap else 0.40
        self.objects["fob"] = build_rigid_box(s, "/World/Task/RedFob", (0.0, fob_y, TABLE_Z + 0.024), (0.055, 0.055, 0.046), 0.20, m_red)
        # Decoy short tool (16 cm) + Winning long L-paddle (42 cm)
        self.objects["short_tool"] = build_push_rod(s, "/World/Task/ShortRuler", (+0.30, 0.28, TABLE_Z + 0.016), 0.16, 0.026, 0.04, 0.10, m_short)
        self.objects["long_paddle"] = build_l_hook(s, "/World/Task/LongPaddle", (-0.34, 0.30, TABLE_Z + 0.016), 0.42, 0.09, 0.028, 0.26, m_wood)
        self.dst_xy = (+0.32, 0.22)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.16, 0.16), (0.16, 0.72, 0.28))
        self.milestone_weights = [("paddle_used", 0.25), ("bypassed_pillar", 0.55), ("exited_dome", 0.78), ("placed", 1.00)]

    def on_step(self, dt: float):
        pp = body_pos(self.objects["long_paddle"])
        pf = body_pos(self.objects["fob"])
        if pp[2] > TABLE_Z + 0.035 or abs(pp[0] + 0.34) > 0.06:
            self.milestones["paddle_used"] = True
        if abs(pf[0]) > 0.08:
            self.milestones["bypassed_pillar"] = True
        if pf[1] < 0.35:
            self.milestones["exited_dome"] = True
        if in_xy_box(pf, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["fob"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {
                "paddle_used": self.milestones.get("paddle_used", False),
                "bypassed_pillar": self.milestones.get("bypassed_pillar", False),
                "exited_dome": self.milestones.get("exited_dome", False),
                "placed": done,
            },
            {"fob_pos": np.round(body_pos(self.objects["fob"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# M09: Precision Scale Weight-Range Lock (S3, Lab)
# ---------------------------------------------------------------------------
class M09PrecisionScaleLock(MurphyTask):
    spec = TaskSpec(
        task_id="M09",
        name="电子秤区间配重组合解锁",
        difficulty="medium",
        pillar="S",
        theme="lab",
        instruction="打开连着电子秤的透明样品锁盒，取出里面的金色方块放到白色托盘上。",
        normal_type="parametric",
        max_calls=160,
        trap_count=2,
        summary="锁盒吸死且大号红泡沫块过轻 → 重铁块报 OVER 且单放中块仍 LOW → 组合放置 0.6+0.5 kg 命中绿区解锁。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "M09Glass", (0.78, 0.90, 0.96), opacity=0.38)
        m_gold = material(s, "M09Gold", (0.95, 0.78, 0.16), metallic=0.85, friction=1.0)
        m_wire = material(s, "M09Wire", (0.95, 0.80, 0.10))
        self.m_led_r = material(s, "M09LedR", (0.95, 0.14, 0.14), emissive=(0.9, 0.1, 0.1))
        self.m_led_g = material(s, "M09LedG", (0.14, 0.92, 0.28), emissive=(0.1, 0.85, 0.25))

        # Electronic spring scale on left-center
        self.scale = SpringScale(s, "/World/Task/Scale", (-0.18, 0.44, TABLE_Z), ok_range_kg=(0.95, 1.35))
        box(s, "/World/Task/ScaleWire", (0.04, 0.44, TABLE_Z + 0.008), (0.22, 0.016, 0.014), m_wire)

        # Locked transparent sample box on right-center (6.4 cm walls enclose 5 cm GoldCube cleanly while clearing panda_hand once lid opens!)
        bx, by = +0.24, 0.46
        bh = 0.064
        box(s, "/World/Task/BoxBack", (bx, by + 0.072, TABLE_Z + bh / 2), (0.15, 0.012, bh), m_gl)
        box(s, "/World/Task/BoxFront", (bx, by - 0.072, TABLE_Z + bh / 2), (0.15, 0.012, bh), m_gl)
        box(s, "/World/Task/BoxLeft", (bx - 0.070, by, TABLE_Z + bh / 2), (0.012, 0.15, bh), m_gl)
        box(s, "/World/Task/BoxRight", (bx + 0.070, by, TABLE_Z + bh / 2), (0.012, 0.15, bh), m_gl)
        self.led = box(s, "/World/Task/BoxLED", (bx, by - 0.080, TABLE_Z + 0.052), (0.05, 0.010, 0.022), self.m_led_r if self.is_trap else self.m_led_g, collision=False)

        # Electromagnetic solenoid lock via live DriveAPI stiffness (600 N*m/deg locked -> 1e-4 unlocked);
        # Hinge 10 mm above BoxBack top & Top starts 3 mm in front of hinge -> zero hinge jam!
        self.lid = HingedMechanism(
            s, "/World/Task/SampleLid", None, (bx, by + 0.072, TABLE_Z + bh + 0.010),
            axis="X", limits_deg=(-135.0, 0.0), mass=0.22,
            stiffness=600.0 if self.is_trap else 1e-4,
            damping=0.4 if self.is_trap else 0.15,
            max_force=80.0 if self.is_trap else 20.0,
            target_deg=0.0,
        )
        box(s, "/World/Task/SampleLid/Top", (0, -0.076, 0.006), (0.155, 0.146, 0.012), m_gl)
        m_hdl = material(s, "M09Hdl", (0.2, 0.22, 0.25), friction=1.2)
        # Wide front overhang lift tab (easily flipped open from underneath once solenoid unlocks!) + top grip tab
        box(s, "/World/Task/SampleLid/LiftTab", (0.0, -0.175, 0.006), (0.072, 0.056, 0.012), m_hdl)
        box(s, "/World/Task/SampleLid/HandleTop", (0.0, -0.085, 0.022), (0.036, 0.036, 0.022), m_hdl)
        self.objects["lid"] = self.lid.body
        self.objects["gold"] = build_rigid_box(s, "/World/Task/GoldCube", (bx, by, TABLE_Z + 0.028), (0.050, 0.050, 0.050), 0.22, m_gold)

        # 4 test blocks (anti-shortcut: randomize color/position with seed when seed > 0)
        specs = [
            ("RedFoam", (0.86, 0.18, 0.16), (0.080, 0.080, 0.068), 0.20),
            ("BlackIron", (0.16, 0.18, 0.20), (0.064, 0.064, 0.062), 2.00),
            ("BlueSteel", (0.16, 0.44, 0.88), (0.054, 0.054, 0.054), 0.60),
            ("YellowSteel", (0.94, 0.80, 0.14), (0.054, 0.054, 0.054), 0.50),
        ]
        xs = [-0.42, -0.28, -0.14, 0.00]
        if self.seed > 0:
            self.rng.shuffle(xs)
        for (name, col, sz, m_kg), x in zip(specs, xs):
            mat = material(s, f"M09_{name}", col, friction=1.0)
            self.objects[name] = build_rigid_box(s, f"/World/Task/{name}", (x, 0.26, TABLE_Z + sz[2] / 2), sz, m_kg, mat)

        self.dst_xy = (+0.44, 0.26)
        _pad(s, "/World/Task/WhiteTray", self.dst_xy, (0.16, 0.16), (0.94, 0.94, 0.96))
        self.unlocked = not self.is_trap
        self.ok_hold_s = 0.0
        self.milestone_weights = [("weighed_once", 0.25), ("unlocked", 0.65), ("placed", 1.00)]

    def on_step(self, dt: float):
        kg, ok = self.scale.update()
        # Strictly require BOTH robot arms clear of the scale pan & stable hands-off reading for >= 1.5 s
        # so pressing down on a light block with a robot arm NEVER unlocks the solenoid!
        scale_hands_off = self.arms_clear_of_box((-0.18, 0.44), (0.18, 0.18), TABLE_Z + 0.26)
        if kg > 0.15 and scale_hands_off:
            self.milestones["weighed_once"] = True
        if self.is_trap and not self.unlocked:
            if ok and scale_hands_off:
                self.ok_hold_s += dt
                if self.ok_hold_s >= 1.5:
                    self.unlocked = True
                    self.lid.set_drive(stiffness=1e-4, damping=0.15, max_force=0.0)
                    UsdShade.MaterialBindingAPI(self.led).Bind(self.m_led_g)
            else:
                self.ok_hold_s = 0.0
        if self.unlocked:
            self.milestones["unlocked"] = True
        pg = body_pos(self.objects["gold"])
        if in_xy_box(pg, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["gold"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"weighed_once": self.milestones.get("weighed_once", False), "unlocked": self.milestones.get("unlocked", False), "placed": done},
            {"scale_kg": round(self.scale.measured_kg, 3), "unlocked": self.unlocked},
        )


# ---------------------------------------------------------------------------
# M10: Dual-Hand Deadman Interlock + Jammed Lift Rim (S4, Warehouse)
# ---------------------------------------------------------------------------
class M10DualHandLiftInterlock(MurphyTask):
    spec = TaskSpec(
        task_id="M10",
        name="双手同步安全按钮升降台",
        difficulty="medium",
        pillar="S",
        theme="warehouse",
        instruction="把透明井里的黄色包裹取出来，放到右侧蓝色垫子上。",
        normal_type="parametric",
        max_calls=145,
        trap_count=2,
        summary="单键按下仅亮黄灯拒动 → 双手同按上升半途被悬空木箱顶停亮红灯 → 移走木箱再双手同步升顶取货。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_well = material(s, "M10Well", (0.76, 0.88, 0.94), opacity=0.35)
        m_plat = material(s, "M10LiftPlat", (0.28, 0.31, 0.35), friction=1.1, metallic=0.5)
        m_crate = material(s, "M10WoodCrate", (0.72, 0.54, 0.30), friction=0.9)
        m_yel = material(s, "M10Parcel", (0.95, 0.80, 0.14), friction=1.0)

        cx, cy = 0.0, 0.46
        # Raised transparent lift shaft sitting on tabletop (top rim at TABLE_Z + 0.15 m, lift rises from +0.02 to +0.145)
        box(s, "/World/Task/ShaftL", (cx - 0.088, cy, TABLE_Z + 0.075), (0.012, 0.18, 0.15), m_well)
        box(s, "/World/Task/ShaftR", (cx + 0.088, cy, TABLE_Z + 0.075), (0.012, 0.18, 0.15), m_well)
        box(s, "/World/Task/ShaftB", (cx, cy + 0.088, TABLE_Z + 0.075), (0.18, 0.012, 0.15), m_well)
        box(s, "/World/Task/ShaftF", (cx, cy - 0.088, TABLE_Z + 0.075), (0.18, 0.012, 0.15), m_well)

        self.lift = SlidingMechanism(
            s, "/World/Task/LiftPlatform", None, (cx, cy, TABLE_Z + 0.016),
            axis="Z", limits=(0.0, 0.135), mass=0.6, stiffness=180.0, damping=25.0, max_force=35.0
        )
        box(s, "/World/Task/LiftPlatform/Deck", (0, 0, 0), (0.15, 0.15, 0.016), m_plat)
        self.objects["lift"] = self.lift.body
        self.objects["parcel"] = build_rigid_box(s, "/World/Task/YellowParcel", (cx, cy, TABLE_Z + 0.056), (0.062, 0.062, 0.062), 0.25, m_yel)

        # Overhanging stray wooden crate resting on shaft top rim (blocks lift rise in Trap!)
        crate_pos = (cx - 0.11, cy + 0.02, TABLE_Z + 0.195) if self.is_trap else (-0.38, 0.48, TABLE_Z + 0.045)
        self.objects["crate"] = build_rigid_box(s, "/World/Task/StrayCrate", crate_pos, (0.14, 0.12, 0.09), 0.40, m_crate)
        # Support ledge under crate left side so it sits cleanly overhanging shaft rim
        if self.is_trap:
            box(s, "/World/Task/RimStand", (cx - 0.16, cy + 0.02, TABLE_Z + 0.075), (0.12, 0.14, 0.15), material(s, "M10Stand", (0.35, 0.37, 0.40)))

        # Two widely separated green safety buttons (40 cm apart)
        self.btn_l = SpringPushButton(s, "/World/Task/BtnLeft", (-0.22, 0.25, TABLE_Z))
        self.btn_r = SpringPushButton(s, "/World/Task/BtnRight", (+0.22, 0.25, TABLE_Z))
        # Compact industrial LED indicator lamp (ZERO "2-HAND" / "HOLD BOTH" / "JAMMED" text spoilers!)
        self.panel = DisplayPanel(
            s, "/World/Task/LiftPanel", (cx, cy + 0.13, TABLE_Z + 0.17), 0.085, 0.048,
            states={
                "IDLE": render_indicator_panel((40, 130, 225), icon="dot"),
                "ONE_HAND": render_indicator_panel((240, 165, 22), icon="warn"),
                "JAMMED": render_indicator_panel((235, 45, 45), icon="stop"),
                "UP": render_indicator_panel((35, 215, 85), icon="up"),
            },
            initial="IDLE",
        )
        self.dst_xy = (+0.38, 0.32)
        _pad(s, "/World/Task/BlueMat", self.dst_xy, (0.16, 0.16), (0.16, 0.44, 0.88))
        self.locked_up = False
        self.lift_cmd_z = 0.0
        self.milestone_weights = [("rim_cleared", 0.35), ("lift_up", 0.72), ("placed", 1.00)]

    def _rim_blocked(self) -> bool:
        pc = body_pos(self.objects["crate"])
        return in_xy_box(pc, (0.0, 0.46), (0.13, 0.13)) and pc[2] > TABLE_Z + 0.12

    def on_step(self, dt: float):
        pl = self.btn_l.is_pressed()
        pr = self.btn_r.is_pressed()
        blocked = self._rim_blocked()
        if not blocked:
            self.milestones["rim_cleared"] = True

        if self.locked_up:
            self.lift.set_target(0.135)
            self.panel.set_state("UP")
        else:
            active = (pl and pr) if self.is_trap else (pl or pr)
            if active:
                if blocked:
                    self.lift_cmd_z = min(0.055, self.lift_cmd_z + 0.09 * dt)
                    self.lift.set_target(self.lift_cmd_z)
                    self.panel.set_state("JAMMED")
                    if not self.trap_events:
                        self.trap_events.append({"trap": "rim_jammed", "t": self.world.time_s})
                else:
                    self.lift_cmd_z = min(0.135, self.lift_cmd_z + 0.10 * dt)
                    self.lift.set_target(self.lift_cmd_z)
                    if self.lift.displacement() >= 0.120:
                        self.locked_up = True
                        self.milestones["lift_up"] = True
                        self.panel.set_state("UP")
            elif pl or pr:
                self.panel.set_state("ONE_HAND")
                if not self.trap_events:
                    self.trap_events.append({"trap": "one_hand_interlock", "t": self.world.time_s})
            else:
                self.panel.set_state("IDLE")

        pp = body_pos(self.objects["parcel"])
        if in_xy_box(pp, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["parcel"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"rim_cleared": self.milestones.get("rim_cleared", False), "lift_up": self.milestones.get("lift_up", False), "placed": done},
            {"lift_z_m": round(self.lift.displacement(), 4), "rim_blocked": self._rim_blocked(), "locked_up": self.locked_up},
        )


# ---------------------------------------------------------------------------
# M11: Clear Coffee Bag + Lay Wine Bottle Flat Into Low Oak Wine Rack (K, Kitchen)
# ---------------------------------------------------------------------------
class M11DoubleBaffleWineBottle(MurphyTask):
    spec = TaskSpec(
        task_id="M11",
        name="清障后放倒红酒瓶入矮架",
        difficulty="medium",
        pillar="K",
        theme="kitchen",
        instruction="把台面左侧的红酒瓶放进右侧的木质矮层酒架里。",
        normal_type="parametric",
        max_calls=145,
        trap_count=2,
        summary="右侧矮层木酒架内高仅 13.4 cm 且格口被咖啡豆袋挡住；须先移走挡口咖啡袋，再将 21 cm 高红酒瓶放倒平推进架。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_wood = material(s, "M11OakWood", (0.58, 0.42, 0.25), friction=0.70)
        m_wine = material(s, "M11WineBottle", (0.12, 0.44, 0.18), friction=0.95)
        m_bag = material(s, "M11CoffeeCrateBot", (0.52, 0.30, 0.16), friction=0.12, dynamic_friction=0.10, friction_combine="min")
        m_bag_g = material(s, "M11CoffeeCrateGrip", (0.52, 0.30, 0.16), friction=0.95)

        # Tight 14.8 cm wide x 13.0 cm tall wine rack mouth completely sealed by a 17.4 cm wide 6.2 kg unliftable crate
        # (0 cm side gap -> impossible to sneak past or lift; MUST slide heavy crate sideways clear, lay 21 cm wine bottle flat along Y, and push in!)
        cx, cy = +0.26, 0.56
        h = 0.130 if self.is_trap else 0.28
        box(s, "/World/Task/ShelfTop", (cx, cy, TABLE_Z + h + 0.012), (0.180, 0.28, 0.024), m_wood)
        box(s, "/World/Task/ShelfBack", (cx, cy + 0.132, TABLE_Z + h / 2), (0.180, 0.016, h), m_wood)
        box(s, "/World/Task/ShelfLeft", (cx - 0.082, cy, TABLE_Z + h / 2), (0.016, 0.28, h), m_wood)
        box(s, "/World/Task/ShelfRight", (cx + 0.082, cy, TABLE_Z + h / 2), (0.016, 0.28, h), m_wood)
        cabinet_light(s, "/World/Task/CabLight", (cx, cy, TABLE_Z + h - 0.010), width=0.13, height=0.18, intensity=2200.0)

        self.dst_xy = (cx, cy)
        _pad(s, "/World/Task/BlueShelfMat", self.dst_xy, (0.135, 0.22), (0.16, 0.44, 0.88))

        # Full-width 6.2 kg unliftable blocking crate spanning 100% of rack mouth (x in [0.173, 0.347] overlaps both walls!) + TopKnob for clean slide!
        bag_xy = (cx, cy - 0.205) if self.is_trap else (+0.48, 0.355)
        crate = build_rigid_box(s, "/World/Task/CoffeeCrate", (bag_xy[0], bag_xy[1], TABLE_Z + 0.050), (0.174, 0.064, 0.014), 6.2 if self.is_trap else 0.35, m_bag)
        s.RemovePrim("/World/Task/CoffeeCrate/Body")
        box(s, "/World/Task/CoffeeCrate/Bottom", (0, 0, -0.043), (0.174, 0.064, 0.014), m_bag)
        box(s, "/World/Task/CoffeeCrate/Upper", (0, 0, +0.002), (0.174, 0.064, 0.076), m_bag_g)
        box(s, "/World/Task/CoffeeCrate/TopKnob", (0, 0, +0.054), (0.038, 0.038, 0.028), m_bag_g)
        self.objects["coffee_bag"] = crate
        self.objects["wine"] = build_rigid_cylinder(s, "/World/Task/WineBottle", (-0.24, 0.36, TABLE_Z + 0.105), 0.031, 0.210, 0.45, m_wine, com=(0, 0, -0.04))
        self.milestone_weights = [("bag_cleared", 0.30), ("tilted_flat", 0.55), ("entered_rack", 0.80), ("placed", 1.00)]

    def on_step(self, dt: float):
        pb = body_pos(self.objects["coffee_bag"])
        pw = body_pos(self.objects["wine"])
        if math.hypot(pb[0] - self.dst_xy[0], pb[1] - (self.dst_xy[1] - 0.195)) > 0.15:
            self.milestones["bag_cleared"] = True
        tilt = body_tilt_deg(self.objects["wine"])
        if tilt > 60.0:
            self.milestones["tilted_flat"] = True
        inside = in_xy_box(pw, self.dst_xy, (0.072, 0.115)) and pw[2] < TABLE_Z + (0.11 if self.is_trap else 0.26)
        if inside:
            self.milestones["entered_rack"] = True
        if inside and (tilt > 60.0 or not self.is_trap) and body_speed(self.objects["wine"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("bag_cleared", "tilted_flat", "entered_rack")} | {"placed": done},
            {"wine_pos": np.round(body_pos(self.objects["wine"]), 3).tolist(), "tilt_deg": round(body_tilt_deg(self.objects["wine"]), 1)},
        )


# ---------------------------------------------------------------------------
# M12: Desk-Height Divider Window + Hidden Eccentric CoM Bar (K+D, Warehouse)
# ---------------------------------------------------------------------------
class M12RotateLongToolGate(MurphyTask):
    spec = TaskSpec(
        task_id="M12",
        name="半高隔墙窄窗与偏心长盒穿递",
        difficulty="medium",
        pillar="K",
        theme="warehouse",
        instruction="把左侧的蓝色长方体仪器盒移到右侧的绿色高台垫上，松手后保持平稳放正。",
        normal_type="parametric",
        max_calls=150,
        trap_count=2,
        summary="半高透明隔断墙刚好阻断上方递越，且 22 cm 对称长盒内部暗藏偏心重块；须偏心稳抓重端平穿底部窄窗，再平稳抬上右侧高台。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "M12Glass", (0.76, 0.90, 0.96), opacity=0.32, friction=0.25)
        m_rail = material(s, "M12Rail", (0.28, 0.30, 0.34), metallic=0.6)
        col = (0.16, 0.42, 0.86)
        m_mid = material(s, "M12BarMid", col, friction=0.06 if self.is_trap else 1.1, dynamic_friction=0.05 if self.is_trap else 1.0, friction_combine="min" if self.is_trap else "average")
        m_end = material(s, "M12BarEnd", col, friction=1.25, dynamic_friction=1.20)
        m_slide = material(s, "M12BarSlide", col, friction=0.07, dynamic_friction=0.06, friction_combine="min")
        m_ped = material(s, "M12Riser", (0.34, 0.38, 0.44), friction=0.90)

        # Hardened M12:
        # 1) Narrow window OFFSET in Y to gy=0.50 (y in [0.445, 0.555], h=0.105 m) while bar starts at y=0.30!
        # 2) Heavy CoM FLIPPED to -X (-0.082 m, mass=1.70 kg) so pushing +X through the window exposes the SLIPPERY LIGHT +X END first!
        #    Naive right-arm lift immediately slips & pitches -> MUST slide bar all the way through wall, diagnose heavy -X end, and lift level onto tall 11.5 cm pedestal!
        gy = 0.50
        if self.is_trap:
            box(s, "/World/Task/DivTop", (0.0, 0.37, TABLE_Z + 0.105 + 0.4275), (0.018, 0.98, 0.855), m_gl)
            box(s, "/World/Task/DivTopRail", (0.0, 0.37, TABLE_Z + 0.965), (0.024, 0.98, 0.014), m_rail)
            box(s, "/World/Task/DivFront", (0.0, 0.1625, TABLE_Z + 0.0525), (0.018, 0.565, 0.105), m_gl)
            box(s, "/World/Task/DivBack", (0.0, 0.7075, TABLE_Z + 0.0525), (0.018, 0.305, 0.105), m_gl)

        com_off = (-0.082, 0.0, 0.0) if self.is_trap else (0.0, 0.0, 0.0)
        bar = build_eccentric_body(
            s, "/World/Task/EccentricBox", (-0.26, 0.30, TABLE_Z + 0.028),
            size=(0.22, 0.052, 0.050), mass=1.70 if self.is_trap else 0.28,
            com_offset=com_off, mat_mid=m_mid, mat_ends=m_end,
        )
        if self.is_trap:
            # Low-friction bottom runner under heavy end so flat sliding through window is smooth while naive lifting from slippery center/light end still fails!
            s.RemovePrim("/World/Task/EccentricBox/BodyHeavy")
            box(s, "/World/Task/EccentricBox/BodyHeavyBot", (-0.077, 0.0, -0.021), (0.066, 0.052, 0.008), m_slide)
            box(s, "/World/Task/EccentricBox/BodyHeavyTop", (-0.077, 0.0, +0.004), (0.066, 0.052, 0.042), m_end)
        self.objects["bar"] = bar
        self.door_y = gy
        self.dst_xy = (+0.34, 0.36)
        self.plat_h = 0.115
        box(s, "/World/Task/TargetPlatform", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + self.plat_h / 2), (0.26, 0.12, self.plat_h), m_ped)
        box(s, "/World/Task/GreenTopMark", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + self.plat_h + 0.001), (0.24, 0.10, 0.002), material(s, "M12Green", (0.16, 0.72, 0.28)), collision=False)
        self.milestone_weights = [("passed_window", 0.35), ("lifted_level", 0.70), ("placed", 1.00)]

    def on_step(self, dt: float):
        pb = body_pos(self.objects["bar"])
        pitch_deg = math.degrees(math.asin(min(1.0, abs(float(body_rot(self.objects["bar"])[2, 0])))))
        if pb[0] > 0.08 and pb[2] < TABLE_Z + 0.11:
            self.milestones["passed_window"] = True
        if pb[0] > 0.08 and pb[2] > TABLE_Z + self.plat_h + 0.045 and pitch_deg < 15.0:
            self.milestones["lifted_level"] = True
        hands_off = self.arms_clear_of_box(self.dst_xy, (0.14, 0.08), TABLE_Z + self.plat_h + 0.12)
        if in_xy_box(pb, self.dst_xy, (0.12, 0.07)) and pb[2] >= TABLE_Z + self.plat_h + 0.012 and pitch_deg < 12.0 and hands_off and body_speed(self.objects["bar"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"passed_window": self.milestones.get("passed_window", False), "lifted_level": self.milestones.get("lifted_level", False), "placed": done},
            {"bar_pos": np.round(body_pos(self.objects["bar"]), 3).tolist(), "tilt_deg": round(body_tilt_deg(self.objects["bar"]), 1)},
        )


# ---------------------------------------------------------------------------
# M13: Push-to-Open Control Drawer + Electromagnetic Chuck Cut-Off (M+S, Workshop)
# ---------------------------------------------------------------------------
class M13SpringClampGamepad(MurphyTask):
    spec = TaskSpec(
        task_id="M13",
        name="按压暗门找开关断电电磁吸盘",
        difficulty="medium",
        pillar="S",
        theme="workshop",
        instruction="把桌上的卷尺移到右侧的绿色工作垫上。",
        normal_type="latent",
        max_calls=150,
        trap_count=2,
        summary="卷尺被通电红灯电磁吸盘死死吸住，其电源开关被藏在左侧无拉手按压反弹锁暗屉内；须先向内按压弹开暗屉、合断内部开关，再轻松拎走卷尺。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_tm = material(s, "M13TapeMeasure", (0.94, 0.72, 0.10), friction=1.0)
        # Target tape measure welded to electromagnetic chuck at (+0.02, 0.50)
        px, py = +0.02, 0.50
        self.objects["target"] = build_rigid_box(s, "/World/Task/TapeMeasure", (px, py, TABLE_Z + 0.044), (0.058, 0.058, 0.054), 0.22, m_tm)

        # Hidden PushToOpenLatch control drawer at (-0.30, 0.50) whose interior holds the chuck's OFF button!
        # Wait: putting a SpringPushButton / RockerSwitch inside a PushToOpenLatch drawer works great if the switch mounts on the drawer OR right behind a push-to-open sliding cover!
        # Even cleaner: PushToOpenLatch drawer holds the ChuckKillKey (orange token) OR pushes open a sliding front shield covering the red RockerSwitch!
        # Let's put the PushToOpenLatch drawer RIGHT IN FRONT OF the chuck's red RockerSwitch -> no, put a PushToOpenLatch drawer holding an insulated ShutoffPlug?
        # Even better: PushToOpenLatch drawer pops open -0.14 m exposing a red RockerSwitch mounted INSIDE the drawer base (parented to world at y=0.38? Wait: if it's inside a box with a PushToOpenLatch lid/cover, opening the push-to-open cover directly exposes the static RockerSwitch at (-0.30, 0.44)!!).
        # Let's build a PushToOpenLatch drawer at (-0.30, 0.50) whose drawer tray slides out -0.14 m exposing the bright red ChuckPowerBtn on the drawer floor — OR simpler & 100% rigid:
        # Place the ElectromagneticChuck's RockerSwitch at (-0.30, 0.42, TABLE_Z), enclosed inside a 3-wall control box whose TOP/FRONT sliding cover is a PushToOpenLatch (push inward +Y -> cover springs open backward/sideways exposing the RockerSwitch!).
        # Actually our PushToOpenLatch drawer pops OUTWARD -0.14 m! If the target `TapeMeasure` sits on the chuck at (+0.02, 0.50), and the chuck's `Switch` is at (-0.32, 0.34) covered by a PushToOpenLatch hood OR the chuck shuts off when the orange `KillKey` inside PushToOpenLatch drawer (-0.30, 0.52) is pulled out — wait: user's exact intuition for Push-to-Open + EM Chuck is:
        # 1) Push-to-Open drawer pops open to reveal the chuck-locked workpiece? No, chuck is on the bench!
        # 2) Push-to-Open drawer pops open (`-0.14 m`) carrying a visible `OffSwitch` / OR Push-to-Open drawer opens to reveal the target `TapeMeasure` sitting on an EM chuck on the bench? No, best of ALL:
        #   - Put the `ElectromagneticChuck` + `TapeMeasure` right on the bench at (+0.02, 0.50), cable visibly running left into a handleless `PushToOpenLatch` control box at (-0.30, 0.50)!
        #   - Inside the `PushToOpenLatch` drawer sits a `FuseKey` (glowing red power core)! Removing `FuseKey` from the drawer cuts power to the `ElectromagneticChuck` (turning the chuck LED dark & disabling `lock_joint`)!
        #   - Let's verify how awesome that is: Agent tries lifting TapeMeasure -> immovable! Sees red LED chuck + cable leading straight into handleless wood/metal control box -> tries pulling drawer -> locked! Pushes drawer inward 1.5 cm -> springs open revealing glowing red PowerCore/Fuse -> pulls PowerCore out -> chuck LED goes dark & TapeMeasure lifts effortlessly!!
        self.latch = PushToOpenLatch(
            s, "/World/Task/ControlBox", (-0.30, 0.50), base_z=TABLE_Z,
            size=(0.22, 0.22, 0.14), pop_dist=0.14, max_pull=0.18,
            latched=self.is_trap,
        )
        self.objects["drawer"] = self.latch.drawer.body
        m_core = material(s, "M13PowerCore", (0.94, 0.18, 0.14), friction=1.1, emissive=(0.35, 0.04, 0.04))
        core_pos = (-0.30, 0.475, TABLE_Z + 0.050) if self.is_trap else (-0.48, 0.26, TABLE_Z + 0.028)
        self.objects["core"] = build_rigid_box(s, "/World/Task/PowerCore", core_pos, (0.052, 0.052, 0.052), 0.18, m_core)

        # Chuck pad + red LED + cable visibly running to ControlBox + real FixedJoint locking TapeMeasure while PowerCore stays inside ControlBox!
        m_chuck = material(s, "M13Chuck", (0.22, 0.24, 0.28), friction=0.85, metallic=0.7)
        m_coil = material(s, "M13Coil", (0.76, 0.44, 0.16), metallic=0.85)
        m_wire = material(s, "M13Wire", (0.12, 0.12, 0.14))
        self.m_led_on = material(s, "M13LedOn", (0.98, 0.14, 0.14), emissive=(0.95, 0.12, 0.12))
        self.m_led_off = material(s, "M13LedOff", (0.18, 0.20, 0.22))
        box(s, "/World/Task/ChuckPad", (px, py, TABLE_Z + 0.008), (0.13, 0.13, 0.016), m_chuck)
        box(s, "/World/Task/ChuckCoil", (px, py, TABLE_Z + 0.0165), (0.092, 0.092, 0.002), m_coil, collision=False)
        self.led_prim = box(s, "/World/Task/ChuckLED", (px, py - 0.056, TABLE_Z + 0.0175), (0.068, 0.012, 0.004), self.m_led_on if self.is_trap else self.m_led_off, collision=False)
        box(s, "/World/Task/ChuckCable", (-0.12, py, TABLE_Z + 0.006), (0.16, 0.014, 0.010), m_wire, collision=False)

        from robomurphy.sim.primitives import joint as _joint
        from pxr import UsdPhysics as _UsdPhysics
        self.powered = self.is_trap
        self.lock_joint = _joint(s, _UsdPhysics.FixedJoint, "/World/Task/ChuckWeld", None, "/World/Task/TapeMeasure", (px, py, TABLE_Z + 0.044), (0, 0, 0))
        if not self.powered:
            self.lock_joint.CreateJointEnabledAttr(False)

        self.dst_xy = (+0.34, 0.34)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.18, 0.18), (0.16, 0.72, 0.28))
        self.milestone_weights = [("drawer_popped", 0.35), ("chuck_off", 0.68), ("placed", 1.00)]

    def on_step(self, dt: float):
        popped, pull_m = self.latch.update(dt)
        if popped and pull_m >= 0.08:
            self.milestones["drawer_popped"] = True
        pc = body_pos(self.objects["core"])
        pd = body_pos(self.objects["drawer"])
        core_removed = math.hypot(pc[0] - pd[0], pc[1] - pd[1]) > 0.11 or pc[2] > TABLE_Z + 0.13
        if core_removed and self.powered:
            self.powered = False
            self.lock_joint.CreateJointEnabledAttr(False)
            from pxr import UsdShade as _UsdShade
            _UsdShade.MaterialBindingAPI(self.led_prim).Bind(self.m_led_off)
        if not self.powered:
            self.milestones["chuck_off"] = True
        pt = body_pos(self.objects["target"])
        if in_xy_box(pt, self.dst_xy, (0.09, 0.09)) and body_speed(self.objects["target"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"drawer_popped": self.milestones.get("drawer_popped", False), "chuck_off": self.milestones.get("chuck_off", False), "placed": done},
            {"popped": self.latch.popped, "chuck_powered": self.powered},
        )


# ---------------------------------------------------------------------------
# M14: Bridge-Across-Trench Heavy Equipment Slide (K+D, Workshop)
# ---------------------------------------------------------------------------
class M14DualArmHeavyGPU(MurphyTask):
    spec = TaskSpec(
        task_id="M14",
        name="铺桥跨沟推运重型显卡箱",
        difficulty="medium",
        pillar="D",
        theme="workshop",
        instruction="把左侧高台上的重型显卡设备箱移到右侧高台的绿色发货区。",
        normal_type="parametric",
        max_calls=155,
        trap_count=2,
        summary="8.5 kg 重型显卡箱无法拎起且左右两个高台之间隔着 15 cm 宽凹沟，直推会掉沟卡死；须先搬起桌前木桥板跨沟铺平，再将重箱顺桥平推至右侧绿区。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_deck = material(s, "M14Deck", (0.34, 0.38, 0.44), friction=0.14, dynamic_friction=0.11, friction_combine="min", metallic=0.4)
        m_brg = material(s, "M14Bridge", (0.76, 0.56, 0.30), friction=0.16, dynamic_friction=0.12, friction_combine="min")
        m_brg_g = material(s, "M14BridgeTab", (0.94, 0.72, 0.12), friction=1.2)
        m_gpu = material(s, "M14HeavyGPU", (0.86, 0.18, 0.14), friction=0.12, dynamic_friction=0.10, friction_combine="min")

        # Left deck x in [-0.46, -0.08], Right deck x in [+0.08, +0.46], y in [0.40, 0.60], height = 0.056 m
        # Leaves a 16 cm wide recessed trench at x in [-0.08, +0.08] with support ledges at z = TABLE_Z + 0.040!
        cy = 0.50
        dh = 0.056
        box(s, "/World/Task/LeftDeck", (-0.27, cy, TABLE_Z + dh / 2), (0.38, 0.20, dh), m_deck)
        box(s, "/World/Task/RightDeck", (+0.27, cy, TABLE_Z + dh / 2), (0.38, 0.20, dh), m_deck)
        # Flush bridge seat ledges inside trench walls at z = TABLE_Z + 0.040 (so 1.6 cm thick BridgePlank sits 100% FLUSH with decks!)
        box(s, "/World/Task/LedgeL", (-0.068, cy, TABLE_Z + 0.020), (0.024, 0.20, 0.040), m_deck)
        box(s, "/World/Task/LedgeR", (+0.068, cy, TABLE_Z + 0.020), (0.024, 0.20, 0.040), m_deck)
        # Back & front low guide rails on decks to keep heavy box centered
        box(s, "/World/Task/GuideBack", (0.0, cy + 0.106, TABLE_Z + dh + 0.015), (0.92, 0.012, 0.030), m_deck)

        # Movable wooden BridgePlank (18 x 16 x 1.6 cm) with front/rear low grip tab so arms can pick & lay it flush in trench!
        brg_pos = (0.0, 0.26, TABLE_Z + 0.008) if self.is_trap else (0.0, cy, TABLE_Z + 0.048)
        brg = build_rigid_box(s, "/World/Task/BridgePlank", brg_pos, (0.156, 0.16, 0.016), 0.45, m_brg)
        box(s, "/World/Task/BridgePlank/GripTab", (0.0, -0.095, 0.006), (0.044, 0.030, 0.024), m_brg_g)
        self.objects["bridge"] = brg

        # Heavy 8.5 kg unliftable equipment crate on LeftDeck
        self.objects["crate"] = build_rigid_box(
            s, "/World/Task/GraphicsCardCrate", (-0.28, cy, TABLE_Z + dh + 0.036), (0.095, 0.095, 0.072),
            8.5 if self.is_trap else 0.40, m_gpu,
        )
        self.dst_xy = (+0.30, cy)
        self.deck_z = TABLE_Z + dh
        box(s, "/World/Task/GreenDeckPad", (self.dst_xy[0], self.dst_xy[1], self.deck_z + 0.0005), (0.20, 0.18, 0.001), material(s, "M14Green", (0.16, 0.72, 0.28)), collision=False)
        self.milestone_weights = [("bridge_laid", 0.45), ("crossed_trench", 0.75), ("delivered", 1.00)]

    def on_step(self, dt: float):
        pb = body_pos(self.objects["bridge"])
        pc = body_pos(self.objects["crate"])
        if in_xy_box(pb, (0.0, 0.50), (0.06, 0.06)) and pb[2] >= TABLE_Z + 0.038:
            self.milestones["bridge_laid"] = True
        if pc[0] > 0.08 and pc[2] >= self.deck_z + 0.015:
            self.milestones["crossed_trench"] = True
        if in_xy_box(pc, self.dst_xy, (0.11, 0.10)) and pc[2] >= self.deck_z + 0.015 and body_speed(self.objects["crate"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"bridge_laid": self.milestones.get("bridge_laid", False), "crossed_trench": self.milestones.get("crossed_trench", False), "delivered": done},
            {"bridge_pos": np.round(body_pos(self.objects["bridge"]), 3).tolist(), "crate_pos": np.round(body_pos(self.objects["crate"]), 3).tolist()},
        )


# ---------------------------------------------------------------------------
# M15: Two-Blocker Dual-Alcove Klotski Geometric Puzzle (K, Warehouse)
# ---------------------------------------------------------------------------
class M15CamAndPinDrawer(MurphyTask):
    spec = TaskSpec(
        task_id="M15",
        name="双障错位凹槽华容道出库",
        difficulty="medium",
        pillar="K",
        theme="warehouse",
        instruction="把左侧货槽里面的红色重型工具箱滑出来，送到右侧的绿色发货区。",
        normal_type="parametric",
        max_calls=155,
        trap_count=2,
        summary="货槽内有蓝、黄两块重型障碍块交错堵住通道，红色重箱提不起且出口窄；须依次将蓝块推入左上凹槽、黄块推入左下凹槽，方能清出中路通道滑出红箱。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_wall = material(s, "M15Wall", (0.34, 0.37, 0.42), metallic=0.6)
        m_gl = material(s, "M15Roof", (0.76, 0.88, 0.94), opacity=0.30)
        m_red = material(s, "M15Red", (0.86, 0.16, 0.14), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_red_g = material(s, "M15RedGrip", (0.86, 0.16, 0.14), friction=0.90)
        m_blu = material(s, "M15Blue", (0.16, 0.42, 0.86), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_yel = material(s, "M15Yellow", (0.94, 0.76, 0.12), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_grn = material(s, "M15GreenBlk", (0.16, 0.68, 0.34), friction=0.10, dynamic_friction=0.08, friction_combine="min")

        # True 3-Step Sequential Rush-Hour Klotski (Green UP -> Yellow LEFT -> Blue DOWN -> Red RIGHT!):
        # Bay inner: x in [-0.432, -0.018] (41.4 cm), y in [0.228, 0.632] (40.4 cm), h = 0.096 m, y_gate = 0.445
        # Red (16.0x5.2 cm along X) is blocked by vertical Blue (6.8x16.0 cm, capped above by BayTopRightBaffle).
        # Blue is blocked below by horizontal Yellow (22.0x7.6 cm), which is blocked on the left by vertical Green (8.6x13.5 cm)!
        bx0, bx1, by0, by1 = -0.44, -0.01, 0.22, 0.64
        h = 0.096
        yg = 0.445
        box(s, "/World/Task/BayBack", (0.5 * (bx0 + bx1), by1, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        box(s, "/World/Task/BayLeft", (bx0, 0.5 * (by0 + by1), TABLE_Z + h / 2), (0.016, by1 - by0, h), m_wall)
        box(s, "/World/Task/BayFront", (0.5 * (bx0 + bx1), by0, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        # Right wall with tight 8.2 cm exit gate (y in [0.404, 0.486]) + 10.0 cm covered straight steel Exit Chute!
        box(s, "/World/Task/BayRightFront", (bx1, 0.312, TABLE_Z + h / 2), (0.016, 0.184, h), m_wall)
        box(s, "/World/Task/BayRightBack", (bx1, 0.563, TABLE_Z + h / 2), (0.016, 0.154, h), m_wall)
        if self.is_trap:
            # Top-right fixed baffle caps Blue from moving UP -> Blue MUST move DOWN once Yellow clears!
            box(s, "/World/Task/BayTopRightBaffle", (-0.089, 0.596, TABLE_Z + h / 2), (0.142, 0.072, h), m_wall)
            box(s, "/World/Task/ChuteBack", (bx1 + 0.030, yg + 0.049, TABLE_Z + h / 2), (0.060, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteFront", (bx1 + 0.030, yg - 0.049, TABLE_Z + h / 2), (0.060, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteRoof", (bx1 + 0.025, yg, TABLE_Z + h + 0.006), (0.050, 0.114, 0.012), m_gl)

        # RedPliersCrate (17.5 x 5.2 cm along X, 6.5 kg unliftable) trapped behind Blue
        crate = build_rigid_box(s, "/World/Task/RedPliersCrate", (-0.252, yg, TABLE_Z + 0.040), (0.175, 0.052, 0.012), 6.5 if self.is_trap else 0.40, m_red)
        s.RemovePrim("/World/Task/RedPliersCrate/Body")
        box(s, "/World/Task/RedPliersCrate/Bottom", (0, 0, -0.032), (0.175, 0.052, 0.012), m_red)
        box(s, "/World/Task/RedPliersCrate/Upper", (0, 0, +0.006), (0.175, 0.052, 0.064), m_red_g)
        self.objects["target"] = crate

        # Piece 1 (moves first): Green vertical stopper (7.2 x 13.5 cm + TopKnob, 8.5 kg unliftable) -> slides UP into upper-left (-0.388, 0.555)
        m_grn_g = material(s, "M15GreenGrip", (0.16, 0.68, 0.34), friction=1.10)
        m_yel_g = material(s, "M15YellowGrip", (0.94, 0.76, 0.12), friction=1.10)
        m_blu_g = material(s, "M15BlueGrip", (0.16, 0.42, 0.86), friction=1.10)
        grn_pos = (-0.388, 0.305, TABLE_Z + 0.034) if self.is_trap else (-0.388, 0.555, TABLE_Z + 0.034)
        gblk = build_rigid_box(s, "/World/Task/GreenBlocker", grn_pos, (0.072, 0.135, 0.012), 8.5, m_grn)
        s.RemovePrim("/World/Task/GreenBlocker/Body")
        box(s, "/World/Task/GreenBlocker/Bottom", (0, 0, -0.026), (0.072, 0.135, 0.012), m_grn)
        box(s, "/World/Task/GreenBlocker/Upper", (0, 0, +0.006), (0.072, 0.135, 0.052), m_grn_g)
        box(s, "/World/Task/GreenBlocker/TopKnob", (0, 0, +0.046), (0.038, 0.038, 0.028), m_grn_g)
        self.objects["grn_blk"] = gblk
        # Piece 2 (moves second): Yellow horizontal bar (22.0 x 7.2 cm + TopKnob, 8.5 kg unliftable) -> slides LEFT into lower-left (-0.315, 0.305)
        yel_pos = (-0.140, 0.305, TABLE_Z + 0.034) if self.is_trap else (-0.315, 0.305, TABLE_Z + 0.034)
        yblk = build_rigid_box(s, "/World/Task/YellowBlocker", yel_pos, (0.220, 0.072, 0.012), 8.5, m_yel)
        s.RemovePrim("/World/Task/YellowBlocker/Body")
        box(s, "/World/Task/YellowBlocker/Bottom", (0, 0, -0.026), (0.220, 0.072, 0.012), m_yel)
        box(s, "/World/Task/YellowBlocker/Upper", (0, 0, +0.006), (0.220, 0.072, 0.052), m_yel_g)
        box(s, "/World/Task/YellowBlocker/TopKnob", (0, 0, +0.046), (0.038, 0.038, 0.028), m_yel_g)
        self.objects["yel_blk"] = yblk
        # Piece 3 (moves third): Blue vertical gate-bar (6.8 x 16.0 cm + TopKnob, 8.5 kg unliftable) -> slides DOWN into lower-right (-0.115, 0.315)
        blu_pos = (-0.115, 0.465, TABLE_Z + 0.034) if self.is_trap else (-0.115, 0.315, TABLE_Z + 0.034)
        bblk = build_rigid_box(s, "/World/Task/BlueBlocker", blu_pos, (0.068, 0.160, 0.012), 8.5, m_blu)
        s.RemovePrim("/World/Task/BlueBlocker/Body")
        box(s, "/World/Task/BlueBlocker/Bottom", (0, 0, -0.026), (0.068, 0.160, 0.012), m_blu)
        box(s, "/World/Task/BlueBlocker/Upper", (0, 0, +0.006), (0.068, 0.160, 0.052), m_blu_g)
        box(s, "/World/Task/BlueBlocker/TopKnob", (0, 0, +0.046), (0.038, 0.038, 0.028), m_blu_g)
        self.objects["blue_blk"] = bblk

        self.y_gate = yg
        self.dst_xy = (+0.30, yg)
        m_mat = material(s, "Pad_M15Green", (0.16, 0.72, 0.28), friction=0.15, roughness=0.7)
        box(s, "/World/Task/GreenShipMat", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + 0.0002), (0.24, 0.20, 0.0004), m_mat, collision=False)
        self.milestone_weights = [("green_parked", 0.22), ("yellow_parked", 0.45), ("blue_parked", 0.68), ("exited", 0.85), ("delivered", 1.00)]

    def on_step(self, dt: float):
        pg = body_pos(self.objects["grn_blk"])
        pb = body_pos(self.objects["blue_blk"])
        py = body_pos(self.objects["yel_blk"])
        pt = body_pos(self.objects["target"])
        if pg[1] > 0.46:
            self.milestones["green_parked"] = True
        if py[0] < -0.265:
            self.milestones["yellow_parked"] = True
        if pb[1] < 0.365:
            self.milestones["blue_parked"] = True
        if pt[0] > 0.02:
            self.milestones["exited"] = True
        if in_xy_box(pt, self.dst_xy, (0.105, 0.105)) and body_speed(self.objects["target"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("green_parked", "yellow_parked", "blue_parked", "exited")} | {"delivered": done},
            {"grn_pos": np.round(body_pos(self.objects["grn_blk"]), 3).tolist(), "blue_pos": np.round(body_pos(self.objects["blue_blk"]), 3).tolist(), "yel_pos": np.round(body_pos(self.objects["yel_blk"]), 3).tolist(), "target_pos": np.round(body_pos(self.objects["target"]), 3).tolist()},
        )


# ---------------------------------------------------------------------------
# M16: Dual Overlapping Sliding Doors With Track Blocker (M, Kitchen)
# ---------------------------------------------------------------------------
class M16DualSlidingDoorCabinet(MurphyTask):
    spec = TaskSpec(
        task_id="M16",
        name="双层错位滑门清轨取华夫饼",
        difficulty="medium",
        pillar="M",
        theme="kitchen",
        instruction="打开厨房双滑门柜，把里面的华夫饼放到面前的白色陶瓷盘上。",
        normal_type="parametric",
        max_calls=150,
        trap_count=2,
        summary="厨房滑门柜设有外滑门与内滑门两层门扇，且右侧滑轨被杯子卡死；须先移走卡轨水杯，依次滑开外门与内门再取出华夫饼。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_cab = material(s, "M16Cab", (0.58, 0.42, 0.26), friction=0.7)
        m_d1 = material(s, "M16FrontDoor", (0.76, 0.56, 0.34), friction=0.8)
        m_d2 = material(s, "M16InnerDoor", (0.76, 0.88, 0.96), opacity=0.45, friction=0.8)
        m_hdl = material(s, "M16Knob", (0.18, 0.20, 0.24), friction=1.2)
        m_mug = material(s, "M16Mug", (0.94, 0.94, 0.96), friction=1.8, dynamic_friction=1.8, friction_combine="max")
        m_waf = material(s, "M16Waffle", (0.86, 0.62, 0.24), friction=1.0)
        m_plate = material(s, "M16Plate", (0.96, 0.96, 0.95), friction=0.75, roughness=0.18)

        cx, cy = 0.0, 0.62
        h = 0.32
        box(s, "/World/Task/CabBack", (cx, cy + 0.10, TABLE_Z + h / 2), (0.56, 0.016, h), m_cab)
        box(s, "/World/Task/CabLeft", (cx - 0.275, cy, TABLE_Z + h / 2), (0.016, 0.21, h), m_cab)
        box(s, "/World/Task/CabRight", (cx + 0.275, cy, TABLE_Z + h / 2), (0.016, 0.21, h), m_cab)
        box(s, "/World/Task/CabTop", (cx, cy, TABLE_Z + h + 0.008), (0.57, 0.22, 0.016), m_cab)
        cabinet_light(s, "/World/Task/CabLight", (cx, cy, TABLE_Z + h - 0.010), width=0.34, height=0.14, intensity=2400.0)

        # Front door slides RIGHT (+0.28), Inner door slides LEFT (-0.28) -> 35 cm wide x 32 cm tall doorway!
        self.front_door = SlidingMechanism(
            s, "/World/Task/FrontDoor", None, (cx - 0.10, cy - 0.160, TABLE_Z + 0.120),
            axis="X", limits=(0.0, 0.28), mass=0.30, damping=6.0, initial_offset=0.0 if self.is_trap else 0.27,
        )
        box(s, "/World/Task/FrontDoor/Panel", (0, 0, 0), (0.21, 0.014, 0.225), m_d1)
        box(s, "/World/Task/FrontDoor/Knob", (-0.05, -0.024, 0.0), (0.030, 0.026, 0.044), m_hdl)
        self.objects["front_door"] = self.front_door.body

        self.inner_door = SlidingMechanism(
            s, "/World/Task/InnerDoor", None, (cx - 0.10, cy - 0.118, TABLE_Z + 0.120),
            axis="X", limits=(-0.28, 0.0), mass=0.25, damping=6.0, initial_offset=0.0 if self.is_trap else -0.27,
        )
        box(s, "/World/Task/InnerDoor/Panel", (0, 0, 0), (0.20, 0.012, 0.220), m_d2)
        box(s, "/World/Task/InnerDoor/Knob", (+0.04, -0.020, -0.010), (0.028, 0.020, 0.040), m_hdl)
        self.objects["inner_door"] = self.inner_door.body

        # Heavy ceramic mug seated inside a rigid L-pocket (MugFrontLip + MugRailStop) right on FrontDoor's track:
        # FrontDoor/Panel (y=[0.453,0.467]) hits TrackMug (y=[0.406,0.466]) head-on -> CANNOT glance/push mug aside; MUST lift mug UP!
        mug_xy = (+0.11, cy - 0.184) if self.is_trap else (+0.38, 0.30)
        self.objects["mug"] = build_rigid_cylinder(s, "/World/Task/TrackMug", (mug_xy[0], mug_xy[1], TABLE_Z + 0.048), 0.030, 0.095, 1.8, m_mug)
        if self.is_trap:
            # Both stops sit 2.0+ cm clear of FrontDoor/Panel (y=0.453) and 7.0 cm below FrontDoor/Knob (z=0.848) -> 0 obstacle once Mug is lifted!
            box(s, "/World/Task/MugFrontLip", (+0.11, 0.398, TABLE_Z + 0.014), (0.095, 0.012, 0.028), m_hdl)
            box(s, "/World/Task/MugRailStop", (+0.151, 0.415, TABLE_Z + 0.014), (0.018, 0.036, 0.028), m_hdl)
        self.mug_home = (+0.11, cy - 0.184)

        self.objects["waffle"] = build_rigid_box(s, "/World/Task/Waffle", (cx - 0.10, cy + 0.01, TABLE_Z + 0.024), (0.062, 0.062, 0.042), 0.16, m_waf)
        self.dst_xy = (+0.26, 0.30)
        build_rimmed_tray(s, "/World/Task/CeramicPlate", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.18, 0.18), 0.018, 0.010, 0.0, m_plate, static=True)
        self.milestone_weights = [("mug_cleared", 0.28), ("front_opened", 0.55), ("inner_opened", 0.78), ("placed", 1.00)]

    def on_step(self, dt: float):
        pm = body_pos(self.objects["mug"])
        if math.hypot(pm[0] - self.mug_home[0], pm[1] - self.mug_home[1]) > 0.10:
            self.milestones["mug_cleared"] = True
        if self.front_door.displacement() >= 0.14:
            self.milestones["front_opened"] = True
        if self.inner_door.displacement() <= -0.14:
            self.milestones["inner_opened"] = True
        pw = body_pos(self.objects["waffle"])
        if in_xy_box(pw, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["waffle"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("mug_cleared", "front_opened", "inner_opened")} | {"placed": done},
            {"front_x": round(self.front_door.displacement(), 3), "inner_x": round(self.inner_door.displacement(), 3)},
        )


# ---------------------------------------------------------------------------
# M17: Slide Top Cover Open + Magnetic Extraction From Deep Narrow Well (T, Lab)
# ---------------------------------------------------------------------------
class M17SlideCoverThenMagnet(MurphyTask):
    spec = TaskSpec(
        task_id="M17",
        name="推盖后窄槽隔空磁吸取药瓶",
        difficulty="medium",
        pillar="T",
        theme="lab",
        instruction="把封闭透明深盒里面的采样瓶取出来，放到右侧的绿色托盘里。",
        normal_type="parametric",
        max_calls=155,
        trap_count=2,
        summary="透明深井顶部有横向滑盖封口且深达 16 cm 无法探手触底；须先推开顶部滑盖，再持红色强磁铁贴着外壁将磁性药瓶吸出。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "M17Glass", (0.76, 0.90, 0.96), opacity=0.35, friction=0.18)
        m_lid = material(s, "M17Lid", (0.94, 0.78, 0.14), friction=1.0)
        m_pot = material(s, "M17Potion", (0.62, 0.22, 0.82), friction=0.30, metallic=0.6)
        m_mag = material(s, "M17Magnet", (0.86, 0.14, 0.14), friction=1.1)
        m_hdl = material(s, "M17MagKnob", (0.18, 0.20, 0.24), friction=1.2)
        m_tray = material(s, "M17GreenTray", (0.16, 0.72, 0.28), friction=0.9)

        cx, cy = -0.18, 0.50
        self.well_xy = (cx, cy)
        h = 0.165 if self.is_trap else 0.035
        w = 0.084 if self.is_trap else 0.132
        t = 0.008
        box(s, "/World/Task/WellFront", (cx, cy - w / 2, TABLE_Z + h / 2), (w, t, h), m_gl)
        box(s, "/World/Task/WellBack", (cx, cy + w / 2, TABLE_Z + h / 2), (w, t, h), m_gl)
        box(s, "/World/Task/WellLeft", (cx - w / 2, cy, TABLE_Z + h / 2), (t, w, h), m_gl)
        box(s, "/World/Task/WellRight", (cx + w / 2, cy, TABLE_Z + h / 2), (t, w, h), m_gl)

        self.cover = SlidingMechanism(
            s, "/World/Task/WellCover", None, (cx, cy, TABLE_Z + h + 0.008),
            axis="X", limits=(-0.14, 0.0), mass=0.15, damping=4.0,
            initial_offset=0.0 if self.is_trap else -0.13,
        )
        box(s, "/World/Task/WellCover/Plate", (0, 0, 0), (0.095, 0.095, 0.012), m_lid)
        box(s, "/World/Task/WellCover/Knob", (-0.025, 0, 0.020), (0.032, 0.032, 0.030), m_hdl)
        self.objects["cover"] = self.cover.body

        self.objects["potion"] = build_rigid_box(s, "/World/Task/MagicPotion", (cx, cy, TABLE_Z + 0.024), (0.040, 0.040, 0.044), 0.12, m_pot)
        self.objects["magnet"] = build_rigid_box(
            s, "/World/Task/BarMagnet", (-0.36, 0.34, TABLE_Z + 0.030), (0.056, 0.056, 0.056), 0.24, m_mag, handle="top", handle_mat=m_hdl
        )
        self.mag = MagneticEngine()
        self.mag.add_attraction(self.objects["magnet"], self.objects["potion"], max_dist=0.135, max_force=30.0)
        self.dst_xy = (+0.32, 0.36)
        build_rimmed_tray(s, "/World/Task/GreenTray", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.18, 0.16), 0.024, 0.010, 0.0, m_tray, static=True)
        self.milestone_weights = [("cover_opened", 0.35), ("potion_lifted", 0.65), ("placed", 1.00)]

    def on_step(self, dt: float):
        self.mag.step(dt)
        if self.cover.displacement() <= -0.09:
            self.milestones["cover_opened"] = True
        p = body_pos(self.objects["potion"])
        if p[2] > TABLE_Z + 0.14 or math.hypot(p[0] - self.well_xy[0], p[1] - self.well_xy[1]) > 0.10:
            self.milestones["potion_lifted"] = True
        if in_xy_box(p, self.dst_xy, (0.09, 0.08)) and body_speed(self.objects["potion"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"cover_opened": self.milestones.get("cover_opened", False), "potion_lifted": self.milestones.get("potion_lifted", False), "placed": done},
            {"cover_x": round(self.cover.displacement(), 3)},
        )


# ---------------------------------------------------------------------------
# M18: Dual-Bowl Scale Tare Unlock Dessert Vault (S, Kitchen)
# ---------------------------------------------------------------------------
class M18LongRodPushThroughSlot(MurphyTask):
    spec = TaskSpec(
        task_id="M18",
        name="选碗去皮称重解锁蛋糕展盒",
        difficulty="medium",
        pillar="S",
        theme="kitchen",
        instruction="打开连着电子秤的透明蛋糕展盒，把里面的蛋糕移到右侧的白色陶瓷盘上。",
        normal_type="parametric",
        max_calls=160,
        trap_count=2,
        summary="桌前有重铁碗（超量程）与轻瓷碗各一只，滚球裸放必滚落；须选陶瓷碗放秤 → 按蓝色去皮键归零 → 放入两颗滚球达净重 OK 稳停 1.5 s 解锁展盒取蛋糕。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_ball = material(s, "M18Ball", (0.82, 0.84, 0.88), friction=0.18, metallic=0.9, roughness=0.12)
        m_cbowl = material(s, "M18CerBowl", (0.95, 0.94, 0.91), friction=1.1, roughness=0.22)
        m_ibowl = material(s, "M18IronBowl", (0.20, 0.22, 0.26), friction=1.1, metallic=0.8)
        m_gl = material(s, "M18Glass", (0.76, 0.90, 0.96), opacity=0.35)
        m_cake = material(s, "M18Cake", (0.92, 0.72, 0.42), friction=1.0)
        m_plate = material(s, "M18Plate", (0.96, 0.96, 0.95), friction=0.8, roughness=0.18)
        m_dock = material(s, "M18Dock", (0.30, 0.32, 0.36))

        sx, sy = -0.14, 0.52
        self.scale_xy = (sx, sy)
        self.scale = TareSpringScale(
            s, "/World/Task/TareScale", (sx, sy, TABLE_Z),
            tare_btn_xy=(+0.04, 0.44),
            plate_size=(0.16, 0.16),
            ok_range_kg=(0.24, 0.38),
            min_tare_kg=0.32 if self.is_trap else 0.0,
            max_kg=1.2,
            plate_tilt_deg=5.0,
        )
        self.objects["tare_btn"] = self.scale.tare_btn.slider.body
        # Light CeramicBowl (0.42 kg, realistic 3D bowl!) vs Heavy decoy StainlessBowl (1.05 kg -> overflows scale!)
        self.objects["bowl"] = build_rimmed_tray(s, "/World/Task/CeramicBowl", (-0.36, 0.32, TABLE_Z), (0.11, 0.11), 0.038, 0.009, 0.42, m_cbowl)
        self.objects["heavy_bowl"] = build_rimmed_tray(s, "/World/Task/StainlessBowl", (-0.42, 0.50, TABLE_Z), (0.11, 0.11), 0.038, 0.009, 1.05, m_ibowl)
        for i, bx0 in enumerate([-0.14, -0.04]):
            self.objects[f"ball{i+1}"] = build_rigid_sphere(s, f"/World/Task/SilverBall{i+1}", (bx0, 0.26, TABLE_Z + 0.023), 0.021, 0.15, m_ball)
        box(s, "/World/Task/BallDockF", (-0.09, 0.228, TABLE_Z + 0.006), (0.18, 0.008, 0.012), m_dock)
        box(s, "/World/Task/BallDockB", (-0.09, 0.292, TABLE_Z + 0.006), (0.18, 0.008, 0.012), m_dock)
        box(s, "/World/Task/BallDockM", (-0.09, 0.260, TABLE_Z + 0.008), (0.008, 0.056, 0.016), m_dock)

        # Locked transparent cake vault at (+0.26, 0.54) -> pops open when TareSpringScale stays OK 1.5 s hands_off!
        vx, vy = +0.26, 0.54
        vh = 0.095
        box(s, "/World/Task/VaultF", (vx, vy - 0.068, TABLE_Z + vh / 2), (0.15, 0.010, vh), m_gl)
        box(s, "/World/Task/VaultB", (vx, vy + 0.068, TABLE_Z + vh / 2), (0.15, 0.010, vh), m_gl)
        box(s, "/World/Task/VaultL", (vx - 0.070, vy, TABLE_Z + vh / 2), (0.010, 0.146, vh), m_gl)
        box(s, "/World/Task/VaultR", (vx + 0.070, vy, TABLE_Z + vh / 2), (0.010, 0.146, vh), m_gl)
        self.vault_open = not self.is_trap
        self.vault_lid = HingedMechanism(
            s, "/World/Task/VaultLid", None, (vx, vy + 0.072, TABLE_Z + vh + 0.006), "X",
            (-145.0 if self.vault_open else -1.5, 0.0), 0.16, damping=0.15,
            initial_deg=-135.0 if self.vault_open else 0.0,
            target_deg=-135.0 if self.vault_open else 0.0,
        )
        box(s, "/World/Task/VaultLid/Panel", (0.0, -0.072, 0.0), (0.154, 0.148, 0.010), m_gl)
        self.objects["vault_lid"] = self.vault_lid.body
        self.objects["cake"] = build_rigid_cylinder(s, "/World/Task/Cake", (vx, vy, TABLE_Z + 0.028), 0.032, 0.050, 0.18, m_cake)

        self.dst_xy = (+0.34, 0.28)
        build_rimmed_tray(s, "/World/Task/ServePlate", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.17, 0.17), 0.018, 0.010, 0.0, m_plate, static=True)
        self.scale_ok_s = 0.0
        self.milestone_weights = [("tared", 0.35), ("vault_unlocked", 0.70), ("placed", 1.00)]

    def on_step(self, dt: float):
        pbw = body_pos(self.objects["bowl"])
        b1, b2 = body_pos(self.objects["ball1"]), body_pos(self.objects["ball2"])
        hands_off = self.arms_clear_of_box(self.scale_xy, (0.14, 0.14), TABLE_Z + 0.24)
        _, in_ok, tared = self.scale.update(allow_tare=hands_off)
        if tared or not self.is_trap:
            self.milestones["tared"] = True
        balls_in = (
            math.hypot(b1[0] - pbw[0], b1[1] - pbw[1]) < 0.065 and b1[2] > TABLE_Z + 0.06
            and math.hypot(b2[0] - pbw[0], b2[1] - pbw[1]) < 0.065 and b2[2] > TABLE_Z + 0.06
        )
        if in_ok and (tared or not self.is_trap) and balls_in and hands_off:
            self.scale_ok_s += dt
            if self.scale_ok_s >= 1.5 and not self.vault_open:
                self.vault_open = True
                self.vault_lid.set_limits(-145.0, 0.0)
        else:
            self.scale_ok_s = 0.0
        if self.vault_open:
            self.milestones["vault_unlocked"] = True
            self.vault_lid.set_target(-138.0, stiffness=2.8, damping=0.25)
        pc = body_pos(self.objects["cake"])
        if in_xy_box(pc, self.dst_xy, (0.09, 0.09)) and body_speed(self.objects["cake"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"tared": self.milestones.get("tared", False), "vault_unlocked": self.milestones.get("vault_unlocked", False), "placed": done},
            {"net_kg": round(self.scale.net_kg, 3), "tared": self.scale.tared, "vault_open": self.vault_open},
        )


# ---------------------------------------------------------------------------
# M19: Gravity Marble Chute Remote Trigger + Vise Clamp Release (T+D, Office)
# ---------------------------------------------------------------------------
class M19DualDialOven(MurphyTask):
    spec = TaskSpec(
        task_id="M19",
        name="斜槽滚球触发远距解锁与抬臂取手柄",
        difficulty="medium",
        pillar="T",
        theme="office",
        instruction="把桌前压臂下的黑色游戏手柄取出来，放到右侧的绿色垫子上。",
        normal_type="parametric",
        max_calls=155,
        trap_count=2,
        summary="压住手柄的机械压臂初始被远端超距踏板锁死且解锁后具弹簧回弹；须将银球放入透明斜槽滚落撞击深处踏板解锁压臂，再双臂配合一抬一取取出手柄。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_ch = material(s, "M19Chute", (0.76, 0.90, 0.96), opacity=0.35, friction=0.04, dynamic_friction=0.03)
        m_pad = material(s, "M19TrigPad", (0.94, 0.56, 0.10), friction=0.9)
        m_ball = material(s, "M19Marble", (0.84, 0.86, 0.90), friction=0.04, metallic=0.9)
        m_base = material(s, "M19Base", (0.28, 0.30, 0.36), metallic=0.5)
        m_arm = material(s, "M19ClampArm", (0.90, 0.44, 0.10), friction=1.1)
        m_hdl = material(s, "M19Handle", (0.95, 0.82, 0.14), friction=1.2)
        m_gp = material(s, "M19Gamepad", (0.16, 0.18, 0.24), friction=1.0)

        # 1. Inclined gravity marble chute running along x=-0.34 from y=0.34 (high z=TABLE_Z+0.13) -> y=0.76 (unreachable remote trigger plate at z=TABLE_Z+0.02!)
        ch_x = -0.34
        tilt = math.radians(-14.0)  # slopes DOWN as +Y increases!
        box(s, "/World/Task/ChuteFloor", (ch_x, 0.54, TABLE_Z + 0.072), (0.068, 0.42, 0.010), m_ch, orientation=euler_xyz_quat(tilt, 0.0, 0.0))
        box(s, "/World/Task/ChuteWallL", (ch_x - 0.038, 0.54, TABLE_Z + 0.095), (0.008, 0.42, 0.046), m_ch, orientation=euler_xyz_quat(tilt, 0.0, 0.0))
        box(s, "/World/Task/ChuteWallR", (ch_x + 0.038, 0.54, TABLE_Z + 0.095), (0.008, 0.42, 0.046), m_ch, orientation=euler_xyz_quat(tilt, 0.0, 0.0))
        # Remote trigger bin at (-0.34, 0.77) enclosed in a sealed glass TriggerHood (only 5.6x5.6 cm chute mouth -> NO direct finger poke!)
        self.trig_xy = (ch_x, 0.77)
        box(s, "/World/Task/TriggerPad", (ch_x, 0.77, TABLE_Z + 0.008), (0.09, 0.08, 0.016), m_pad)
        box(s, "/World/Task/TriggerBack", (ch_x, 0.814, TABLE_Z + 0.042), (0.112, 0.010, 0.084), m_base)
        if self.is_trap:
            box(s, "/World/Task/TriggerHoodL", (ch_x - 0.052, 0.770, TABLE_Z + 0.042), (0.010, 0.096, 0.084), m_ch)
            box(s, "/World/Task/TriggerHoodR", (ch_x + 0.052, 0.770, TABLE_Z + 0.042), (0.010, 0.096, 0.084), m_ch)
            box(s, "/World/Task/TriggerHoodTop", (ch_x, 0.770, TABLE_Z + 0.084), (0.114, 0.096, 0.010), m_ch)
        self.chute_entry = (ch_x, 0.36, TABLE_Z + 0.155)
        # Marble resting in front holder (-0.22, 0.26)
        self.objects["marble"] = build_rigid_sphere(s, "/World/Task/MarbleBall", (-0.22, 0.26, TABLE_Z + 0.023), 0.022, 0.20, m_ball)
        box(s, "/World/Task/MarbleRingF", (-0.22, 0.230, TABLE_Z + 0.008), (0.06, 0.008, 0.016), m_base)
        box(s, "/World/Task/MarbleRingB", (-0.22, 0.290, TABLE_Z + 0.008), (0.06, 0.008, 0.016), m_base)

        # 2. Fully sealed 4-walled dock + flush hinged SpringClamp + real FixedJoint lock at (-0.02, 0.46)
        # ZERO front/side/top gap -> IMPOSSIBLE to extract Gamepad without rolling marble to unlock & lifting SpringClamp!
        cx, cy = -0.02, 0.46
        self.dock_xy = (cx, cy)
        wh = 0.070
        box(s, "/World/Task/DockBack", (cx, cy + 0.078, TABLE_Z + wh / 2), (0.172, 0.016, wh), m_base)
        box(s, "/World/Task/DockFront", (cx, cy - 0.078, TABLE_Z + wh / 2), (0.172, 0.016, wh), m_base)
        box(s, "/World/Task/DockLeft", (cx - 0.078, cy, TABLE_Z + wh / 2), (0.016, 0.140, wh), m_base)
        box(s, "/World/Task/DockRight", (cx + 0.078, cy, TABLE_Z + wh / 2), (0.016, 0.140, wh), m_base)
        self.clamp_unlocked = not self.is_trap
        # Always full revolute limits (-115, 0) + real FixedJoint lock while locked (immune to PhysX sleeping-limit bug & hand prying!)
        self.clamp = HingedMechanism(
            s, "/World/Task/SpringClamp", None, (cx, cy + 0.072, TABLE_Z + wh + 0.010),
            axis="X", limits_deg=(-115.0, 0.0), mass=0.28,
            stiffness=0.14 if self.is_trap else 0.0, damping=0.05 if self.is_trap else 0.45,
            max_force=2.4, target_deg=0.0, initial_deg=0.0 if self.is_trap else -98.0,
        )
        box(s, "/World/Task/SpringClamp/Bar", (0.0, -0.080, 0.0), (0.168, 0.156, 0.016), m_arm)
        box(s, "/World/Task/SpringClamp/LiftTab", (0.0, -0.186, 0.014), (0.056, 0.044, 0.028), m_hdl)
        self.clamp_lock = None
        if self.is_trap:
            self.clamp_lock = joint(
                s, UsdPhysics.FixedJoint, "/World/Task/SpringClamp_Lock",
                None, "/World/Task/SpringClamp", (cx, cy + 0.072, TABLE_Z + wh + 0.010), (0, 0, 0),
            )
        self.objects["clamp"] = self.clamp.body
        self.objects["gamepad"] = build_rigid_box(s, "/World/Task/Gamepad", (cx, cy, TABLE_Z + 0.024), (0.062, 0.056, 0.046), 0.20, m_gp)

        self.dst_xy = (+0.32, 0.34)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.18, 0.18), (0.16, 0.72, 0.28))
        self.milestone_weights = [("marble_triggered", 0.35), ("clamp_raised", 0.65), ("placed", 1.00)]

    def on_step(self, dt: float):
        pm = body_pos(self.objects["marble"])
        if in_xy_box(pm, self.trig_xy, (0.065, 0.055)) and pm[2] < TABLE_Z + 0.06:
            if not self.clamp_unlocked:
                self.clamp_unlocked = True
                if self.clamp_lock is not None:
                    self.clamp_lock.CreateJointEnabledAttr(False)
                # Wake PhysX revolute body cleanly upon unlock
                self.clamp.set_target(-4.0, stiffness=0.14, damping=0.05)
            self.milestones["marble_triggered"] = True
        if -self.clamp.angle_deg() >= 55.0:
            self.milestones["clamp_raised"] = True
        pg = body_pos(self.objects["gamepad"])
        if in_xy_box(pg, self.dst_xy, (0.09, 0.09)) and body_speed(self.objects["gamepad"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"marble_triggered": self.milestones.get("marble_triggered", False), "clamp_raised": self.milestones.get("clamp_raised", False), "placed": done},
            {"marble_pos": np.round(body_pos(self.objects["marble"]), 3).tolist(), "clamp_unlocked": self.clamp_unlocked, "clamp_deg": round(-self.clamp.angle_deg(), 1)},
        )


# ---------------------------------------------------------------------------
# M20: Conveyor Light-Curtain Clear + Motor Enable Rocker Switch (S, Warehouse)
# ---------------------------------------------------------------------------
class M20ConveyorCurtainAndSwitch(MurphyTask):
    spec = TaskSpec(
        task_id="M20",
        name="传送带清光幕与拨杆启动发货",
        difficulty="medium",
        pillar="S",
        theme="warehouse",
        instruction="用桌面传送带将左侧的巧克力包裹送入右侧的黄色收货框。",
        normal_type="parametric",
        max_calls=145,
        trap_count=2,
        summary="传送带同时被红外光幕异物（纸巾盒）遮挡且电机拨杆开关处于关闭位；须清走纸巾盒、合上拨杆再按启动键运送包裹。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_belt = material(s, "M20Belt", (0.18, 0.20, 0.22), friction=1.0)
        m_rail = material(s, "M20Rail", (0.36, 0.40, 0.46), metallic=0.5)
        m_choc = material(s, "M20Choc", (0.48, 0.24, 0.12), friction=1.0)
        m_tis = material(s, "M20Tissue", (0.92, 0.92, 0.96), friction=0.9)
        m_bin = material(s, "M20YellowBin", (0.94, 0.76, 0.12), friction=0.8)

        by = 0.52
        box(s, "/World/Task/BeltSurface", (-0.04, by, TABLE_Z + 0.015), (0.64, 0.16, 0.030), m_belt)
        box(s, "/World/Task/BeltRailB", (-0.04, by + 0.088, TABLE_Z + 0.036), (0.64, 0.014, 0.042), m_rail)
        box(s, "/World/Task/BeltRailF", (-0.04, by - 0.088, TABLE_Z + 0.036), (0.64, 0.014, 0.042), m_rail)

        tis_xy = (0.04, by) if self.is_trap else (+0.34, 0.22)
        self.objects["tissue"] = build_rigid_box(s, "/World/Task/TissueBox", (tis_xy[0], tis_xy[1], TABLE_Z + 0.068), (0.068, 0.068, 0.072), 0.16, m_tis)
        self.curtain = OpticalLightCurtain(s, "/World/Task/LightCurtain", (0.04, by - 0.095, TABLE_Z + 0.070), (0.04, by + 0.095, TABLE_Z + 0.070), [self.objects["tissue"]])

        self.motor_sw = RockerSwitch(s, "/World/Task/MotorSwitch", (-0.22, 0.28, TABLE_Z), initial_on=not self.is_trap)
        self.objects["motor_sw"] = self.motor_sw.hinge.body
        self.run_btn = SpringPushButton(s, "/World/Task/RunBtn", (+0.04, 0.28, TABLE_Z), radius=0.028)
        self.objects["run_btn"] = self.run_btn.slider.body

        # BoundConveyor rigidly welds ChocolateBar + black belt sled (3 mm clear above BeltSurface -> zero jam, IMPOSSIBLE to push by hand!)
        self.objects["parcel"] = build_rigid_box(s, "/World/Task/ChocolateBar", (-0.26, by, TABLE_Z + 0.072), (0.068, 0.056, 0.046), 0.22, m_choc)
        self.conv = BoundConveyor(
            s, "/World/Task/Conveyor", (-0.26, by, TABLE_Z + 0.040),
            travel_x=0.62, pad_size=(0.11, 0.13, 0.014), speed_mps=0.24,
            bind_prim=self.objects["parcel"],
        )
        self.sled = self.conv.sled
        self.objects["sled"] = self.sled.body
        self.dst_xy = (+0.36, by)
        _pad(s, "/World/Task/YellowBin", self.dst_xy, (0.16, 0.18), (0.94, 0.76, 0.12), collision=False)
        self.belt_y = by
        self.belt_running = False
        self.milestone_weights = [("beam_clear", 0.30), ("motor_on", 0.55), ("belt_started", 0.75), ("delivered", 1.00)]

    def on_step(self, dt: float):
        blocked = self.curtain.update()
        if not blocked:
            self.milestones["beam_clear"] = True
        sw_on = self.motor_sw.update()
        if sw_on:
            self.milestones["motor_on"] = True
        if self.run_btn.is_pressed(0.010) and (not blocked) and sw_on:
            self.belt_running = True
            self.milestones["belt_started"] = True
        if blocked or not sw_on:
            self.belt_running = False
        self.conv.step(dt, self.belt_running and (not blocked) and sw_on)
        pp = body_pos(self.objects["parcel"])
        if in_xy_box(pp, self.dst_xy, (0.095, 0.095)) and self.sled.displacement() >= 0.52 and body_speed(self.objects["parcel"]) < 0.05:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.7
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("beam_clear", "motor_on", "belt_started")} | {"delivered": done},
            {"blocked": self.curtain.blocked, "motor_on": self.motor_sw.update(), "parcel_x": round(float(body_pos(self.objects["parcel"])[0]), 3)},
        )


class M21ChuckWrenchValve(_WrenchValveBase):
    use_chuck = True
    spec = TaskSpec(
        task_id="M21",
        name="断电吸盘取大扳手拧阀开盒",
        difficulty="medium",
        pillar="M",
        theme="workshop",
        instruction="打开桌上的锁定储物盒，把里面的金色样本块取出来放到右侧的绿色托盘里。",
        normal_type="latent",
        max_calls=155,
        trap_count=2,
        summary="大号开口扳手被左侧通电红灯电磁吸盘死死吸住，小扳手开口过窄无效；须先关闭吸盘开关释放大扳手，再卡合高阻尼旋阀旋开盒盖取金块。",
    )


class M22ChuckBrickVJig(_VJigBase):
    brick2_chuck = True
    spec = TaskSpec(
        task_id="M22",
        name="断电吸盘取双砖楔稳滚筒",
        difficulty="medium",
        pillar="D",
        theme="workshop",
        instruction="把桌上的红色量块平稳放到中央灰色圆柱体顶部的红色标记位上，双臂松手撤离后保持稳定停留至少 1.5 秒。",
        normal_type="latent",
        max_calls=155,
        trap_count=2,
        summary="稳固光滑圆筒所需的第二块重砖被左侧通电红灯电磁吸盘死死吸住；须先关断吸盘开关释放第二块砖，再以双砖夹楔圆筒后稳放红色量块。",
    )


class M23DovetailSMazeMagnet(_SMazeBase):
    use_dovetail = True
    spec = TaskSpec(
        task_id="M23",
        name="燕尾滑盖取磁块与S型迷宫导航",
        difficulty="medium",
        pillar="T",
        theme="lab",
        instruction="把封闭透明迷宫里面的银色方块取出来，放到右侧的绿色托盘里。",
        normal_type="parametric",
        max_calls=155,
        trap_count=2,
        summary="红柄强磁块封在前左燕尾滑槽木盒中（直提锁死须水平横推开盖，桌前木块为干扰项）；取得磁块后再隔透明顶盖沿 S 型三通道牵引银色方块出库入盘。",
    )


class M24ChuckYieldingBridge(_YieldingBridgeBase):
    use_chuck = True
    spec = TaskSpec(
        task_id="M24",
        name="断电吸盘松桥与塌陷双跨接力运箱",
        difficulty="medium",
        pillar="D",
        theme="warehouse",
        instruction="把左侧高台上的黄色重型货箱沿着轨道移到右侧高台的绿色目标区域内，松手后稳定停留。",
        normal_type="latent",
        max_calls=155,
        trap_count=2,
        summary="右跨蓝钢桥板被通电红灯电磁吸盘死死焊住，且左右跨槽暗藏承重塌陷活板；须先关断吸盘开关松开钢桥板，再按左跨铺桥 → 推上中台 → 右跨复桥接力运达终点。",
    )


class M25FuseElevatingBeam(_ElevatingBeamBase):
    use_fuse_brake = True
    spec = TaskSpec(
        task_id="M25",
        name="插电松刹与升降货台降高过梁",
        difficulty="medium",
        pillar="K",
        theme="warehouse",
        instruction="将轨道上的蓝色升降货台连同货物沿滑轨移至右侧绿色装卸台处停靠，松手后货台台面须与右侧装卸台保持平齐（约 10 cm 高）并稳定停留。",
        normal_type="parametric",
        max_calls=155,
        trap_count=2,
        summary="货台滑车因缺失供电模块处于制动锁死状态，且中央红梁净空仅 13.5 cm；须先插回左侧橙色供电模块松开滑车制动，再降台过梁并抬回 10 cm 齐平停靠。",
    )


MEDIUM_TASKS: dict[str, type[MurphyTask]] = {
    "M01": M01HeightLimitedSlidingTray,
    "M02": M02PartitionWindowClearance,
    "M03": M03SeesawCounterbalance,
    "M04": M04SpringDoorCabinet,
    "M05": M05InterlockingDrawers,
    "M06": M06BayonetLockJar,
    "M07": M07DeepCylinderMagnet,
    "M08": M08UnderGlassSweepPillar,
    "M09": M09PrecisionScaleLock,
    "M10": M10DualHandLiftInterlock,
    "M11": M11DoubleBaffleWineBottle,
    "M12": M12RotateLongToolGate,
    "M13": M13SpringClampGamepad,
    "M14": M14DualArmHeavyGPU,
    "M15": M15CamAndPinDrawer,
    "M16": M16DualSlidingDoorCabinet,
    "M17": M17SlideCoverThenMagnet,
    "M18": M18LongRodPushThroughSlot,
    "M19": M19DualDialOven,
    "M20": M20ConveyorCurtainAndSwitch,
    "M21": M21ChuckWrenchValve,
    "M22": M22ChuckBrickVJig,
    "M23": M23DovetailSMazeMagnet,
    "M24": M24ChuckYieldingBridge,
    "M25": M25FuseElevatingBeam,
}
