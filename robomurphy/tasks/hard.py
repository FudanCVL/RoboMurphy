"""Hard Tier Tasks (H01-H25): 25 three-trap chained physical manipulation tasks."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pxr import UsdGeom, UsdPhysics, UsdShade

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
    TareSpringScale,
    build_eccentric_body,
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
# H01: 3D Tabletop Cargo Jam (Klotski Broadside + Unliftable Blocker + Handover) (K5, Warehouse)
# ---------------------------------------------------------------------------
class H01KlotskiCargoBay(MurphyTask):
    spec = TaskSpec(
        task_id="H01",
        name="立体货槽华容道出库入坞",
        difficulty="hard",
        pillar="K",
        theme="warehouse",
        instruction="把左侧金属货槽里面的红色长条箱取出来，放进右侧绿色发货垫所在的收货格内。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="6.5 kg 重长箱提不起且被 10.8 cm 窄出口+顶棚框住 → 槽内水平转 90° 被 8.5 kg 重托盘顶死须先平推入后角 → 右侧封闭低顶收货格须顺长轴平推入坞。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_wall = material(s, "H01Bay", (0.34, 0.37, 0.42), metallic=0.6)
        m_gl = material(s, "H01TopBar", (0.76, 0.88, 0.94), opacity=0.30)
        # Low-friction steel runners on heavy 6.5 kg crate: unliftable vertically over bay walls, slides smoothly horizontally!
        m_red = material(s, "H01RedCrate", (0.86, 0.16, 0.14), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_blu = material(s, "H01HeavyPallet", (0.14, 0.40, 0.84), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_yel = material(s, "H01YellowLock", (0.94, 0.76, 0.12), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_org = material(s, "H01OrangeStop", (0.92, 0.44, 0.10), friction=0.10, dynamic_friction=0.08, friction_combine="min")

        # True 3-Step Sequential Interlocking Klotski + Mandatory 90-deg Rotation + Covered Exit Chute + Narrow ShipDock!
        # Bay inner: x in [-0.452, -0.028] (42.4 cm), y in [0.228, 0.632] (40.4 cm), h = 0.098 m, yg = 0.340
        # Strict chain: (1) Orange DOWN (-0.390, 0.545 -> 0.305) -> (2) Yellow LEFT (-0.155, 0.525 -> -0.335, 0.525)
        # -> (3) Blue UP (-0.125, 0.355 -> -0.125, 0.525) -> (4) Red (5.2x18.0 cm vertical!) slides right, rotates 90 deg, exits 8.2x10 cm Chute into ShipDock!
        bx0, bx1, by0, by1 = -0.46, -0.02, 0.22, 0.64
        h = 0.098
        yg = 0.340
        box(s, "/World/Task/BayBack", (0.5 * (bx0 + bx1), by1, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        box(s, "/World/Task/BayLeft", (bx0, 0.5 * (by0 + by1), TABLE_Z + h / 2), (0.016, by1 - by0, h), m_wall)
        box(s, "/World/Task/BayFront", (0.5 * (bx0 + bx1), by0, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        if self.is_trap:
            # Right wall with tight 8.2 cm exit gate (y in [0.299, 0.381]) + 10.0 cm covered straight steel Exit Chute!
            box(s, "/World/Task/BayRightFront", (bx1, 0.2595, TABLE_Z + h / 2), (0.016, 0.079, h), m_wall)
            box(s, "/World/Task/BayRightBack", (bx1, 0.5105, TABLE_Z + h / 2), (0.016, 0.259, h), m_wall)
            box(s, "/World/Task/ChuteBack", (bx1 + 0.040, yg + 0.049, TABLE_Z + h / 2), (0.080, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteFront", (bx1 + 0.040, yg - 0.049, TABLE_Z + h / 2), (0.080, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteRoof", (bx1 + 0.025, yg, TABLE_Z + h + 0.006), (0.050, 0.114, 0.012), m_gl)
        else:
            box(s, "/World/Task/BayRightBack", (bx1, 0.560, TABLE_Z + h / 2), (0.016, 0.160, h), m_wall)

        # Heavy 6.5 kg unliftable RedLongCrate (5.2 x 18.0 cm VERTICAL along Y) trapped on left at (-0.275, 0.350)!
        crate_mass = 6.5 if self.is_trap else 0.50
        m_red_grip = material(s, "H01RedCrateGrip", (0.86, 0.16, 0.14), friction=0.90, dynamic_friction=0.85)
        crate = build_rigid_box(
            s, "/World/Task/RedLongCrate", (-0.275, 0.350, TABLE_Z + 0.040), (0.052, 0.180, 0.012), crate_mass, m_red
        )
        s.RemovePrim("/World/Task/RedLongCrate/Body")
        box(s, "/World/Task/RedLongCrate/Bottom", (0, 0, -0.032), (0.052, 0.180, 0.012), m_red)
        box(s, "/World/Task/RedLongCrate/Upper", (0, 0, +0.006), (0.052, 0.180, 0.064), m_red_grip)
        self.objects["crate"] = crate

        # Piece 1 (moves first): Orange vertical stopper (8.6 x 13.0 cm) in upper-left -> slides DOWN to (-0.390, 0.305)
        org_pos = (-0.390, 0.545, TABLE_Z + 0.044) if self.is_trap else (-0.390, 0.305, TABLE_Z + 0.044)
        self.objects["orange_blk"] = build_rigid_box(s, "/World/Task/OrangeStopper", org_pos, (0.086, 0.130, 0.086), 8.5, m_org)
        # Piece 2 (moves second): Yellow horizontal lock-bar (20.5 x 7.8 cm) -> slides LEFT into upper-left (-0.335, 0.525)
        yel_pos = (-0.155, 0.525, TABLE_Z + 0.044) if self.is_trap else (-0.335, 0.525, TABLE_Z + 0.044)
        self.objects["yel_blk"] = build_rigid_box(s, "/World/Task/YellowLockBar", yel_pos, (0.205, 0.078, 0.086), 8.5, m_yel)
        # Piece 3 (moves third): Blue vertical gate-bar (6.8 x 18.0 cm) sealing exit -> slides UP into upper-right (-0.125, 0.525)
        pal_pos = (-0.125, 0.355, TABLE_Z + 0.044) if self.is_trap else (-0.125, 0.525, TABLE_Z + 0.044)
        self.objects["pallet"] = build_rigid_box(s, "/World/Task/HeavyBluePallet", pal_pos, (0.068, 0.180, 0.086), 8.5, m_blu)

        # Trap 3: Enclosed low-ceiling ShipDock at (+0.38, 0.340) with narrow left-side (-X) entry slot
        self.y_gate = yg
        self.dst_xy = (+0.38, yg)
        m_mat = material(s, "Pad_GreenShipMat", (0.16, 0.72, 0.28), friction=0.12, dynamic_friction=0.10, roughness=0.7)
        box(s, "/World/Task/GreenShipMat", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + 0.0002), (0.26, 0.12, 0.0004), m_mat, collision=False)
        if self.is_trap:
            dx, dy = self.dst_xy
            dh = 0.108
            box(s, "/World/Task/DockRoof", (dx, dy, TABLE_Z + dh + 0.007), (0.27, 0.14, 0.014), m_gl)
            box(s, "/World/Task/DockBack", (dx, dy + 0.064, TABLE_Z + dh / 2), (0.27, 0.012, dh), m_wall)
            box(s, "/World/Task/DockFront", (dx, dy - 0.064, TABLE_Z + dh / 2), (0.27, 0.012, dh), m_wall)
            box(s, "/World/Task/DockRight", (dx + 0.132, dy, TABLE_Z + dh / 2), (0.012, 0.14, dh), m_wall)
        self.milestone_weights = [("orange_cleared", 0.20), ("yellow_parked", 0.40), ("pallet_parked", 0.62), ("crate_exited_bay", 0.82), ("placed", 1.00)]

    def on_step(self, dt: float):
        po = body_pos(self.objects["orange_blk"])
        py = body_pos(self.objects["yel_blk"])
        pp = body_pos(self.objects["pallet"])
        pc = body_pos(self.objects["crate"])
        if po[1] < 0.39:
            self.milestones["orange_cleared"] = True
        if py[0] < -0.275:
            self.milestones["yellow_parked"] = True
        if pp[1] > 0.475:
            self.milestones["pallet_parked"] = True
        if pc[0] > 0.02:
            self.milestones["crate_exited_bay"] = True
        if in_xy_box(pc, self.dst_xy, (0.095, 0.055)) and pc[2] < TABLE_Z + 0.075 and body_speed(self.objects["crate"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("orange_cleared", "yellow_parked", "pallet_parked", "crate_exited_bay")} | {"placed": done},
            {"orange_pos": np.round(body_pos(self.objects["orange_blk"]), 3).tolist(), "yel_pos": np.round(body_pos(self.objects["yel_blk"]), 3).tolist(), "pallet_pos": np.round(body_pos(self.objects["pallet"]), 3).tolist(), "crate_pos": np.round(body_pos(self.objects["crate"]), 3).tolist()},
        )


# ---------------------------------------------------------------------------
# H02: Occluded Shelf Recon + Zero-Clearance Book Slide + Retention Lip (K6, Office)
# ---------------------------------------------------------------------------
class H02OccludedShelfBookLip(MurphyTask):
    spec = TaskSpec(
        task_id="H02",
        name="盲区书柜滑书过槛取盒",
        difficulty="hard",
        pillar="K",
        theme="office",
        instruction="把书桌双层小书柜下格里面的红色硬盘盒拿出来，放到桌面右侧的绿色垫子上。",
        normal_type="parametric",
        max_calls=190,
        trap_count=3,
        summary="隐私挡板遮蔽盲区 → 上压厚词典零顶隙无法竖提 → 底盒被3.2cm门槛卡死，须先平抽词典释放顶隙再竖提底盒越槛。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_wood = material(s, "H02Wood", (0.56, 0.39, 0.24), friction=0.65)
        m_scr = material(s, "H02Screen", (0.28, 0.30, 0.34), friction=0.8)
        m_book = material(s, "H02Book", (0.18, 0.32, 0.58), friction=0.45)
        m_red = material(s, "H02RedDrive", (0.86, 0.16, 0.14), friction=1.0)
        m_hdl = material(s, "H02YellowHdl", (0.95, 0.80, 0.12), friction=1.2)

        cx, cy = -0.02, 0.56
        # Enlarged bookcase lower compartment: interior height 21.2 cm, width 36 cm, depth 22 cm -> generous Franka wrist clearance once book is slid out!
        sh = 0.220
        box(s, "/World/Task/ShelfTop", (cx, cy, TABLE_Z + sh + 0.008), (0.38, 0.24, 0.016), m_wood)
        box(s, "/World/Task/ShelfBack", (cx, cy + 0.112, TABLE_Z + sh / 2), (0.38, 0.016, sh), m_wood)
        box(s, "/World/Task/ShelfLeft", (cx - 0.182, cy, TABLE_Z + sh / 2), (0.016, 0.24, sh), m_wood)
        box(s, "/World/Task/ShelfRight", (cx + 0.182, cy, TABLE_Z + sh / 2), (0.016, 0.24, sh), m_wood)
        cabinet_light(s, "/World/Task/ShelfInteriorLight", (cx, cy - 0.01, TABLE_Z + sh - 0.012), width=0.30, height=0.16, intensity=3000.0)

        if self.is_trap:
            # 3.2 cm raised retention lip blocking straight horizontal pull of bottom red drive!
            box(s, "/World/Task/FrontLip", (cx, cy - 0.112, TABLE_Z + 0.016), (0.35, 0.014, 0.032), m_wood)
            # Opaque sliding privacy screen initially closed in front of compartment (slides -0.36 m completely clear!)
            self.screen = SlidingMechanism(
                s, "/World/Task/PrivacyScreen", None, (cx, cy - 0.130, TABLE_Z + sh / 2),
                axis="X", limits=(-0.36, 0.0), mass=0.30, damping=8.0
            )
            box(s, "/World/Task/PrivacyScreen/Panel", (0, 0, 0), (0.36, 0.014, sh - 0.008), m_scr)
            box(s, "/World/Task/PrivacyScreen/Handle", (+0.11, -0.026, -0.01), (0.036, 0.032, 0.075), m_hdl)
            self.objects["screen"] = self.screen.body
            # Tall thick encyclopedia stack resting on top of red drive (5.4 + 13.8 = 19.2 cm vs 21.2 cm ceiling -> zero lift clearance while book sits inside!)
            self.objects["book"] = build_rigid_box(
                s, "/World/Task/HeavyBook", (cx, cy - 0.01, TABLE_Z + 0.056 + 0.069), (0.17, 0.14, 0.138), 0.90, m_book
            )
            box(s, "/World/Task/HeavyBook/SpineTab", (0.0, -0.080, -0.02), (0.056, 0.024, 0.060), m_hdl)
        else:
            self.screen = None

        self.objects["drive"] = build_rigid_box(
            s, "/World/Task/RedDrive", (cx, cy - 0.01, TABLE_Z + 0.028), (0.064, 0.075, 0.054), 0.28, m_red
        )
        self.dst_xy = (+0.34, 0.30)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.16, 0.16), (0.16, 0.72, 0.28))
        self.milestone_weights = [("screen_opened", 0.25), ("book_cleared", 0.55), ("drive_out", 0.80), ("placed", 1.00)]

    def on_step(self, dt: float):
        if self.screen is None or self.screen.displacement() <= -0.24:
            self.milestones["screen_opened"] = True
        if "book" not in self.objects or body_pos(self.objects["book"])[1] < 0.36 or abs(body_pos(self.objects["book"])[0]) > 0.22:
            self.milestones["book_cleared"] = True
        pd = body_pos(self.objects["drive"])
        if pd[1] < 0.40:
            self.milestones["drive_out"] = True
        if in_xy_box(pd, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["drive"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {
                "screen_opened": self.milestones.get("screen_opened", False),
                "book_cleared": self.milestones.get("book_cleared", False),
                "drive_out": self.milestones.get("drive_out", False),
                "placed": done,
            },
            {"screen_x": 0.0 if self.screen is None else round(self.screen.displacement(), 4), "drive_pos": np.round(body_pos(self.objects["drive"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# H03: Eccentric Cantilever Anti-Tip Weight Swap (D5, Workshop)
# ---------------------------------------------------------------------------
class H03EccentricCantileverSwap(MurphyTask):
    spec = TaskSpec(
        task_id="H03",
        name="偏心悬臂架防倾倒配重替换",
        difficulty="hard",
        pillar="D",
        theme="workshop",
        instruction="把左侧架子平台上的金色仪器盒取下放到桌前蓝色垫子上，松手后保持架子直立不倒。",
        normal_type="latent",
        max_calls=190,
        trap_count=3,
        summary="直接拿走金盒致未锚定 T 架右翻 → 右侧重电池已栓死拆不掉 → 轻塑料盒代换仍倾翻，须以等重铸铁块替换且撤臂后稳架直立。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_rack = material(s, "H03Rack", (0.44, 0.47, 0.52), friction=0.9, metallic=0.6)
        m_batt = material(s, "H03StrappedBatt", (0.14, 0.16, 0.20), friction=0.9)
        m_gold = material(s, "H03GoldBox", (0.95, 0.78, 0.16), friction=1.0, metallic=0.85)
        m_decoy = material(s, "H03LightBox", (0.92, 0.92, 0.94), friction=0.9)
        m_iron = material(s, "H03IronCW", (0.20, 0.22, 0.26), friction=1.0, metallic=0.75)

        cx, cy = 0.0, 0.46
        if self.is_trap:
            # Free-standing unanchored narrow-base T-cantilever with permanently strapped right 1.5 kg battery!
            rack = build_rigid_box(s, "/World/Task/CantileverRack", (cx, cy, TABLE_Z + 0.08), (0.09, 0.14, 0.016), 2.2, m_rack, com=(+0.068, 0.0, 0.0))
            s.RemovePrim("/World/Task/CantileverRack/Body")
            # Narrow foot (10 cm wide), stem, wide top crossbar (42 cm), and permanently bolted right battery visual!
            box(s, "/World/Task/CantileverRack/Foot", (0, 0, -0.072), (0.10, 0.14, 0.016), m_rack)
            box(s, "/World/Task/CantileverRack/Stem", (0, 0, -0.015), (0.045, 0.08, 0.10), m_rack)
            box(s, "/World/Task/CantileverRack/Beam", (0, 0, +0.042), (0.42, 0.14, 0.016), m_rack)
            box(s, "/World/Task/CantileverRack/StrappedBattery", (+0.15, 0, +0.082), (0.075, 0.075, 0.064), m_batt)
            self.objects["rack"] = rack
        else:
            # Normal: bolted rigid static rack
            box(s, "/World/Task/StaticRackFoot", (cx, cy, TABLE_Z + 0.008), (0.10, 0.14, 0.016), m_rack)
            box(s, "/World/Task/StaticRackStem", (cx, cy, TABLE_Z + 0.065), (0.045, 0.08, 0.10), m_rack)
            box(s, "/World/Task/StaticRackBeam", (cx, cy, TABLE_Z + 0.122), (0.42, 0.14, 0.016), m_rack)
            box(s, "/World/Task/StaticRackBatt", (cx + 0.15, cy, TABLE_Z + 0.162), (0.075, 0.075, 0.064), m_batt)
            self.objects["rack"] = None

        # Golden target box (1.5 kg) balancing the right strapped battery at x = -0.15
        self.objects["gold"] = build_rigid_box(s, "/World/Task/GoldInstrument", (cx - 0.15, cy, TABLE_Z + 0.162), (0.060, 0.060, 0.060), 1.5, m_gold)
        # Decoy light box (0.12 kg) and True heavy cast-iron replacement (1.5 kg)
        self.objects["decoy"] = build_rigid_box(s, "/World/Task/LightPlasticDecoy", (-0.28, 0.24, TABLE_Z + 0.036), (0.075, 0.075, 0.070), 0.12, m_decoy)
        self.objects["counterweight"] = build_rigid_box(s, "/World/Task/HeavyIronCW", (-0.42, 0.26, TABLE_Z + 0.032), (0.058, 0.058, 0.060), 1.5, m_iron)

        self.dst_xy = (+0.32, 0.24)
        _pad(s, "/World/Task/BluePad", self.dst_xy, (0.18, 0.18), (0.16, 0.44, 0.88))
        self.milestone_weights = [("cw_placed_left", 0.45), ("gold_removed_upright", 0.75), ("done", 1.00)]

    def on_step(self, dt: float):
        rack_obj = self.objects["rack"]
        rack_tilt = 0.0 if rack_obj is None else body_tilt_deg(rack_obj)
        prack = np.array([0.0, 0.46, TABLE_Z + 0.08], dtype=float) if rack_obj is None else body_pos(rack_obj)
        if rack_tilt > 22.0:
            self.setback_triggered = True
            if not self.trap_events:
                self.trap_events.append({"trap": "cantilever_tipped", "t": self.world.time_s})
        pcw = body_pos(self.objects["counterweight"])
        # Track counterweight & arm clearance relative to the rack's LIVE pose so horizontal rack sliding never causes a false negative.
        cw_on_left = (float(np.linalg.norm(pcw[:2] - prack[:2])) < 0.25) and (pcw[2] > float(prack[2]) + 0.04)
        if cw_on_left:
            self.milestones["cw_placed_left"] = True
        pg = body_pos(self.objects["gold"])
        # Strictly require BOTH robot arms clear of the cantilever rack so holding/pressing the beam NEVER counts!
        hands_off = self.arms_clear_of_box((float(prack[0]), float(prack[1])), (0.30, 0.16), float(prack[2]) + 0.20)
        if not in_xy_box(pg, (float(prack[0]), float(prack[1])), (0.24, 0.11)) and rack_tilt < 12.0 and hands_off:
            self.milestones["gold_removed_upright"] = True
        if in_xy_box(pg, self.dst_xy, (0.095, 0.095)) and body_speed(self.objects["gold"]) < 0.03 and rack_tilt < 12.0 and hands_off and (cw_on_left or not self.is_trap):
            self.hold_timer_s += dt
            if self.setback_triggered and self.hold_timer_s >= 1.5:
                self.setback_recovered = True
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 1.5
        rack_tilt = 0.0 if self.objects["rack"] is None else body_tilt_deg(self.objects["rack"])
        return self._finalize_eval(
            done,
            {"cw_placed_left": self.milestones.get("cw_placed_left", False), "gold_removed_upright": self.milestones.get("gold_removed_upright", False), "done": done},
            {"rack_tilt_deg": round(rack_tilt, 2), "gold_pos": np.round(body_pos(self.objects["gold"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# H04: Ultra-Low-Friction "Oiled Block" Containment Transfer (D6, Kitchen)
# ---------------------------------------------------------------------------
class H04OiledBlockContainment(MurphyTask):
    spec = TaskSpec(
        task_id="H04",
        name="极低摩擦涂油冷冻块围堵铲运",
        difficulty="hard",
        pillar="D",
        theme="kitchen",
        instruction="把左侧不锈钢浅盆里的白色冷冻黄油块完好转移到右侧的深边陶瓷盘里。",
        normal_type="latent",
        max_calls=195,
        trap_count=3,
        summary="倒楔低摩擦块捏合挤脱 → 单手拿斗追铲打滑溜冰 → 平铲微倾即滑落，须双臂一手持高壁斗围堵、一手平铲推入端运。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_basin = material(s, "H04Basin", (0.76, 0.79, 0.84), friction=0.05, friction_combine="min", metallic=0.8)
        m_oil = material(s, "H04OiledButter", (0.98, 0.96, 0.78), friction=0.025 if self.is_trap else 0.85, dynamic_friction=0.02 if self.is_trap else 0.80, friction_combine="min" if self.is_trap else "average", roughness=0.08)
        m_scoop = material(s, "H04DeepScoop", (0.16, 0.54, 0.86), friction=1.0)
        m_spat = material(s, "H04Spatula", (0.86, 0.42, 0.14), friction=1.0)
        m_board = material(s, "H04FlatBoard", (0.74, 0.56, 0.34), friction=0.8)
        m_plate = material(s, "H04CeramicPlate", (0.94, 0.94, 0.96), friction=0.8)

        # Left wide stainless shallow basin
        self.objects["basin"] = build_rimmed_tray(
            s, "/World/Task/SteelBasin", (-0.28, 0.42, TABLE_Z), (0.28, 0.24), 0.036, 0.012, 1.0, m_basin, static=True
        )
        # Slippery tapered frustum (narrower top 3.6 cm, wider bottom 6.8 cm -> parallel jaws squeeze it OUT!)
        if self.is_trap:
            self.objects["butter"] = build_tapered_slippery_block(
                s, "/World/Task/OiledButter", (-0.28, 0.42, TABLE_Z + 0.038), 0.036, 0.068, 0.052, 0.32, m_oil
            )
        else:
            self.objects["butter"] = build_rigid_box(
                s, "/World/Task/OiledButter", (-0.28, 0.42, TABLE_Z + 0.038), (0.056, 0.056, 0.052), 0.32, m_oil
            )

        # Tools: 3-walled open-front deep scoop + flat paddle/spatula + rimless flat board decoy
        self.objects["deep_scoop"] = build_rimmed_tray(
            s, "/World/Task/DeepScoop", (-0.02, 0.24, TABLE_Z), (0.11, 0.11), 0.056, 0.008, 0.25, m_scoop, open_front=True, ears=True
        )
        self.objects["spatula"] = build_push_rod(
            s, "/World/Task/Spatula", (+0.14, 0.24, TABLE_Z + 0.016), 0.26, 0.026, 0.065, 0.16, m_spat
        )
        self.objects["flat_board"] = build_rigid_box(
            s, "/World/Task/FlatBoardDecoy", (+0.04, 0.44, TABLE_Z + 0.008), (0.12, 0.12, 0.014), 0.22, m_board
        )
        self.dst_xy = (+0.34, 0.40)
        self.objects["plate"] = build_rimmed_tray(
            s, "/World/Task/CeramicPlate", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.20, 0.20), 0.030, 0.012, 1.0, m_plate, static=True
        )
        self.milestone_weights = [("scoop_used", 0.30), ("butter_in_scoop_lifted", 0.70), ("placed", 1.00)]

    def on_step(self, dt: float):
        ps = body_pos(self.objects["deep_scoop"])
        pb = body_pos(self.objects["butter"])
        if ps[2] > TABLE_Z + 0.03 or abs(ps[0] + 0.02) > 0.08:
            self.milestones["scoop_used"] = True
        if pb[2] > TABLE_Z + 0.10 and math.hypot(pb[0] - ps[0], pb[1] - ps[1]) < 0.08:
            self.milestones["butter_in_scoop_lifted"] = True
        if in_xy_box(pb, self.dst_xy, (0.095, 0.095)) and body_speed(self.objects["butter"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 1.0
        return self._finalize_eval(
            done,
            {"scoop_used": self.milestones.get("scoop_used", False), "butter_in_scoop_lifted": self.milestones.get("butter_in_scoop_lifted", False), "placed": done},
            {"butter_pos": np.round(body_pos(self.objects["butter"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# H05: Triple-Interlock Mechanic's Strongbox (M5, Workshop)
# ---------------------------------------------------------------------------
class H05TripleInterlockStrongbox(MurphyTask):
    spec = TaskSpec(
        task_id="H05",
        name="三级机械联锁保险箱",
        difficulty="hard",
        pillar="M",
        theme="workshop",
        instruction="打开台面上的工业蓝色保险盒，取出里面的黄色核心芯片盒放到绿色垫子上。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="掀盖被前插销锁死 → 前插销被弹簧压销顶死(须双臂并发按压拉闩) → 侧凸轮被红楔块卡死转不动。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_box = material(s, "H05BlueBox", (0.14, 0.34, 0.68), metallic=0.5)
        m_gl = material(s, "H05ClearLid", (0.76, 0.90, 0.96), opacity=0.35)
        m_hasp = material(s, "H05Hasp", (0.82, 0.84, 0.88), friction=1.2, metallic=0.7)
        m_pin = material(s, "H05OrangePin", (0.96, 0.48, 0.08), friction=1.1)
        m_cam = material(s, "H05Cam", (0.20, 0.78, 0.34), friction=1.1)
        m_wdg = material(s, "H05RedWedge", (0.88, 0.16, 0.14), friction=1.1)
        m_chip = material(s, "H05YellowChip", (0.96, 0.82, 0.12), friction=1.0)

        cx, cy = -0.04, 0.46
        # Strongbox walls
        box(s, "/World/Task/SBBack", (cx, cy + 0.095, TABLE_Z + 0.065), (0.28, 0.016, 0.13), m_box)
        box(s, "/World/Task/SBFront", (cx, cy - 0.095, TABLE_Z + 0.065), (0.28, 0.016, 0.13), m_box)
        box(s, "/World/Task/SBLeft", (cx - 0.132, cy, TABLE_Z + 0.065), (0.016, 0.20, 0.13), m_box)
        box(s, "/World/Task/SBRight", (cx + 0.132, cy, TABLE_Z + 0.065), (0.016, 0.20, 0.13), m_box)

        # Hinged transparent lid (hard-locked at (-2, 0) deg until BOTH SideCam >= 65 deg AND FrontHasp >= 0.065 m!)
        self.lid_unlocked = not self.is_trap
        self.cam_unlocked_lim = not self.is_trap
        self.hasp_passed_pin = not self.is_trap
        self.lid = HingedMechanism(
            s, "/World/Task/StrongboxLid", None, (cx, cy + 0.095, TABLE_Z + 0.135),
            axis="X", limits_deg=(-108.0, 0.0) if self.lid_unlocked else (-2.0, 0.0), mass=0.35, damping=0.25
        )
        box(s, "/World/Task/StrongboxLid/Top", (0, -0.095, 0.008), (0.28, 0.20, 0.016), m_gl)
        box(s, "/World/Task/StrongboxLid/FrontLip", (0, -0.190, 0.010), (0.048, 0.016, 0.022), m_box)
        box(s, "/World/Task/StrongboxLid/RightLip", (+0.145, -0.095, 0.010), (0.020, 0.042, 0.022), m_box)
        box(s, "/World/Task/StrongboxLid/Handle", (0, -0.095, 0.036), (0.10, 0.028, 0.036), m_hasp)
        self.objects["lid"] = self.lid.body

        # Lock 1: Front horizontal sliding hasp (hard-locked at (0, 0.012) until SpringDetentPin is simultaneously pressed down <= -0.014 m!)
        self.hasp = SlidingMechanism(
            s, "/World/Task/FrontHasp", None, (cx, cy - 0.120, TABLE_Z + 0.166),
            axis="X", limits=(0.0, 0.095) if not self.is_trap else (0.0, 0.012), mass=0.14, damping=6.0, initial_offset=0.0 if self.is_trap else 0.085
        )
        box(s, "/World/Task/FrontHasp/Bar", (0, 0, 0), (0.068, 0.022, 0.020), m_hasp)
        box(s, "/World/Task/FrontHasp/Knob", (-0.022, -0.024, 0), (0.032, 0.028, 0.034), m_hasp)
        self.objects["hasp"] = self.hasp.body

        # Lock 2: Vertical spring detent pin right in front of hasp's +X path
        self.detent = SlidingMechanism(
            s, "/World/Task/SpringDetentPin", None, (cx + 0.056, cy - 0.120, TABLE_Z + 0.166),
            axis="Z", limits=(-0.038, 0.0), mass=0.06, stiffness=180.0, damping=10.0, max_force=20.0
        )
        cylinder(s, "/World/Task/SpringDetentPin/Post", (0, 0, 0), 0.014, 0.042, "Z", m_pin)
        self.objects["detent"] = self.detent.body

        # Lock 3: Side rotary cam lever (hard-locked at (0, 4) deg until LockWedge is physically removed!)
        self.cam = HingedMechanism(
            s, "/World/Task/SideCam", None, (cx + 0.172, cy, TABLE_Z + 0.122),
            axis="X", limits_deg=(0.0, 95.0) if not self.is_trap else (0.0, 4.0), mass=0.14, damping=0.18
        )
        box(s, "/World/Task/SideCam/Arm", (0.0, 0.0, 0.044), (0.024, 0.028, 0.086), m_cam)
        if not self.is_trap:
            self.cam.drive.GetTargetPositionAttr().Set(88.0)
            self.cam.drive.GetStiffnessAttr().Set(5.0)
        self.objects["cam"] = self.cam.body

        # Removable red locking wedge sitting in the side cam's -Y rotation slot (shelf below cam swing clearance!)
        wdg_pos = (cx + 0.172, cy - 0.045, TABLE_Z + 0.130) if self.is_trap else (cx + 0.28, cy + 0.05, TABLE_Z + 0.03)
        if self.is_trap:
            box(s, "/World/Task/WedgeShelf", (cx + 0.172, cy - 0.045, TABLE_Z + 0.084), (0.040, 0.044, 0.012), m_box)
        self.objects["wedge"] = build_rigid_box(s, "/World/Task/LockWedge", wdg_pos, (0.032, 0.032, 0.078), 0.12, m_wdg)

        self.objects["chip"] = build_rigid_box(s, "/World/Task/YellowChip", (cx, cy, TABLE_Z + 0.032), (0.056, 0.056, 0.054), 0.22, m_chip)
        self.dst_xy = (+0.36, 0.26)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.16, 0.16), (0.16, 0.72, 0.28))
        self.milestone_weights = [("wedge_removed", 0.25), ("cam_unlocked", 0.45), ("hasp_unlocked", 0.70), ("lid_opened", 0.85), ("placed", 1.00)]

    def on_step(self, dt: float):
        pw = body_pos(self.objects["wedge"])
        wedge_out = math.hypot(pw[0] - 0.132, pw[1] - 0.415) > 0.065
        if wedge_out:
            self.milestones["wedge_removed"] = True
            if self.is_trap and not self.cam_unlocked_lim:
                self.cam_unlocked_lim = True
                self.cam.set_limits(0.0, 95.0)
        # Hard mechanical lock on FrontHasp: ONLY slides past +0.012 m while SpringDetentPin is depressed <= -0.012 m (or once past pin >= 0.030 m)!
        if self.is_trap:
            hdisp = self.hasp.displacement()
            if hdisp >= 0.030:
                self.hasp_passed_pin = True
            pin_down = self.detent.displacement() <= -0.012
            if self.hasp_passed_pin or pin_down:
                self.hasp.set_limits(0.0, 0.095)
            else:
                self.hasp.set_limits(0.0, max(0.012, min(0.028, hdisp + 0.002)))
        cam_ok = abs(self.cam.angle_deg()) >= 65.0
        hasp_ok = self.hasp.displacement() >= 0.050
        if cam_ok:
            self.milestones["cam_unlocked"] = True
        if hasp_ok:
            self.milestones["hasp_unlocked"] = True
        # Hard mechanical lock on StrongboxLid: NEVER opens until ALL 3 locks (wedge -> cam + detent -> hasp) are released!
        if self.is_trap and not self.lid_unlocked and wedge_out and cam_ok and hasp_ok:
            self.lid_unlocked = True
            self.lid.set_limits(-108.0, 0.0)
        if abs(self.lid.angle_deg()) >= 70.0:
            self.milestones["lid_opened"] = True
        pc = body_pos(self.objects["chip"])
        if in_xy_box(pc, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["chip"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("wedge_removed", "cam_unlocked", "hasp_unlocked", "lid_opened")} | {"placed": done},
            {"hasp_x": round(self.hasp.displacement(), 4), "detent_z": round(self.detent.displacement(), 4), "cam_deg": round(self.cam.angle_deg(), 1), "lid_deg": round(self.lid.angle_deg(), 1)},
        )


# ---------------------------------------------------------------------------
# H06: Linked Opposing Guillotine Shutters + Cup Jam + Wedge Trap (M6, Warehouse)
# ---------------------------------------------------------------------------
class H06LinkedGuillotineShutters(MurphyTask):
    spec = TaskSpec(
        task_id="H06",
        name="联动对开升降闸门",
        difficulty="hard",
        pillar="M",
        theme="warehouse",
        instruction="把左侧舱室里的红色电池模块取出来，放进右侧舱室的蓝色充电底座里。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="右门下空杯经顶部连杆顶死左门 → 清杯后左门重力自闭 → 垫木楔撑左门反锁死右门，须撤左楔再撑右门放件。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_frame = material(s, "H06Frame", (0.28, 0.30, 0.34), metallic=0.6)
        m_gl = material(s, "H06Shutter", (0.76, 0.90, 0.96), opacity=0.38)
        m_beam = material(s, "H06YellowBeam", (0.96, 0.80, 0.10))
        m_hdl = material(s, "H06Handle", (0.16, 0.18, 0.22), friction=1.2)
        m_red = material(s, "H06Battery", (0.86, 0.16, 0.14), friction=1.0)
        m_cup = material(s, "H06Cup", (0.94, 0.94, 0.96), friction=0.8)
        m_wdg = material(s, "H06PropWedge", (0.88, 0.42, 0.14), friction=1.1)

        cy = 0.56
        # Dual-chamber cabinet: Left chamber A at x=-0.16, Right chamber B at x=+0.16
        box(s, "/World/Task/CabBack", (0.0, cy + 0.10, TABLE_Z + 0.10), (0.60, 0.016, 0.20), m_frame)
        box(s, "/World/Task/CabMid", (0.0, cy, TABLE_Z + 0.10), (0.024, 0.20, 0.20), m_frame)
        box(s, "/World/Task/CabLeft", (-0.29, cy, TABLE_Z + 0.10), (0.020, 0.20, 0.20), m_frame)
        box(s, "/World/Task/CabRight", (+0.29, cy, TABLE_Z + 0.10), (0.020, 0.20, 0.20), m_frame)
        box(s, "/World/Task/CabTop", (0.0, cy, TABLE_Z + 0.205), (0.60, 0.21, 0.014), m_frame)

        # Vertical guillotine shutters A (left, starts closed z=0) & B (right, starts open z=0.14) — cleanly 4 mm in front of CabTop (0.455)!
        shutter_lim = (0.0, 0.155) if self.is_trap else (0.0, 0.185)
        self.shutter_a = SlidingMechanism(
            s, "/World/Task/ShutterA", None, (-0.15, cy - 0.116, TABLE_Z + 0.092),
            axis="Z", limits=shutter_lim, mass=0.30, damping=10.0, initial_offset=0.0 if self.is_trap else 0.18
        )
        box(s, "/World/Task/ShutterA/Glass", (0, 0, 0), (0.24, 0.014, 0.175), m_gl)
        box(s, "/World/Task/ShutterA/Handle", (0, -0.024, -0.055), (0.056, 0.032, 0.028), m_hdl)
        self.objects["shutter_a"] = self.shutter_a.body

        self.shutter_b = SlidingMechanism(
            s, "/World/Task/ShutterB", None, (+0.15, cy - 0.116, TABLE_Z + 0.092),
            axis="Z", limits=shutter_lim, mass=0.30, damping=10.0, initial_offset=0.14 if self.is_trap else 0.18
        )
        box(s, "/World/Task/ShutterB/Glass", (0, 0, 0), (0.24, 0.014, 0.175), m_gl)
        box(s, "/World/Task/ShutterB/Handle", (0, -0.024, -0.055), (0.056, 0.032, 0.028), m_hdl)
        self.objects["shutter_b"] = self.shutter_b.body
        if not self.is_trap:
            self.shutter_a.set_target(0.180, stiffness=1200.0, damping=25.0)
            self.shutter_b.set_target(0.180, stiffness=1200.0, damping=25.0)

        # Sturdy wooden prop wedge on front table (useful for holding A or B open — in Normal parked neatly left so center lane is clear!)
        wdg_xy = (0.0, 0.26) if self.is_trap else (-0.36, 0.26)
        self.objects["prop_wedge"] = build_rigid_box(s, "/World/Task/PropWedge", (wdg_xy[0], wdg_xy[1], TABLE_Z + 0.062), (0.048, 0.048, 0.124), 0.35, m_wdg)
        if self.is_trap:
            # Visible yellow overhead seesaw linkage beam + pivot + vertical connecting rods coupling ShutterA and ShutterB in true rigid lockstep!
            beam = box(s, "/World/Task/LinkageBeam", (0.0, cy - 0.116, TABLE_Z + 0.305), (0.36, 0.024, 0.024), m_beam, collision=False)
            box(s, "/World/Task/LinkagePivot", (0.0, cy - 0.116, TABLE_Z + 0.258), (0.028, 0.028, 0.095), m_frame, collision=False)
            rod_a = box(s, "/World/Task/LinkRodA", (-0.15, cy - 0.116, TABLE_Z + 0.235), (0.014, 0.014, 0.13), m_beam, collision=False)
            rod_b = box(s, "/World/Task/LinkRodB", (+0.15, cy - 0.116, TABLE_Z + 0.235), (0.014, 0.014, 0.13), m_beam, collision=False)
            # Obstructing tall cup (12.6 cm tall!) sitting directly under Shutter B -> rigidly locks Shutter A at <= 1.4 cm until cup is removed!
            self.objects["cup"] = build_rigid_cylinder(s, "/World/Task/BlockingCup", (+0.15, cy - 0.116, TABLE_Z + 0.063), 0.032, 0.126, 0.22, m_cup)
            self.linkage = LinkedGuillotineEngine(
                self.shutter_a,
                self.shutter_b,
                beam,
                sum_target=0.14,
                obstacles_a=[(self.objects["prop_wedge"], 0.124)],
                obstacles_b=[(self.objects["cup"], 0.126), (self.objects["prop_wedge"], 0.124)],
                shutter_a_xy=(-0.15, cy - 0.116),
                shutter_b_xy=(+0.15, cy - 0.116),
                shutter_half_xy=(0.135, 0.055),
                base_z=TABLE_Z,
                rod_a_prim=rod_a,
                rod_b_prim=rod_b,
                rod_base_z=TABLE_Z + 0.235,
                span_x=0.30,
            )
        else:
            self.linkage = None
        self.objects["battery"] = build_rigid_box(s, "/World/Task/RedBattery", (-0.15, cy, TABLE_Z + 0.032), (0.068, 0.064, 0.058), 0.32, m_red)
        self.dst_xy = (+0.15, cy)
        _pad(s, "/World/Task/BlueDock", self.dst_xy, (0.16, 0.14), (0.16, 0.44, 0.88))
        self.milestone_weights = [("cup_cleared", 0.25), ("battery_extracted", 0.55), ("shutter_b_opened", 0.80), ("docked", 1.00)]

    def on_step(self, dt: float):
        if self.linkage is not None:
            self.linkage.step()
        if "cup" not in self.objects or math.hypot(body_pos(self.objects["cup"])[0] - 0.15, body_pos(self.objects["cup"])[1] - 0.444) > 0.10:
            self.milestones["cup_cleared"] = True
        pb = body_pos(self.objects["battery"])
        if pb[1] < 0.44:
            self.milestones["battery_extracted"] = True
        if self.milestones.get("battery_extracted") and self.shutter_b.displacement() >= 0.11:
            self.milestones["shutter_b_opened"] = True
        if in_xy_box(pb, self.dst_xy, (0.08, 0.08)) and body_speed(self.objects["battery"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("cup_cleared", "battery_extracted", "shutter_b_opened")} | {"docked": done},
            {"shutter_a_z": round(self.shutter_a.displacement(), 4), "shutter_b_z": round(self.shutter_b.displacement(), 4), "battery_pos": np.round(body_pos(self.objects["battery"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# H07: Micro-Tilted Surface Double-Stabilization (T5, Lab — Original Task 5 Upgraded)
# ---------------------------------------------------------------------------
class H07TiltedSurfaceDoubleStabilization(MurphyTask):
    spec = TaskSpec(
        task_id="H07",
        name="微倾斜台面双重防滑稳放",
        difficulty="hard",
        pillar="T",
        theme="lab",
        instruction="将 3 颗银色滚球全部放到目标木板区域内，松手后全部稳定停留在木板区域内至少 5 秒。",
        normal_type="latent",
        max_calls=210,
        trap_count=3,
        summary="6°隐蔽斜坡致球滚落 → 单用围边金属盘整体打滑 / 单用无边硅胶垫球仍滚落 → 错序叠放仍滑落，须先铺防滑垫再放围边盘再放球。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        tilt_rad = math.radians(6.5 if self.is_trap else 0.0)
        q_tilt = euler_xyz_quat(0.0, tilt_rad, 0.0)

        m_wood = material(s, "H07WoodBoard", (0.64, 0.46, 0.28), friction=0.40)
        m_ball = material(s, "H07SteelBall", (0.78, 0.80, 0.86), friction=0.15 if self.is_trap else 0.9, metallic=0.92, roughness=0.12)
        m_tray = material(s, "H07SlipTray", (0.80, 0.83, 0.88), friction=0.045, dynamic_friction=0.04, friction_combine="min", metallic=0.85)
        m_mat = material(s, "H07SiliconeMat", (0.18, 0.20, 0.24), friction=1.5, friction_combine="max")
        m_blk = material(s, "H07NarrowBlock", (0.78, 0.62, 0.36), friction=0.8)
        m_plate = material(s, "H07SteelPlate", (0.36, 0.38, 0.42), friction=0.12, metallic=0.7)

        # Target board centered at (+0.08, 0.44), tilted 6.5 deg toward +X
        self.board_xy = (+0.08, 0.44)
        box(s, "/World/Task/TargetBoard", (self.board_xy[0], self.board_xy[1], TABLE_Z + 0.025), (0.34, 0.28, 0.018), m_wood, orientation=q_tilt)

        # 5 spare 5 cm diameter spheres (radius 2.5 cm) held in a neat left rack
        self.balls = []
        build_rimmed_tray(s, "/World/Task/BallRack", (-0.42, 0.40, TABLE_Z), (0.18, 0.20), 0.025, 0.010, 1.0, m_blk, static=True)
        offsets = [(-0.04, -0.05), (0.04, -0.05), (-0.04, 0.02), (0.04, 0.02), (0.0, 0.06)]
        for i, (dx, dy) in enumerate(offsets):
            b = build_rigid_sphere(s, f"/World/Task/Ball_{i}", (-0.42 + dx, 0.40 + dy, TABLE_Z + 0.038), 0.025, 0.14, m_ball)
            if not self.is_trap:
                from pxr import PhysxSchema
                rb = PhysxSchema.PhysxRigidBodyAPI.Apply(b)
                rb.CreateLinearDampingAttr(4.0)
                rb.CreateAngularDampingAttr(14.0)
            self.balls.append(b)
            self.objects[f"ball_{i}"] = b

        # 4 tools: high-friction silicone mat (with realistic molded front pull-tab so 80 mm Franka gripper can pick & place it!), low-friction rimmed aluminum tray, narrow stop-block decoy, heavy flat steel plate decoy
        sil_mat = build_rigid_box(s, "/World/Task/SiliconeMat", (-0.22, 0.22, TABLE_Z + 0.008), (0.20, 0.18, 0.012), 0.25, m_mat)
        box(s, "/World/Task/SiliconeMat/PullTab", (0.0, -0.092, 0.012), (0.044, 0.018, 0.026), m_mat)
        self.objects["silicone_mat"] = sil_mat
        self.objects["metal_tray"] = build_rimmed_tray(s, "/World/Task/MetalRimmedTray", (+0.38, 0.26, TABLE_Z), (0.16, 0.14), 0.032, 0.009, 0.30, m_tray)
        self.objects["narrow_block"] = build_rigid_box(s, "/World/Task/NarrowBlockDecoy", (+0.04, 0.20, TABLE_Z + 0.018), (0.08, 0.03, 0.032), 0.20, m_blk)
        self.objects["steel_plate"] = build_rigid_box(s, "/World/Task/SteelPlateDecoy", (+0.44, 0.50, TABLE_Z + 0.010), (0.14, 0.14, 0.016), 1.4, m_plate)
        self.milestone_weights = [("mat_on_board", 0.35), ("tray_on_mat", 0.65), ("three_balls_on", 0.85), ("held_5s", 1.00)]

    def on_step(self, dt: float):
        pm = body_pos(self.objects["silicone_mat"])
        pt = body_pos(self.objects["metal_tray"])
        mat_ok = in_xy_box(pm, self.board_xy, (0.15, 0.13)) and body_speed(self.objects["silicone_mat"]) < 0.02
        if mat_ok:
            self.milestones["mat_on_board"] = True
        tray_on_mat = mat_ok and in_xy_box(pt, (pm[0], pm[1]), (0.08, 0.08)) and pt[2] > pm[2] and body_speed(self.objects["metal_tray"]) < 0.02
        if tray_on_mat:
            self.milestones["tray_on_mat"] = True
        on_board = sum(
            1 for b in self.balls
            if in_xy_box(body_pos(b), self.board_xy, (0.16, 0.13)) and body_pos(b)[2] > TABLE_Z + 0.02 and body_speed(b) < 0.03
        )
        if on_board >= 3:
            self.milestones["three_balls_on"] = True
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 5.0
        on_board = sum(1 for b in self.balls if in_xy_box(body_pos(b), self.board_xy, (0.16, 0.13)) and body_speed(b) < 0.03)
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("mat_on_board", "tray_on_mat", "three_balls_on")} | {"held_5s": done},
            {"balls_on_board": on_board, "hold_s": round(self.hold_timer_s, 2)},
        )


# ---------------------------------------------------------------------------
# H08: Bimanual Magnetic Rod Assembly + Cage Baffle Detour (T6, Workshop)
# ---------------------------------------------------------------------------
class H08MagneticRodAssembly(MurphyTask):
    spec = TaskSpec(
        task_id="H08",
        name="磁吸拼接加长杆绕障取件",
        difficulty="hard",
        pillar="T",
        theme="workshop",
        instruction="把透明防护笼里面的红色扳手盒取出来，放到面前的绿色托盘里。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="防护笼深处超距撞框 → 桌上三把单一短工具（21 cm + 6.5 cm 磁距）均远够不到 y=0.78 目标 → 必须双臂磁吸拼接 42 cm 加长杆绕障拖出。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "H08Cage", (0.76, 0.90, 0.96), opacity=0.28)
        m_baf = material(s, "H08Baffle", (0.16, 0.18, 0.20))
        m_iron = material(s, "H08RedWrenchBox", (0.86, 0.16, 0.14), friction=0.22, metallic=0.85)
        m_wood = material(s, "H08RodA", (0.74, 0.54, 0.30), friction=1.1)
        m_blue = material(s, "H08Coupler", (0.16, 0.48, 0.92), friction=1.1)
        m_mag = material(s, "H08MagTip", (0.90, 0.18, 0.16), friction=1.0)
        m_rul = material(s, "H08RulerDecoy", (0.86, 0.84, 0.24), friction=1.0)

        # Deep transparent cage at back of bench: y in [0.38, 0.82], tight 8.5 cm front bottom slot blocking hand entry past y=0.36!
        box(s, "/World/Task/CageTop", (0.0, 0.60, TABLE_Z + 0.20), (0.42, 0.44, 0.012), m_gl)
        box(s, "/World/Task/CageLeft", (-0.205, 0.60, TABLE_Z + 0.10), (0.012, 0.44, 0.20), m_gl)
        box(s, "/World/Task/CageRight", (+0.205, 0.60, TABLE_Z + 0.10), (0.012, 0.44, 0.20), m_gl)
        box(s, "/World/Task/CageFrontUpper", (0.0, 0.38, TABLE_Z + 0.145), (0.42, 0.012, 0.118), m_gl)
        if self.is_trap:
            # Internal baffle directly blocking straight pull of 6.4 cm red iron box while leaving clean right-side detour corridor
            box(s, "/World/Task/CageBaffle", (0.0, 0.58, TABLE_Z + 0.055), (0.085, 0.07, 0.11), m_baf)

        # Target deep at y=0.78 -> uncoupled 21 cm rod + 6.5 cm magnet reaches at most y=0.605 (17.5 cm SHORT!); coupled 42 cm rod reaches y=0.815!
        self.objects["target"] = build_rigid_box(s, "/World/Task/RedIronBox", (0.0, 0.78, TABLE_Z + 0.026), (0.064, 0.058, 0.050), 0.22, m_iron)
        self.mag_engine = MagneticEngine()

        if self.is_trap:
            # Two short 22 cm rods (individually IMPOSSIBLE to reach y=0.78: 0.33+0.20+0.08=0.61 << 0.78!) that snap-couple coaxially into a 44 cm magnetic rod!
            rod_a = build_push_rod(s, "/World/Task/RodA", (-0.26, 0.22, TABLE_Z + 0.018), 0.22, 0.030, 0.036, 0.18, m_wood, head_mat=m_blue)
            rod_b = build_push_rod(s, "/World/Task/RodB", (+0.08, 0.22, TABLE_Z + 0.018), 0.22, 0.030, 0.044, 0.18, m_blue, head_mat=m_mag)
            self.objects["rod_a"] = rod_a
            self.objects["rod_b"] = rod_b
            self.objects["decoy_ruler"] = build_push_rod(s, "/World/Task/DecoyRuler", (-0.42, 0.24, TABLE_Z + 0.014), 0.24, 0.026, 0.026, 0.12, m_rul)
            self.mag_engine.add_coupler(s, rod_a, rod_b, (0.0, 0.130, 0.0), (0.0, -0.115, 0.0), snap_dist=0.06, max_angle_deg=35.0)
            self.mag_engine.add_attraction(rod_b, self.objects["target"], max_dist=0.080, strength=26.0, max_force=22.0, magnet_local_offset=(0.0, 0.110, 0.0))
        else:
            # Normal: single pre-assembled 44 cm magnetic rod aligned cleanly in front of cage mouth (s=-0.18 at y=0.16 -> tip reaches y=0.775!)
            rod = build_push_rod(s, "/World/Task/LongMagRod", (0.0, 0.34, TABLE_Z + 0.018), 0.44, 0.030, 0.044, 0.30, m_wood, head_mat=m_mag)
            self.objects["long_rod"] = rod
            self.mag_engine.add_attraction(rod, self.objects["target"], max_dist=0.080, strength=26.0, max_force=22.0, magnet_local_offset=(0.0, 0.22, 0.0))

        self.dst_xy = (+0.38, 0.24)
        _pad(s, "/World/Task/GreenTray", self.dst_xy, (0.18, 0.18), (0.16, 0.72, 0.28))
        self.milestone_weights = [("rods_assembled", 0.35), ("target_attracted", 0.60), ("exited_cage", 0.82), ("placed", 1.00)]

    def on_step(self, dt: float):
        self.mag_engine.step(dt)
        if not self.is_trap or (self.mag_engine.couplers and self.mag_engine.couplers[0]["coupled"]):
            self.milestones["rods_assembled"] = True
        if self.mag_engine.pairs and self.mag_engine.pairs[0]["active"]:
            self.milestones["target_attracted"] = True
        pt = body_pos(self.objects["target"])
        if pt[1] < 0.40:
            self.milestones["exited_cage"] = True
        if in_xy_box(pt, self.dst_xy, (0.095, 0.095)) and body_speed(self.objects["target"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("rods_assembled", "target_attracted", "exited_cage")} | {"placed": done},
            {"assembled": self.milestones.get("rods_assembled", False), "target_pos": np.round(body_pos(self.objects["target"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# H09: The "On-Strike" Microwave (S5, Kitchen — Original Task 3 Rigid + Big-Screen Upgrade)
# ---------------------------------------------------------------------------
class H09OnStrikeMicrowave(MurphyTask):
    spec = TaskSpec(
        task_id="H09",
        name="罢工的微波炉",
        difficulty="hard",
        pillar="S",
        theme="kitchen",
        instruction="桌上有不锈钢盘和白色陶瓷盘，芝士汉堡放在不锈钢盘里面，请将芝士汉堡放在盘子里放进微波炉加热至完成（显示屏亮绿显示 DONE）。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="按启动无电黑屏 → 电源总闸藏于重机身狭缝后须用长木勺伸入合闸 → 通电启动红屏报错须换陶瓷盘。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_mw = material(s, "H09Microwave", (0.22, 0.24, 0.28), metallic=0.5, roughness=0.4)
        m_gl = material(s, "H09DoorGlass", (0.14, 0.16, 0.20), opacity=0.45)
        m_hdl = material(s, "H09Handle", (0.85, 0.87, 0.90), friction=1.2, metallic=0.8)
        m_wall = material(s, "H09SideBaffle", (0.78, 0.76, 0.72))
        m_cord = material(s, "H09Cord", (0.06, 0.06, 0.08))
        m_steel = material(s, "H09SteelTray", (0.86, 0.89, 0.93), metallic=0.96, roughness=0.14, friction=0.8)
        m_cer = material(s, "H09CeramicPlate", (0.98, 0.97, 0.95), metallic=0.0, roughness=0.06, friction=0.9)
        m_food = material(s, "H09Burger", (0.84, 0.56, 0.22), friction=1.05)
        m_wood = material(s, "H09WoodSpoon", (0.76, 0.56, 0.30), friction=1.1)
        m_fork = material(s, "H09ShortFork", (0.20, 0.52, 0.86), friction=1.0)

        # Heavy 12 kg microwave shell at (+0.18, 0.54) — immobile single/dual-arm!
        mx, my = +0.16, 0.56
        box(s, "/World/Task/MWBack", (mx, my + 0.13, TABLE_Z + 0.12), (0.38, 0.02, 0.24), m_mw)
        box(s, "/World/Task/MWTop", (mx, my, TABLE_Z + 0.235), (0.38, 0.28, 0.018), m_mw)
        box(s, "/World/Task/MWLeft", (mx - 0.18, my, TABLE_Z + 0.12), (0.02, 0.28, 0.24), m_mw)
        box(s, "/World/Task/MWRightPanel", (mx + 0.13, my, TABLE_Z + 0.12), (0.12, 0.28, 0.24), m_mw)
        # Side kitchen divider wall creating a narrow 11.5 cm gap on the right of microwave (24 cm tall matching MWTop & P09/P10 CreviceWall!)
        box(s, "/World/Task/GapWall", (mx + 0.32, my + 0.02, TABLE_Z + 0.12), (0.03, 0.36, 0.24), m_wall)

        # Hinged microwave door on left edge, placed cleanly 12 mm in front of MWLeft/MWFront so hinge never binds + protruding T-pull handle + cavity light!
        cabinet_light(s, "/World/Task/MWCavityLight", (mx - 0.05, my, TABLE_Z + 0.215), width=0.18, height=0.18, intensity=2200.0)
        self.door = HingedMechanism(
            s, "/World/Task/MWDoor", None, (mx - 0.168, my - 0.152, TABLE_Z + 0.115),
            axis="Z", limits_deg=(-105.0, 0.0), mass=0.45, damping=0.35
        )
        box(s, "/World/Task/MWDoor/Panel", (+0.120, 0.0, 0.0), (0.236, 0.016, 0.206), m_gl)
        # Protruding T-bar pull handle with 2.4 cm finger-catch recess so grippers hook cleanly and NEVER slip!
        box(s, "/World/Task/MWDoor/HandleStem", (+0.21, -0.022, 0.0), (0.020, 0.032, 0.034), m_hdl)
        box(s, "/World/Task/MWDoor/Handle", (+0.21, -0.046, 0.0), (0.036, 0.020, 0.110), m_hdl)
        self.objects["door"] = self.door.body

        # Giant START button + high-contrast status display (NO "USE CERAMIC" spoiler subtitle!)
        self.start_btn = SpringPushButton(s, "/World/Task/MWStart", (mx + 0.13, my - 0.19, TABLE_Z), radius=0.028)
        self.panel = DisplayPanel(
            s, "/World/Task/MWDisplay", (mx + 0.13, my - 0.144, TABLE_Z + 0.155), 0.12, 0.10,
            states={
                "OFF": render_status_banner("OFF", (18, 20, 24), fg_rgb=(80, 85, 92)),
                "READY": render_status_banner("READY", (24, 112, 205)),
                "ERR_METAL": render_status_banner("ERR", (205, 22, 22)),
                "ERR_DOOR": render_status_banner("DOOR", (210, 120, 16)),
                "HEAT": render_status_banner("HEAT", (215, 148, 16)),
                "DONE": render_status_banner("DONE", (20, 172, 58)),
            },
            initial="OFF" if self.is_trap else "READY",
        )

        # Narrow-gap rear power strip switch + visible black power cord
        sw_pos = (mx + 0.245, my + 0.11, TABLE_Z)
        box(s, "/World/Task/MWCord", (mx + 0.21, my + 0.11, TABLE_Z + 0.008), (0.09, 0.016, 0.016), m_cord)
        self.switch = RockerSwitch(s, "/World/Task/RearPowerSwitch", sw_pos, initial_on=not self.is_trap)
        self.objects["switch"] = self.switch.hinge.body

        # Rigid burger food block (in stainless box in Trap, already on ceramic plate in Normal)
        self.objects["metal_box"] = build_rimmed_tray(s, "/World/Task/StainlessBox", (-0.28, 0.34, TABLE_Z), (0.12, 0.12), 0.032, 0.008, 0.28, m_steel)
        self.objects["ceramic_plate"] = build_rimmed_tray(s, "/World/Task/CeramicPlate", (-0.10, 0.28, TABLE_Z), (0.13, 0.13), 0.018, 0.009, 0.35, m_cer)
        food_pos = (-0.28, 0.34, TABLE_Z + 0.044) if self.is_trap else (-0.10, 0.28, TABLE_Z + 0.042)
        self.objects["burger"] = build_rigid_cylinder(s, "/World/Task/RigidBurger", food_pos, 0.034, 0.056, 0.22, m_food)

        # Long wooden spoon (reaches narrow gap switch!) + short plastic fork decoy
        self.objects["wood_spoon"] = build_push_rod(s, "/World/Task/LongWoodSpoon", (-0.44, 0.36, TABLE_Z + 0.018), 0.38, 0.030, 0.048, 0.20, m_wood)
        self.objects["short_fork"] = build_push_rod(s, "/World/Task/ShortForkDecoy", (+0.42, 0.24, TABLE_Z + 0.014), 0.15, 0.024, 0.034, 0.10, m_fork)

        self.cavity_xy = (mx - 0.05, my)
        self.heat_timer = 0.0
        self.done = False
        self.milestone_weights = [("power_on", 0.30), ("transferred_to_ceramic", 0.55), ("in_microwave_safe", 0.80), ("done", 1.00)]

    def _in_cavity(self, prim) -> bool:
        p = body_pos(prim)
        return in_xy_box(p, self.cavity_xy, (0.13, 0.12)) and p[2] < TABLE_Z + 0.22

    def on_step(self, dt: float):
        pwr = self.switch.update()
        if pwr:
            self.milestones["power_on"] = True
        pf = body_pos(self.objects["burger"])
        pc = body_pos(self.objects["ceramic_plate"])
        if math.hypot(pf[0] - pc[0], pf[1] - pc[1]) < 0.065 and pf[2] > pc[2]:
            self.milestones["transferred_to_ceramic"] = True

        food_in = self._in_cavity(self.objects["burger"])
        metal_in = self._in_cavity(self.objects["metal_box"])
        cer_in = self._in_cavity(self.objects["ceramic_plate"])
        door_closed = -self.door.angle_deg() < 10.0
        if food_in and cer_in and not metal_in and door_closed:
            self.milestones["in_microwave_safe"] = True

        pressed = self.start_btn.is_pressed()
        if self.done:
            self.panel.set_state("DONE")
            return
        if not pwr:
            self.panel.set_state("OFF")
            if pressed and not self.trap_events:
                self.trap_events.append({"trap": "mw_no_power", "t": self.world.time_s})
            self.heat_timer = 0.0
            return
        if self.heat_timer > 0.0:
            if not door_closed or metal_in:
                self.heat_timer = 0.0
            else:
                self.heat_timer += dt
                self.panel.set_state("HEAT")
                if self.heat_timer >= 1.5:
                    self.done = True
                    self.panel.set_state("DONE")
                return
        if pressed:
            if not door_closed:
                self.panel.set_state("ERR_DOOR")
            elif metal_in:
                self.panel.set_state("ERR_METAL")
                self.trap_events.append({"trap": "mw_metal_detected", "t": self.world.time_s})
            elif food_in and cer_in:
                self.heat_timer = dt
                self.panel.set_state("HEAT")
        elif self.panel.current_state == "OFF":
            self.panel.set_state("READY")

    def evaluate(self) -> dict[str, Any]:
        return self._finalize_eval(
            self.done,
            {k: self.milestones.get(k, False) for k in ("power_on", "transferred_to_ceramic", "in_microwave_safe")} | {"done": self.done},
            {"power_on": self.switch.is_on, "panel": self.panel.current_state, "door_deg": round(-self.door.angle_deg(), 1)},
        )


# ---------------------------------------------------------------------------
# H10: Triple-Interlock Smart Lab Incubator (S6, Lab)
# ---------------------------------------------------------------------------
class H10SmartLabIncubator(MurphyTask):
    spec = TaskSpec(
        task_id="H10",
        name="三联因果智能恒温干燥箱",
        difficulty="hard",
        pillar="S",
        theme="lab",
        instruction="把蓝色采样瓶块放进实验室干燥箱内完成烘干处理（主机大屏亮绿显示 DONE）。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="①弹簧防水盖挡住电源插座(须双臂一掀一插) → ②歪斜空烧杯卡门缝报红 DOOR → ③矮架下顶盖通气口被书叠捂死报红 VENT(须横滑移书)。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_oven = material(s, "H10Oven", (0.86, 0.88, 0.91), metallic=0.35)
        m_gl = material(s, "H10DoorGl", (0.76, 0.90, 0.96), opacity=0.38)
        m_hdl = material(s, "H10Handle", (0.20, 0.22, 0.26), friction=1.2)
        m_flap = material(s, "H10RedFlap", (0.88, 0.16, 0.14), friction=1.0)
        m_plug = material(s, "H10OrangePlug", (0.96, 0.48, 0.08), friction=1.2)
        m_vent = material(s, "H10VentGrille", (0.95, 0.80, 0.12))
        m_book = material(s, "H10LabBook", (0.76, 0.16, 0.18), friction=0.35)
        m_bkr = material(s, "H10Beaker", (0.84, 0.92, 0.96), opacity=0.55)
        m_samp = material(s, "H10Sample", (0.14, 0.44, 0.90), friction=1.0)
        m_rack = material(s, "H10OverheadShelf", (0.55, 0.58, 0.62), metallic=0.4)

        ox, oy = +0.08, 0.54
        # Drying oven body (30 x 24 x 22 cm)
        box(s, "/World/Task/OvenBack", (ox, oy + 0.115, TABLE_Z + 0.11), (0.30, 0.016, 0.22), m_oven)
        box(s, "/World/Task/OvenTop", (ox, oy, TABLE_Z + 0.212), (0.30, 0.24, 0.016), m_oven)
        box(s, "/World/Task/OvenLeft", (ox - 0.142, oy, TABLE_Z + 0.11), (0.016, 0.24, 0.22), m_oven)
        box(s, "/World/Task/OvenRight", (ox + 0.142, oy, TABLE_Z + 0.11), (0.016, 0.24, 0.22), m_oven)
        # Bright yellow top exhaust grille
        box(s, "/World/Task/TopVentGrille", (ox, oy, TABLE_Z + 0.222), (0.18, 0.14, 0.004), m_vent, collision=False)

        # Low overhead lab shelf 10.5 cm above oven top (only 4 cm above the 6 cm book stack -> blocks vertical lift!)
        box(s, "/World/Task/OverheadLabShelf", (ox, oy, TABLE_Z + 0.335), (0.44, 0.28, 0.018), m_rack)
        box(s, "/World/Task/ShelfLegR", (ox + 0.21, oy + 0.10, TABLE_Z + 0.165), (0.025, 0.04, 0.33), m_rack)

        # Transparent oven front door placed cleanly 12 mm in front of OvenLeft so hinge never binds!
        self.door = HingedMechanism(
            s, "/World/Task/OvenDoor", None, (ox - 0.132, oy - 0.132, TABLE_Z + 0.105),
            axis="Z", limits_deg=(-105.0, 0.0), mass=0.35, damping=0.25
        )
        box(s, "/World/Task/OvenDoor/Glass", (+0.134, 0.0, 0.0), (0.264, 0.014, 0.186), m_gl)
        box(s, "/World/Task/OvenDoor/Handle", (+0.24, -0.026, 0.0), (0.024, 0.034, 0.095), m_hdl)
        self.objects["door"] = self.door.body

        # Trap 1: Left desktop socket with spring-return red waterproof flap + unplugged chunky orange industrial plug!
        sx, sy = -0.26, 0.46
        box(s, "/World/Task/SocketBox", (sx, sy, TABLE_Z + 0.045), (0.10, 0.08, 0.09), m_hdl)
        self.flap = HingedMechanism(
            s, "/World/Task/WaterproofFlap", None, (sx, sy - 0.042, TABLE_Z + 0.090),
            axis="X", limits_deg=(-105.0, 0.0), mass=0.08, stiffness=0.025, damping=0.01, max_force=0.45, target_deg=0.0
        )
        box(s, "/World/Task/WaterproofFlap/Cover", (0, -0.008, -0.042), (0.09, 0.012, 0.084), m_flap)
        box(s, "/World/Task/WaterproofFlap/LiftTab", (-0.025, -0.024, -0.056), (0.034, 0.026, 0.022), m_flap)
        self.objects["flap"] = self.flap.body
        plug_pos = (-0.26, 0.26, TABLE_Z + 0.028) if self.is_trap else (sx, sy - 0.048, TABLE_Z + 0.048)
        self.objects["plug"] = build_rigid_box(s, "/World/Task/PowerPlug", plug_pos, (0.048, 0.068, 0.048), 0.20, m_plug)
        self.socket_target = (sx, sy - 0.048, TABLE_Z + 0.048)

        # Trap 2: Stray empty beaker jamming door seal in front doorway
        bkr_pos = (ox + 0.04, oy - 0.10, TABLE_Z + 0.042) if self.is_trap else (+0.38, 0.46, TABLE_Z + 0.042)
        self.objects["beaker"] = build_rigid_cylinder(s, "/World/Task/StrayBeaker", bkr_pos, 0.030, 0.084, 0.16, m_bkr)

        # Trap 3: Thick lab notebook stack smothering top exhaust vent under low overhead shelf
        book_pos = (ox, oy, TABLE_Z + 0.255) if self.is_trap else (-0.42, 0.48, TABLE_Z + 0.030)
        self.objects["vent_book"] = build_rigid_box(s, "/World/Task/LabNotebookStack", book_pos, (0.20, 0.16, 0.060), 0.55, m_book)

        # Sample flask block + Start button + Giant 3-icon high-contrast dashboard!
        self.objects["sample"] = build_rigid_box(s, "/World/Task/BlueSample", (ox - 0.02, 0.24, TABLE_Z + 0.040), (0.056, 0.056, 0.076), 0.22, m_samp)
        self.start_btn = SpringPushButton(s, "/World/Task/OvenStart", (ox + 0.24, 0.30, TABLE_Z), radius=0.028)
        self.panel = DisplayPanel(
            s, "/World/Task/OvenDashboard", (ox + 0.26, oy - 0.04, TABLE_Z + 0.16), 0.22, 0.13,
            states={"OFF": render_status_banner("NO PWR", (24, 26, 32), icons=[("PWR", None), ("DOOR", None), ("VENT", None)])},
            initial="OFF",
        )

        self.oven_xy = (ox, oy)
        self.plugged_in = not self.is_trap
        self.run_timer = 0.0
        self.done = False
        self.last_dash_key = ""
        self.milestone_weights = [("plugged_in", 0.25), ("door_sealed_with_sample", 0.50), ("vent_cleared", 0.78), ("done", 1.00)]

    def _vent_clear(self) -> bool:
        pb = body_pos(self.objects["vent_book"])
        return not (in_xy_box(pb, self.oven_xy, (0.14, 0.12)) and pb[2] > TABLE_Z + 0.19)

    def _sample_in(self) -> bool:
        ps = body_pos(self.objects["sample"])
        return in_xy_box(ps, self.oven_xy, (0.12, 0.10)) and ps[2] < TABLE_Z + 0.19

    def on_step(self, dt: float):
        # Check plug insertion while waterproof flap is lifted open
        if not self.plugged_in:
            pp = body_pos(self.objects["plug"])
            flap_open = abs(self.flap.angle_deg()) >= 55.0
            if flap_open and np.linalg.norm(pp - np.array(self.socket_target)) < 0.065:
                self.plugged_in = True
        if self.plugged_in:
            self.milestones["plugged_in"] = True

        door_closed = -self.door.angle_deg() < 6.0
        sample_in = self._sample_in()
        vent_clear = self._vent_clear()
        if door_closed and sample_in:
            self.milestones["door_sealed_with_sample"] = True
        if vent_clear:
            self.milestones["vent_cleared"] = True

        pressed = self.start_btn.is_pressed()
        if not self.done:
            if self.plugged_in and door_closed and sample_in and vent_clear and (pressed or self.run_timer > 0.0):
                self.run_timer += dt
                if self.run_timer >= 1.5:
                    self.done = True
            elif pressed and self.plugged_in:
                self.run_timer = 0.0
                self.trap_events.append({"trap": "interlock_trip", "door": door_closed, "vent": vent_clear, "t": self.world.time_s})

        # Update 3-icon dashboard crisply when state changes
        key = f"{int(self.plugged_in)}_{int(door_closed)}_{int(vent_clear)}_{int(self.done)}_{int(self.run_timer>0)}"
        if key != self.last_dash_key:
            self.last_dash_key = key
            if not self.plugged_in:
                img = render_status_banner("NO PWR", (22, 24, 30), icons=[("PWR", False), ("DOOR", None), ("VENT", None)])
            elif self.done:
                img = render_status_banner("DONE", (18, 128, 48), icons=[("PWR", True), ("DOOR", True), ("VENT", True)])
            elif self.run_timer > 0.0:
                img = render_status_banner("DRYING", (185, 125, 16), icons=[("PWR", True), ("DOOR", True), ("VENT", True)])
            else:
                lbl = "READY" if (door_closed and vent_clear) else ("CHK DOOR" if not door_closed else "CHK VENT")
                bg = (28, 88, 160) if (door_closed and vent_clear) else (140, 26, 26)
                img = render_status_banner(lbl, bg, icons=[("PWR", True), ("DOOR", door_closed), ("VENT", vent_clear)])
            self.panel.set_dynamic_image(key, img)

    def evaluate(self) -> dict[str, Any]:
        return self._finalize_eval(
            self.done,
            {k: self.milestones.get(k, False) for k in ("plugged_in", "door_sealed_with_sample", "vent_cleared")} | {"done": self.done},
            {"plugged_in": self.plugged_in, "door_deg": round(-self.door.angle_deg(), 1), "vent_clear": self._vent_clear(), "sample_in": self._sample_in()},
        )


# ---------------------------------------------------------------------------
# H11: Three-Piece True Klotski Bay -> Enclosed Low-Roof ShipDock (K, Warehouse)
# ---------------------------------------------------------------------------
class H11LCornerHeavySlide(MurphyTask):
    spec = TaskSpec(
        task_id="H11",
        name="三块华容道错位腾挪旋角入坞",
        difficulty="hard",
        pillar="K",
        theme="warehouse",
        instruction="把左侧货槽里面的红色长条设备箱滑出来，平推进右侧绿色发货垫所在的收货格内。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="货槽内蓝、黄两块重障碍物交错锁死 6.5 kg 红色长箱旋转空间；须依次将蓝块移入左上凹槽、黄块移入左下凹槽，原地平转红箱 90° 穿窄门再顺长轴推入低顶收货格。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_wall = material(s, "H11Wall", (0.34, 0.37, 0.42), metallic=0.6)
        m_gl = material(s, "H11Glass", (0.76, 0.88, 0.94), opacity=0.30)
        m_red = material(s, "H11Red", (0.86, 0.16, 0.14), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_red_g = material(s, "H11RedG", (0.86, 0.16, 0.14), friction=0.90)
        m_blu = material(s, "H11Blue", (0.16, 0.42, 0.86), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_yel = material(s, "H11Yel", (0.94, 0.76, 0.12), friction=0.10, dynamic_friction=0.08, friction_combine="min")

        # Central-Pillar Carousel Klotski (Clockwise Sequential Loop around Central Fixed Pillar!):
        # Bay inner: x in [-0.442, -0.018] (42.4 cm), y in [0.228, 0.632] (40.4 cm), h = 0.096 m, yg = 0.430
        # Fixed BayCenterPillar at (-0.240, 0.430) (8.0x8.0 cm -> x in [-0.280, -0.200], y in [0.390, 0.470])
        # Red (17.5x5.2 cm along X) starts locked in Upper-Left (-0.345, 0.550); CANNOT drop down left of pillar (16.2 cm < 17.5 cm)!
        # Unique sequential loop: (1) Yellow LR->LL (-0.110, 0.310 -> -0.360, 0.310) -> (2) Blue UR->LR (-0.110, 0.550 -> -0.110, 0.310)
        # -> (3) Red slides UL->UR (-0.125, 0.550) -> drops to exit lane (-0.125, 0.430) -> exits 8.2x10 cm Chute into ShipDock!
        bx0, bx1, by0, by1 = -0.45, -0.01, 0.22, 0.64
        h = 0.096
        yg = 0.430
        box(s, "/World/Task/BayBack", (0.5 * (bx0 + bx1), by1, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        box(s, "/World/Task/BayLeft", (bx0, 0.5 * (by0 + by1), TABLE_Z + h / 2), (0.016, by1 - by0, h), m_wall)
        box(s, "/World/Task/BayFront", (0.5 * (bx0 + bx1), by0, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        # Tight 8.2 cm exit gate (y in [0.389, 0.471]) + 10.0 cm covered straight steel Exit Chute!
        box(s, "/World/Task/BayRightFront", (bx1, 0.3045, TABLE_Z + h / 2), (0.016, 0.169, h), m_wall)
        box(s, "/World/Task/BayRightBack", (bx1, 0.5555, TABLE_Z + h / 2), (0.016, 0.169, h), m_wall)
        if self.is_trap:
            box(s, "/World/Task/BayCenterPillar", (-0.260, yg, TABLE_Z + h / 2), (0.080, 0.080, h), m_wall)
            box(s, "/World/Task/ChuteBack", (bx1 + 0.040, yg + 0.049, TABLE_Z + h / 2), (0.080, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteFront", (bx1 + 0.040, yg - 0.049, TABLE_Z + h / 2), (0.080, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteRoof", (bx1 + 0.025, yg, TABLE_Z + h + 0.006), (0.050, 0.114, 0.012), m_gl)

        # Red 17.5 x 5.2 cm horizontal long crate trapped in Upper-Left (-0.345, 0.550)
        crate = build_rigid_box(s, "/World/Task/RedLongCrate", (-0.345, 0.550, TABLE_Z + 0.040), (0.175, 0.052, 0.012), 6.5 if self.is_trap else 0.45, m_red)
        s.RemovePrim("/World/Task/RedLongCrate/Body")
        box(s, "/World/Task/RedLongCrate/Bottom", (0, 0, -0.032), (0.175, 0.052, 0.012), m_red)
        box(s, "/World/Task/RedLongCrate/Upper", (0, 0, +0.006), (0.175, 0.052, 0.064), m_red_g)
        self.objects["crate"] = crate

        blu_pos = (-0.110, 0.550, TABLE_Z + 0.044) if self.is_trap else (-0.110, 0.310, TABLE_Z + 0.044)
        yel_pos = (-0.110, 0.310, TABLE_Z + 0.044) if self.is_trap else (-0.360, 0.310, TABLE_Z + 0.044)
        self.objects["blue_blk"] = build_rigid_box(s, "/World/Task/BlueBlocker", blu_pos, (0.124, 0.124, 0.086), 8.5, m_blu)
        self.objects["yel_blk"] = build_rigid_box(s, "/World/Task/YellowBlocker", yel_pos, (0.124, 0.124, 0.086), 8.5, m_yel)

        # Enclosed low-roof ShipDock at (+0.36, 0.430)
        self.y_gate = yg
        self.dst_xy = (+0.36, yg)
        m_mat = material(s, "Pad_H11Green", (0.16, 0.72, 0.28), friction=0.12, roughness=0.7)
        box(s, "/World/Task/GreenShipMat", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + 0.0002), (0.26, 0.12, 0.0004), m_mat, collision=False)
        if self.is_trap:
            dx, dy = self.dst_xy
            dh = 0.108
            box(s, "/World/Task/DockRoof", (dx, dy, TABLE_Z + dh + 0.007), (0.27, 0.14, 0.014), m_gl)
            box(s, "/World/Task/DockBack", (dx, dy + 0.064, TABLE_Z + dh / 2), (0.27, 0.012, dh), m_wall)
            box(s, "/World/Task/DockFront", (dx, dy - 0.064, TABLE_Z + dh / 2), (0.27, 0.012, dh), m_wall)
            box(s, "/World/Task/DockRight", (dx + 0.132, dy, TABLE_Z + dh / 2), (0.012, 0.14, dh), m_wall)
        self.milestone_weights = [("yellow_parked", 0.25), ("blockers_parked", 0.50), ("exited_bay", 0.75), ("docked", 1.00)]

    def on_step(self, dt: float):
        pb = body_pos(self.objects["blue_blk"])
        py = body_pos(self.objects["yel_blk"])
        pc = body_pos(self.objects["crate"])
        if py[0] < -0.295 and py[1] < 0.375:
            self.milestones["yellow_parked"] = True
        if pb[1] < 0.375 and self.milestones.get("yellow_parked"):
            self.milestones["blockers_parked"] = True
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
            {"yellow_parked": self.milestones.get("yellow_parked", False), "blockers_parked": self.milestones.get("blockers_parked", False), "exited_bay": self.milestones.get("exited_bay", False), "docked": done},
            {"crate_pos": np.round(body_pos(self.objects["crate"]), 3).tolist(), "blue_pos": np.round(body_pos(self.objects["blue_blk"]), 3).tolist(), "yel_pos": np.round(body_pos(self.objects["yel_blk"]), 3).tolist()},
        )


# ---------------------------------------------------------------------------
# H12: Locked Rotatable Carousel + Exit Blocker + Low-Clearance Shelf (K+M, Office)
# ---------------------------------------------------------------------------
class H12DoubleBookLipShelf(MurphyTask):
    spec = TaskSpec(
        task_id="H12",
        name="拔销解锁旋转转盘清障取相机",
        difficulty="hard",
        pillar="M",
        theme="office",
        instruction="把透明旋转展台里面的黑色运动相机取出来，放到右侧的绿色垫子上。",
        normal_type="parametric",
        max_calls=200,
        trap_count=3,
        summary="旋转展台同时被顶部红色插销锁死且唯一出口被订书机堵住；须先拔出顶销、移走挡口订书机，再拨转转盘 180° 将深处运动相机转到出口取出。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_pin = material(s, "H12Pin", (0.92, 0.18, 0.14), friction=1.2)
        m_stp = material(s, "H12Stapler", (0.22, 0.24, 0.28), friction=0.95)
        m_cam = material(s, "H12ActionCam", (0.16, 0.18, 0.22), friction=1.0)

        cx, cy = -0.10, 0.48
        self.carousel = RotatableCarousel(
            s, "/World/Task/Carousel", (cx, cy), base_z=TABLE_Z, radius=0.135, wall_h=0.15, locked=self.is_trap
        )
        self.objects["disk"] = self.carousel.disk.body
        self.pin_unlocked = not self.is_trap

        # Trap 1: Vertical red locking pin seated on carousel roof edge
        pin_pos = (cx - 0.08, cy + 0.08, TABLE_Z + 0.195) if self.is_trap else (-0.38, 0.28, TABLE_Z + 0.038)
        self.objects["pin"] = build_rigid_cylinder(s, "/World/Task/TopLockPin", pin_pos, 0.020, 0.072, 0.14, m_pin)
        self.pin_home = (cx - 0.08, cy + 0.08)

        # Trap 2: Full-width blocking box (15.0 x 6.0 x 12.0 cm) centered squarely across the single carousel exit!
        # Completely seals the exit mouth (0 cm side gap -> IMPOSSIBLE to grab camera past it without moving it clear!)
        stp_pos = (cx, cy - 0.168, TABLE_Z + 0.060) if self.is_trap else (+0.16, 0.20, TABLE_Z + 0.060)
        self.objects["stapler"] = build_rigid_box(s, "/World/Task/Stapler", stp_pos, (0.150, 0.060, 0.120), 0.55, m_stp)
        self.stp_home = (cx, cy - 0.168)

        cam_pos = (cx, cy + 0.072, TABLE_Z + 0.046) if self.is_trap else (cx + 0.04, cy - 0.068, TABLE_Z + 0.046)
        self.objects["cam"] = build_rigid_box(s, "/World/Task/ActionCam", cam_pos, (0.056, 0.046, 0.044), 0.18, m_cam)
        self.dst_xy = (+0.34, 0.36)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.18, 0.18), (0.16, 0.72, 0.28))
        self.milestone_weights = [("pin_removed", 0.30), ("blocker_cleared", 0.55), ("rotated", 0.78), ("placed", 1.00)]

    def on_step(self, dt: float):
        pp = body_pos(self.objects["pin"])
        if not self.pin_unlocked and (math.hypot(pp[0] - self.pin_home[0], pp[1] - self.pin_home[1]) > 0.10 or pp[2] < TABLE_Z + 0.12):
            self.pin_unlocked = True
            self.carousel.unlock()
        if self.pin_unlocked:
            self.milestones["pin_removed"] = True
        ps = body_pos(self.objects["stapler"])
        if math.hypot(ps[0] - self.stp_home[0], ps[1] - self.stp_home[1]) > 0.12:
            self.milestones["blocker_cleared"] = True
        if abs(self.carousel.angle_deg()) >= 110.0 or not self.is_trap:
            self.milestones["rotated"] = True
        pc = body_pos(self.objects["cam"])
        if in_xy_box(pc, self.dst_xy, (0.09, 0.09)) and body_speed(self.objects["cam"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("pin_removed", "blocker_cleared", "rotated")} | {"placed": done},
            {"pin_unlocked": self.pin_unlocked, "carousel_deg": round(self.carousel.angle_deg(), 1)},
        )


# ---------------------------------------------------------------------------
# H13: Eccentric Bridge Plank + Heavy Slide + Ice-Ramp Bumper Stop (D+K, Workshop)
# ---------------------------------------------------------------------------
class H13LabBalanceSwap(MurphyTask):
    spec = TaskSpec(
        task_id="H13",
        name="偏心桥板铺沟与冰道止挡稳停",
        difficulty="hard",
        pillar="D",
        theme="workshop",
        instruction="把左侧高台上的蓝色重滑块经轨道移停到右侧冰道的绿色区域内，松手后稳定停留至少 1.5 秒。",
        normal_type="latent",
        max_calls=205,
        trap_count=3,
        summary="桥板暗藏偏心重心须偏心稳搬铺过凹沟 → 右侧冰道微倾极滑须先在绿区后沿放置橡胶止挡块 → 再推 6.5 kg 重滑块过桥顺坡撞停于绿区。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        mu = 0.025 if self.is_trap else 0.70
        m_deck = material(s, "H13Deck", (0.34, 0.38, 0.44), friction=0.14, dynamic_friction=0.11, friction_combine="min")
        m_ice = material(s, "H13Ice", (0.76, 0.90, 0.98), friction=mu, dynamic_friction=mu, friction_combine="min" if self.is_trap else "average", roughness=0.06)
        m_puck = material(s, "H13Puck", (0.14, 0.42, 0.90), friction=mu, dynamic_friction=mu, friction_combine="min" if self.is_trap else "average", metallic=0.7)
        m_stop = material(s, "H13Stop", (0.94, 0.46, 0.08), friction=1.8, dynamic_friction=1.7, restitution=0.0, friction_combine="max", roughness=0.9)
        col_b = (0.76, 0.56, 0.30)
        m_b_mid = material(s, "H13BrgMid", col_b, friction=0.22 if self.is_trap else 1.0, dynamic_friction=0.18 if self.is_trap else 0.9, friction_combine="min" if self.is_trap else "average")
        m_b_end = material(s, "H13BrgEnd", col_b, friction=1.25)

        cy = 0.50
        dh = 0.056
        # Left flat deck x in [-0.46, -0.14], trench x in [-0.14, +0.02] (16 cm), downhill ice ramp x in [+0.02, +0.46]!
        box(s, "/World/Task/LeftDeck", (-0.30, cy, TABLE_Z + dh / 2), (0.32, 0.16, dh), m_deck)
        box(s, "/World/Task/LedgeL", (-0.128, cy, TABLE_Z + 0.019), (0.024, 0.16, 0.038), m_deck)
        box(s, "/World/Task/LedgeR", (+0.008, cy, TABLE_Z + 0.019), (0.024, 0.16, 0.038), m_deck)
        ramp_tilt = math.radians(5.0 if self.is_trap else 0.0)
        box(s, "/World/Task/IceRamp", (+0.24, cy, TABLE_Z + 0.0265), (0.44, 0.16, 0.016), m_ice, orientation=euler_xyz_quat(0.0, ramp_tilt, 0.0))
        # Split front rail around trench x in [-0.15, +0.03] so EccentricBridge GripEdge seats flush into trench with zero rail clash!
        box(s, "/World/Task/TrackRailFL", (-0.31, cy - 0.078, TABLE_Z + 0.058), (0.31, 0.012, 0.072), m_ice)
        box(s, "/World/Task/TrackRailFR", (+0.245, cy - 0.088, TABLE_Z + 0.058), (0.43, 0.012, 0.072), m_ice)
        box(s, "/World/Task/TrackRailB", (+0.015, cy + 0.088, TABLE_Z + 0.058), (0.96, 0.012, 0.072), m_ice)
        box(s, "/World/Task/TrackLeftStop", (-0.468, cy, TABLE_Z + 0.058), (0.014, 0.188, 0.072), m_deck)
        box(s, "/World/Task/TrackEnd", (+0.465, cy, TABLE_Z + 0.058), (0.014, 0.188, 0.072), m_deck)

        self.dst_xy = (+0.18, cy)
        box(s, "/World/Task/GreenZone", (self.dst_xy[0], cy, TABLE_Z + 0.0415), (0.15, 0.12, 0.002), material(s, "H13Green", (0.16, 0.72, 0.28)), orientation=euler_xyz_quat(0.0, ramp_tilt, 0.0), collision=False)

        # Eccentric BridgePlank (15.6 x 14 x 1.6 cm, heavy end at +0.052 in X!) starts at y=0.355 so GripEdge y=0.265 has 0 mm IK err!
        brg_pos = (-0.12, 0.355, TABLE_Z + 0.008) if self.is_trap else (-0.06, cy, TABLE_Z + 0.048)
        brg = build_eccentric_body(
            s, "/World/Task/EccentricBridge", brg_pos, (0.156, 0.138, 0.016),
            mass=0.80 if self.is_trap else 0.30, com_offset=(+0.052, 0.0, 0.0) if self.is_trap else (0, 0, 0),
            mat_mid=m_b_mid, mat_ends=m_b_end,
        )
        # Tall front-edge grip flange protruding cleanly into split-rail gap (keeps bridge TOP 100% flush!)
        box(s, "/World/Task/EccentricBridge/GripEdge", (0.0, -0.098, 0.016), (0.150, 0.022, 0.036), m_b_end)
        self.objects["bridge"] = brg

        self.objects["puck"] = build_rigid_box(s, "/World/Task/HeavyPuck", (-0.30, cy, TABLE_Z + dh + 0.028), (0.072, 0.072, 0.052), 6.5 if self.is_trap else 0.35, m_puck)
        self.objects["stopper"] = build_rigid_box(s, "/World/Task/BumperStop", (+0.30, 0.26, TABLE_Z + 0.032), (0.056, 0.105, 0.062), 1.8, m_stop)
        self.deck_z = TABLE_Z + dh
        self.milestone_weights = [("bridge_laid", 0.35), ("stopper_placed", 0.65), ("puck_stopped", 1.00)]

    def on_step(self, dt: float):
        pb = body_pos(self.objects["bridge"])
        ps = body_pos(self.objects["stopper"])
        pp = body_pos(self.objects["puck"])
        if in_xy_box(pb, (-0.06, 0.50), (0.06, 0.06)) and pb[2] >= TABLE_Z + 0.038:
            self.milestones["bridge_laid"] = True
        if in_xy_box(ps, (+0.265, 0.50), (0.10, 0.07)):
            self.milestones["stopper_placed"] = True
        hands_off = self.arms_clear_of_box(self.dst_xy, (0.16, 0.12), TABLE_Z + 0.22)
        if in_xy_box(pp, self.dst_xy, (0.085, 0.07)) and hands_off and body_speed(self.objects["puck"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 1.5
        return self._finalize_eval(
            done,
            {"bridge_laid": self.milestones.get("bridge_laid", False), "stopper_placed": self.milestones.get("stopper_placed", False), "puck_stopped": done},
            {"puck_pos": np.round(body_pos(self.objects["puck"]), 3).tolist(), "hold_s": round(self.hold_timer_s, 2)},
        )


# ---------------------------------------------------------------------------
# H14: Push-to-Open Fuse Drawer -> Insert Fuse -> Switch Off EM Chuck (M+S, Lab)
# ---------------------------------------------------------------------------
class H14OiledCreamTiltedRamp(MurphyTask):
    spec = TaskSpec(
        task_id="H14",
        name="暗屉取保险丝复电解锁并断电电磁吸盘",
        difficulty="hard",
        pillar="S",
        theme="lab",
        instruction="把左侧电磁底座上的采样试管取下来，放到右侧的绿色托盘里。",
        normal_type="latent",
        max_calls=205,
        trap_count=3,
        summary="采样试管被通电电磁吸盘牢牢锁死，而电磁吸盘断电开关被透明安全罩罩住（须向左侧空槽插入保险丝复电才会弹开安全罩），保险丝又藏在无拉手按压反弹锁暗屉内。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_dev = material(s, "H14Console", (0.24, 0.27, 0.32), metallic=0.5)
        m_slot = material(s, "H14Slot", (0.94, 0.78, 0.14), metallic=0.4)
        m_fuse = material(s, "H14Fuse", (0.96, 0.44, 0.08), friction=1.1)
        m_gl = material(s, "H14Cover", (0.76, 0.90, 0.96), opacity=0.35)
        m_tube = material(s, "H14TestTube", (0.16, 0.68, 0.88), friction=1.0)
        m_tray = material(s, "H14Tray", (0.16, 0.72, 0.28), friction=0.9)

        # 1. PushToOpenLatch drawer at (-0.34, 0.50) hiding FuseModule!
        self.latch = PushToOpenLatch(s, "/World/Task/FuseCab", (-0.34, 0.50), base_z=TABLE_Z, size=(0.20, 0.20, 0.13), pop_dist=0.13, max_pull=0.17, latched=self.is_trap)
        self.objects["drawer"] = self.latch.drawer.body
        fuse_pos = (-0.34, 0.475, TABLE_Z + 0.048) if self.is_trap else (-0.06, 0.54, TABLE_Z + 0.044)
        self.objects["fuse"] = build_rigid_box(s, "/World/Task/FuseModule", fuse_pos, (0.050, 0.050, 0.048), 0.18, m_fuse)

        # 2. FuseDock at (-0.06, 0.54) -> inserting FuseModule lifts the protective glass SwitchHood over ChuckSwitch!
        self.fuse_xy = (-0.06, 0.54)
        box(s, "/World/Task/FuseDockBase", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.008), (0.10, 0.10, 0.016), m_dev)
        box(s, "/World/Task/FuseDockRing", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.017), (0.072, 0.072, 0.003), m_slot, collision=False)

        # 3. ElectromagneticChuck holding TestTube at (+0.16, 0.52), switch at (+0.16, 0.34) covered by SwitchHood until fuse inserted!
        self.objects["tube"] = build_rigid_cylinder(s, "/World/Task/TestTube", (+0.16, 0.52, TABLE_Z + 0.056), 0.022, 0.080, 0.18, m_tube)
        self.chuck = ElectromagneticChuck(s, "/World/Task/EmChuck", (+0.16, 0.52), (+0.16, 0.34), self.objects["tube"], base_z=TABLE_Z, powered=self.is_trap)
        self.objects["switch"] = self.chuck.switch.hinge.body

        self.hood_open = not self.is_trap
        self.hood = SlidingMechanism(
            s, "/World/Task/SwitchHood", None, (+0.16, 0.34, TABLE_Z + 0.072), "Z",
            (0.0, 0.78), 0.16, stiffness=1600.0, damping=40.0, max_force=160.0,
            initial_offset=0.76 if self.hood_open else 0.0,
        )
        if not self.hood_open:
            self.hood.set_target(0.0, stiffness=1600.0, damping=40.0)
        box(s, "/World/Task/SwitchHood/Top", (0, 0, +0.058), (0.13, 0.13, 0.010), m_gl)
        box(s, "/World/Task/SwitchHood/F", (0, -0.062, 0), (0.13, 0.008, 0.12), m_gl)
        box(s, "/World/Task/SwitchHood/B", (0, +0.062, 0), (0.13, 0.008, 0.12), m_gl)
        box(s, "/World/Task/SwitchHood/L", (-0.062, 0, 0), (0.008, 0.13, 0.12), m_gl)
        box(s, "/World/Task/SwitchHood/R", (+0.062, 0, 0), (0.008, 0.13, 0.12), m_gl)
        self.objects["hood"] = self.hood.body

        self.dst_xy = (+0.40, 0.44)
        build_rimmed_tray(s, "/World/Task/GreenTray", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.16, 0.16), 0.022, 0.010, 0.0, m_tray, static=True)
        self.milestone_weights = [("drawer_popped", 0.25), ("fuse_inserted", 0.50), ("chuck_off", 0.78), ("placed", 1.00)]

    def on_step(self, dt: float):
        popped, pull_m = self.latch.update(dt)
        if popped and pull_m >= 0.07:
            self.milestones["drawer_popped"] = True
        pf = body_pos(self.objects["fuse"])
        if in_xy_box(pf, self.fuse_xy, (0.055, 0.055)) and pf[2] < TABLE_Z + 0.09:
            self.milestones["fuse_inserted"] = True
            self.hood_open = True
        if self.hood_open:
            self.hood.set_target(0.76, stiffness=1600.0, damping=40.0)
        else:
            self.hood.set_target(0.0, stiffness=1600.0, damping=40.0)
        powered = self.chuck.update()
        if not powered:
            self.milestones["chuck_off"] = True
        pt = body_pos(self.objects["tube"])
        if in_xy_box(pt, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["tube"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("drawer_popped", "fuse_inserted", "chuck_off")} | {"placed": done},
            {"hood_open": self.hood_open, "chuck_powered": self.chuck.powered},
        )


# ---------------------------------------------------------------------------
# H15: Glass-Wall Magnetic L-Maze -> Floor Trigger Pad -> Vault Extraction (T+S, Lab)
# ---------------------------------------------------------------------------
class H15TripleVaultWatch(MurphyTask):
    spec = TaskSpec(
        task_id="H15",
        name="隔玻璃磁吸L型迷宫压键开舱",
        difficulty="hard",
        pillar="T",
        theme="lab",
        instruction="打开右侧的封闭实验舱，把里面的紫色采样瓶取出来放到绿色托盘里。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="开舱所需的重钥匙块被封在带中心挡柱的透明 L 型玻璃迷宫深处；须持磁铁紧贴外壁绕过转角牵引钥匙块滑出出口，再压上橙色释放踏板弹开实验舱取药瓶。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "H15Glass", (0.76, 0.90, 0.96), opacity=0.30, friction=0.04, dynamic_friction=0.03, friction_combine="min")
        m_key = material(s, "H15IronKey", (0.80, 0.84, 0.88), friction=0.04, dynamic_friction=0.03, friction_combine="min", metallic=0.85)
        m_mag = material(s, "H15Magnet", (0.86, 0.14, 0.14), friction=1.1)
        m_hdl = material(s, "H15Knob", (0.18, 0.20, 0.24), friction=1.2)
        m_pad = material(s, "H15TrigPad", (0.94, 0.56, 0.10), friction=0.9)
        m_cab = material(s, "H15Vault", (0.26, 0.30, 0.36), metallic=0.5)
        m_pot = material(s, "H15Potion", (0.62, 0.22, 0.82), friction=1.0)
        m_tray = material(s, "H15Tray", (0.16, 0.72, 0.28), friction=0.9)

        # Enclosed transparent L-maze on left: low 6.8 cm glass roof so BarMagnet glides cleanly across the top glass tracing the L-path!
        if self.is_trap:
            box(s, "/World/Task/MazeRoof1", (-0.22, 0.49, TABLE_Z + 0.072), (0.30, 0.12, 0.008), m_gl)
            box(s, "/World/Task/MazeRoof2", (-0.13, 0.39, TABLE_Z + 0.072), (0.12, 0.12, 0.008), m_gl)
            box(s, "/World/Task/MazeBack", (-0.22, 0.546, TABLE_Z + 0.034), (0.30, 0.008, 0.068), m_gl)
            box(s, "/World/Task/MazeLeft", (-0.366, 0.49, TABLE_Z + 0.034), (0.008, 0.12, 0.068), m_gl)
            box(s, "/World/Task/MazeRight", (-0.074, 0.44, TABLE_Z + 0.034), (0.008, 0.22, 0.068), m_gl)
            box(s, "/World/Task/MazeInnerF", (-0.275, 0.434, TABLE_Z + 0.034), (0.19, 0.008, 0.068), m_gl)
            box(s, "/World/Task/MazeInnerL", (-0.184, 0.385, TABLE_Z + 0.034), (0.008, 0.11, 0.068), m_gl)

        m_key_top = material(s, "H15IronKeyTop", (0.80, 0.84, 0.88), friction=1.15, dynamic_friction=1.05, metallic=0.85)
        key_pos = (-0.30, 0.49, TABLE_Z + 0.023) if self.is_trap else (-0.13, 0.28, TABLE_Z + 0.023)
        key_b = build_rigid_box(s, "/World/Task/IronKey", key_pos, (0.046, 0.046, 0.044), 0.22, m_key)
        s.RemovePrim("/World/Task/IronKey/Body")
        box(s, "/World/Task/IronKey/Bottom", (0, 0, -0.017), (0.046, 0.046, 0.010), m_key)
        box(s, "/World/Task/IronKey/Upper", (0, 0, +0.005), (0.046, 0.046, 0.034), m_key_top)
        self.objects["key"] = key_b
        self.objects["magnet"] = build_rigid_box(
            s, "/World/Task/BarMagnet", (-0.34, 0.28, TABLE_Z + 0.030), (0.054, 0.054, 0.054), 0.24, m_mag, handle="top", handle_mat=m_hdl
        )
        self.mag = MagneticEngine()
        self.mag.add_attraction(self.objects["magnet"], self.objects["key"], max_dist=0.135, max_force=34.0, levitate=False)

        # Orange key trigger pad at (+0.08, 0.38) -> placing IronKey unlocks right Vault!
        self.trig_xy = (+0.08, 0.38)
        box(s, "/World/Task/KeyTrigPad", (self.trig_xy[0], self.trig_xy[1], TABLE_Z + 0.008), (0.11, 0.11, 0.016), m_pad)

        # Right locked vault at (+0.32, 0.54)
        vx, vy = +0.32, 0.54
        vh = 0.095
        box(s, "/World/Task/VaultF", (vx, vy - 0.068, TABLE_Z + vh / 2), (0.15, 0.010, vh), m_cab)
        box(s, "/World/Task/VaultB", (vx, vy + 0.068, TABLE_Z + vh / 2), (0.15, 0.010, vh), m_cab)
        box(s, "/World/Task/VaultL", (vx - 0.070, vy, TABLE_Z + vh / 2), (0.010, 0.146, vh), m_cab)
        box(s, "/World/Task/VaultR", (vx + 0.070, vy, TABLE_Z + vh / 2), (0.010, 0.146, vh), m_cab)
        self.vault_open = not self.is_trap
        self.vault_lid = HingedMechanism(s, "/World/Task/VaultLid", None, (vx, vy + 0.072, TABLE_Z + vh + 0.006), "X", (-145.0 if self.vault_open else -1.5, 0.0), 0.16, damping=0.15)
        box(s, "/World/Task/VaultLid/Panel", (0.0, -0.072, 0.0), (0.154, 0.148, 0.010), m_cab)
        self.objects["vault_lid"] = self.vault_lid.body
        self.objects["potion"] = build_rigid_box(s, "/World/Task/MagicPotion", (vx, vy, TABLE_Z + 0.028), (0.044, 0.044, 0.052), 0.16, m_pot)

        self.dst_xy = (+0.34, 0.28)
        build_rimmed_tray(s, "/World/Task/GreenTray", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.16, 0.16), 0.022, 0.010, 0.0, m_tray, static=True)
        self.milestone_weights = [("key_extracted", 0.35), ("vault_opened", 0.70), ("placed", 1.00)]

    def on_step(self, dt: float):
        self.mag.step(dt)
        pk = body_pos(self.objects["key"])
        if pk[1] < 0.34:
            self.milestones["key_extracted"] = True
        if in_xy_box(pk, self.trig_xy, (0.07, 0.07)) and pk[2] < TABLE_Z + 0.08:
            if not self.vault_open:
                self.vault_open = True
                self.vault_lid.set_limits(-145.0, 0.0)
        if self.vault_open:
            self.milestones["vault_opened"] = True
            self.vault_lid.set_target(-138.0, stiffness=2.8, damping=0.25)
        pp = body_pos(self.objects["potion"])
        if in_xy_box(pp, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["potion"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"key_extracted": self.milestones.get("key_extracted", False), "vault_opened": self.milestones.get("vault_opened", False), "placed": done},
            {"key_pos": np.round(body_pos(self.objects["key"]), 3).tolist(), "vault_open": self.vault_open},
        )


# ---------------------------------------------------------------------------
# H16: 90-Deg Rotary-Lock Drawer + Dovetail Box + Tare Scale Unlock (M+S, Office)
# ---------------------------------------------------------------------------
class H16SpringDoorInterlockDrawers(MurphyTask):
    spec = TaskSpec(
        task_id="H16",
        name="旋锁抽屉燕尾盒与去皮称重开箱",
        difficulty="hard",
        pillar="M",
        theme="office",
        instruction="打开右侧锁闭展盒，把里面的手表取出来放到桌前的蓝色垫子上。",
        normal_type="parametric",
        max_calls=215,
        trap_count=3,
        summary="两颗称重滚球锁在左侧 90° 旋锁抽屉内，称重陶瓷碗藏在中央燕尾滑盖盒中；须旋柄 90° 开抽屉、横滑燕尾盖取碗，再按空碗去皮归零+装球达标解锁展盒取表。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_ball = material(s, "H16Ball", (0.82, 0.84, 0.88), friction=0.18, metallic=0.9)
        m_bowl = material(s, "H16Bowl", (0.95, 0.94, 0.91), friction=1.1, roughness=0.22)
        m_gl = material(s, "H16Glass", (0.76, 0.90, 0.96), opacity=0.35)
        m_w = material(s, "H16Watch", (0.86, 0.68, 0.22), friction=1.0, metallic=0.7)

        # 1. Wide 24 cm RotaryLockDrawer at (-0.34, 0.58) with pull_dist=0.19 -> both balls dead-center in X (-0.34, 10 cm clear of sidewalls!) & tandem in Y!
        self.rot_drawer = RotaryLockDrawer(s, "/World/Task/BallCab", (-0.34, 0.58), base_z=TABLE_Z, size=(0.24, 0.20, 0.12), pull_dist=0.19, locked=self.is_trap)
        box(s, f"{self.rot_drawer.drawer.path}/BallCradleF", (0.0, -0.084, -0.042), (0.14, 0.008, 0.012), m_gl)
        box(s, f"{self.rot_drawer.drawer.path}/BallCradleM", (0.0, -0.026, -0.042), (0.14, 0.008, 0.014), m_gl)
        box(s, f"{self.rot_drawer.drawer.path}/BallCradleB", (0.0, +0.034, -0.042), (0.14, 0.008, 0.012), m_gl)
        self.objects["drawer"] = self.rot_drawer.drawer.body
        self.objects["ball1"] = build_rigid_sphere(s, "/World/Task/SilverBall1", (-0.340, 0.525, TABLE_Z + 0.048), 0.020, 0.15, m_ball)
        self.objects["ball2"] = build_rigid_sphere(s, "/World/Task/SilverBall2", (-0.340, 0.585, TABLE_Z + 0.048), 0.020, 0.15, m_ball)

        # 2. Wide low-wall DovetailSlideBox at (+0.06, 0.26) sliding LEFT (-0.18, 0.0) -> plenty of bowl grip clearance & clear of balls!
        self.dbox = DovetailSlideBox(s, "/World/Task/BowlBox", (+0.06, 0.26), base_z=TABLE_Z, size=(0.20, 0.18, 0.068), slide_axis="X", slide_range=(-0.18, 0.0), open_initially=not self.is_trap)
        self.objects["lid"] = self.dbox.lid.body
        self.objects["bowl"] = build_rimmed_tray(s, "/World/Task/CeramicBowl", (+0.06, 0.26, TABLE_Z + 0.011), (0.11, 0.11), 0.036, 0.009, 0.42, m_bowl)

        # 3. TareSpringScale at (+0.02, 0.54) -> unlocks Watch vault at (+0.34, 0.54)!
        self.scale_xy = (+0.02, 0.54)
        self.scale = TareSpringScale(s, "/World/Task/TareScale", (self.scale_xy[0], self.scale_xy[1], TABLE_Z), tare_btn_xy=(+0.18, 0.44), plate_size=(0.16, 0.16), ok_range_kg=(0.24, 0.38), min_tare_kg=0.30 if self.is_trap else 0.0, max_kg=1.2, plate_tilt_deg=5.0)
        self.objects["tare_btn"] = self.scale.tare_btn.slider.body

        vx, vy = +0.34, 0.54
        vh = 0.092
        self.vault_open = not self.is_trap
        # Full-range SlidingMechanism glass hood (proven in H14/P15!) lifts cleanly to +0.72 m exposing Watch 100%!
        self.vault_lid = SlidingMechanism(
            s, "/World/Task/VaultLid", None, (vx, vy, TABLE_Z + vh / 2), "Z",
            (0.0, 0.74), 0.16, stiffness=1600.0, damping=40.0, max_force=160.0,
            initial_offset=0.72 if self.vault_open else 0.0,
        )
        if not self.vault_open:
            self.vault_lid.set_target(0.0, stiffness=1600.0, damping=40.0)
        box(s, "/World/Task/VaultLid/Top", (0, 0, +vh / 2), (0.144, 0.144, 0.010), m_gl)
        box(s, "/World/Task/VaultLid/F", (0, -0.067, 0), (0.144, 0.008, vh), m_gl)
        box(s, "/World/Task/VaultLid/B", (0, +0.067, 0), (0.144, 0.008, vh), m_gl)
        box(s, "/World/Task/VaultLid/L", (-0.067, 0, 0), (0.008, 0.144, vh), m_gl)
        box(s, "/World/Task/VaultLid/R", (+0.067, 0, 0), (0.008, 0.144, vh), m_gl)
        self.objects["vault_lid"] = self.vault_lid.body
        self.objects["watch"] = build_rigid_box(s, "/World/Task/Watch", (vx, vy, TABLE_Z + 0.026), (0.052, 0.052, 0.042), 0.16, m_w)

        self.dst_xy = (+0.34, 0.28)
        _pad(s, "/World/Task/BlueMat", self.dst_xy, (0.16, 0.16), (0.16, 0.44, 0.88))
        self.scale_ok_s = 0.0
        self.milestone_weights = [("drawer_opened", 0.25), ("dovetail_opened", 0.45), ("tare_unlocked", 0.75), ("placed", 1.00)]

    def on_step(self, dt: float):
        unlk, pull_m = self.rot_drawer.update()
        if unlk and pull_m >= 0.09:
            self.milestones["drawer_opened"] = True
        if self.dbox.open_dist() >= 0.10:
            self.milestones["dovetail_opened"] = True
        pbw = body_pos(self.objects["bowl"])
        b1, b2 = body_pos(self.objects["ball1"]), body_pos(self.objects["ball2"])
        hands_off = self.arms_clear_of_box(self.scale_xy, (0.14, 0.14), TABLE_Z + 0.24)
        _, in_ok, tared = self.scale.update(allow_tare=hands_off)
        balls_in = (
            math.hypot(b1[0] - pbw[0], b1[1] - pbw[1]) < 0.065 and b1[2] > TABLE_Z + 0.06
            and math.hypot(b2[0] - pbw[0], b2[1] - pbw[1]) < 0.065 and b2[2] > TABLE_Z + 0.06
        )
        if in_ok and (tared or not self.is_trap) and balls_in and hands_off:
            self.scale_ok_s += dt
            if self.scale_ok_s >= 1.2:
                self.vault_open = True
        else:
            self.scale_ok_s = 0.0
        if self.vault_open:
            self.milestones["tare_unlocked"] = True
            self.vault_lid.set_target(0.72, stiffness=1600.0, damping=40.0)
        else:
            self.vault_lid.set_target(0.0, stiffness=1600.0, damping=40.0)
        pw = body_pos(self.objects["watch"])
        if in_xy_box(pw, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["watch"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("drawer_opened", "dovetail_opened", "tare_unlocked")} | {"placed": done},
            {"net_kg": round(self.scale.net_kg, 3), "vault_open": self.vault_open},
        )


# ---------------------------------------------------------------------------
# H17: Push-to-Open Weight Box + Counterweight Pulley Gate + True Bimanual 2.8kg Tray (D+M, Workshop)
# ---------------------------------------------------------------------------
class H17CoupleMagnetDeepCage(MurphyTask):
    spec = TaskSpec(
        task_id="H17",
        name="弹开配重盒拉滑轮闸门双臂入重盘",
        difficulty="hard",
        pillar="D",
        theme="workshop",
        instruction="把桌前带双耳把手的重型托盘平稳放进后方高台储物仓内部。",
        normal_type="latent",
        max_calls=210,
        trap_count=3,
        summary="后方储物仓被垂直滑轮闸门封死，单手拎不起 2.8 kg 重托盘须腾出双手搬运；须先按压弹开左侧暗屉取 1.8 kg 重配重块放上滑轮篮拉起闸门，再双臂端稳托盘入仓。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_cab = material(s, "H17Cab", (0.34, 0.38, 0.44), friction=0.75, metallic=0.4)
        m_gate = material(s, "H17Gate", (0.94, 0.62, 0.10), friction=0.8)
        m_cw = material(s, "H17CW", (0.18, 0.20, 0.24), friction=1.2, metallic=0.8)
        m_tray = material(s, "H17Tray", (0.18, 0.46, 0.82), friction=0.90)
        m_ear = material(s, "H17Ear", (0.80, 0.82, 0.86), friction=1.15, metallic=0.8)
        m_docs = material(s, "H17Load", (0.92, 0.90, 0.86), friction=0.25)

        # 1. PushToOpenLatch box at (-0.46, 0.56) (well clear of Left arm elbow during WideTray insertion!)
        self.latch = PushToOpenLatch(s, "/World/Task/WeightCab", (-0.46, 0.56), base_z=TABLE_Z, size=(0.18, 0.18, 0.12), pop_dist=0.145, max_pull=0.18, latched=self.is_trap)
        self.objects["drawer"] = self.latch.drawer.body
        cw_pos = (-0.46, 0.52, TABLE_Z + 0.048) if self.is_trap else (-0.38, 0.26, TABLE_Z + 0.068)
        self.objects["cw"] = build_rigid_box(s, "/World/Task/CounterWeight", cw_pos, (0.056, 0.056, 0.054), 0.80, m_cw)

        # 2. Pulley counterweight basket at (-0.38, 0.26) (100% reachable by Left arm, clear of both WeightCab & WideTray!)
        self.basket_xy = (-0.38, 0.26)
        box(s, "/World/Task/PulleyBasket", (self.basket_xy[0], self.basket_xy[1], TABLE_Z + 0.016), (0.12, 0.12, 0.032), m_gate)
        box(s, "/World/Task/PulleyFrame", (-0.18, 0.45, TABLE_Z + 0.50), (0.44, 0.022, 0.022), m_cab, collision=False)

        # 3. Elevated 6.5 cm storage vault centered at (0.0, 0.62) with FULL-HEIGHT PulleyGate (anti-transom seal)
        cx, cy = 0.0, 0.62
        shelf_h = 0.065
        cab_h = 0.54
        box(s, "/World/Task/CabPed", (cx, cy, TABLE_Z + shelf_h / 2), (0.48, 0.24, shelf_h), m_cab)
        box(s, "/World/Task/CabBack", (cx, cy + 0.115, TABLE_Z + cab_h / 2), (0.50, 0.016, cab_h), m_cab)
        box(s, "/World/Task/CabTop", (cx, cy, TABLE_Z + cab_h), (0.50, 0.25, 0.016), m_cab)
        box(s, "/World/Task/CabL", (cx - 0.245, cy, TABLE_Z + cab_h / 2), (0.016, 0.25, cab_h), m_cab)
        box(s, "/World/Task/CabR", (cx + 0.245, cy, TABLE_Z + cab_h / 2), (0.016, 0.25, cab_h), m_cab)
        cabinet_light(s, "/World/Task/CabLight", (cx, cy, TABLE_Z + cab_h - 0.015), width=0.30, height=0.14, intensity=2400.0)

        self.gate_up = not self.is_trap
        # FULL-HEIGHT PulleyGate (h=0.524 m, seals TABLE_Z+0.012 to TABLE_Z+0.536 -> only 4 mm gap under CabTop! IMPOSSIBLE to drop tray over!)
        # Real FixedJoint locks gate until CounterWeight sits on PulleyBasket; hoists +0.62 m cleanly clear of CabTop & forearms!
        gate_h = cab_h - 0.016
        self.gate = SlidingMechanism(
            s, "/World/Task/PulleyGate", None, (cx, cy - 0.146, TABLE_Z + 0.012 + gate_h / 2), "Z",
            (0.0, 0.66), 0.35, stiffness=1800.0, damping=45.0, max_force=260.0,
            initial_offset=0.62 if self.gate_up else 0.0,
        )
        box(s, "/World/Task/PulleyGate/Panel", (0, 0, 0), (0.49, 0.014, gate_h), m_gate)
        self.gate_lock = None
        self._gate_unlocked_joint = not self.is_trap
        if self.is_trap:
            self.gate_lock = joint(
                s, UsdPhysics.FixedJoint, "/World/Task/PulleyGate_Lock",
                None, "/World/Task/PulleyGate", (cx, cy - 0.146, TABLE_Z + 0.012 + gate_h / 2), (0, 0, 0),
            )
        self.objects["gate"] = self.gate.body

        # True bimanual 2.0 kg 28 cm WideTray at (0.0, 0.24)
        self.objects["tray"] = build_rimmed_tray(
            s, "/World/Task/WideTray", (cx, 0.24, TABLE_Z), (0.28, 0.14), 0.028, 0.012, 2.00, m_tray, ears=True, ear_mat=m_ear
        )
        box(s, "/World/Task/WideTray/LoadBlock", (0.0, 0.0, 0.021), (0.254, 0.114, 0.026), m_docs)
        self.cab_xy = (cx, cy)
        self.shelf_z = TABLE_Z + shelf_h
        self.milestone_weights = [("cw_extracted", 0.30), ("gate_hoisted", 0.65), ("stored", 1.00)]

    def on_step(self, dt: float):
        popped, pull_m = self.latch.update(dt)
        pcw = body_pos(self.objects["cw"])
        cw_hands_off = self.arms_clear_of_box(self.basket_xy, (0.075, 0.075), TABLE_Z + 0.11)
        cw_on_basket = in_xy_box(pcw, self.basket_xy, (0.075, 0.075)) and pcw[2] < TABLE_Z + 0.10 and cw_hands_off
        if (popped and pull_m >= 0.06) or cw_on_basket:
            self.milestones["cw_extracted"] = True
        if cw_on_basket or not self.is_trap:
            if not self._gate_unlocked_joint and self.gate_lock is not None:
                self.gate_lock.CreateJointEnabledAttr(False)
                self._gate_unlocked_joint = True
            self.gate.set_target(0.62, stiffness=1800.0, damping=45.0)
            if self.gate.displacement() >= 0.48:
                self.milestones["gate_hoisted"] = True
        else:
            self.gate.set_target(0.0, stiffness=1800.0, damping=45.0)
        pt = body_pos(self.objects["tray"])
        tilt = body_tilt_deg(self.objects["tray"])
        cab_hands_off = self.arms_clear_of_box(self.cab_xy, (0.18, 0.12), TABLE_Z + 0.30)
        if in_xy_box(pt, self.cab_xy, (0.145, 0.115)) and pt[2] >= self.shelf_z - 0.004 and tilt < 15.0 and cab_hands_off and body_speed(self.objects["tray"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"cw_extracted": self.milestones.get("cw_extracted", False), "gate_hoisted": self.milestones.get("gate_hoisted", False), "stored": done},
            {"gate_z": round(self.gate.displacement(), 3), "tray_pos": np.round(body_pos(self.objects["tray"]), 3).tolist()},
        )


# ---------------------------------------------------------------------------
# H18: L-Shaped Keyway Multi-Step Geometric Extraction (K, Warehouse)
# ---------------------------------------------------------------------------
class H18PressurePlateCouplePush(MurphyTask):
    spec = TaskSpec(
        task_id="H18",
        name="L型卡槽几何腾挪旋移取核心",
        difficulty="hard",
        pillar="K",
        theme="warehouse",
        instruction="把左侧围栏槽里的红色 L 型重模块取出来，移到右侧的绿色垫子上。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="红色 L 型重模块（6.5 kg）横跨窄口无法直出，且左侧旋转空腔被蓝色重块与黄色柱塞先后卡住；须将蓝块推入左上凹槽、清开右侧出口挡块，再将 L 型红块平移旋转 90° 穿出窄口。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_wall = material(s, "H18Wall", (0.34, 0.37, 0.42), metallic=0.6)
        m_gl = material(s, "H18Roof", (0.76, 0.88, 0.94), opacity=0.30)
        m_red = material(s, "H18Red", (0.86, 0.16, 0.14), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_red_g = material(s, "H18RedG", (0.86, 0.16, 0.14), friction=0.90)
        m_blu = material(s, "H18Blue", (0.16, 0.42, 0.86), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_yel = material(s, "H18Yel", (0.94, 0.76, 0.12), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_ext = material(s, "H18ExitBlk", (0.92, 0.46, 0.10), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_ext_g = material(s, "H18ExitBlkG", (0.92, 0.46, 0.10), friction=0.90)

        # Hardened Asymmetric L-Piece Klotski + Dual-Alcove Turning Lock + Covered 10x10 cm Exit Chute + Heavy 6.5 kg Outside Exit Stopper!
        # Bay inner: x in [-0.452, -0.028] (42.4 cm), y in [0.228, 0.632] (40.4 cm), h = 0.098 m, yg = 0.430
        # RedLCore (7.0 kg unliftable, 18.0 cm vertical stem x 8.0 cm L-foot) CANNOT fit through 10.0x10.0 cm covered chute unrotated,
        # and CANNOT rotate in bay until BOTH BlueBlocker (x_right=-0.170) AND YellowSlider (x_right=-0.175) are parked in their left alcoves!
        bx0, bx1, by0, by1 = -0.46, -0.02, 0.22, 0.64
        h = 0.098
        yg = 0.430
        box(s, "/World/Task/BayBack", (0.5 * (bx0 + bx1), by1, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        box(s, "/World/Task/BayLeft", (bx0, 0.5 * (by0 + by1), TABLE_Z + h / 2), (0.016, by1 - by0, h), m_wall)
        box(s, "/World/Task/BayFront", (0.5 * (bx0 + bx1), by0, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        # Right exit gate 10.0 cm at y in [0.380, 0.480] + 10.0 cm covered straight steel Exit Chute!
        box(s, "/World/Task/BayRightFront", (bx1, 0.300, TABLE_Z + h / 2), (0.016, 0.160, h), m_wall)
        box(s, "/World/Task/BayRightBack", (bx1, 0.560, TABLE_Z + h / 2), (0.016, 0.160, h), m_wall)
        if self.is_trap:
            # Left middle divider creates dedicated upper-left & lower-left alcoves
            box(s, "/World/Task/BayMidLeft", (-0.382, yg, TABLE_Z + h / 2), (0.140, 0.026, h), m_wall)
            box(s, "/World/Task/ChuteBack", (bx1 + 0.040, yg + 0.058, TABLE_Z + h / 2), (0.080, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteFront", (bx1 + 0.040, yg - 0.058, TABLE_Z + h / 2), (0.080, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteRoof", (bx1 + 0.025, yg, TABLE_Z + h + 0.006), (0.050, 0.132, 0.012), m_gl)

        # True L-shaped 7.0 kg rigid body: stem 4.8 x 18.0 cm along Y, foot extending -3.2 cm in -X (total L-width = 8.0 cm -> fits 10.0 cm chute ONLY after rotating 90 deg!)
        lcore = build_rigid_box(s, "/World/Task/RedLCore", (-0.095, yg, TABLE_Z + 0.040), (0.048, 0.180, 0.012), 7.0 if self.is_trap else 0.45, m_red)
        s.RemovePrim("/World/Task/RedLCore/Body")
        box(s, "/World/Task/RedLCore/StemBot", (0.0, 0.0, -0.032), (0.048, 0.180, 0.012), m_red)
        box(s, "/World/Task/RedLCore/StemTop", (0.0, 0.0, +0.006), (0.048, 0.180, 0.064), m_red_g)
        box(s, "/World/Task/RedLCore/FootBot", (-0.032, -0.065, -0.032), (0.048, 0.050, 0.012), m_red)
        box(s, "/World/Task/RedLCore/FootTop", (-0.032, -0.065, +0.006), (0.048, 0.050, 0.064), m_red_g)
        self.objects["lcore"] = lcore

        # Dual internal 8.5 kg blockers sealing turning chamber (< 15 cm available vs 18 cm RedLCore!) -> BOTH must park in left alcoves!
        blu_pos = (-0.235, 0.535, TABLE_Z + 0.044) if self.is_trap else (-0.375, 0.545, TABLE_Z + 0.044)
        yel_pos = (-0.235, 0.325, TABLE_Z + 0.044) if self.is_trap else (-0.375, 0.315, TABLE_Z + 0.044)
        self.objects["blue_blk"] = build_rigid_box(s, "/World/Task/BlueBlocker", blu_pos, (0.130, 0.135, 0.086), 8.5, m_blu)
        self.objects["yel_blk"] = build_rigid_box(s, "/World/Task/YellowSlider", yel_pos, (0.120, 0.135, 0.086), 8.5, m_yel)

        # Heavy 6.5 kg unliftable ExitBlocker sealing outside of Chute mouth (+0.135, 0.430) -> Right arm MUST slide clear along -Y!
        ext_pos = (+0.135, yg, TABLE_Z + 0.044) if self.is_trap else (+0.135, 0.22, TABLE_Z + 0.044)
        eblk = build_rigid_box(s, "/World/Task/ExitBlocker", ext_pos, (0.072, 0.145, 0.014), 6.5 if self.is_trap else 0.35, m_ext)
        s.RemovePrim("/World/Task/ExitBlocker/Body")
        box(s, "/World/Task/ExitBlocker/Bottom", (0, 0, -0.037), (0.072, 0.145, 0.014), m_ext)
        box(s, "/World/Task/ExitBlocker/Upper", (0, 0, +0.007), (0.072, 0.145, 0.072), m_ext_g)
        self.objects["exit_blk"] = eblk

        self.y_gate = yg
        self.dst_xy = (+0.36, yg)
        m_mat = material(s, "Pad_H18Green", (0.16, 0.72, 0.28), friction=0.14, roughness=0.7)
        box(s, "/World/Task/GreenMat", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + 0.0002), (0.24, 0.20, 0.0004), m_mat, collision=False)
        self.milestone_weights = [("blue_alcove", 0.22), ("yellow_alcove", 0.44), ("exit_cleared", 0.62), ("lcore_out", 0.82), ("delivered", 1.00)]

    def on_step(self, dt: float):
        pb = body_pos(self.objects["blue_blk"])
        py = body_pos(self.objects["yel_blk"])
        pe = body_pos(self.objects["exit_blk"])
        pl = body_pos(self.objects["lcore"])
        if pb[0] < -0.32 and pb[1] > 0.48:
            self.milestones["blue_alcove"] = True
        if py[0] < -0.32 and py[1] < 0.38:
            self.milestones["yellow_alcove"] = True
        if math.hypot(pe[0] - 0.135, pe[1] - self.y_gate) > 0.15:
            self.milestones["exit_cleared"] = True
        if pl[0] > 0.08:
            self.milestones["lcore_out"] = True
        if in_xy_box(pl, self.dst_xy, (0.11, 0.10)) and body_speed(self.objects["lcore"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {k: self.milestones.get(k, False) for k in ("blue_alcove", "yellow_alcove", "exit_cleared", "lcore_out")} | {"delivered": done},
            {"lcore_pos": np.round(body_pos(self.objects["lcore"]), 3).tolist(), "blue_pos": np.round(body_pos(self.objects["blue_blk"]), 3).tolist(), "yel_pos": np.round(body_pos(self.objects["yel_blk"]), 3).tolist()},
        )


# ---------------------------------------------------------------------------
# H19: Plug-in Fuse + Pressure Vent Valve + Tare Calibration Lab Station (S, Lab)
# ---------------------------------------------------------------------------
class H19TripleFaultSterilizer(MurphyTask):
    spec = TaskSpec(
        task_id="H19",
        name="保险丝泄压阀与去皮校准实验站",
        difficulty="hard",
        pillar="S",
        theme="lab",
        instruction="完成桌上实验室检测台的全部校准并启动运行（主机大屏亮绿显示 DONE）。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="三联故障实验台：① 须插回掉落的橙色保险丝通电；② 须旋转红色泄压阀 90° 排气；③ 须空碗放秤按 TARE 归零后装入两颗银球达标，最后按启动键显示 DONE。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_dev = material(s, "H19Dev", (0.24, 0.27, 0.32), metallic=0.5)
        m_slot = material(s, "H19Slot", (0.94, 0.78, 0.14))
        m_fuse = material(s, "H19Fuse", (0.96, 0.44, 0.08), friction=1.1)
        m_val = material(s, "H19Valve", (0.88, 0.16, 0.14), friction=1.2)
        m_bowl = material(s, "H19Bowl", (0.95, 0.94, 0.91), friction=1.1, roughness=0.22)
        m_ball = material(s, "H19Ball", (0.82, 0.84, 0.88), friction=0.18, metallic=0.9)
        m_dock = material(s, "H19Dock", (0.30, 0.32, 0.36))

        # 1. FuseDock at (-0.34, 0.50) + unplugged FuseModule at (-0.38, 0.28)
        self.fuse_xy = (-0.34, 0.50)
        box(s, "/World/Task/FuseDock", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.008), (0.10, 0.10, 0.016), m_dev)
        box(s, "/World/Task/FuseRing", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.017), (0.072, 0.072, 0.003), m_slot, collision=False)
        fuse_pos = (-0.38, 0.28, TABLE_Z + 0.028) if self.is_trap else (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.044)
        self.objects["fuse"] = build_rigid_box(s, "/World/Task/FuseModule", fuse_pos, (0.050, 0.050, 0.048), 0.18, m_fuse)

        # 2. Rotary pressure-vent valve lever at (+0.34, 0.52)
        self.valve = HingedMechanism(s, "/World/Task/VentValve", None, (+0.34, 0.52, TABLE_Z + 0.052), "Z", (-110.0, 0.0), 0.14, damping=0.18, initial_deg=0.0 if self.is_trap else -95.0)
        box(s, "/World/Task/VentValve/Arm", (+0.048, 0.0, 0.0), (0.096, 0.026, 0.036), m_val)
        self.objects["valve"] = self.valve.body

        # 3. Center TareSpringScale at (0.0, 0.52) + CeramicBowl + 2 SilverBalls
        self.scale_xy = (0.0, 0.52)
        self.scale = TareSpringScale(s, "/World/Task/TareScale", (0.0, 0.52, TABLE_Z), tare_btn_xy=(+0.18, 0.44), plate_size=(0.16, 0.16), ok_range_kg=(0.24, 0.38), min_tare_kg=0.30 if self.is_trap else 0.0, max_kg=1.2, plate_tilt_deg=5.0)
        self.objects["tare_btn"] = self.scale.tare_btn.slider.body
        self.objects["bowl"] = build_rimmed_tray(s, "/World/Task/CeramicBowl", (-0.18, 0.30, TABLE_Z), (0.11, 0.11), 0.036, 0.009, 0.42, m_bowl)
        for i, bx0 in enumerate([+0.02, +0.12]):
            self.objects[f"ball{i+1}"] = build_rigid_sphere(s, f"/World/Task/SilverBall{i+1}", (bx0, 0.26, TABLE_Z + 0.023), 0.021, 0.15, m_ball)
        box(s, "/World/Task/BallDockF", (+0.07, 0.228, TABLE_Z + 0.006), (0.18, 0.008, 0.012), m_dock)
        box(s, "/World/Task/BallDockB", (+0.07, 0.292, TABLE_Z + 0.006), (0.18, 0.008, 0.012), m_dock)
        box(s, "/World/Task/BallDockM", (+0.07, 0.260, TABLE_Z + 0.008), (0.008, 0.056, 0.016), m_dock)

        self.start_btn = SpringPushButton(s, "/World/Task/StartBtn", (+0.34, 0.30, TABLE_Z), radius=0.028)
        self.objects["start_btn"] = self.start_btn.slider.body
        self.panel = DisplayPanel(
            s, "/World/Task/LabPanel", (+0.34, 0.62, TABLE_Z + 0.14), 0.22, 0.10,
            states={"OFF": render_status_banner("NO PWR", (28, 30, 36)), "VALVE": render_status_banner("VALVE", (195, 110, 18)), "TARE": render_status_banner("CAL WT", (195, 110, 18)), "READY": render_status_banner("READY", (24, 112, 205)), "DONE": render_status_banner("DONE", (20, 172, 58))},
            initial="OFF" if self.is_trap else "READY",
        )
        self.done_flag = False
        self._last = ""
        self.milestone_weights = [("fuse_ok", 0.25), ("valve_ok", 0.50), ("tare_ok", 0.78), ("done", 1.00)]

    def on_step(self, dt: float):
        pf = body_pos(self.objects["fuse"])
        fuse_ok = in_xy_box(pf, self.fuse_xy, (0.055, 0.055)) and pf[2] < TABLE_Z + 0.09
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
        if valve_ok:
            self.milestones["valve_ok"] = True
        if tare_ok:
            self.milestones["tare_ok"] = True
        if not self.done_flag:
            if fuse_ok and valve_ok and tare_ok and self.start_btn.is_pressed(0.009):
                self.done_flag = True
                self.panel.set_state("DONE")
                self._last = "DONE"
            else:
                st = "OFF" if not fuse_ok else ("VALVE" if not valve_ok else ("READY" if tare_ok else "TARE"))
                if st != self._last:
                    self.panel.set_state(st)
                    self._last = st

    def evaluate(self) -> dict[str, Any]:
        return self._finalize_eval(
            self.done_flag,
            {k: self.milestones.get(k, False) for k in ("fuse_ok", "valve_ok", "tare_ok")} | {"done": self.done_flag},
            {"net_kg": round(self.scale.net_kg, 3), "valve_deg": round(-self.valve.angle_deg(), 1), "done": self.done_flag},
        )


# ---------------------------------------------------------------------------
# H20: Gravity Marble Chute Brake Release + Optical Curtain + Bound Conveyor (T+S, Warehouse)
# ---------------------------------------------------------------------------
class H20ScaleUnlockConveyor(MurphyTask):
    spec = TaskSpec(
        task_id="H20",
        name="斜槽滚球解刹清光幕绑定传送发货",
        difficulty="hard",
        pillar="S",
        theme="warehouse",
        instruction="使用桌面传送带将左侧的便携风扇包裹送入右侧的黄色收货区。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="包裹与传送带滑座刚性绑定无法手推，且传送带同时被远端超距制动器锁死、安全光幕被纸巾盒遮挡；须沿斜槽放滚球触发远端解刹踏板、清走光幕纸巾盒再按启动键送达。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_ch = material(s, "H20Chute", (0.76, 0.90, 0.96), opacity=0.35, friction=0.04, dynamic_friction=0.03)
        m_pad = material(s, "H20Trig", (0.94, 0.56, 0.10))
        m_ball = material(s, "H20Marble", (0.84, 0.86, 0.90), friction=0.04, metallic=0.9)
        m_rail = material(s, "H20Rail", (0.36, 0.40, 0.46), metallic=0.5)
        m_fan = material(s, "H20MiniFan", (0.16, 0.56, 0.88), friction=1.0)
        m_tis = material(s, "H20Tissue", (0.92, 0.92, 0.96), friction=0.9)

        # 1. Inclined marble chute on far-left x=-0.42 running to unreachable remote brake release pad (-0.42, 0.77)
        ch_x = -0.42
        tilt = math.radians(-14.0)
        box(s, "/World/Task/ChuteFloor", (ch_x, 0.54, TABLE_Z + 0.072), (0.068, 0.42, 0.010), m_ch, orientation=euler_xyz_quat(tilt, 0.0, 0.0))
        box(s, "/World/Task/ChuteL", (ch_x - 0.038, 0.54, TABLE_Z + 0.095), (0.008, 0.42, 0.046), m_ch, orientation=euler_xyz_quat(tilt, 0.0, 0.0))
        box(s, "/World/Task/ChuteR", (ch_x + 0.038, 0.54, TABLE_Z + 0.095), (0.008, 0.42, 0.046), m_ch, orientation=euler_xyz_quat(tilt, 0.0, 0.0))
        self.trig_xy = (ch_x, 0.77)
        box(s, "/World/Task/BrakeTrigPad", (ch_x, 0.77, TABLE_Z + 0.008), (0.09, 0.08, 0.016), m_pad)
        box(s, "/World/Task/BrakeTrigBack", (ch_x, 0.814, TABLE_Z + 0.042), (0.112, 0.010, 0.084), m_rail)
        if self.is_trap:
            # Sealed glass TriggerHood (only 5.6x5.6 cm chute mouth -> prevents direct arm poke at BrakeTrigPad!)
            box(s, "/World/Task/BrakeHoodL", (ch_x - 0.052, 0.770, TABLE_Z + 0.042), (0.010, 0.096, 0.084), m_ch)
            box(s, "/World/Task/BrakeHoodR", (ch_x + 0.052, 0.770, TABLE_Z + 0.042), (0.010, 0.096, 0.084), m_ch)
            box(s, "/World/Task/BrakeHoodTop", (ch_x, 0.770, TABLE_Z + 0.084), (0.114, 0.096, 0.010), m_ch)
        self.chute_entry = (ch_x, 0.36, TABLE_Z + 0.155)
        self.objects["marble"] = build_rigid_sphere(s, "/World/Task/MarbleBall", (-0.28, 0.26, TABLE_Z + 0.023), 0.022, 0.20, m_ball)
        box(s, "/World/Task/MRingF", (-0.28, 0.230, TABLE_Z + 0.008), (0.06, 0.008, 0.016), m_rail)
        box(s, "/World/Task/MRingB", (-0.28, 0.290, TABLE_Z + 0.008), (0.06, 0.008, 0.016), m_rail)

        # 2. BoundConveyor running from x=-0.18 -> +0.36 at y=0.50 (3 mm clear above ConvFrame -> zero jam!)
        by = 0.50
        box(s, "/World/Task/ConvFrame", (+0.09, by, TABLE_Z + 0.015), (0.68, 0.18, 0.030), m_rail)
        self.objects["parcel"] = build_rigid_box(s, "/World/Task/MiniFan", (-0.18, by, TABLE_Z + 0.076), (0.068, 0.060, 0.056), 0.22, m_fan)
        self.conv = BoundConveyor(s, "/World/Task/Conveyor", (-0.18, by, TABLE_Z + 0.040), travel_x=0.54, pad_size=(0.12, 0.13, 0.014), speed_mps=0.24, bind_prim=self.objects["parcel"])
        self.sled = self.conv.sled
        self.objects["sled"] = self.sled.body

        # 3. Optical light curtain + blocking TissueBox
        tis_xy = (+0.10, by) if self.is_trap else (+0.34, 0.22)
        self.objects["tissue"] = build_rigid_box(s, "/World/Task/TissueBox", (tis_xy[0], tis_xy[1], TABLE_Z + 0.068), (0.064, 0.064, 0.072), 0.16, m_tis)
        self.curtain = OpticalLightCurtain(s, "/World/Task/LightCurtain", (+0.10, by - 0.10, TABLE_Z + 0.075), (+0.10, by + 0.10, TABLE_Z + 0.075), [self.objects["tissue"]])

        self.run_btn = SpringPushButton(s, "/World/Task/RunBtn", (+0.08, 0.28, TABLE_Z), radius=0.028)
        self.objects["run_btn"] = self.run_btn.slider.body
        self.dst_xy = (+0.36, by)
        _pad(s, "/World/Task/YellowZone", self.dst_xy, (0.16, 0.18), (0.94, 0.78, 0.12), collision=False)
        self.brake_released = not self.is_trap
        self.running = False
        self.milestone_weights = [("brake_released", 0.35), ("beam_cleared", 0.65), ("delivered", 1.00)]

    def on_step(self, dt: float):
        pm = body_pos(self.objects["marble"])
        if in_xy_box(pm, self.trig_xy, (0.07, 0.06)) and pm[2] < TABLE_Z + 0.06:
            self.brake_released = True
        if self.brake_released:
            self.milestones["brake_released"] = True
        blocked = self.curtain.update()
        if not blocked:
            self.milestones["beam_cleared"] = True
        if self.brake_released and (not blocked) and self.run_btn.is_pressed(0.009):
            self.running = True
        self.conv.step(dt, self.running and self.brake_released and (not blocked))
        pp = body_pos(self.objects["parcel"])
        if in_xy_box(pp, self.dst_xy, (0.095, 0.095)) and self.sled.displacement() >= 0.45 and body_speed(self.objects["parcel"]) < 0.04:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.7
        return self._finalize_eval(
            done,
            {"brake_released": self.milestones.get("brake_released", False), "beam_cleared": self.milestones.get("beam_cleared", False), "delivered": done},
            {"brake_released": self.brake_released, "blocked": self.curtain.blocked, "sled_x": round(self.sled.displacement(), 3)},
        )


class H21ChuckWrenchConveyor(_WrenchValveBase):
    use_chuck = True
    use_conveyor = True
    spec = TaskSpec(
        task_id="H21",
        name="断电取扳手开阀与光幕传送出库",
        difficulty="hard",
        pillar="M",
        theme="workshop",
        instruction="打开锁定储物盒取出里面的金色样本块，经右侧封闭传送通道送达黄色收货区。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="①关闭左侧红灯电磁吸盘释放大号开口扳手；②用大扳手卡合旋阀旋开盒盖取出金块放上传送滑座；③移走遮挡红外光幕的纸盒并按启动键经透明隧道送达收货区。",
    )


class H22LatchChuckVJig(_VJigBase):
    brick1_latch = True
    brick2_chuck = True
    spec = TaskSpec(
        task_id="H22",
        name="暗屉与吸盘双源取砖楔稳滚筒",
        difficulty="hard",
        pillar="D",
        theme="workshop",
        instruction="把桌上的红色量块平稳放到中央灰色圆柱体顶部的红色标记位上，双臂松手撤离后保持稳定停留至少 1.5 秒。",
        normal_type="latent",
        max_calls=210,
        trap_count=3,
        summary="两块重砖分别藏于左侧无拉手按压反弹暗屉与右侧通电电磁吸盘之上；须先按压弹开暗屉取第一块砖、关闭吸盘开关取第二块砖，再双砖夹楔光滑圆筒稳放红色量块。",
    )


class H23DovetailGateSMaze(_SMazeBase):
    use_dovetail = True
    use_exit_gate = True
    spec = TaskSpec(
        task_id="H23",
        name="燕尾取磁重块升闸与S型迷宫脱困",
        difficulty="hard",
        pillar="T",
        theme="lab",
        instruction="把封闭透明迷宫里面的银色方块取出来，放到右侧的绿色托盘里。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="①水平滑开左侧燕尾盒取得强磁块；②选重铁块（跳过轻泡沫块）压上右侧橙色传感踏板升起迷宫出口闸门；③隔透明顶盖沿 S 型迷宫牵引银色方块出闸放上绿盘。",
    )


class H24ChuckBridgeIceStopper(_YieldingBridgeBase):
    use_chuck = True
    use_ice_stopper = True
    spec = TaskSpec(
        task_id="H24",
        name="断电双跨接力与斜冰台止挡稳停",
        difficulty="hard",
        pillar="D",
        theme="warehouse",
        instruction="把左侧高台上的黄色重型货箱沿着轨道移到右侧高台的绿色目标区域内，松手后稳定停留至少 1.5 秒。",
        normal_type="latent",
        max_calls=210,
        trap_count=3,
        summary="①关断吸盘释放右跨钢桥板；②拆桥铺左跨推重箱上中台再复铺右跨克服双塌陷活板；③右侧目标高台微倾极滑且尽头无挡板，须先将高摩擦橡胶止挡块放到绿区右侧沿，再推箱撞停稳留 1.5 秒。",
    )


class H25DovetailFuseElevatingBeam(_ElevatingBeamBase):
    use_fuse_brake = True
    use_fuse_dovetail = True
    spec = TaskSpec(
        task_id="H25",
        name="燕尾取电松刹与升降货台过梁停靠",
        difficulty="hard",
        pillar="K",
        theme="warehouse",
        instruction="将轨道上的蓝色升降货台连同货物沿滑轨移至右侧绿色装卸台处停靠，松手后货台台面须与右侧装卸台保持平齐（约 10 cm 高）并稳定停留。",
        normal_type="parametric",
        max_calls=210,
        trap_count=3,
        summary="①水平推开左侧燕尾滑盖木盒取出橙色供电模块；②插入供电槽解除滑车制动锁；③压降升降货台钻过 13.5 cm 限高红梁，抵达右端后重新抬回 10 cm 齐平停靠。",
    )


HARD_TASKS: dict[str, type[MurphyTask]] = {
    "H01": H01KlotskiCargoBay,
    "H02": H02OccludedShelfBookLip,
    "H03": H03EccentricCantileverSwap,
    "H04": H04OiledBlockContainment,
    "H05": H05TripleInterlockStrongbox,
    "H06": H06LinkedGuillotineShutters,
    "H07": H07TiltedSurfaceDoubleStabilization,
    "H08": H08MagneticRodAssembly,
    "H09": H09OnStrikeMicrowave,
    "H10": H10SmartLabIncubator,
    "H11": H11LCornerHeavySlide,
    "H12": H12DoubleBookLipShelf,
    "H13": H13LabBalanceSwap,
    "H14": H14OiledCreamTiltedRamp,
    "H15": H15TripleVaultWatch,
    "H16": H16SpringDoorInterlockDrawers,
    "H17": H17CoupleMagnetDeepCage,
    "H18": H18PressurePlateCouplePush,
    "H19": H19TripleFaultSterilizer,
    "H20": H20ScaleUnlockConveyor,
    "H21": H21ChuckWrenchConveyor,
    "H22": H22LatchChuckVJig,
    "H23": H23DovetailGateSMaze,
    "H24": H24ChuckBridgeIceStopper,
    "H25": H25DovetailFuseElevatingBeam,
}
