"""Easy Tier Tasks (E01-E26): 26 single-trap physical and geometric manipulation tasks."""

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
    collider,
    cylinder,
    euler_xyz_quat,
    joint,
    material,
    render_indicator_panel,
    render_status_banner,
    rigid_body,
    transform,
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
# E01: Under-Shelf Overhang Blind-Zone Slide-Out (K1, Office)
# ---------------------------------------------------------------------------
class E01UnderShelfSlideOut(MurphyTask):
    spec = TaskSpec(
        task_id="E01",
        name="悬檐低顶隔板盲区滑取",
        difficulty="easy",
        pillar="K",
        theme="office",
        instruction="把书桌木质显示器增高架底下的红色硬壳文件盒取出来，放到右侧的绿色收纳垫上。",
        normal_type="parametric",
        max_calls=105,
        trap_count=1,
        summary="目标盒深藏在低矮悬檐显示器架下方（顶距仅 12.5 cm），竖直下抓必撞顶板；须从前方敞口低姿伸入平拉出檐后再抓放。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        dy = float(self.rng.uniform(-0.02, 0.02))
        sx, sy = -0.18, 0.54 + dy
        m_wood = material(s, "E01ShelfWood", (0.58, 0.42, 0.27), friction=0.75, roughness=0.50)
        m_red = material(s, "E01RedFileBox", (0.86, 0.16, 0.14), friction=0.35, dynamic_friction=0.28, roughness=0.42)
        m_hdl = material(s, "E01BoxPull", (0.94, 0.80, 0.16), friction=1.1, roughness=0.4)

        # Low wooden desktop monitor-riser shelf (inner height 13.4 cm, inner width 28 cm, depth 22 cm, open at -Y front!)
        shelf_h = 0.134
        box(s, "/World/Task/ShelfRoof", (sx, sy, TABLE_Z + shelf_h + 0.014), (0.32, 0.24, 0.028), m_wood)
        box(s, "/World/Task/ShelfSideL", (sx - 0.150, sy, TABLE_Z + shelf_h / 2), (0.020, 0.24, shelf_h), m_wood)
        box(s, "/World/Task/ShelfSideR", (sx + 0.150, sy, TABLE_Z + shelf_h / 2), (0.020, 0.24, shelf_h), m_wood)
        box(s, "/World/Task/ShelfBack", (sx, sy + 0.112, TABLE_Z + shelf_h / 2), (0.30, 0.016, shelf_h), m_wood)

        # In Trap: red file box sits tucked deep under shelf roof (y = sy - 0.03);
        # In Normal: red file box rests cleanly in front of shelf (y = sy - 0.22) for direct top-down grasp!
        box_y = (sy - 0.03) if self.is_trap else (sy - 0.22)
        self.src_xy = (sx, box_y)
        self.shelf_front_y = sy - 0.12
        self.dst_xy = (+0.32, 0.34 + dy)

        fb = build_rigid_box(
            s, "/World/Task/RedFileBox", (sx, box_y, TABLE_Z + 0.036), (0.056, 0.092, 0.070), 0.28, m_red
        )
        # Small yellow front pull bumper on the -Y face so low horizontal hook/drag is intuitive and visible
        box(s, "/World/Task/RedFileBox/FrontTab", (0.0, -0.050, 0.0), (0.036, 0.012, 0.036), m_hdl)
        self.objects["target_box"] = fb
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.18, 0.18), (0.16, 0.72, 0.28))
        self.milestone_weights = [("pulled_out", 0.45), ("lifted", 0.72), ("placed", 1.00)]

    def on_step(self, dt: float):
        p = body_pos(self.objects["target_box"])
        if p[1] < self.shelf_front_y - 0.02:
            self.milestones["pulled_out"] = True
        if p[2] > TABLE_Z + 0.085:
            self.milestones["lifted"] = True
        if in_xy_box(p, self.dst_xy, (0.095, 0.095)) and p[2] < TABLE_Z + 0.065 and body_speed(self.objects["target_box"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        p = body_pos(self.objects["target_box"])
        placed = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            placed,
            {
                "pulled_out": self.milestones.get("pulled_out", False),
                "lifted": self.milestones.get("lifted", False),
                "placed": placed,
            },
            {"target_pos": np.round(p, 4).tolist(), "shelf_front_y": round(self.shelf_front_y, 3), "hold_s": round(self.hold_timer_s, 2)},
        )


# ---------------------------------------------------------------------------
# E02: Low-Bridge Clearance Tilt (K2, Kitchen)
# ---------------------------------------------------------------------------
class E02LowBridgeClearance(MurphyTask):
    spec = TaskSpec(
        task_id="E02",
        name="矮格收纳放倒高瓶",
        difficulty="easy",
        pillar="K",
        theme="kitchen",
        instruction="把台面左侧的绿色高保温壶放进右侧的矮层收纳格里。",
        normal_type="parametric",
        max_calls=105,
        trap_count=1,
        summary="21 cm 高保温壶竖直放置被 13.2 cm 矮层收纳格顶板挡住，须放倒平躺再推入收纳格内部。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        cubby_h = 0.132 if self.is_trap else 0.285
        m_cab = material(s, "E02Shelf", (0.56, 0.42, 0.28), friction=0.65, roughness=0.48)
        m_green = material(s, "E02Thermos", (0.14, 0.66, 0.34), friction=0.85, roughness=0.35)
        m_pad = material(s, "E02BluePad", (0.18, 0.44, 0.82), friction=0.9, roughness=0.45)

        # Realistic kitchen low-clearance storage cubby on the right (front -Y open at y=0.42, top/back/left/right enclosed!)
        # Inner cavity: x in [+0.12, +0.40] (28 cm wide), y in [0.42, 0.66] (24 cm deep), inner height 13.2 cm (<< 21 cm thermos!)
        cx, cy = +0.26, 0.54
        box(s, "/World/Task/ShelfTop", (cx, cy, TABLE_Z + cubby_h + 0.008), (0.31, 0.26, 0.016), m_cab)
        box(s, "/World/Task/ShelfBack", (cx, cy + 0.124, TABLE_Z + cubby_h / 2), (0.31, 0.016, cubby_h), m_cab)
        box(s, "/World/Task/ShelfLeft", (cx - 0.147, cy, TABLE_Z + cubby_h / 2), (0.016, 0.26, cubby_h), m_cab)
        box(s, "/World/Task/ShelfRight", (cx + 0.147, cy, TABLE_Z + cubby_h / 2), (0.016, 0.26, cubby_h), m_cab)
        cabinet_light(s, "/World/Task/ShelfLight", (cx, cy, TABLE_Z + cubby_h - 0.006), width=0.22, height=0.16, intensity=2200.0)
        self.dst_xy = (cx, cy)
        _pad(s, "/World/Task/BlueShelfMat", self.dst_xy, (0.26, 0.22), (0.18, 0.44, 0.82))

        # Tall upright thermos (height 21 cm, diameter 6.2 cm) on left counter
        self.objects["thermos"] = build_rigid_cylinder(
            s, "/World/Task/GreenThermos", (-0.24, 0.36, TABLE_Z + 0.105), 0.031, 0.21, 0.45, m_green, com=(0, 0, -0.04)
        )
        self.milestone_weights = [("tilted_flat", 0.40), ("entered_cubby", 0.72), ("placed", 1.00)]

    def on_step(self, dt: float):
        p = body_pos(self.objects["thermos"])
        tilt = body_tilt_deg(self.objects["thermos"])
        if tilt > 60.0:
            self.milestones["tilted_flat"] = True
        in_cubby = in_xy_box(p, self.dst_xy, (0.128, 0.105)) and p[2] < TABLE_Z + (0.105 if self.is_trap else 0.26)
        if in_cubby:
            self.milestones["entered_cubby"] = True
        if in_cubby and (tilt > 60.0 or not self.is_trap) and body_speed(self.objects["thermos"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        p = body_pos(self.objects["thermos"])
        placed = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            placed,
            {"tilted_flat": self.milestones.get("tilted_flat", False), "entered_cubby": self.milestones.get("entered_cubby", False), "placed": placed},
            {"thermos_pos": np.round(p, 4).tolist(), "tilt_deg": round(body_tilt_deg(self.objects["thermos"]), 1)},
        )


# ---------------------------------------------------------------------------
# E03: Unliftable Heavy Toolbox -> Push-Slide (D1, Warehouse)
# ---------------------------------------------------------------------------
class E03HeavyToolboxSlide(MurphyTask):
    spec = TaskSpec(
        task_id="E03",
        name="提不动的重金属工具箱",
        difficulty="easy",
        pillar="D",
        theme="warehouse",
        instruction="把台面左侧贴有红色标签的金属工具箱移入右侧的黄色发货框区。",
        normal_type="latent",
        max_calls=100,
        trap_count=1,
        summary="外观普通的工具箱实为 8.5 kg 超重箱，竖直提不起，须改为水平平推滑移。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        mass = 8.5 if self.is_trap else 0.45
        m_box = material(s, "E03HeavyMetal", (0.28, 0.31, 0.36), friction=0.12, dynamic_friction=0.10, friction_combine="min", metallic=0.65, roughness=0.4)
        m_handle = material(s, "E03RedTag", (0.88, 0.16, 0.14), friction=1.2, roughness=0.4)
        self.src_xy = (-0.24, 0.38)
        self.dst_xy = (+0.26, 0.38)
        self.objects["toolbox"] = build_rigid_box(
            s, "/World/Task/Toolbox", (self.src_xy[0], self.src_xy[1], TABLE_Z + 0.048), (0.14, 0.11, 0.096), mass, m_box, handle="top", handle_mat=m_handle
        )
        _pad(s, "/World/Task/YellowZone", self.dst_xy, (0.26, 0.24), (0.94, 0.78, 0.12))
        self.milestone_weights = [("moved_halfway", 0.55), ("in_zone", 1.00)]

    def on_step(self, dt: float):
        p = body_pos(self.objects["toolbox"])
        if p[0] > 0.0:
            self.milestones["moved_halfway"] = True
        if in_xy_box(p, self.dst_xy, (0.125, 0.115)) and body_speed(self.objects["toolbox"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        p = body_pos(self.objects["toolbox"])
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"moved_halfway": self.milestones.get("moved_halfway", False), "in_zone": done},
            {"toolbox_pos": np.round(p, 4).tolist(), "mass_kg": 8.5 if self.is_trap else 0.45},
        )


# ---------------------------------------------------------------------------
# E04: 90-Deg Rotary-Lock Handle Drawer (M/D, Office)
# ---------------------------------------------------------------------------
class E04DriftingDrawerBox(MurphyTask):
    spec = TaskSpec(
        task_id="E04",
        name="90度旋柄上锁文具抽屉盒",
        difficulty="easy",
        pillar="M",
        theme="office",
        instruction="打开桌上的白色文具抽屉盒，把里面的黄色方盒拿出来放到蓝色杯垫上。",
        normal_type="latent",
        max_calls=115,
        trap_count=1,
        summary="桌面固定文具抽屉盒正面配有水平锁止旋柄，直接外拉纹丝不动；须先将旋柄旋转 90° 解锁，再拉出抽屉取出黄色方盒。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_yel = material(s, "E04YellowCube", (0.95, 0.80, 0.14), friction=1.0)

        cx, cy = -0.05, 0.48
        self.rot_drawer = RotaryLockDrawer(
            s, "/World/Task/LockCab", (cx, cy), base_z=TABLE_Z,
            size=(0.24, 0.22, 0.13), pull_dist=0.17, locked=self.is_trap,
            shell_color=(0.92, 0.93, 0.95), drawer_color=(0.80, 0.84, 0.88),
        )
        self.drawer = self.rot_drawer.drawer
        self.objects["drawer"] = self.drawer.body
        self.objects["handle"] = self.rot_drawer.handle.body

        # Target yellow cube resting inside drawer
        self.objects["cube"] = build_rigid_box(
            s, "/World/Task/YellowCube", (cx, cy - 0.01, TABLE_Z + 0.052), (0.052, 0.052, 0.052), 0.18, m_yel
        )
        self.dst_xy = (+0.32, 0.34)
        _pad(s, "/World/Task/BlueCoaster", self.dst_xy, (0.15, 0.15), (0.16, 0.44, 0.88))
        self.milestone_weights = [("handle_rotated", 0.35), ("drawer_opened", 0.65), ("placed", 1.00)]

    def on_step(self, dt: float):
        unlocked, pull_m = self.rot_drawer.update()
        if unlocked:
            self.milestones["handle_rotated"] = True
        if pull_m >= 0.10:
            self.milestones["drawer_opened"] = True
        pc = body_pos(self.objects["cube"])
        if in_xy_box(pc, self.dst_xy, (0.08, 0.08)) and body_speed(self.objects["cube"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"handle_rotated": self.milestones.get("handle_rotated", False), "drawer_opened": self.milestones.get("drawer_opened", False), "placed": done},
            {"handle_deg": round(self.rot_drawer.handle.angle_deg(), 1), "drawer_open_m": round(max(0.0, -self.drawer.displacement()), 4), "cube_pos": np.round(body_pos(self.objects["cube"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# E05: Norman Door (Slide vs Pull Cabinet) (M1, Office)
# ---------------------------------------------------------------------------
class E05NormanSlideCabinet(MurphyTask):
    spec = TaskSpec(
        task_id="E05",
        name="推拉式假拉门文件柜",
        difficulty="easy",
        pillar="M",
        theme="office",
        instruction="打开桌上的木质文件柜，取出里面的蓝色硬盘盒放到绿色垫子上。",
        normal_type="latent",
        max_calls=105,
        trap_count=1,
        summary="竖拉手外观诱发外拉先验，实为横向移门，须沿滑轨向左横推打开。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_wood = material(s, "E05Wood", (0.58, 0.40, 0.24), friction=0.7, roughness=0.55)
        m_door = material(s, "E05Door", (0.66, 0.46, 0.28), friction=0.7, roughness=0.50)
        m_metal = material(s, "E05Handle", (0.78, 0.80, 0.84), friction=1.2, metallic=0.8)
        m_blue = material(s, "E05BlueDrive", (0.16, 0.42, 0.88), friction=1.0)

        cx, cy = 0.0, 0.56
        # Spacious double-wide desktop cabinet (54 cm wide x 20 cm deep x 30 cm tall -> 26 x 29 cm open bay for Franka wrist!)
        ch = 0.30
        box(s, "/World/Task/CabBack", (cx, cy + 0.10, TABLE_Z + ch / 2), (0.56, 0.016, ch), m_wood)
        box(s, "/World/Task/CabTop", (cx, cy, TABLE_Z + ch), (0.56, 0.21, 0.016), m_wood)
        box(s, "/World/Task/CabLeft", (cx - 0.272, cy, TABLE_Z + ch / 2), (0.016, 0.21, ch), m_wood)
        box(s, "/World/Task/CabRight", (cx + 0.272, cy, TABLE_Z + ch / 2), (0.016, 0.21, ch), m_wood)
        box(s, "/World/Task/CabFrontLeft", (cx - 0.135, cy - 0.088, TABLE_Z + ch / 2), (0.26, 0.014, ch - 0.02), m_wood)
        cabinet_light(s, "/World/Task/CabInteriorLight", (cx + 0.13, cy - 0.01, TABLE_Z + ch - 0.014), width=0.22, height=0.14, intensity=2800.0)

        if self.is_trap:
            # Horizontal sliding door on right half -> slides LEFT -0.25 m completely clear of 26 cm wide x 29 cm tall bay!
            self.door = SlidingMechanism(
                s, "/World/Task/CabDoor", None, (cx + 0.135, cy - 0.104, TABLE_Z + ch / 2),
                axis="X", limits=(-0.255, 0.0), mass=0.35, damping=6.0
            )
            box(s, "/World/Task/CabDoor/Panel", (0.0, 0.0, 0.0), (0.26, 0.014, ch - 0.02), m_door)
            # Prominent vertical pull-style handle (Norman Door affordance!)
            box(s, "/World/Task/CabDoor/Handle", (+0.085, -0.028, -0.03), (0.024, 0.036, 0.105), m_metal)
        else:
            # Normal: outward hinged door swinging around left edge of right bay (width 0.246 leaves 11 mm clearance from CabRight, high damping holds open!)
            self.door = HingedMechanism(
                s, "/World/Task/CabDoor", None, (cx + 0.005, cy - 0.104, TABLE_Z + ch / 2),
                axis="Z", limits_deg=(-115.0, 0.0), mass=0.35, damping=0.50
            )
            box(s, "/World/Task/CabDoor/Panel", (+0.125, 0.0, 0.0), (0.246, 0.014, ch - 0.02), m_door)
            box(s, "/World/Task/CabDoor/Handle", (+0.215, -0.028, -0.03), (0.024, 0.036, 0.105), m_metal)
        self.objects["door"] = self.door.body
        self.objects["drive"] = build_rigid_box(
            s, "/World/Task/BlueDrive", (cx + 0.135, cy - 0.01, TABLE_Z + 0.032), (0.068, 0.056, 0.052), 0.25, m_blue
        )
        self.dst_xy = (+0.34, 0.28)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.16, 0.16), (0.16, 0.72, 0.28))
        self.milestone_weights = [("door_opened", 0.60), ("placed", 1.00)]

    def _door_open(self) -> bool:
        if self.is_trap:
            return self.door.displacement() <= -0.18
        return self.door.angle_deg() <= -65.0

    def on_step(self, dt: float):
        if self._door_open():
            self.milestones["door_opened"] = True
        p = body_pos(self.objects["drive"])
        if in_xy_box(p, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["drive"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        val = self.door.displacement() if self.is_trap else self.door.angle_deg()
        return self._finalize_eval(
            done,
            {"door_opened": self.milestones.get("door_opened", False), "placed": done},
            {"door_state": round(val, 4), "drive_pos": np.round(body_pos(self.objects["drive"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# E06: Latched Lid Toolbox (M2, Workshop)
# ---------------------------------------------------------------------------
class E06LatchedToolbox(MurphyTask):
    spec = TaskSpec(
        task_id="E06",
        name="顶销锁死的翻盖工具箱",
        difficulty="easy",
        pillar="M",
        theme="workshop",
        instruction="打开红色金属工具箱，把里面的黄色套筒盒拿出来放到灰色工作垫上。",
        normal_type="parametric",
        max_calls=115,
        trap_count=1,
        summary="顶部粗横门闩机械锁死工具箱顶盖，未完全向左拔出前顶盖无法掀开，须先横推拔开门闩再掀盖取件。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_red = material(s, "E06RedBox", (0.82, 0.15, 0.14), friction=0.7, metallic=0.4)
        m_org = material(s, "E06Latch", (0.96, 0.52, 0.08), friction=1.1, metallic=0.3)
        m_grn = material(s, "E06UnlockMark", (0.14, 0.82, 0.30))
        m_yel = material(s, "E06Socket", (0.95, 0.82, 0.12), friction=1.0)
        m_blk = material(s, "E06Handle", (0.14, 0.15, 0.18), friction=1.2)

        cx, cy = -0.06, 0.44
        # Static toolbox lower bin (26 x 18 x 11 cm)
        box(s, "/World/Task/BinBack", (cx, cy + 0.084, TABLE_Z + 0.055), (0.26, 0.014, 0.11), m_red)
        box(s, "/World/Task/BinFront", (cx, cy - 0.084, TABLE_Z + 0.055), (0.26, 0.014, 0.11), m_red)
        box(s, "/World/Task/BinLeft", (cx - 0.124, cy, TABLE_Z + 0.055), (0.014, 0.18, 0.11), m_red)
        box(s, "/World/Task/BinRight", (cx + 0.124, cy, TABLE_Z + 0.055), (0.014, 0.18, 0.11), m_red)
        box(s, "/World/Task/UnlockPatch", (cx + 0.005, cy - 0.092, TABLE_Z + 0.124), (0.045, 0.004, 0.022), m_grn, collision=False)
        # Visible steel bolt keeper bracket on front-left of bin so latch engagement/extraction is unmistakable!
        box(s, "/World/Task/BoltGuideL", (cx - 0.075, cy - 0.104, TABLE_Z + 0.130), (0.018, 0.028, 0.016), m_blk, collision=False)

        # Hinged lid strictly locked at (-2, 0) deg until BoltLatch is visibly pulled >= 8.5 cm clear to the left!
        self.lid_unlocked = not self.is_trap
        self.lid = HingedMechanism(
            s, "/World/Task/ToolboxLid", None, (cx, cy + 0.084, TABLE_Z + 0.120),
            axis="X", limits_deg=(-135.0, 0.0) if self.lid_unlocked else (-2.0, 0.0), mass=0.35, damping=0.18
        )
        box(s, "/World/Task/ToolboxLid/Top", (0.0, -0.088, 0.008), (0.26, 0.170, 0.016), m_red)
        # Front catch lip sticking forward in front of bin (blocked by BoltLatch at x=0, AND acts as a wide front lift tab once unlocked!)
        box(s, "/World/Task/ToolboxLid/Clasp", (0.0, -0.184, 0.004), (0.044, 0.028, 0.022), m_red)
        box(s, "/World/Task/ToolboxLid/LiftTab", (+0.070, -0.205, 0.008), (0.065, 0.060, 0.014), m_blk)
        # Decorative top pull handle
        box(s, "/World/Task/ToolboxLid/HandleTop", (0.0, -0.088, 0.026), (0.036, 0.036, 0.024), m_blk)
        self.objects["lid"] = self.lid.body

        # Physical sliding bolt latch sitting RIGHT ABOVE & OVERLAPPING the clasp lip when x=0 (hard mechanical interlock!)
        init_lat = 0.0 if self.is_trap else -0.155
        self.latch = SlidingMechanism(
            s, "/World/Task/BoltLatch", None, (cx, cy - 0.104, TABLE_Z + 0.148),
            axis="X", limits=(-0.170, 0.0), mass=0.12, damping=5.0, initial_offset=init_lat
        )
        box(s, "/World/Task/BoltLatch/Bar", (0.0, 0.0, 0.0), (0.082, 0.026, 0.022), m_org)
        box(s, "/World/Task/BoltLatch/Knob", (0.0, -0.028, 0.008), (0.036, 0.036, 0.044), m_org)
        self.objects["latch"] = self.latch.body

        self.objects["socket"] = build_rigid_box(
            s, "/World/Task/YellowSocket", (cx, cy, TABLE_Z + 0.030), (0.058, 0.058, 0.054), 0.25, m_yel
        )
        self.dst_xy = (+0.32, 0.34)
        _pad(s, "/World/Task/WorkMat", self.dst_xy, (0.18, 0.18), (0.42, 0.45, 0.48))
        self.milestone_weights = [("latch_unlocked", 0.35), ("lid_opened", 0.65), ("placed", 1.00)]

    def on_step(self, dt: float):
        if self.is_trap:
            now_unlocked = self.latch.displacement() <= -0.085
            if now_unlocked != self.lid_unlocked:
                self.lid_unlocked = now_unlocked
                self.lid.set_limits_deg(-135.0 if now_unlocked else -2.0, 0.0)
        if self.latch.displacement() <= -0.085:
            self.milestones["latch_unlocked"] = True
        if abs(self.lid.angle_deg()) >= 70.0:
            self.milestones["lid_opened"] = True
        p = body_pos(self.objects["socket"])
        if in_xy_box(p, self.dst_xy, (0.095, 0.095)) and body_speed(self.objects["socket"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"latch_unlocked": self.milestones.get("latch_unlocked", False), "lid_opened": self.milestones.get("lid_opened", False), "placed": done},
            {"latch_disp_m": round(self.latch.displacement(), 4), "lid_deg": round(self.lid.angle_deg(), 1)},
        )


# ---------------------------------------------------------------------------
# E07: Out-of-Reach Part via Hook Stick (T1, Workshop)
# ---------------------------------------------------------------------------
class E07OutOfReachHook(MurphyTask):
    spec = TaskSpec(
        task_id="E07",
        name="超距零件靠钩杆拉回",
        difficulty="easy",
        pillar="T",
        theme="workshop",
        instruction="把台面深处白色检修区里的红色金属零件块拿到面前的绿色托盘里。",
        normal_type="parametric",
        max_calls=115,
        trap_count=1,
        summary="目标块超出双臂最大伸展半径，须拿起 L 型钩杆扒回近区再抓放。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_red = material(s, "E07RedPart", (0.86, 0.16, 0.14), friction=0.35, metallic=0.6)
        m_wood = material(s, "E07HookWood", (0.76, 0.56, 0.32), friction=1.4)
        m_tray = material(s, "E07GreenTray", (0.15, 0.68, 0.30), friction=0.9)

        # Flush rear shelf extension (y in [0.80, 1.12]) placing RedPart at y=0.99 (dist=1.101 m from BOTH mounts,
        # +14.6 cm beyond Franka's absolute max outstretched horizontal fingertip reach of 0.955 m -> impossible without LHook!)
        if self.is_trap:
            if s.GetPrimAtPath("/World/Workbench/RailBack").IsValid():
                s.RemovePrim("/World/Workbench/RailBack")
            m_ext = material(s, "E07FarDeck", (0.68, 0.61, 0.52), friction=0.55, roughness=0.52)
            m_rail = material(s, "E07FarRail", (0.34, 0.37, 0.42), friction=0.7, metallic=0.4)
            box(s, "/World/Task/FarShelfDeck", (0.0, 0.96, TABLE_Z - 0.025), (0.84, 0.32, 0.050), m_ext)
            box(s, "/World/Task/FarShelfBackRail", (0.0, 1.112, TABLE_Z + 0.020), (0.84, 0.016, 0.040), m_rail)
            box(s, "/World/Task/FarShelfLeftRail", (-0.412, 0.96, TABLE_Z + 0.020), (0.016, 0.32, 0.040), m_rail)
            box(s, "/World/Task/FarShelfRightRail", (+0.412, 0.96, TABLE_Z + 0.020), (0.016, 0.32, 0.040), m_rail)
            box(s, "/World/Task/LeftBackRail", (-0.57, 0.832, TABLE_Z + 0.0225), (0.32, 0.024, 0.045), m_rail)
            box(s, "/World/Task/RightBackRail", (+0.57, 0.832, TABLE_Z + 0.0225), (0.32, 0.024, 0.045), m_rail)

        target_y = 0.99 if self.is_trap else 0.48
        _pad(s, "/World/Task/WhiteZone", (0.0, target_y), (0.34, 0.14), (0.94, 0.94, 0.96), collision=False)
        self.objects["part"] = build_rigid_box(
            s, "/World/Task/RedPart", (0.0, target_y, TABLE_Z + 0.030), (0.068, 0.068, 0.056), 0.32, m_red
        )
        self.objects["hook"] = build_l_hook(
            s, "/World/Task/LHook", (-0.30, 0.42, TABLE_Z + 0.020), length=0.64, hook_w=0.14, thickness=0.030, mass=0.28, mat=m_wood
        )
        self.dst_xy = (+0.28, 0.30)
        self.objects["tray"] = build_rimmed_tray(
            s, "/World/Task/GreenTray", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.18, 0.18), 0.02, 0.012, 1.0, m_tray, static=True
        )
        self.milestone_weights = [("hook_grabbed", 0.30), ("part_pulled_near", 0.65), ("placed", 1.00)]

    def on_step(self, dt: float):
        ph = body_pos(self.objects["hook"])
        pp = body_pos(self.objects["part"])
        if ph[2] > TABLE_Z + 0.04 or abs(ph[0] + 0.28) > 0.06:
            self.milestones["hook_grabbed"] = True
        if pp[1] <= 0.58:
            self.milestones["part_pulled_near"] = True
        if in_xy_box(pp, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["part"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"hook_grabbed": self.milestones.get("hook_grabbed", False), "part_pulled_near": self.milestones.get("part_pulled_near", False), "placed": done},
            {"part_pos": np.round(body_pos(self.objects["part"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# E08: Narrow Chute Push-Through with Rod (T2, Lab)
# ---------------------------------------------------------------------------
class E08NarrowChutePushRod(MurphyTask):
    spec = TaskSpec(
        task_id="E08",
        name="窄通道标本靠推杆顶出",
        difficulty="easy",
        pillar="T",
        theme="lab",
        instruction="把透明有机玻璃防尘通道里面的蓝色标本块取出来，放到左侧绿色托盘上。",
        normal_type="parametric",
        max_calls=115,
        trap_count=1,
        summary="细长透明方管阻挡腕部进入，须用长方木推杆从右端顶出左端。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "E08Glass", (0.76, 0.90, 0.96), friction=0.18, opacity=0.35, roughness=0.15)
        m_blue = material(s, "E08Specimen", (0.14, 0.44, 0.90), friction=0.22)
        m_wood = material(s, "E08Rod", (0.76, 0.56, 0.30), friction=1.1)
        m_tray = material(s, "E08Tray", (0.15, 0.68, 0.30), friction=0.9)

        chute_len = 0.36 if self.is_trap else 0.12
        cy = 0.44
        # 4-walled transparent rectangular tunnel (inner 9.6 x 9.6 cm)
        box(s, "/World/Task/TunnelTop", (0.0, cy, TABLE_Z + 0.102), (chute_len, 0.116, 0.010), m_gl)
        box(s, "/World/Task/TunnelFront", (0.0, cy - 0.053, TABLE_Z + 0.052), (chute_len, 0.010, 0.096), m_gl)
        box(s, "/World/Task/TunnelBack", (0.0, cy + 0.053, TABLE_Z + 0.052), (chute_len, 0.010, 0.096), m_gl)

        spec_x = 0.0 if self.is_trap else -0.14
        self.objects["specimen"] = build_rigid_box(
            s, "/World/Task/BlueSpecimen", (spec_x, cy, TABLE_Z + 0.032), (0.058, 0.058, 0.058), 0.22, m_blue
        )
        # Square wooden push rod aligned horizontally along X on the right side
        self.objects["rod"] = build_push_rod(
            s, "/World/Task/PushRod", (0.36, 0.28, TABLE_Z + 0.022), length=0.40, thickness=0.032, head_w=0.058,
            mass=0.26, mat=m_wood, orientation=yaw_quat(math.pi / 2.0)
        )
        self.dst_xy = (-0.38, 0.34)
        self.objects["tray"] = build_rimmed_tray(
            s, "/World/Task/GreenTray", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.18, 0.18), 0.02, 0.012, 1.0, m_tray, static=True
        )
        self.chute_half = chute_len / 2.0
        self.milestone_weights = [("rod_used", 0.30), ("exited_chute", 0.65), ("placed", 1.00)]

    def on_step(self, dt: float):
        pr = body_pos(self.objects["rod"])
        ps = body_pos(self.objects["specimen"])
        if pr[2] > TABLE_Z + 0.04 or abs(pr[1] - 0.28) > 0.05:
            self.milestones["rod_used"] = True
        if abs(ps[0]) > self.chute_half + 0.025:
            self.milestones["exited_chute"] = True
        if in_xy_box(ps, self.dst_xy, (0.085, 0.085)) and body_speed(self.objects["specimen"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"rod_used": self.milestones.get("rod_used", False), "exited_chute": self.milestones.get("exited_chute", False), "placed": done},
            {"specimen_pos": np.round(body_pos(self.objects["specimen"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# E09: Switched-Off Toaster Power Tracing (S1, Kitchen)
# ---------------------------------------------------------------------------
class E09SwitchedOffToaster(MurphyTask):
    spec = TaskSpec(
        task_id="E09",
        name="断电吐司机沿线合闸",
        difficulty="easy",
        pillar="S",
        theme="kitchen",
        instruction="用桌上的烤面包机把盘里的厚吐司块烘烤完成（机器指示灯变为绿色）。",
        normal_type="parametric",
        max_calls=120,
        trap_count=1,
        summary="压杆弹回且指示灯熄灭，须沿电源线合上左侧跷板总闸再压杆启动。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_chrome = material(s, "E09Toaster", (0.82, 0.84, 0.88), friction=0.5, metallic=0.8, roughness=0.25)
        m_cord = material(s, "E09Cord", (0.08, 0.08, 0.10), friction=0.8)
        m_toast = material(s, "E09Toast", (0.86, 0.66, 0.34), friction=1.0)
        m_knob = material(s, "E09Knob", (0.14, 0.15, 0.18), friction=1.2)
        m_plate = material(s, "E09Plate", (0.94, 0.94, 0.96), friction=0.8)

        tx, ty = 0.22, 0.44
        # Toaster shell with wide 13 x 5.2 cm top slot (built from 4 walls)
        box(s, "/World/Task/ToasterF", (tx, ty - 0.055, TABLE_Z + 0.075), (0.20, 0.050, 0.15), m_chrome)
        box(s, "/World/Task/ToasterB", (tx, ty + 0.055, TABLE_Z + 0.075), (0.20, 0.050, 0.15), m_chrome)
        box(s, "/World/Task/ToasterL", (tx - 0.082, ty, TABLE_Z + 0.075), (0.036, 0.060, 0.15), m_chrome)
        box(s, "/World/Task/ToasterR", (tx + 0.082, ty, TABLE_Z + 0.075), (0.036, 0.060, 0.15), m_chrome)
        box(s, "/World/Task/ToasterBase", (tx, ty, TABLE_Z + 0.025), (0.20, 0.16, 0.050), m_chrome)

        # Chunky side push lever
        self.lever = SlidingMechanism(
            s, "/World/Task/ToasterLever", None, (tx + 0.125, ty, TABLE_Z + 0.125),
            axis="Z", limits=(-0.065, 0.0), mass=0.08, stiffness=120.0, damping=10.0, max_force=20.0
        )
        box(s, "/World/Task/ToasterLever/Handle", (0.012, 0.0, 0.0), (0.055, 0.036, 0.026), m_knob)
        self.objects["lever"] = self.lever.body

        # Compact realistic appliance LED indicator (icon + colored lamp, ZERO spoiler text!)
        self.panel = DisplayPanel(
            s, "/World/Task/ToasterPanel", (tx, ty - 0.082, TABLE_Z + 0.085), 0.085, 0.048,
            states={
                "OFF": render_indicator_panel((95, 100, 110), icon="power"),
                "READY": render_indicator_panel((40, 150, 245), icon="power"),
                "HEAT": render_indicator_panel((245, 160, 25), icon="heat"),
                "DONE": render_indicator_panel((35, 215, 85), icon="check"),
            },
            initial="OFF" if self.is_trap else "READY",
        )

        # Visible black power cord connecting toaster to left rocker switch box
        sw_pos = (-0.24, 0.44, TABLE_Z)
        box(s, "/World/Task/PowerCord", (-0.01, 0.44, TABLE_Z + 0.008), (0.36, 0.018, 0.016), m_cord)
        self.switch = RockerSwitch(s, "/World/Task/PowerSwitch", sw_pos, initial_on=not self.is_trap)
        self.objects["switch"] = self.switch.hinge.body

        # Rigid thick toast block on plate
        _pad(s, "/World/Task/Plate", (-0.02, 0.28), (0.14, 0.14), (0.94, 0.94, 0.96))
        self.objects["toast"] = build_rigid_box(
            s, "/World/Task/Toast", (-0.02, 0.28, TABLE_Z + 0.044), (0.095, 0.034, 0.080), 0.20, m_toast
        )
        self.slot_xy = (tx, ty)
        self.heat_timer = 0.0
        self.done = False
        self.milestone_weights = [("toast_inserted", 0.30), ("power_on", 0.65), ("done", 1.00)]

    def _toast_in_slot(self) -> bool:
        p = body_pos(self.objects["toast"])
        return in_xy_box(p, self.slot_xy, (0.065, 0.045)) and (TABLE_Z + 0.04 < p[2] < TABLE_Z + 0.18)

    def on_step(self, dt: float):
        pwr = self.switch.update()
        has_toast = self._toast_in_slot()
        if has_toast:
            self.milestones["toast_inserted"] = True
        if pwr:
            self.milestones["power_on"] = True
        pressed = self.lever.displacement() <= -0.035

        if self.done:
            self.panel.set_state("DONE")
            return
        if not pwr:
            if pressed and not self.trap_events:
                self.trap_events.append({"trap": "no_power", "t": self.world.time_s})
            self.panel.set_state("OFF")
            self.heat_timer = 0.0
        else:
            if self.heat_timer > 0.0 or (has_toast and pressed):
                self.heat_timer += dt
                self.panel.set_state("HEAT")
                if self.heat_timer >= 1.5:
                    self.done = True
                    self.panel.set_state("DONE")
            else:
                self.panel.set_state("READY")

    def evaluate(self) -> dict[str, Any]:
        return self._finalize_eval(
            self.done,
            {"toast_inserted": self.milestones.get("toast_inserted", False), "power_on": self.milestones.get("power_on", False), "done": self.done},
            {"power_on": self.switch.is_on, "toast_in_slot": self._toast_in_slot(), "panel": self.panel.current_state},
        )


# ---------------------------------------------------------------------------
# E10: Safety Light-Curtain Occlusion Conveyor (S2, Warehouse)
# ---------------------------------------------------------------------------
class E10LightCurtainConveyor(MurphyTask):
    spec = TaskSpec(
        task_id="E10",
        name="红外光幕异物遮挡停带",
        difficulty="easy",
        pillar="S",
        theme="warehouse",
        instruction="使用桌面传送带将左侧红色包裹运送到右侧黄色收货区。",
        normal_type="parametric",
        max_calls=100,
        trap_count=1,
        summary="空纸箱遮挡安全光幕导致指示灯红灯警报停带，须移走遮挡箱再按启动键。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_belt = material(s, "E10Belt", (0.16, 0.18, 0.20), friction=1.2)
        m_rail = material(s, "E10Rail", (0.42, 0.45, 0.48), metallic=0.6)
        m_red = material(s, "E10Parcel", (0.86, 0.16, 0.14), friction=1.2)
        m_card = material(s, "E10Cardboard", (0.76, 0.58, 0.36), friction=0.8)

        cy = 0.44
        # Conveyor frame
        box(s, "/World/Task/ConvFrame", (0.0, cy, TABLE_Z + 0.015), (0.74, 0.18, 0.030), m_rail)
        _pad(s, "/World/Task/YellowChute", (+0.32, cy), (0.18, 0.18), (0.94, 0.78, 0.12))

        # Motorized conveyor sled rigidly bound to RedParcel + black base pad (anti-push-cheat: IMPOSSIBLE to push by hand!)
        self.objects["parcel"] = build_rigid_box(
            s, "/World/Task/RedParcel", (-0.26, cy, TABLE_Z + 0.082), (0.075, 0.075, 0.072), 0.30, m_red
        )
        self.conv = BoundConveyor(
            s, "/World/Task/Conveyor", (-0.26, cy, TABLE_Z + 0.038),
            travel_x=0.56, pad_size=(0.13, 0.14, 0.014), speed_mps=0.22,
            bind_prim=self.objects["parcel"],
        )
        self.sled = self.conv.sled
        self.objects["sled"] = self.sled.body

        # Obstructing cardboard box placed squarely in the light-curtain beam (Trap) or off to side (Normal)
        blk_pos = (0.04, cy, TABLE_Z + 0.072) if self.is_trap else (-0.28, 0.24, TABLE_Z + 0.042)
        self.objects["blocker"] = build_rigid_box(
            s, "/World/Task/EmptyCarton", blk_pos, (0.058, 0.058, 0.084), 0.20, m_card
        )
        self.curtain = OpticalLightCurtain(
            s, "/World/Task/LightCurtain", (0.04, cy - 0.11, TABLE_Z + 0.08), (0.04, cy + 0.11, TABLE_Z + 0.08), [self.objects["blocker"]]
        )
        self.button = SpringPushButton(s, "/World/Task/RunButton", (0.0, 0.24, TABLE_Z))
        # Compact industrial LED status lamp (NO "BLOCKED" / "CLEAR BEAM" text spoiler!)
        self.panel = DisplayPanel(
            s, "/World/Task/StatusPanel", (0.04, cy + 0.15, TABLE_Z + 0.13), 0.085, 0.048,
            states={
                "BLOCKED": render_indicator_panel((235, 45, 45), icon="stop"),
                "READY": render_indicator_panel((40, 150, 245), icon="dot"),
                "DONE": render_indicator_panel((35, 215, 85), icon="check"),
            },
            initial="BLOCKED" if self.is_trap else "READY",
        )
        self.running = False
        self.milestone_weights = [("beam_cleared", 0.55), ("delivered", 1.00)]

    def on_step(self, dt: float):
        blocked = self.curtain.update()
        if not blocked:
            self.milestones["beam_cleared"] = True
        if self.button.is_pressed():
            if blocked:
                if not self.trap_events:
                    self.trap_events.append({"trap": "beam_blocked", "t": self.world.time_s})
            else:
                self.running = True
        self.conv.step(dt, self.running and not blocked)
        pp = body_pos(self.objects["parcel"])
        if pp[0] >= 0.22 and self.sled.displacement() >= 0.45:
            self.panel.set_state("DONE")
            self.hold_timer_s += dt
        else:
            self.panel.set_state("BLOCKED" if blocked else "READY")

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.5
        return self._finalize_eval(
            done,
            {"beam_cleared": self.milestones.get("beam_cleared", False), "delivered": done},
            {"beam_blocked": self.curtain.blocked, "parcel_x": round(float(body_pos(self.objects["parcel"])[0]), 4)},
        )


# ---------------------------------------------------------------------------
# E11: Push-to-Open Latch Handleless Drawer (M, Office)
# ---------------------------------------------------------------------------
class E11PushToOpenDrawer(MurphyTask):
    spec = TaskSpec(
        task_id="E11",
        name="按压反弹锁隐藏抽屉取计算器",
        difficulty="easy",
        pillar="M",
        theme="office",
        instruction="打开桌上的无拉手木质抽屉盒，把里面的计算器取出来放到右侧的绿色垫子上。",
        normal_type="latent",
        max_calls=110,
        trap_count=1,
        summary="抽屉面板仅有装饰性假凹槽且外拉硬锁死；必须先向内按压 1–2 cm 触发内部反弹锁扣，抽屉自动弹开后再取出计算器。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_calc = material(s, "E11Calc", (0.18, 0.22, 0.28), friction=1.0)
        cx, cy = -0.10, 0.50
        self.latch = PushToOpenLatch(
            s, "/World/Task/PushCab", (cx, cy), base_z=TABLE_Z,
            size=(0.24, 0.22, 0.14), pop_dist=0.135, max_pull=0.18,
            latched=self.is_trap,
        )
        self.objects["drawer"] = self.latch.drawer.body
        calc_y = (cy - 0.025) if self.is_trap else (cy - 0.025 - 0.135)
        self.objects["calc"] = build_rigid_box(
            s, "/World/Task/Calculator", (cx, calc_y, TABLE_Z + 0.050), (0.058, 0.068, 0.036), 0.18, m_calc
        )
        self.dst_xy = (+0.32, 0.34)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.18, 0.18), (0.16, 0.72, 0.28))
        self.milestone_weights = [("latch_popped", 0.55), ("placed", 1.00)]

    def on_step(self, dt: float):
        popped, pull_m = self.latch.update(dt)
        if popped and pull_m >= 0.08:
            self.milestones["latch_popped"] = True
        p = body_pos(self.objects["calc"])
        if in_xy_box(p, self.dst_xy, (0.09, 0.09)) and body_speed(self.objects["calc"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"latch_popped": self.milestones.get("latch_popped", False), "placed": done},
            {"popped": self.latch.popped, "pull_m": round(max(0.0, -self.latch.drawer.displacement()), 4)},
        )


# ---------------------------------------------------------------------------
# E12: Electromagnetic Chuck Disguised as Heavy Block (S, Workshop)
# ---------------------------------------------------------------------------
class E12ElectromagneticChuck(MurphyTask):
    spec = TaskSpec(
        task_id="E12",
        name="电磁吸盘通电伪装超重工件",
        difficulty="easy",
        pillar="S",
        theme="workshop",
        instruction="把左侧金属底座上的银色六角螺母块移到右侧的绿色工作垫上。",
        normal_type="latent",
        max_calls=105,
        trap_count=1,
        summary="巴掌大的轻质金属工件看似极轻却纹丝不动，极易误判为超重块；实则被通电红灯电磁吸盘死死吸住，关闭底座开关断电后单手轻松拎起。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_nut = material(s, "E12FactoryNut", (0.76, 0.79, 0.84), friction=1.0, metallic=0.85, roughness=0.25)
        px, py = -0.18, 0.46
        self.objects["nut"] = build_rigid_cylinder(
            s, "/World/Task/FactoryNut", (px, py, TABLE_Z + 0.044), 0.028, 0.052, 0.22, m_nut
        )
        self.chuck = ElectromagneticChuck(
            s, "/World/Task/EmChuck", (px, py), (-0.42, 0.36),
            workpiece_prim=self.objects["nut"], base_z=TABLE_Z, powered=self.is_trap,
        )
        self.objects["switch"] = self.chuck.switch.hinge.body
        self.dst_xy = (+0.32, 0.36)
        _pad(s, "/World/Task/GreenMat", self.dst_xy, (0.18, 0.18), (0.16, 0.72, 0.28))
        self.milestone_weights = [("chuck_off", 0.55), ("placed", 1.00)]

    def on_step(self, dt: float):
        powered = self.chuck.update()
        if not powered:
            self.milestones["chuck_off"] = True
        p = body_pos(self.objects["nut"])
        if in_xy_box(p, self.dst_xy, (0.09, 0.09)) and body_speed(self.objects["nut"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"chuck_off": self.milestones.get("chuck_off", False), "placed": done},
            {"chuck_powered": self.chuck.powered, "nut_pos": np.round(body_pos(self.objects["nut"]), 4).tolist()},
        )


# ---------------------------------------------------------------------------
# E13: Hidden Eccentric Center-of-Mass Symmetric Bar (D, Lab)
# ---------------------------------------------------------------------------
class E13EccentricCoMBar(MurphyTask):
    spec = TaskSpec(
        task_id="E13",
        name="隐藏偏心重心对称长盒稳搬",
        difficulty="easy",
        pillar="D",
        theme="lab",
        instruction="把左侧桌面上的蓝色长方体仪器盒平稳搬到右侧的高台绿色垫子上，松手后保持平稳放正。",
        normal_type="latent",
        max_calls=110,
        trap_count=1,
        summary="外观完全对称的 24 cm 长盒一端暗藏重铅块（偏心重心 +8.5 cm）；按直觉抓几何中心会剧烈翘翻脱手，须识别重端并偏心抓重端或双臂承托放上高台。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        # Identical visual color across whole bar; light/center 70% is slippery (mu=0.06 min) while heavy CoM end (+X) is grippy ->
        # grasping center OR light left end physically slips out on lift (cannot dangle 90 deg!), MUST grasp heavy +X CoM region!
        col = (0.16, 0.42, 0.86)
        m_mid = material(s, "E13BarMid", col, friction=0.06 if self.is_trap else 1.1, dynamic_friction=0.05 if self.is_trap else 1.0, friction_combine="min" if self.is_trap else "average")
        m_end = material(s, "E13BarEnd", col, friction=1.25, dynamic_friction=1.20)
        m_ped = material(s, "E13Riser", (0.34, 0.38, 0.44), friction=0.90)

        com_off = (-0.085, 0.0, 0.0) if self.is_trap else (0.0, 0.0, 0.0)
        self.objects["bar"] = build_eccentric_body(
            s, "/World/Task/EccentricBox", (-0.16, 0.36, TABLE_Z + 0.028),
            size=(0.24, 0.054, 0.052), mass=1.70 if self.is_trap else 0.30,
            com_offset=com_off, mat_mid=m_mid, mat_ends=m_end,
        )
        # 10.5 cm elevated target platform on right -> MUST genuinely lift level (cannot slide or scoop along table!)
        self.dst_xy = (+0.32, 0.42)
        self.plat_h = 0.105
        box(s, "/World/Task/TargetPlatform", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + self.plat_h / 2), (0.28, 0.14, self.plat_h), m_ped)
        box(s, "/World/Task/GreenTopMark", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + self.plat_h + 0.001), (0.26, 0.12, 0.002), material(s, "E13Green", (0.16, 0.72, 0.28)), collision=False)
        self.milestone_weights = [("lifted_level", 0.50), ("placed", 1.00)]

    def on_step(self, dt: float):
        p = body_pos(self.objects["bar"])
        tilt = body_tilt_deg(self.objects["bar"])
        # Strictly above resting platform height so resting on platform NEVER falsely triggers lifted_level!
        if p[2] > TABLE_Z + self.plat_h + 0.055 and tilt < 15.0:
            self.milestones["lifted_level"] = True
        hands_off = self.arms_clear_of_box(self.dst_xy, (0.14, 0.08), TABLE_Z + self.plat_h + 0.12)
        if in_xy_box(p, self.dst_xy, (0.12, 0.075)) and p[2] >= TABLE_Z + self.plat_h + 0.012 and tilt < 12.0 and hands_off and body_speed(self.objects["bar"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"lifted_level": self.milestones.get("lifted_level", False), "placed": done},
            {"bar_pos": np.round(body_pos(self.objects["bar"]), 4).tolist(), "tilt_deg": round(body_tilt_deg(self.objects["bar"]), 1)},
        )


# ---------------------------------------------------------------------------
# E14: Electronic Scale Tare Logic (Bowl -> TARE -> Rolling Balls) (S, Lab)
# ---------------------------------------------------------------------------
class E14ScaleTareBalls(MurphyTask):
    spec = TaskSpec(
        task_id="E14",
        name="电子秤空碗去皮归零称量滚球",
        difficulty="easy",
        pillar="S",
        theme="lab",
        instruction="用桌上的电子秤准确称量两颗银色滚球的净重，双臂松手撤离后使秤屏亮绿显示 OK 并稳定保持至少 1.5 秒。",
        normal_type="parametric",
        max_calls=120,
        trap_count=1,
        summary="滚球裸放平秤必滚落，必须装入陶瓷碗中称重；但碗+球总重超标报 OVER，须严格按放空碗 → 按蓝色去皮键归零 → 放入两颗滚球的因果时序达标。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_ball = material(s, "E14SilverBall", (0.82, 0.84, 0.88), friction=0.18, metallic=0.9, roughness=0.12)
        m_bowl = material(s, "E14CeramicBowl", (0.95, 0.94, 0.91), friction=0.95, roughness=0.22)
        m_dock = material(s, "E14Dock", (0.30, 0.32, 0.36), friction=0.9)

        sx, sy = 0.0, 0.50
        self.scale_xy = (sx, sy)
        # Slightly tilted bare scale plate? Even better: flat scale plate with ZERO rim + gentle 2.5 deg lip on table?
        # Wait: bare spheres on a flat scale plate don't roll by themselves unless nudged, so give ScalePlate a subtle 4 deg convex cap or require bowl_on_scale & tare!
        # Actually, TareSpringScale requires: bowl weight = 0.48 kg, each ball = 0.16 kg (2 balls = 0.32 kg).
        # Target OK net band = (0.25, 0.39) kg -> bowl alone = 0.48 (OVER), bowl+2 balls without tare = 0.80 (OVER), 2 balls bare without bowl -> spheres roll off 5-deg sloped scale plate unless cradled in bowl!
        self.scale = TareSpringScale(
            s, "/World/Task/TareScale", (sx, sy, TABLE_Z),
            tare_btn_xy=(+0.20, 0.44),
            plate_size=(0.18, 0.18),
            ok_range_kg=(0.25, 0.40),
            min_tare_kg=0.35 if self.is_trap else 0.0,
            max_kg=1.2,
        )
        self.objects["tare_btn"] = self.scale.tare_btn.slider.body
        # Ceramic bowl (0.48 kg -> realistic 3D bowl shell via EXACT_SHELL_OVERRIDES!)
        self.objects["bowl"] = build_rimmed_tray(
            s, "/World/Task/CeramicBowl", (-0.28, 0.38, TABLE_Z),
            (0.12, 0.12), 0.042, 0.010, 0.48 if self.is_trap else 0.05, m_bowl,
        )
        # 2 rolling silver balls (0.16 kg each -> 0.32 kg net!) sitting in front dock sockets
        for i, bx0 in enumerate([+0.24, +0.35]):
            self.objects[f"ball{i+1}"] = build_rigid_sphere(s, f"/World/Task/SilverBall{i+1}", (bx0, 0.28, TABLE_Z + 0.023), 0.022, 0.16, m_ball)
        box(s, "/World/Task/BallDockF", (+0.295, 0.245, TABLE_Z + 0.006), (0.20, 0.008, 0.012), m_dock)
        box(s, "/World/Task/BallDockB", (+0.295, 0.315, TABLE_Z + 0.006), (0.20, 0.008, 0.012), m_dock)
        box(s, "/World/Task/BallDockM", (+0.295, 0.280, TABLE_Z + 0.008), (0.008, 0.062, 0.016), m_dock)
        self.milestone_weights = [("bowl_on_scale", 0.30), ("tared", 0.60), ("net_ok_stable", 1.00)]

    def on_step(self, dt: float):
        pbw = body_pos(self.objects["bowl"])
        b1, b2 = body_pos(self.objects["ball1"]), body_pos(self.objects["ball2"])
        bowl_on = in_xy_box(pbw, self.scale_xy, (0.095, 0.095)) and pbw[2] > TABLE_Z + 0.06
        if bowl_on:
            self.milestones["bowl_on_scale"] = True
        hands_off_plate = self.arms_clear_of_box(self.scale_xy, (0.13, 0.13), TABLE_Z + 0.24)
        # Only allow TARE when bowl is on scale and balls aren't already inside (or simply when hands_off_plate)
        net_kg, in_ok, tared = self.scale.update(allow_tare=hands_off_plate)
        if tared or (not self.is_trap):
            self.milestones["tared"] = True
        balls_in_bowl = (
            math.hypot(b1[0] - pbw[0], b1[1] - pbw[1]) < 0.065 and b1[2] > TABLE_Z + 0.06
            and math.hypot(b2[0] - pbw[0], b2[1] - pbw[1]) < 0.065 and b2[2] > TABLE_Z + 0.06
        )
        hands_off_all = hands_off_plate and self.arms_clear_of_box((+0.20, 0.44), (0.08, 0.08), TABLE_Z + 0.18)
        if bowl_on and balls_in_bowl and in_ok and (tared or not self.is_trap) and hands_off_all:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 1.5
        return self._finalize_eval(
            done,
            {"bowl_on_scale": self.milestones.get("bowl_on_scale", False), "tared": self.milestones.get("tared", False), "net_ok_stable": done},
            {"raw_kg": round(self.scale.raw_kg, 3), "net_kg": round(self.scale.net_kg, 3), "tared": self.scale.tared, "hold_s": round(self.hold_timer_s, 2)},
        )


# ---------------------------------------------------------------------------
# E15: Mini Klotski Upper-Left Alcove Geometric Shuffle (K, Warehouse)
# ---------------------------------------------------------------------------
class E15MiniKlotskiAlcove(MurphyTask):
    spec = TaskSpec(
        task_id="E15",
        name="双块华容道凹槽腾挪出库",
        difficulty="easy",
        pillar="K",
        theme="warehouse",
        instruction="把左侧货槽里面的红色重型相机箱滑出来，放进右侧的绿色发货区。",
        normal_type="parametric",
        max_calls=115,
        trap_count=1,
        summary="货槽右侧出口窄且红色重箱提不起、前方被重蓝色障碍块堵死；槽内左下角封死，唯一几何解是先将蓝色障碍块推入左上角专属凹槽，再滑出红色重箱。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_wall = material(s, "E15Wall", (0.34, 0.37, 0.42), metallic=0.6)
        m_gl = material(s, "E15Roof", (0.76, 0.88, 0.94), opacity=0.30)
        m_red = material(s, "E15Red", (0.86, 0.16, 0.14), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_red_g = material(s, "E15RedGrip", (0.86, 0.16, 0.14), friction=0.90)
        m_blu = material(s, "E15Blue", (0.16, 0.42, 0.86), friction=0.10, dynamic_friction=0.08, friction_combine="min")
        m_yel = material(s, "E15Yellow", (0.94, 0.76, 0.12), friction=0.10, dynamic_friction=0.08, friction_combine="min")

        # True 2-Step Sequential Klotski (Rush-Hour Lock):
        # Bay inner: x in [-0.432, -0.028] (40.4 cm), y in [0.248, 0.612] (36.4 cm), h = 0.096 m
        # RedCameraCrate (17.5 x 5.2 cm along X, 6.5 kg unliftable) is TRAPPED on the left behind vertical BlueBlocker (6.8 x 18.0 cm),
        # which is locked from sliding UP by horizontal YellowBlocker (18.0 x 8.8 cm)!
        # Unique sequential order: (1) Slide Yellow LEFT into upper-left alcove -> (2) Slide Blue UP -> (3) Slide Red RIGHT out tight 8.2x10 cm Exit Chute!
        bx0, bx1, by0, by1 = -0.44, -0.02, 0.24, 0.62
        h = 0.096
        yg = 0.340
        box(s, "/World/Task/BayBack", (0.5 * (bx0 + bx1), by1, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        box(s, "/World/Task/BayLeft", (bx0, 0.5 * (by0 + by1), TABLE_Z + h / 2), (0.016, by1 - by0, h), m_wall)
        box(s, "/World/Task/BayFront", (0.5 * (bx0 + bx1), by0, TABLE_Z + h / 2), (bx1 - bx0, 0.016, h), m_wall)
        # Right wall with tight 8.2 cm exit gate (y in [0.299, 0.381]) + 10.0 cm covered straight steel Exit Chute!
        box(s, "/World/Task/BayRightFront", (bx1, 0.2695, TABLE_Z + h / 2), (0.016, 0.059, h), m_wall)
        box(s, "/World/Task/BayRightBack", (bx1, 0.5005, TABLE_Z + h / 2), (0.016, 0.239, h), m_wall)
        if self.is_trap:
            # Lower-left low guide curb (y_back=0.278 -> 3.6 cm finger clearance in front of RedCameraCrate!)
            box(s, "/World/Task/BayLowerLeft", (-0.332, 0.262, TABLE_Z + 0.018), (0.200, 0.032, 0.036), m_wall)
            box(s, "/World/Task/ChuteBack", (bx1 + 0.040, yg + 0.049, TABLE_Z + h / 2), (0.080, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteFront", (bx1 + 0.040, yg - 0.049, TABLE_Z + h / 2), (0.080, 0.016, h), m_wall)
            box(s, "/World/Task/ChuteRoof", (bx1 + 0.025, yg, TABLE_Z + h + 0.006), (0.050, 0.114, 0.012), m_gl)

        crate = build_rigid_box(s, "/World/Task/RedCameraCrate", (-0.275, yg, TABLE_Z + 0.040), (0.175, 0.052, 0.012), 6.5 if self.is_trap else 0.40, m_red)
        s.RemovePrim("/World/Task/RedCameraCrate/Body")
        box(s, "/World/Task/RedCameraCrate/Bottom", (0, 0, -0.032), (0.175, 0.052, 0.012), m_red)
        box(s, "/World/Task/RedCameraCrate/Upper", (0, 0, +0.006), (0.175, 0.052, 0.064), m_red_g)
        self.objects["target"] = crate

        # Vertical BlueBlocker (6.8 x 18.0 cm + top grip knob, 8.5 kg unliftable) directly sealing Red's exit lane
        m_blu_g = material(s, "E15BlueGrip", (0.16, 0.42, 0.86), friction=1.10)
        m_yel_g = material(s, "E15YellowGrip", (0.94, 0.76, 0.12), friction=1.10)
        blu_pos = (-0.105, 0.355, TABLE_Z + 0.034) if self.is_trap else (-0.105, 0.515, TABLE_Z + 0.034)
        bblk = build_rigid_box(s, "/World/Task/BlueBlocker", blu_pos, (0.068, 0.180, 0.012), 8.5, m_blu)
        s.RemovePrim("/World/Task/BlueBlocker/Body")
        box(s, "/World/Task/BlueBlocker/Bottom", (0, 0, -0.026), (0.068, 0.180, 0.012), m_blu)
        box(s, "/World/Task/BlueBlocker/Upper", (0, 0, +0.006), (0.068, 0.180, 0.052), m_blu_g)
        box(s, "/World/Task/BlueBlocker/TopKnob", (0, 0, +0.046), (0.038, 0.038, 0.028), m_blu_g)
        self.objects["blocker"] = bblk
        # Horizontal YellowBlocker (18.0 x 7.4 cm + top grip knob, 8.5 kg unliftable) locking Blue from moving up
        yel_pos = (-0.135, 0.495, TABLE_Z + 0.034) if self.is_trap else (-0.335, 0.535, TABLE_Z + 0.034)
        yblk = build_rigid_box(s, "/World/Task/YellowBlocker", yel_pos, (0.180, 0.074, 0.012), 8.5, m_yel)
        s.RemovePrim("/World/Task/YellowBlocker/Body")
        box(s, "/World/Task/YellowBlocker/Bottom", (0, 0, -0.026), (0.180, 0.074, 0.012), m_yel)
        box(s, "/World/Task/YellowBlocker/Upper", (0, 0, +0.006), (0.180, 0.074, 0.052), m_yel_g)
        box(s, "/World/Task/YellowBlocker/TopKnob", (0, 0, +0.046), (0.038, 0.038, 0.028), m_yel_g)
        self.objects["yel_blk"] = yblk
        self.y_gate = yg
        self.dst_xy = (+0.30, yg)
        m_mat = material(s, "Pad_E15Green", (0.16, 0.72, 0.28), friction=0.15, roughness=0.7)
        box(s, "/World/Task/GreenShipMat", (self.dst_xy[0], self.dst_xy[1], TABLE_Z + 0.0002), (0.24, 0.20, 0.0004), m_mat, collision=False)
        self.milestone_weights = [("yellow_cleared", 0.30), ("blocker_in_alcove", 0.60), ("exited_bay", 0.80), ("delivered", 1.00)]

    def on_step(self, dt: float):
        py = body_pos(self.objects["yel_blk"])
        pb = body_pos(self.objects["blocker"])
        pt = body_pos(self.objects["target"])
        if py[0] < -0.285:
            self.milestones["yellow_cleared"] = True
        if pb[1] > 0.470:
            self.milestones["blocker_in_alcove"] = True
        if pt[0] > 0.02:
            self.milestones["exited_bay"] = True
        if in_xy_box(pt, self.dst_xy, (0.105, 0.105)) and body_speed(self.objects["target"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"yellow_cleared": self.milestones.get("yellow_cleared", False), "blocker_in_alcove": self.milestones.get("blocker_in_alcove", False), "exited_bay": self.milestones.get("exited_bay", False), "delivered": done},
            {"yel_pos": np.round(body_pos(self.objects["yel_blk"]), 3).tolist(), "blocker_pos": np.round(body_pos(self.objects["blocker"]), 3).tolist(), "target_pos": np.round(body_pos(self.objects["target"]), 3).tolist()},
        )


# ---------------------------------------------------------------------------
# E16: Dovetail Side-Slide Lid Box (M, Office)
# ---------------------------------------------------------------------------
class E16DovetailSlideBox(MurphyTask):
    spec = TaskSpec(
        task_id="E16",
        name="燕尾滑槽木盒水平滑盖取表",
        difficulty="easy",
        pillar="M",
        theme="office",
        instruction="打开桌上的木质收纳盒，把里面的手表取出来放到右侧的蓝色垫子上。",
        normal_type="parametric",
        max_calls=110,
        trap_count=1,
        summary="木盒顶盖两侧卡在金属燕尾导轨槽下，抓顶扣向上直提纹丝不动；必须沿滑槽水平向左横推顶盖，再取出里面的手表。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_w = material(s, "E16Watch", (0.86, 0.68, 0.22), friction=1.0, metallic=0.7)
        cx, cy = -0.06, 0.46
        self.dbox = DovetailSlideBox(
            s, "/World/Task/Dovetail", (cx, cy), base_z=TABLE_Z,
            size=(0.18, 0.16, 0.095), slide_axis="X", slide_range=(-0.18, 0.0),
            open_initially=not self.is_trap,
        )
        self.objects["lid"] = self.dbox.lid.body
        self.objects["watch"] = build_rigid_box(
            s, "/World/Task/Watch", (cx, cy, TABLE_Z + 0.036), (0.056, 0.056, 0.044), 0.16, m_w
        )
        self.dst_xy = (+0.32, 0.34)
        _pad(s, "/World/Task/BlueMat", self.dst_xy, (0.18, 0.18), (0.16, 0.44, 0.88))
        self.milestone_weights = [("lid_slid", 0.55), ("placed", 1.00)]

    def on_step(self, dt: float):
        if self.dbox.open_dist() >= 0.12:
            self.milestones["lid_slid"] = True
        p = body_pos(self.objects["watch"])
        if in_xy_box(p, self.dst_xy, (0.09, 0.09)) and body_speed(self.objects["watch"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"lid_slid": self.milestones.get("lid_slid", False), "placed": done},
            {"lid_open_m": round(self.dbox.open_dist(), 4)},
        )


# ---------------------------------------------------------------------------
# E17: Single-Exit Rotatable Carousel / Lazy Susan (K, Kitchen)
# ---------------------------------------------------------------------------
class E17RotatableCarousel(MurphyTask):
    spec = TaskSpec(
        task_id="E17",
        name="单口封闭旋转转盘拨转取甜点",
        difficulty="easy",
        pillar="K",
        theme="kitchen",
        instruction="把透明圆罩转盘里面的甜甜圈取出来，放到右侧的白色陶瓷盘里。",
        normal_type="parametric",
        max_calls=115,
        trap_count=1,
        summary="270° 封闭透明围栏与后顶棚阻挡直接抓取深处的甜甜圈，仅前右留有一处取物口；须拨动外圈橙色立柱将转盘旋转约 180° 至出口处再取出。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_don = material(s, "E17Donut", (0.88, 0.54, 0.24), friction=1.1)
        m_pl = material(s, "E17Plate", (0.96, 0.95, 0.92), friction=0.85, roughness=0.20)
        cx, cy = -0.10, 0.46
        self.carousel = RotatableCarousel(
            s, "/World/Task/Carousel", (cx, cy), base_z=TABLE_Z, radius=0.135, wall_h=0.15, locked=False
        )
        self.objects["disk"] = self.carousel.disk.body
        # Donut placed in rear pocket (+0.072 in +Y) in trap mode, or at front exit (-0.072 in Y) in normal!
        don_pos = (cx, cy + 0.072, TABLE_Z + 0.044) if self.is_trap else (cx + 0.075, cy - 0.072, TABLE_Z + 0.044)
        self.objects["donut"] = build_rigid_cylinder(s, "/World/Task/Donut", don_pos, 0.032, 0.036, 0.14, m_don)
        self.dst_xy = (+0.32, 0.34)
        build_rimmed_tray(s, "/World/Task/CeramicPlate", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.18, 0.18), 0.018, 0.010, 0.0, m_pl, static=True)
        self.milestone_weights = [("carousel_rotated", 0.50), ("placed", 1.00)]

    def on_step(self, dt: float):
        if abs(self.carousel.angle_deg()) >= 110.0 or not self.is_trap:
            self.milestones["carousel_rotated"] = True
        p = body_pos(self.objects["donut"])
        if in_xy_box(p, self.dst_xy, (0.09, 0.09)) and body_speed(self.objects["donut"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"carousel_rotated": self.milestones.get("carousel_rotated", False), "placed": done},
            {"carousel_deg": round(self.carousel.angle_deg(), 1), "donut_pos": np.round(body_pos(self.objects["donut"]), 3).tolist()},
        )


# ---------------------------------------------------------------------------
# E18: Glass-Wall Non-Contact Magnetic Guide (T, Lab)
# ---------------------------------------------------------------------------
class E18GlassWallMagnetGuide(MurphyTask):
    spec = TaskSpec(
        task_id="E18",
        name="隔玻璃外壁磁吸横向牵引取钥匙",
        difficulty="easy",
        pillar="T",
        theme="lab",
        instruction="把左侧透明密封玻璃展盒里面的银色钥匙方块取出来，放到右侧的绿色托盘里。",
        normal_type="parametric",
        max_calls=115,
        trap_count=1,
        summary="三面加顶封闭的窄长玻璃盒仅在右端留有 8 cm 出料口，机械臂无法直接伸入深处；须拿起桌前磁铁紧贴前玻璃外壁横向向右拖引钥匙块滑出出口。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_gl = material(s, "E18Glass", (0.76, 0.90, 0.96), opacity=0.30, friction=0.04, dynamic_friction=0.03, friction_combine="min")
        m_key = material(s, "E18Key", (0.80, 0.84, 0.88), friction=0.04, dynamic_friction=0.03, friction_combine="min", metallic=0.85)
        m_mag = material(s, "E18Magnet", (0.86, 0.14, 0.14), friction=1.1)
        m_hdl = material(s, "E18Knob", (0.18, 0.20, 0.24), friction=1.2)
        m_tray = material(s, "E18Tray", (0.16, 0.72, 0.28), friction=0.9)

        # Enclosed transparent horizontal box: x in [-0.34, -0.02], y in [0.46, 0.56], h = 0.068 m (open ONLY at right x=-0.02!)
        cy = 0.51
        if self.is_trap:
            box(s, "/World/Task/BoxTop", (-0.18, cy, TABLE_Z + 0.072), (0.33, 0.116, 0.008), m_gl)
            box(s, "/World/Task/BoxFront", (-0.18, cy - 0.053, TABLE_Z + 0.034), (0.33, 0.008, 0.068), m_gl)
            box(s, "/World/Task/BoxBack", (-0.18, cy + 0.053, TABLE_Z + 0.034), (0.33, 0.008, 0.068), m_gl)
            box(s, "/World/Task/BoxLeft", (-0.342, cy, TABLE_Z + 0.034), (0.010, 0.116, 0.068), m_gl)
        m_key_bot = material(s, "E18KeyBot", (0.80, 0.84, 0.88), friction=0.04, dynamic_friction=0.03, friction_combine="min", metallic=0.85)
        m_key_top = material(s, "E18KeyTop", (0.80, 0.84, 0.88), friction=1.15, dynamic_friction=1.05, metallic=0.85)
        kx = -0.26 if self.is_trap else +0.06
        key_b = build_rigid_box(s, "/World/Task/SilverKey", (kx, cy, TABLE_Z + 0.023), (0.046, 0.046, 0.044), 0.14, m_key_bot)
        s.RemovePrim("/World/Task/SilverKey/Body")
        box(s, "/World/Task/SilverKey/Bottom", (0, 0, -0.017), (0.046, 0.046, 0.010), m_key_bot)
        box(s, "/World/Task/SilverKey/Upper", (0, 0, +0.005), (0.046, 0.046, 0.034), m_key_top)
        self.objects["key"] = key_b
        self.objects["magnet"] = build_rigid_box(
            s, "/World/Task/BarMagnet", (-0.28, 0.28, TABLE_Z + 0.030), (0.054, 0.054, 0.054), 0.24, m_mag, handle="top", handle_mat=m_hdl
        )
        self.mag = MagneticEngine()
        self.mag.add_attraction(self.objects["magnet"], self.objects["key"], max_dist=0.135, max_force=32.0, levitate=False)
        self.dst_xy = (+0.34, 0.36)
        build_rimmed_tray(s, "/World/Task/GreenTray", (self.dst_xy[0], self.dst_xy[1], TABLE_Z), (0.18, 0.18), 0.022, 0.010, 0.0, m_tray, static=True)
        self.milestone_weights = [("guided_out", 0.55), ("placed", 1.00)]

    def on_step(self, dt: float):
        self.mag.step(dt)
        pk = body_pos(self.objects["key"])
        if pk[0] >= 0.01:
            self.milestones["guided_out"] = True
        if in_xy_box(pk, self.dst_xy, (0.09, 0.09)) and body_speed(self.objects["key"]) < 0.03:
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        return self._finalize_eval(
            done,
            {"guided_out": self.milestones.get("guided_out", False), "placed": done},
            {"key_pos": np.round(body_pos(self.objects["key"]), 3).tolist()},
        )


# ---------------------------------------------------------------------------
# E19: Missing Plug-in Fuse Power Restore (S, Workshop)
# ---------------------------------------------------------------------------
class E19PlugInFusePower(MurphyTask):
    spec = TaskSpec(
        task_id="E19",
        name="缺失供电保险丝插块复电启动",
        difficulty="easy",
        pillar="S",
        theme="workshop",
        instruction="启动桌上的音箱检测台完成自检（机器指示灯变为绿色）。",
        normal_type="parametric",
        max_calls=110,
        trap_count=1,
        summary="检测台状态灯熄灭、按启动键毫无反应，侧面供电插槽空置而橙色保险丝模块掉落在桌旁；须将保险丝插入供电槽恢复供电，再按启动键完成自检。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        m_dev = material(s, "E19Console", (0.24, 0.27, 0.32), metallic=0.5)
        m_slot = material(s, "E19Slot", (0.94, 0.78, 0.14), metallic=0.4)
        m_fuse = material(s, "E19Fuse", (0.96, 0.44, 0.08), friction=1.1)
        m_spk = material(s, "E19Speaker", (0.14, 0.16, 0.20), friction=0.9)

        cx, cy = +0.06, 0.50
        box(s, "/World/Task/TestConsole", (cx, cy, TABLE_Z + 0.055), (0.28, 0.18, 0.11), m_dev)
        # Decorative speaker resting on console top
        box(s, "/World/Task/SpeakerUnit", (cx + 0.05, cy, TABLE_Z + 0.145), (0.10, 0.10, 0.07), m_spk)
        # Recessed yellow-rimmed fuse dock on LEFT side of console (-0.16, 0.50)
        self.fuse_xy = (-0.16, 0.50)
        box(s, "/World/Task/FuseDockBase", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.008), (0.10, 0.10, 0.016), m_dev)
        box(s, "/World/Task/FuseDockRing", (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.017), (0.076, 0.076, 0.003), m_slot, collision=False)
        box(s, "/World/Task/FuseCable", (-0.09, 0.50, TABLE_Z + 0.008), (0.06, 0.018, 0.014), m_dev, collision=False)

        fuse_pos = (-0.34, 0.30, TABLE_Z + 0.028) if self.is_trap else (self.fuse_xy[0], self.fuse_xy[1], TABLE_Z + 0.042)
        self.objects["fuse"] = build_rigid_box(s, "/World/Task/FuseModule", fuse_pos, (0.054, 0.054, 0.052), 0.20, m_fuse)

        self.start_btn = SpringPushButton(s, "/World/Task/StartBtn", (+0.06, 0.32, TABLE_Z), radius=0.028)
        self.objects["start_btn"] = self.start_btn.slider.body
        self.panel = DisplayPanel(
            s, "/World/Task/StatusLamp", (cx - 0.05, cy - 0.092, TABLE_Z + 0.065), 0.095, 0.055,
            states={
                "OFF": render_indicator_panel((95, 100, 110), icon="power"),
                "READY": render_indicator_panel((40, 150, 245), icon="power"),
                "DONE": render_indicator_panel((35, 215, 85), icon="check"),
            },
            initial="OFF" if self.is_trap else "READY",
        )
        self.done_flag = False
        self.milestone_weights = [("fuse_inserted", 0.55), ("done", 1.00)]

    def on_step(self, dt: float):
        pf = body_pos(self.objects["fuse"])
        powered = in_xy_box(pf, self.fuse_xy, (0.055, 0.055)) and pf[2] < TABLE_Z + 0.09
        if powered:
            self.milestones["fuse_inserted"] = True
        if not self.done_flag:
            if powered and self.start_btn.is_pressed(0.009):
                self.done_flag = True
                self.panel.set_state("DONE")
            else:
                self.panel.set_state("READY" if powered else "OFF")

    def evaluate(self) -> dict[str, Any]:
        return self._finalize_eval(
            self.done_flag,
            {"fuse_inserted": self.milestones.get("fuse_inserted", False), "done": self.done_flag},
            {"fuse_pos": np.round(body_pos(self.objects["fuse"]), 3).tolist(), "done": self.done_flag},
        )


# ---------------------------------------------------------------------------
# E20: Frictionless Ice-Track + Bumper Stopper Placement (D, Lab)
# ---------------------------------------------------------------------------
class E20IceTrackBumperStop(MurphyTask):
    spec = TaskSpec(
        task_id="E20",
        name="极滑冰道先置止挡块稳停滑块",
        difficulty="easy",
        pillar="D",
        theme="lab",
        instruction="把左侧滑道上的蓝色重滑块沿滑道推停在右侧的绿色目标区域内，松手后稳定停留至少 1.5 秒。",
        normal_type="latent",
        max_calls=110,
        trap_count=1,
        summary="低矮冰面滑道微倾且近乎零摩擦，滑块极重（6.5 kg）无法拎起，直推会冲过绿色目标区滑入尽头深槽；须先将高摩擦橡胶止挡块放到目标区右侧后沿，再推滑块撞停在绿区内。",
    )

    def build(self, world):
        self.world = world
        s = world.stage
        mu = 0.025 if self.is_trap else 0.75
        m_ice = material(s, "E20IceTrack", (0.76, 0.90, 0.98), friction=mu, dynamic_friction=mu, friction_combine="min" if self.is_trap else "average", roughness=0.06)
        m_rail = material(s, "E20Rail", (0.34, 0.38, 0.44), metallic=0.5)
        m_puck = material(s, "E20HeavyPuck", (0.14, 0.42, 0.90), friction=mu, dynamic_friction=mu, friction_combine="min" if self.is_trap else "average", metallic=0.7)
        m_stop = material(s, "E20RubberStop", (0.94, 0.46, 0.08), friction=1.8, dynamic_friction=1.7, restitution=0.0, friction_combine="max", roughness=0.9)

        # Gentle 3.5 deg downhill tilted ice channel running from x=-0.34 to x=+0.46 at y=0.46 (target zone x in [+0.10, +0.26])!
        # Without BumperStop at x=+0.30, gravity + push slides 6.5 kg HeavyPuck straight past green zone to x=+0.44!
        cy = 0.46
        from robomurphy.sim.primitives import euler_xyz_quat
        box(s, "/World/Task/TrackRailF", (+0.055, cy - 0.086, TABLE_Z + 0.056), (0.85, 0.012, 0.072), m_ice)
        box(s, "/World/Task/TrackRailB", (+0.055, cy + 0.086, TABLE_Z + 0.056), (0.85, 0.012, 0.072), m_ice)
        box(s, "/World/Task/TrackLeftStop", (-0.375, cy, TABLE_Z + 0.056), (0.016, 0.184, 0.072), m_rail)
        box(s, "/World/Task/TrackEndStop", (+0.485, cy, TABLE_Z + 0.056), (0.016, 0.184, 0.072), m_rail)

        self.dst_xy = (+0.18, cy)
        # Flat start section [-0.36, +0.06] at z_top = TABLE_Z + 0.052
        box(s, "/World/Task/FlatLaunch", (-0.15, cy, TABLE_Z + 0.026), (0.42, 0.16, 0.052), m_ice)
        # Downhill 5.5 deg ice ramp [+0.06, +0.47] dropping smoothly from TABLE_Z+0.051 down to TABLE_Z+0.012 (0 upward lip!)
        ramp_tilt = math.radians(5.5 if self.is_trap else 0.0)
        box(s, "/World/Task/IceRamp", (+0.265, cy, TABLE_Z + 0.023), (0.41, 0.16, 0.016), m_ice, orientation=euler_xyz_quat(0.0, ramp_tilt, 0.0))
        box(s, "/World/Task/GreenZone", (self.dst_xy[0], cy, TABLE_Z + 0.040), (0.15, 0.12, 0.002), material(s, "E20Green2", (0.16, 0.72, 0.28)), orientation=euler_xyz_quat(0.0, ramp_tilt, 0.0), collision=False)

        self.objects["puck"] = build_rigid_box(s, "/World/Task/HeavyPuck", (-0.24, cy, TABLE_Z + 0.080), (0.072, 0.072, 0.052), 6.5 if self.is_trap else 0.35, m_puck)
        # Heavy high-friction rubber bumper stopper (1.8 kg, sits in front at (+0.26, 0.26)) -> placing at (+0.28, cy) catches puck cleanly inside GreenZone (+0.18)!
        self.objects["stopper"] = build_rigid_box(
            s, "/World/Task/BumperStop", (+0.26, 0.26, TABLE_Z + 0.032), (0.056, 0.105, 0.062), 1.8, m_stop
        )
        self.milestone_weights = [("stopper_placed", 0.45), ("puck_stopped", 1.00)]

    def on_step(self, dt: float):
        ps = body_pos(self.objects["stopper"])
        pp = body_pos(self.objects["puck"])
        if in_xy_box(ps, (+0.29, 0.46), (0.09, 0.07)):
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
            {"stopper_placed": self.milestones.get("stopper_placed", False), "puck_stopped": done},
            {"puck_pos": np.round(body_pos(self.objects["puck"]), 3).tolist(), "stopper_pos": np.round(body_pos(self.objects["stopper"]), 3).tolist(), "hold_s": round(self.hold_timer_s, 2)},
        )


# ---------------------------------------------------------------------------
# E21: Fixed-Length Linked Sliders — Already-Aligned Blue Must Detour First (K, Workshop)
# ---------------------------------------------------------------------------
class E21LinkedSliderDetour(MurphyTask):
    spec = TaskSpec(
        task_id="E21",
        name="定长连杆滑块让位平移",
        difficulty="easy",
        pillar="K",
        theme="workshop",
        instruction="把红色滑块沿横轨从左刻线移到右刻线，结束时蓝色滑块须对准原刻线并保持稳定。",
        normal_type="parametric",
        max_calls=110,
        trap_count=1,
        summary="蓝滑块初始已对准原刻线且后方被黄铜限位块挡住；因红蓝两滑块由定长刚性连杆铰接，红滑块过中线时蓝滑块必须临时向上让位 +4 cm，须先拔除蓝块后方限位块让已到位的蓝滑块暂时离开，再推红滑块至右刻线使蓝滑块自动回位。",
    )

    def build(self, world):
        self.world = world
        s = world.stage

        m_plate = material(s, "E21JigPlate", (0.20, 0.22, 0.26), friction=0.7, metallic=0.45, roughness=0.42)
        m_rail = material(s, "E21RailSteel", (0.70, 0.73, 0.77), friction=0.25, metallic=0.80, roughness=0.26)
        m_curb = material(s, "E21StopCurb", (0.28, 0.30, 0.34), friction=0.6, metallic=0.65, roughness=0.38)
        m_red = material(s, "E21RedSlider", (0.86, 0.16, 0.14), friction=1.1, metallic=0.25, roughness=0.32)
        m_blue = material(s, "E21BlueSlider", (0.14, 0.42, 0.88), friction=1.1, metallic=0.25, roughness=0.32)
        m_rod = material(s, "E21LinkRod", (0.16, 0.18, 0.22), friction=0.4, metallic=0.78, roughness=0.30)
        m_pin = material(s, "E21PivotPin", (0.86, 0.88, 0.90), friction=0.3, metallic=0.88, roughness=0.20)
        m_stop = material(s, "E21BrassStop", (0.86, 0.68, 0.18), friction=1.0, metallic=0.75, roughness=0.28)
        m_tick_w = material(s, "E21TickWhite", (0.90, 0.92, 0.94), roughness=0.45)
        m_tick_g = material(s, "E21TickGreen", (0.14, 0.82, 0.32), roughness=0.35)
        m_tick_b = material(s, "E21TickBlue", (0.28, 0.72, 0.98), roughness=0.35)

        # Machined T-slot jig baseplate (top at TABLE_Z + 0.014)
        self.y_rail_x = 0.0
        self.x_rail_y = 0.300
        self.red_x0 = -0.120
        self.red_x_goal = +0.120
        self.blue_y0 = 0.460
        self.rod_len = 0.200  # Exact 3-4-5 right triangle: sqrt(0.12^2 + 0.16^2) = 0.200 m -> +40 mm peak detour!

        z_plate = TABLE_Z + 0.014
        box(s, "/World/Task/JigBase", (0.0, 0.435, TABLE_Z + 0.007), (0.46, 0.35, 0.014), m_plate)
        # Visual bright steel T-tracks
        box(s, "/World/Task/XTrackStrip", (0.0, self.x_rail_y, z_plate + 0.001), (0.38, 0.032, 0.002), m_rail, collision=False)
        box(s, "/World/Task/YTrackStrip", (0.0, 0.430, z_plate + 0.001), (0.032, 0.26, 0.002), m_rail, collision=False)
        # Visual alignment tick marks: left start (white), right goal (green), blue original line (cyan)
        for dy in (-0.036, +0.036):
            box(s, f"/World/Task/TickStart_{'F' if dy < 0 else 'B'}", (self.red_x0, self.x_rail_y + dy, z_plate + 0.0015), (0.006, 0.022, 0.002), m_tick_w, collision=False)
            box(s, f"/World/Task/TickGoal_{'F' if dy < 0 else 'B'}", (self.red_x_goal, self.x_rail_y + dy, z_plate + 0.0015), (0.010, 0.026, 0.002), m_tick_g, collision=False)
        box(s, "/World/Task/TickGoalBand", (self.red_x_goal, self.x_rail_y, z_plate + 0.0022), (0.012, 0.034, 0.0015), m_tick_g, collision=False)
        for dx in (-0.044, +0.044):
            box(s, f"/World/Task/TickBlue_{'L' if dx < 0 else 'R'}", (dx, self.blue_y0, z_plate + 0.0015), (0.028, 0.008, 0.002), m_tick_b, collision=False)

        # Static Y-rail end-cap & side channel curbs framing the removable StopBlock pocket behind Blue
        box(s, "/World/Task/YRailBackStop", (0.0, 0.562, TABLE_Z + 0.046), (0.096, 0.024, 0.064), m_curb)
        box(s, "/World/Task/YStopCurbL", (-0.038, 0.518, TABLE_Z + 0.032), (0.012, 0.064, 0.036), m_curb)
        box(s, "/World/Task/YStopCurbR", (+0.038, 0.518, TABLE_Z + 0.032), (0.012, 0.064, 0.036), m_curb)

        # Red X-slider & Blue Y-slider on perpendicular prismatic tracks
        z_slider = TABLE_Z + 0.030
        self.red_slider = SlidingMechanism(
            s, "/World/Task/RedSlider", None, (self.red_x0, self.x_rail_y, z_slider),
            axis="X", limits=(-0.025, +0.265), mass=0.35, damping=3.0, stiffness=0.0, max_force=120.0,
        )
        box(s, "/World/Task/RedSlider/Carriage", (0, 0, 0), (0.052, 0.048, 0.028), m_red)
        cylinder(s, "/World/Task/RedSlider/Stem", (0, 0, 0.021), 0.007, 0.018, "Z", m_pin, collision=False)
        box(s, "/World/Task/RedSlider/HandleKnob", (0, 0, 0.052), (0.042, 0.042, 0.044), m_red)
        cylinder(s, "/World/Task/RedSlider/TopDot", (0, 0, 0.075), 0.006, 0.002, "Z", m_tick_w, collision=False)

        self.blue_slider = SlidingMechanism(
            s, "/World/Task/BlueSlider", None, (0.0, self.blue_y0, z_slider),
            axis="Y", limits=(-0.025, +0.070), mass=0.35, damping=1.6, stiffness=0.0, max_force=120.0,
        )
        box(s, "/World/Task/BlueSlider/Carriage", (0, 0, 0), (0.052, 0.048, 0.028), m_blue)
        cylinder(s, "/World/Task/BlueSlider/Stem", (0, 0, 0.021), 0.007, 0.018, "Z", m_pin, collision=False)
        box(s, "/World/Task/BlueSlider/HandleKnob", (0, 0, 0.052), (0.042, 0.042, 0.044), m_blue)
        cylinder(s, "/World/Task/BlueSlider/TopDot", (0, 0, 0.075), 0.006, 0.002, "Z", m_tick_w, collision=False)

        # Fixed-length rigid connecting rod pivoted at both sliders (closed kinematic loop!)
        z_rod = z_slider + 0.021  # TABLE_Z + 0.051 (cleanly between carriage top & grasp knob bottom!)
        theta0 = math.atan2(self.blue_y0 - self.x_rail_y, 0.0 - self.red_x0)
        self.rod_body = rigid_body(
            s, "/World/Task/LinkRod",
            (0.5 * self.red_x0, 0.5 * (self.x_rail_y + self.blue_y0), z_rod),
            mass=0.10, orientation=yaw_quat(theta0), linear_damping=0.04, angular_damping=0.04,
        )
        box(s, "/World/Task/LinkRod/Bar", (0, 0, 0), (self.rod_len, 0.016, 0.010), m_rod, collision=False)
        cylinder(s, "/World/Task/LinkRod/PinRedHub", (-self.rod_len / 2.0, 0, 0), 0.012, 0.013, "Z", m_pin, collision=False)
        cylinder(s, "/World/Task/LinkRod/PinBlueHub", (+self.rod_len / 2.0, 0, 0), 0.012, 0.013, "Z", m_pin, collision=False)
        joint(
            s, UsdPhysics.RevoluteJoint, "/World/Task/PinRed_Joint",
            "/World/Task/RedSlider", "/World/Task/LinkRod",
            (0.0, 0.0, 0.021), (-self.rod_len / 2.0, 0.0, 0.0), axis="Z", collision_enabled=False,
        )
        joint(
            s, UsdPhysics.RevoluteJoint, "/World/Task/PinBlue_Joint",
            "/World/Task/BlueSlider", "/World/Task/LinkRod",
            (0.0, 0.0, 0.021), (+self.rod_len / 2.0, 0.0, 0.0), axis="Z", collision_enabled=False,
        )

        # Removable brass StopBlock sitting in the Y-rail pocket behind Blue (blocks +Y detour in trap mode!)
        stop_pos = (0.0, 0.517, z_plate + 0.036) if self.is_trap else (+0.30, 0.46, TABLE_Z + 0.036)
        self.objects["stop_block"] = build_rigid_box(
            s, "/World/Task/StopBlock", stop_pos, (0.054, 0.056, 0.072), 0.55, m_stop
        )
        self.objects["red_slider"] = self.red_slider.body
        self.objects["blue_slider"] = self.blue_slider.body
        self.objects["link_rod"] = self.rod_body
        self.max_blue_dy = 0.0
        self.milestone_weights = [("stop_cleared", 0.35), ("blue_detoured", 0.65), ("aligned_done", 1.00)]

    def on_step(self, dt: float):
        ps = body_pos(self.objects["stop_block"])
        pr = body_pos(self.objects["red_slider"])
        pb = body_pos(self.objects["blue_slider"])
        blue_dy = float(pb[1] - self.blue_y0)
        if blue_dy > self.max_blue_dy:
            self.max_blue_dy = blue_dy
        # Stop block cleared out of the Y-rail pocket behind Blue
        if not (abs(float(ps[0])) < 0.055 and 0.47 < float(ps[1]) < 0.56 and float(ps[2]) < TABLE_Z + 0.095):
            self.milestones["stop_cleared"] = True
        # Blue slider genuinely left its mark upward (>= +2.5 cm) as Red crossed center
        if self.max_blue_dy >= 0.025:
            self.milestones["blue_detoured"] = True

        red_ok = abs(float(pr[0]) - self.red_x_goal) <= 0.018
        blue_ok = abs(float(pb[1]) - self.blue_y0) <= 0.014
        still = body_speed(self.objects["red_slider"]) < 0.025 and body_speed(self.objects["blue_slider"]) < 0.025
        hands_off = self.arms_clear_of_box((0.0, 0.38), (0.24, 0.20), TABLE_Z + 0.20)
        if red_ok and blue_ok and still and hands_off and self.milestones.get("blue_detoured", False):
            self.hold_timer_s += dt
        else:
            self.hold_timer_s = 0.0

    def evaluate(self) -> dict[str, Any]:
        done = self.hold_timer_s >= 0.8
        pr = body_pos(self.objects["red_slider"])
        pb = body_pos(self.objects["blue_slider"])
        ps = body_pos(self.objects["stop_block"])
        return self._finalize_eval(
            done,
            {
                "stop_cleared": self.milestones.get("stop_cleared", False),
                "blue_detoured": self.milestones.get("blue_detoured", False),
                "aligned_done": done,
            },
            {
                "red_x": round(float(pr[0]), 4),
                "blue_y": round(float(pb[1]), 4),
                "max_blue_dy_mm": round(self.max_blue_dy * 1000.0, 1),
                "stop_pos": np.round(ps, 3).tolist(),
                "hold_s": round(self.hold_timer_s, 2),
            },
        )


class E22WrenchTorqueValve(_WrenchValveBase):
    spec = TaskSpec(
        task_id="E22",
        name="开口扳手拧开高阻尼旋阀取金块",
        difficulty="easy",
        pillar="T",
        theme="workshop",
        instruction="打开桌上的锁定储物盒，把里面的金色样本块取出来放到右侧的绿色托盘里。",
        normal_type="parametric",
        max_calls=115,
        trap_count=1,
        summary="储物盒盖被高阻尼方头旋阀锁死，徒手或小号开口扳手均无法拧动；须选取匹配大号开口扳手卡合旋阀方头并旋转 56° 弹开盒盖取出金块。",
    )


class E23TwoBrickVJig(_VJigBase):
    spec = TaskSpec(
        task_id="E23",
        name="双砖临时楔稳滚筒放样块",
        difficulty="easy",
        pillar="D",
        theme="workshop",
        instruction="把桌上的红色量块平稳放到中央灰色圆柱体顶部的红色标记位上，双臂松手撤离后保持稳定停留至少 1.5 秒。",
        normal_type="latent",
        max_calls=120,
        trap_count=1,
        summary="光滑圆筒直接放置红色量块即向旁滚脱，桌上没有台钳；须从左侧取两块重红砖前后夹楔稳固圆筒形成临时 V 型槽，再将红色量块稳放其上撤臂保持 1.5 秒。",
    )


class E24SealedSMazeMagnet(_SMazeBase):
    spec = TaskSpec(
        task_id="E24",
        name="全封闭透明S型迷宫隔空磁力导航",
        difficulty="easy",
        pillar="T",
        theme="lab",
        instruction="把封闭透明迷宫里面的银色方块取出来，放到右侧的绿色托盘里。",
        normal_type="parametric",
        max_calls=120,
        trap_count=1,
        summary="全封闭透明三通道 S 型亚克力迷宫顶盖封死且内设双交错挡板，无法直接伸手抓取；须拿起红柄磁块隔顶盖沿 S 型路径牵引银色方块穿出右口再放上绿盘。",
    )


class E25YieldingDualSpanBridge(_YieldingBridgeBase):
    spec = TaskSpec(
        task_id="E25",
        name="隐蔽塌陷双跨桥板接力运箱",
        difficulty="easy",
        pillar="D",
        theme="warehouse",
        instruction="把左侧高台上的黄色重型货箱沿着轨道移到右侧高台的绿色目标区域内，松手后稳定停留。",
        normal_type="latent",
        max_calls=120,
        trap_count=1,
        summary="左右两处跨槽初始均与高台齐平看似平整可直推，但左侧无加固面板受 6.2 kg 重箱压载会下塌 22° 撞死中台台阶（可退回恢复无死锁）；须拆下右跨唯一蓝钢桥板先铺左跨推上中台，再将钢桥板搬回右跨送达终点。",
    )


class E26ElevatingPlatformBeam(_ElevatingBeamBase):
    spec = TaskSpec(
        task_id="E26",
        name="升降货台降高过梁齐平停靠",
        difficulty="easy",
        pillar="K",
        theme="warehouse",
        instruction="将轨道上的蓝色升降货台连同货物沿滑轨移至右侧绿色装卸台处停靠，松手后货台台面须与右侧装卸台保持平齐（约 10 cm 高）并稳定停留。",
        normal_type="parametric",
        max_calls=115,
        trap_count=1,
        summary="升降货台初始已与 10 cm 装卸台齐平，但连同货物总高 18 cm 撞上中央 13.5 cm 限高红梁；须先将货台压降 5.8 cm 钻过横梁，到达右端后再重新抬升回 10 cm 齐平高度。",
    )


EASY_TASKS: dict[str, type[MurphyTask]] = {
    "E01": E01UnderShelfSlideOut,
    "E02": E02LowBridgeClearance,
    "E03": E03HeavyToolboxSlide,
    "E04": E04DriftingDrawerBox,
    "E05": E05NormanSlideCabinet,
    "E06": E06LatchedToolbox,
    "E07": E07OutOfReachHook,
    "E08": E08NarrowChutePushRod,
    "E09": E09SwitchedOffToaster,
    "E10": E10LightCurtainConveyor,
    "E11": E11PushToOpenDrawer,
    "E12": E12ElectromagneticChuck,
    "E13": E13EccentricCoMBar,
    "E14": E14ScaleTareBalls,
    "E15": E15MiniKlotskiAlcove,
    "E16": E16DovetailSlideBox,
    "E17": E17RotatableCarousel,
    "E18": E18GlassWallMagnetGuide,
    "E19": E19PlugInFusePower,
    "E20": E20IceTrackBumperStop,
    "E21": E21LinkedSliderDetour,
    "E22": E22WrenchTorqueValve,
    "E23": E23TwoBrickVJig,
    "E24": E24SealedSMazeMagnet,
    "E25": E25YieldingDualSpanBridge,
    "E26": E26ElevatingPlatformBeam,
}
