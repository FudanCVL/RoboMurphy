"""P1-P7 modular physics primitive builders & runtime engines for RoboMurphy (Isaac Sim 5.1)."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

try:
    from pxr import PhysxSchema
except ImportError:
    PhysxSchema = None

from robomurphy.sim.primitives import (
    DisplayPanel,
    box,
    collider,
    cylinder,
    drive,
    euler_xyz_quat,
    get_prim_world_pose,
    joint,
    material,
    render_status_banner,
    rigid_body,
    sphere,
    tapered_prism,
    transform,
    yaw_quat,
)


# ---------------------------------------------------------------------------
# P1: Custom Rigid Bodies, Trays, Hooks, Rods, Tapered Low-Friction Blocks
# ---------------------------------------------------------------------------

def build_rigid_box(
    stage,
    path: str,
    pos: Sequence[float],
    size: Sequence[float],
    mass: float,
    mat,
    orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    handle: str | None = None,
    handle_mat=None,
    com: Sequence[float] | None = None,
):
    """P1: Rigid box with optional chunky top or side VLA-friendly handle."""
    root = rigid_body(stage, path, pos, mass, orientation=orientation, com=com)
    box(stage, f"{path}/Body", (0, 0, 0), size, mat)
    if handle == "top":
        sx, sy, sz = size
        hm = handle_mat or mat
        # Solid chunky top grip knob (3.6 cm wide along X so parallel jaws clamp cleanly inside body footprint!)
        knob_x = min(0.044, max(0.034, sx * 0.55))
        knob_y = min(0.055, max(0.036, sy * 0.65))
        knob_h = 0.058
        box(stage, f"{path}/HandleKnob", (0, 0, sz / 2 + knob_h / 2), (knob_x, knob_y, knob_h), hm)
    elif handle == "dual_ears":
        sx, sy, sz = size
        hm = handle_mat or mat
        box(stage, f"{path}/EarLeft", (-sx / 2 - 0.018, 0, sz / 2 + 0.015), (0.030, 0.065, 0.045), hm)
        box(stage, f"{path}/EarRight", (sx / 2 + 0.018, 0, sz / 2 + 0.015), (0.030, 0.065, 0.045), hm)
    return root


def build_rigid_cylinder(
    stage,
    path: str,
    pos: Sequence[float],
    radius: float,
    height: float,
    mass: float,
    mat,
    axis: str = "Z",
    orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    com: Sequence[float] | None = None,
):
    root = rigid_body(stage, path, pos, mass, orientation=orientation, com=com)
    cylinder(stage, f"{path}/Cyl", (0, 0, 0), radius, height, axis, mat)
    return root


def build_rigid_sphere(stage, path: str, pos: Sequence[float], radius: float, mass: float, mat):
    root = rigid_body(stage, path, pos, mass, linear_damping=0.01, angular_damping=0.01)
    sphere(stage, f"{path}/Ball", (0, 0, 0), radius, mat)
    return root


def build_tapered_slippery_block(
    stage,
    path: str,
    pos: Sequence[float],
    top_w: float,
    bot_w: float,
    height: float,
    mass: float,
    mat,
):
    """P1: Inverted-frustum low-friction block ('wet soap bar' for H04)."""
    root = rigid_body(stage, path, pos, mass, linear_damping=0.01, angular_damping=0.02)
    b = bot_w / 2.0
    t = top_w / 2.0
    bot = [(-b, -b), (b, -b), (b, b), (-b, b)]
    top = [(-t, -t), (t, -t), (t, t), (-t, t)]
    tapered_prism(stage, f"{path}/Frustum", bot, top, -height / 2.0, height / 2.0, mat)
    return root


def build_rimmed_tray(
    stage,
    path: str,
    pos: Sequence[float],
    size_xy: tuple[float, float],
    wall_h: float,
    wall_t: float,
    mass: float,
    mat,
    open_front: bool = False,
    ears: bool = False,
    ear_mat=None,
    static: bool = False,
    orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
):
    """P1: Hollow tray / scoop built from 4-5 boxes so objects cleanly rest inside."""
    if static:
        root = UsdGeom.Xform.Define(stage, path).GetPrim()
        transform(root, pos, orientation)
    else:
        root = rigid_body(stage, path, pos, mass, orientation=orientation)
    sx, sy = size_xy
    if open_front:
        # True kitchen/lab scoop geometry: thin 3 mm floor + 2.4 cm gently beveled leading lip so low-friction blocks glide cleanly inside!
        bt = 0.003
        lip_len = min(0.024, sy * 0.25)
        box(stage, f"{path}/Base", (0, lip_len / 2.0, bt / 2), (sx, sy - lip_len, bt), mat)
        # Tapered leading wedge from 0.4 mm knife-edge at -sy/2 up to 3.0 mm floor at -sy/2 + lip_len
        w_half = sx / 2.0
        y0 = -sy / 2.0
        y1 = y0 + lip_len
        bot_quad = [(-w_half, y0), (w_half, y0), (w_half, y1), (-w_half, y1)]
        top_quad = [(-w_half, y0 + lip_len * 0.65), (w_half, y0 + lip_len * 0.65), (w_half, y1), (-w_half, y1)]
        tapered_prism(stage, f"{path}/FrontLip", bot_quad, top_quad, 0.0002, bt, mat)
    else:
        bt = 0.010
        box(stage, f"{path}/Base", (0, 0, bt / 2), (sx, sy, bt), mat)
    if wall_h > 0:
        box(stage, f"{path}/WallBack", (0, sy / 2 - wall_t / 2, bt + wall_h / 2), (sx, wall_t, wall_h), mat)
        if not open_front:
            box(stage, f"{path}/WallFront", (0, -sy / 2 + wall_t / 2, bt + wall_h / 2), (sx, wall_t, wall_h), mat)
        box(stage, f"{path}/WallLeft", (-sx / 2 + wall_t / 2, 0, bt + wall_h / 2), (wall_t, sy - 2 * wall_t, wall_h), mat)
        box(stage, f"{path}/WallRight", (sx / 2 - wall_t / 2, 0, bt + wall_h / 2), (wall_t, sy - 2 * wall_t, wall_h), mat)
    if ears:
        em = ear_mat or mat
        eh = max(wall_h, 0.04) + 0.025
        box(stage, f"{path}/HandleLeft", (-sx / 2 - 0.018, 0, bt + eh / 2), (0.028, 0.070, eh), em)
        box(stage, f"{path}/HandleRight", (sx / 2 + 0.018, 0, bt + eh / 2), (0.028, 0.070, eh), em)
    return root


def build_l_hook(
    stage,
    path: str,
    pos: Sequence[float],
    length: float,
    hook_w: float,
    thickness: float,
    mass: float,
    mat,
    orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
):
    """P1: Chunky L-shaped rake/hook rod (graspable along shaft, hook at +Y end)."""
    root = rigid_body(stage, path, pos, mass, orientation=orientation)
    box(stage, f"{path}/Shaft", (0, 0, 0), (thickness, length, thickness), mat)
    box(stage, f"{path}/Hook", (hook_w / 2 - thickness / 2, length / 2 - thickness / 2, 0), (hook_w, thickness, thickness * 1.3), mat)
    return root


def build_push_rod(
    stage,
    path: str,
    pos: Sequence[float],
    length: float,
    thickness: float,
    head_w: float,
    mass: float,
    mat,
    head_mat=None,
    orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
):
    """P1: Chunky square pushing rod with optional flared pusher head at +Y end."""
    root = rigid_body(stage, path, pos, mass, orientation=orientation)
    box(stage, f"{path}/Shaft", (0, 0, 0), (thickness, length, thickness), mat)
    if head_w > thickness:
        box(stage, f"{path}/Head", (0, length / 2, 0), (head_w, 0.025, head_w * 0.75), head_mat or mat)
    return root


# ---------------------------------------------------------------------------
# P2: Articulated Mechanisms (Sliders, Hinges, Latches, Interlocks, Bayonet, Linked Shutters)
# ---------------------------------------------------------------------------

class SlidingMechanism:
    """P2: Generic prismatic joint body (sliding tray, sliding door, bolt latch, drawer)."""

    def __init__(
        self,
        stage,
        path: str,
        parent_body: str | None,
        world_origin: Sequence[float],
        axis: str,
        limits: tuple[float, float],
        mass: float,
        damping: float = 8.0,
        stiffness: float = 0.0,
        max_force: float = 100.0,
        initial_offset: float = 0.0,
        parent_pos: Sequence[float] | None = None,
        collision_enabled: bool = True,
    ):
        self.stage = stage
        self.path = path
        self.axis = axis
        self.axis_idx = {"X": 0, "Y": 1, "Z": 2}[axis]
        self.origin = np.array(world_origin, dtype=np.float64)
        init_pos = self.origin.copy()
        init_pos[self.axis_idx] += initial_offset
        self.body = rigid_body(stage, path, init_pos, mass, linear_damping=0.2, angular_damping=0.5)
        pos0 = world_origin if parent_body is None else ((0.0, 0.0, 0.0) if parent_pos is None else parent_pos)
        self.joint = joint(
            stage,
            UsdPhysics.PrismaticJoint,
            f"{path}_Joint",
            parent_body,
            path,
            pos0,
            (0.0, 0.0, 0.0),
            axis=axis,
            limits=limits,
        )
        if not collision_enabled:
            self.joint.CreateCollisionEnabledAttr(False)
        self.drive = drive(self.joint, "linear", stiffness=max(stiffness, 1e-4), damping=damping, max_force=max_force)

    def displacement(self) -> float:
        pos, _ = get_prim_world_pose(self.body)
        return float(pos[self.axis_idx] - self.origin[self.axis_idx])

    def set_limits(self, low: float, high: float):
        self.joint.GetLowerLimitAttr().Set(float(low))
        self.joint.GetUpperLimitAttr().Set(float(high))

    def set_target(self, target_pos: float, stiffness: float | None = None, damping: float | None = None):
        self.drive.GetTargetPositionAttr().Set(float(target_pos))
        if stiffness is not None:
            self.drive.GetStiffnessAttr().Set(float(stiffness))
        if damping is not None:
            self.drive.GetDampingAttr().Set(float(damping))


class HingedMechanism:
    """P2/P3: Revolute joint door, lid, cam lever, or spring-loaded flap."""

    def __init__(
        self,
        stage,
        path: str,
        parent_body: str | None,
        hinge_world: Sequence[float],
        axis: str,
        limits_deg: tuple[float, float],
        mass: float,
        stiffness: float = 0.0,
        damping: float = 0.5,
        max_force: float = 20.0,
        target_deg: float = 0.0,
        initial_deg: float | None = None,
    ):
        self.stage = stage
        self.path = path
        self.axis = axis
        self.axis_idx = {"X": 0, "Y": 1, "Z": 2}[axis]
        self.hinge_world = np.array(hinge_world, dtype=np.float64)
        init_q = (1.0, 0.0, 0.0, 0.0)
        if initial_deg is not None and abs(initial_deg) > 1e-4:
            rad = math.radians(initial_deg)
            init_q = euler_xyz_quat(
                rad if axis == "X" else 0.0,
                rad if axis == "Y" else 0.0,
                rad if axis == "Z" else 0.0,
            )
        self.body = rigid_body(stage, path, hinge_world, mass, orientation=init_q, linear_damping=0.1, angular_damping=0.3)
        if parent_body is None:
            pos0 = hinge_world
        else:
            p0, _ = get_prim_world_pose(stage.GetPrimAtPath(parent_body))
            pos0 = tuple((self.hinge_world - np.asarray(p0, dtype=np.float64)).tolist())
        self.joint = joint(
            stage,
            UsdPhysics.RevoluteJoint,
            f"{path}_Joint",
            parent_body,
            path,
            pos0,
            (0.0, 0.0, 0.0),
            axis=axis,
            limits=limits_deg,
        )
        self.drive = drive(
            self.joint,
            "angular",
            stiffness=max(stiffness, 1e-4),
            damping=damping,
            max_force=max_force,
            target_pos=target_deg,
        )

    def angle_deg(self) -> float:
        _, R = get_prim_world_pose(self.body)
        if self.axis == "Z":
            return math.degrees(math.atan2(R[1, 0], R[0, 0]))
        if self.axis == "X":
            return math.degrees(math.atan2(R[2, 1], R[1, 1]))
        return math.degrees(math.atan2(-R[2, 0], R[0, 0]))

    def set_limits_deg(self, low: float, high: float):
        self.joint.GetLowerLimitAttr().Set(float(low))
        self.joint.GetUpperLimitAttr().Set(float(high))

    set_limits = set_limits_deg

    def set_drive(self, stiffness: float | None = None, damping: float | None = None, target_deg: float | None = None, max_force: float | None = None):
        if stiffness is not None:
            self.drive.GetStiffnessAttr().Set(float(stiffness))
        if damping is not None:
            self.drive.GetDampingAttr().Set(float(damping))
        if target_deg is not None:
            self.drive.GetTargetPositionAttr().Set(float(target_deg))
        if max_force is not None:
            self.drive.GetMaxForceAttr().Set(float(max_force))

    def set_target(self, target_deg: float, stiffness: float | None = None, damping: float | None = None, max_force: float | None = None):
        self.set_drive(stiffness=stiffness, damping=damping, target_deg=target_deg, max_force=max_force)


class SpringPushButton:
    """P3: Chunky industrial spring-return vertical push button (E10, M10, H09, H10)."""

    def __init__(
        self,
        stage,
        path: str,
        base_pos: Sequence[float],
        radius: float = 0.028,
        travel: float = 0.018,
        cap_mat=None,
        housing_mat=None,
    ):
        self.stage = stage
        self.path = path
        self.base_pos = np.array(base_pos, dtype=np.float64)
        self.travel = travel
        bx, by, bz = base_pos
        hm = housing_mat or material(stage, f"BtnHouse_{path.split('/')[-1]}", (0.18, 0.19, 0.21))
        cm = cap_mat or material(stage, f"BtnCap_{path.split('/')[-1]}", (0.12, 0.78, 0.26))
        box(stage, f"{path}_Housing", (bx, by, bz + 0.012), (radius * 2.6, radius * 2.6, 0.024), hm)
        self.cap_origin = (bx, by, bz + 0.052)
        self.slider = SlidingMechanism(
            stage,
            path,
            None,
            self.cap_origin,
            axis="Z",
            limits=(-travel, 0.0),
            mass=0.06,
            stiffness=140.0,
            damping=8.0,
            max_force=15.0,
        )
        cylinder(stage, f"{path}/Cap", (0, 0, 0), radius, 0.020, "Z", cm)
        self.latched = False

    def depth(self) -> float:
        return max(0.0, -self.slider.displacement())

    def is_pressed(self, threshold: float = 0.008) -> bool:
        return self.depth() >= threshold


class RockerSwitch:
    """P2/P3: Chunky toggle lever / power strip switch (E09, H09)."""

    def __init__(
        self,
        stage,
        path: str,
        base_pos: Sequence[float],
        initial_on: bool = False,
        axis: str = "X",
        housing_mat=None,
        lever_mat=None,
        led_on_mat=None,
        led_off_mat=None,
    ):
        self.stage = stage
        self.path = path
        self.base_pos = np.array(base_pos, dtype=np.float64)
        bx, by, bz = base_pos
        hm = housing_mat or material(stage, f"SwHouse_{path.split('/')[-1]}", (0.22, 0.23, 0.25))
        lm = lever_mat or material(stage, f"SwLev_{path.split('/')[-1]}", (0.88, 0.18, 0.14))
        self.led_on_mat = led_on_mat or material(stage, f"SwLedOn_{path.split('/')[-1]}", (0.1, 0.95, 0.25), emissive=(0.1, 0.95, 0.25))
        self.led_off_mat = led_off_mat or material(stage, f"SwLedOff_{path.split('/')[-1]}", (0.18, 0.18, 0.20))

        box(stage, f"{path}_Box", (bx, by, bz + 0.018), (0.095, 0.095, 0.036), hm)
        self.led_prim = box(stage, f"{path}_LED", (bx, by - 0.035, bz + 0.038), (0.045, 0.018, 0.008), self.led_on_mat if initial_on else self.led_off_mat, collision=False)
        init_deg = 28.0 if initial_on else -28.0
        self.hinge = HingedMechanism(
            stage,
            path,
            None,
            (bx, by, bz + 0.044),
            axis=axis,
            limits_deg=(-38.0, 38.0),
            mass=0.05,
            stiffness=0.04,
            damping=0.015,
            max_force=5.0,
            target_deg=init_deg,
        )
        # Chunky tall red toggle paddle raised 8 mm above box top so bottom corners never jam on housing!
        box(stage, f"{path}/Paddle", (0, 0, 0.042), (0.040, 0.022, 0.068), lm)
        self.is_on = initial_on

    def update(self) -> bool:
        ang = self.hinge.angle_deg()
        # Bistable snap: flips ON when pushed past +8 deg, OFF when pushed past -8 deg
        if ang > 8.0 and not self.is_on:
            self.is_on = True
            self.hinge.drive.GetTargetPositionAttr().Set(30.0)
            UsdShade.MaterialBindingAPI(self.led_prim).Bind(self.led_on_mat)
        elif ang < -8.0 and self.is_on:
            self.is_on = False
            self.hinge.drive.GetTargetPositionAttr().Set(-30.0)
            UsdShade.MaterialBindingAPI(self.led_prim).Bind(self.led_off_mat)
        return self.is_on


# ---------------------------------------------------------------------------
# P5: Non-Contact Magnetic Force Field & Coaxial Magnetic Tool Coupler
# ---------------------------------------------------------------------------

class MagneticEngine:
    """P5: PhysX distance-clamped magnetic attraction + optional coaxial snap-coupling (M07, H08)."""

    def __init__(self):
        self.pairs: list[dict] = []
        self.couplers: list[dict] = []

    def add_attraction(
        self,
        magnet_prim,
        target_prim,
        max_dist: float = 0.115,
        strength: float = 18.0,
        max_force: float = 16.0,
        magnet_local_offset: Sequence[float] = (0.0, 0.0, 0.0),
        damping: float = 4.0,
        levitate: bool = True,
    ):
        self.pairs.append({
            "magnet": magnet_prim,
            "target": target_prim,
            "max_dist": max_dist,
            "strength": strength,
            "max_force": max_force,
            "offset": np.array(magnet_local_offset, dtype=np.float64),
            "damping": damping,
            "levitate": bool(levitate),
            "active": False,
        })

    def add_coupler(
        self,
        stage,
        rod_a_prim,
        rod_b_prim,
        tip_a_local: Sequence[float],
        tip_b_local: Sequence[float],
        snap_dist: float = 0.055,
        max_angle_deg: float = 35.0,
        break_force: float = 45.0,
    ):
        self.couplers.append({
            "stage": stage,
            "a": rod_a_prim,
            "b": rod_b_prim,
            "tip_a": np.array(tip_a_local, dtype=np.float64),
            "tip_b": np.array(tip_b_local, dtype=np.float64),
            "snap_dist": snap_dist,
            "max_angle_deg": max_angle_deg,
            "break_force": break_force,
            "coupled": False,
            "joint_path": f"{rod_a_prim.GetPath()}_MagCoupler",
        })

    def step(self, dt: float):
        """Apply bounded magnetic forces directly via PhysX dynamic body velocity/impulse."""
        from isaacsim.core.prims import SingleRigidPrim

        for p in self.pairs:
            if "rigid" not in p:
                rp = SingleRigidPrim(str(p["target"].GetPath()))
                rp.initialize()
                p["rigid"] = rp
                m_attr = UsdPhysics.MassAPI(p["target"]).GetMassAttr().Get()
                p["mass"] = float(m_attr) if m_attr else 0.2
            pm, Rm = get_prim_world_pose(p["magnet"])
            pt, _ = get_prim_world_pose(p["target"])
            mag_tip = pm + Rm @ p["offset"]
            diff = mag_tip - pt
            dist = float(np.linalg.norm(diff))
            if 1e-4 < dist < p["max_dist"]:
                p["active"] = True
                rp = p["rigid"]
                # Target velocity smoothly tracks magnet tip (wall/roof colliders block tunneling while allowing crisp glide!)
                desired_vel = np.clip(diff * 10.0, -0.58, 0.58)
                cur_vel = np.asarray(rp.get_linear_velocity(), dtype=np.float64)
                blend = min(1.0, 26.0 * dt)
                if not p.get("levitate", True):
                    # Horizontal glass-roof maze mode: pull briskly in XY on tabletop, never levitate into midair when magnet lifts!
                    new_vel = cur_vel.copy()
                    new_vel[:2] = (1.0 - blend) * cur_vel[:2] + blend * desired_vel[:2]
                else:
                    new_vel = (1.0 - blend) * cur_vel + blend * desired_vel
                    if diff[2] > 0.02:
                        new_vel[2] += 9.81 * dt
                rp.set_linear_velocity(new_vel)
            else:
                p["active"] = False

        for c in self.couplers:
            if c["coupled"]:
                continue
            pa, Ra = get_prim_world_pose(c["a"])
            pb, Rb = get_prim_world_pose(c["b"])
            wa = pa + Ra @ c["tip_a"]
            wb = pb + Rb @ c["tip_b"]
            diff = wa - wb
            dist = float(np.linalg.norm(diff))
            # Rod shafts may lie along local +Y (H08/P08) or local +X (P07) — align along tip_a unit axis
            axis_idx = int(np.argmax(np.abs(c["tip_a"])))
            cos_ang = float(abs(np.dot(Ra[:, axis_idx], Rb[:, axis_idx])))
            ang_deg = math.degrees(math.acos(min(1.0, cos_ang)))
            if dist < c["snap_dist"] and ang_deg < c["max_angle_deg"]:
                # Smoothly draw rod B's mating tip to rod A before welding so PhysX never sees a 5 cm 1-substep impulse explosion!
                if dist > 0.018:
                    if "rigid_b" not in c:
                        rb = SingleRigidPrim(str(c["b"].GetPath()))
                        rb.initialize()
                        c["rigid_b"] = rb
                    desired_vel = np.clip(diff * 10.0, -0.45, 0.45)
                    c["rigid_b"].set_linear_velocity(desired_vel)
                    continue
                if "rigid_b" in c:
                    c["rigid_b"].set_linear_velocity(np.zeros(3, dtype=np.float64))
                j = joint(
                    c["stage"],
                    UsdPhysics.FixedJoint,
                    c["joint_path"],
                    str(c["a"].GetPath()),
                    str(c["b"].GetPath()),
                    c["tip_a"].tolist(),
                    c["tip_b"].tolist(),
                )
                j.CreateCollisionEnabledAttr(False)
                j.CreateBreakForceAttr(float(max(c["break_force"], 250.0)))
                j.CreateBreakTorqueAttr(float(max(c["break_force"] * 2.5, 120.0)))
                c["coupled"] = True


# ---------------------------------------------------------------------------
# P6: Physical Spring-Travel Electronic Scale & Top Vent Occlusion Sensor
# ---------------------------------------------------------------------------

class SpringScale:
    """P6: True physical spring-platform weight scale (M09) — measures actual plate compression."""

    def __init__(
        self,
        stage,
        path: str,
        base_pos: Sequence[float],
        plate_size: tuple[float, float] = (0.22, 0.22),
        spring_k: float = 980.0,  # ~10 mm per 1.0 kg (9.8 N / 980 N/m = 0.01 m)
        ok_range_kg: tuple[float, float] = (0.95, 1.35),
        max_kg: float = 2.4,
    ):
        self.stage = stage
        self.path = path
        self.spring_k = spring_k
        self.ok_range_kg = ok_range_kg
        self.max_kg = max_kg
        bx, by, bz = base_pos
        house_m = material(stage, f"ScaleBody_{path.split('/')[-1]}", (0.20, 0.22, 0.26), roughness=0.45)
        plate_m = material(stage, f"ScalePlate_{path.split('/')[-1]}", (0.76, 0.78, 0.82), friction=1.1, metallic=0.6, roughness=0.3)

        box(stage, f"{path}_Housing", (bx, by, bz + 0.022), (plate_size[0] + 0.02, plate_size[1] + 0.02, 0.044), house_m)
        self.plate_origin = (bx, by, bz + 0.086)
        self.tare_disp = 0.25 * 9.81 / spring_k
        self.plate = SlidingMechanism(
            stage,
            path,
            None,
            self.plate_origin,
            axis="Z",
            limits=(-0.035, 0.002),
            mass=0.25,
            stiffness=spring_k,
            damping=35.0,
            max_force=80.0,
            initial_offset=-self.tare_disp,
        )
        box(stage, f"{path}/Plate", (0, 0, 0), (plate_size[0], plate_size[1], 0.012), plate_m)

        # Giant front-facing color-bar gauge panel mounted on the BACK edge of the scale so front cameras see it face-on!
        self.panel = DisplayPanel(
            stage,
            f"{path}_Display",
            center=(bx, by + plate_size[1] / 2 + 0.016, bz + 0.125),
            width=0.22,
            height=0.12,
            facing=(0.0, -1.0),
            states={"INIT": render_status_banner("LOW", (35, 38, 44), bar_frac=0.0, bar_ok_range=(ok_range_kg[0] / max_kg, ok_range_kg[1] / max_kg))},
            initial="INIT",
        )
        self.last_bucket = -1
        self.measured_kg = 0.0

    def update(self) -> tuple[float, bool]:
        raw = -self.plate.displacement()
        disp = max(0.0, raw - self.tare_disp)
        self.measured_kg = max(0.0, disp * self.spring_k / 9.81)
        lo, hi = self.ok_range_kg
        in_ok = lo <= self.measured_kg <= hi
        bucket = int(round(min(self.max_kg, self.measured_kg) / 0.08))
        if bucket != self.last_bucket:
            self.last_bucket = bucket
            if in_ok:
                label, bg = "OK", (18, 120, 48)
            elif self.measured_kg < lo:
                label, bg = "LOW", (120, 32, 32)
            else:
                label, bg = "OVER", (175, 25, 25)
            img = render_status_banner(
                label,
                bg,
                subtitle=f"{self.measured_kg:.2f} kg",
                bar_frac=self.measured_kg / self.max_kg,
                bar_ok_range=(lo / self.max_kg, hi / self.max_kg),
            )
            self.panel.set_dynamic_image(f"b{bucket}_{label}", img)
        return self.measured_kg, in_ok


# ---------------------------------------------------------------------------
# P7: Optical Light-Curtain Sensor & Coupled Guillotine Linkage
# ---------------------------------------------------------------------------

class OpticalLightCurtain:
    """P7: Visible safety light-curtain posts + dynamic beam occlusion check (E10)."""

    def __init__(
        self,
        stage,
        path: str,
        p0: Sequence[float],
        p1: Sequence[float],
        watched_prims: list,
        beam_radius: float = 0.045,
    ):
        self.stage = stage
        self.p0 = np.array(p0, dtype=np.float64)
        self.p1 = np.array(p1, dtype=np.float64)
        self.watched = watched_prims
        self.beam_radius = beam_radius
        post_m = material(stage, f"LC_Post_{path.split('/')[-1]}", (0.95, 0.78, 0.08), roughness=0.4)
        self.red_m = material(stage, f"LC_Red_{path.split('/')[-1]}", (1.0, 0.1, 0.1), emissive=(1.0, 0.12, 0.12), opacity=0.85)
        self.grn_m = material(stage, f"LC_Grn_{path.split('/')[-1]}", (0.1, 0.95, 0.25), emissive=(0.1, 0.95, 0.25), opacity=0.65)
        box(stage, f"{path}_Post0", (p0[0], p0[1], p0[2]), (0.032, 0.032, 0.16), post_m)
        box(stage, f"{path}_Post1", (p1[0], p1[1], p1[2]), (0.032, 0.032, 0.16), post_m)
        mid = 0.5 * (self.p0 + self.p1)
        length = float(np.linalg.norm(self.p1 - self.p0))
        self.beam_prim = cylinder(stage, f"{path}_Beam", mid, 0.006, length, "Y", self.red_m, collision=False)
        self.blocked = True

    def update(self) -> bool:
        """Check whether any watched rigid body's bounding box intersects the beam segment."""
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        seg = self.p1 - self.p0
        seg_len_sq = float(np.dot(seg, seg)) or 1e-6
        is_blocked = False
        for prim in self.watched:
            rng = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            lo = np.array(rng.GetMin(), dtype=np.float64)
            hi = np.array(rng.GetMax(), dtype=np.float64)
            # Sample 11 points along beam segment
            for s in np.linspace(0.05, 0.95, 11):
                pt = self.p0 + s * seg
                if np.all(pt >= lo - 0.008) and np.all(pt <= hi + 0.008):
                    is_blocked = True
                    break
            if is_blocked:
                break
        if is_blocked != self.blocked:
            self.blocked = is_blocked
            UsdShade.MaterialBindingAPI(self.beam_prim).Bind(self.red_m if is_blocked else self.grn_m)
        return self.blocked


class LinkedGuillotineEngine:
    """P2: Physically faithful rigid opposing seesaw linkage between vertical shutters A and B (H06, P05).

    Enforces z_A + z_B == sum_target via hard real-time obstacle limits + tight lockstep upper limits +
    high-stiffness bidirectional drive, and updates the visible overhead balance beam & vertical link rods!
    If an obstacle sits under B (e.g. cup in H06), A's joint hard-stops immediately (cannot be pulled open!).
    If a wedge props A up, B's joint hard-stops closed until the wedge is removed.
    """

    def __init__(
        self,
        shutter_a: SlidingMechanism,
        shutter_b: SlidingMechanism,
        beam_prim,
        sum_target: float = 0.14,
        obstacles_a: Sequence[tuple] = (),
        obstacles_b: Sequence[tuple] = (),
        shutter_a_xy: tuple[float, float] | None = None,
        shutter_b_xy: tuple[float, float] | None = None,
        shutter_half_xy: tuple[float, float] = (0.125, 0.045),
        base_z: float = 0.75,
        rod_a_prim=None,
        rod_b_prim=None,
        rod_base_z: float = 0.935,
        span_x: float = 0.30,
    ):
        self.a = shutter_a
        self.b = shutter_b
        self.beam_prim = beam_prim
        self.sum_target = float(sum_target)
        self.max_travel = max(0.15, self.sum_target + 0.01)
        self.obstacles_a = list(obstacles_a)
        self.obstacles_b = list(obstacles_b)
        self.shutter_a_xy = shutter_a_xy
        self.shutter_b_xy = shutter_b_xy
        self.shutter_half_xy = shutter_half_xy
        self.base_z = float(base_z)
        self.rod_a_prim = rod_a_prim
        self.rod_b_prim = rod_b_prim
        self.rod_base_z = float(rod_base_z)
        self.span_x = float(span_x)
        self.a_locked = False

        def _read_pos_scale(prim):
            if prim is None:
                return None, None
            p, _ = get_prim_world_pose(prim)
            sc = None
            for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                    v = op.Get()
                    sc = (float(v[0]), float(v[1]), float(v[2]))
            return (float(p[0]), float(p[1]), float(p[2])), sc

        self._beam_pos, self._beam_scale = _read_pos_scale(self.beam_prim)
        self._rod_a_pos, self._rod_a_scale = _read_pos_scale(self.rod_a_prim)
        self._rod_b_pos, self._rod_b_scale = _read_pos_scale(self.rod_b_prim)

    def _obstacle_min_z(self, obstacles: list[tuple], s_xy: tuple[float, float] | None) -> float:
        if not obstacles or s_xy is None:
            return 0.0
        hx, hy = self.shutter_half_xy
        min_z = 0.0
        for prim, obj_h in obstacles:
            p, _ = get_prim_world_pose(prim)
            if abs(float(p[0]) - s_xy[0]) <= hx and abs(float(p[1]) - s_xy[1]) <= hy:
                # Object sits underneath the shutter: its top blocks shutter descent!
                top_clearance = max(0.0, float(p[2]) + 0.5 * float(obj_h) - self.base_z)
                min_z = max(min_z, min(self.sum_target, top_clearance))
        return min_z

    def step(self):
        za = self.a.displacement()
        zb = self.b.displacement()

        min_za = self._obstacle_min_z(self.obstacles_a, self.shutter_a_xy)
        min_zb = self._obstacle_min_z(self.obstacles_b, self.shutter_b_xy)

        hard_max_za = 0.004 if self.a_locked else max(0.006, self.sum_target - min_zb)
        hard_max_zb = max(0.006, self.sum_target - min_za)

        # Tight lockstep dynamic upper limits: A cannot rise past (sum_target - zb + 0.018) OR hard_max_za!
        lim_a_hi = min(hard_max_za, max(0.006, self.sum_target - zb + 0.018))
        lim_b_hi = min(hard_max_zb, max(0.006, self.sum_target - za + 0.018))
        self.a.set_limits(0.0, lim_a_hi)
        self.b.set_limits(0.0, lim_b_hi)

        # True rigid seesaw / pulley nullspace dynamics:
        # Constrain sum (za + zb -> sum_target) stiffly while leaving diff (za - zb) FREE to move with tiny closing bias on A!
        err = self.sum_target - (za + zb)
        target_a = max(0.0, min(hard_max_za, za + 0.5 * err - 0.004))
        target_b = max(0.0, min(hard_max_zb, zb + 0.5 * err + 0.004))
        self.a.set_target(target_a, stiffness=1800.0, damping=45.0)
        self.b.set_target(target_b, stiffness=1800.0, damping=45.0)

        # Update visible overhead yellow balance beam tilt & vertical link rods in real time
        # (preserving exact cached ScaleOp so box prims never revert to unit 1m cubes!)
        tilt = math.atan2(zb - za, self.span_x)
        half_dz = 0.5 * self.span_x * math.sin(tilt)
        if self.beam_prim is not None and self._beam_pos is not None:
            transform(self.beam_prim, self._beam_pos, euler_xyz_quat(0.0, -tilt, 0.0), scale=self._beam_scale)
        if self.rod_a_prim is not None and self._rod_a_pos is not None:
            rod_len = self._rod_a_scale[2] if self._rod_a_scale is not None else 0.11
            z_end_a = (self._beam_pos[2] - half_dz) if self._beam_pos is not None else (self.rod_base_z + za)
            transform(
                self.rod_a_prim,
                (self._rod_a_pos[0], self._rod_a_pos[1], z_end_a - 0.5 * rod_len),
                scale=self._rod_a_scale,
            )
        if self.rod_b_prim is not None and self._rod_b_pos is not None:
            rod_len = self._rod_b_scale[2] if self._rod_b_scale is not None else 0.11
            z_end_b = (self._beam_pos[2] + half_dz) if self._beam_pos is not None else (self.rod_base_z + zb)
            transform(
                self.rod_b_prim,
                (self._rod_b_pos[0], self._rod_b_pos[1], z_end_b - 0.5 * rod_len),
                scale=self._rod_b_scale,
            )


# ---------------------------------------------------------------------------
# Extended Mechanics: RotaryLockDrawer, PushToOpenLatch, ElectromagneticChuck,
# Eccentric CoM Body, TareSpringScale, BoundConveyor, Carousel, DovetailBox
# ---------------------------------------------------------------------------

class RotaryLockDrawer:
    """Fixed cabinet drawer whose front cam-lock lever handle MUST rotate 90 deg to unlock (E04, P03, H16, P13)."""

    def __init__(
        self,
        stage,
        prefix: str,
        center_xy: tuple[float, float],
        base_z: float = 0.75,
        size: tuple[float, float, float] = (0.22, 0.20, 0.12),
        pull_dist: float = 0.17,
        locked: bool = True,
        shell_color: tuple[float, float, float] = (0.90, 0.91, 0.94),
        drawer_color: tuple[float, float, float] = (0.76, 0.80, 0.85),
    ):
        self.stage = stage
        self.prefix = prefix
        self.pull_dist = float(pull_dist)
        self.locked = bool(locked)
        cx, cy = center_xy
        sx, sy, sz = size[0], size[1], max(float(size[2]), 0.148)
        pfx = prefix.split("/")[-1]

        m_shell = material(stage, f"{pfx}_Shell", shell_color, friction=0.75, roughness=0.42)
        m_drw = material(stage, f"{pfx}_Drw", drawer_color, friction=0.80, roughness=0.38)
        m_hdl = material(stage, f"{pfx}_Hdl", (0.18, 0.20, 0.24), friction=1.25, metallic=0.75)
        m_tip = material(stage, f"{pfx}_HdlTip", (0.94, 0.62, 0.10), friction=1.25)
        self.m_red = material(stage, f"{pfx}_LedR", (0.92, 0.14, 0.14), emissive=(0.8, 0.1, 0.1))
        self.m_grn = material(stage, f"{pfx}_LedG", (0.14, 0.88, 0.28), emissive=(0.1, 0.8, 0.2))

        # Static anchored cabinet shell (cannot drift or be lifted!)
        t = 0.012
        box(stage, f"{prefix}_Top", (cx, cy, base_z + sz - t / 2), (sx, sy, t), m_shell)
        box(stage, f"{prefix}_Back", (cx, cy + sy / 2 - t / 2, base_z + sz / 2), (sx, t, sz), m_shell)
        box(stage, f"{prefix}_Left", (cx - sx / 2 + t / 2, cy, base_z + sz / 2), (t, sy, sz), m_shell)
        box(stage, f"{prefix}_Right", (cx + sx / 2 - t / 2, cy, base_z + sz / 2), (t, sy, sz), m_shell)
        self.led_prim = box(
            stage, f"{prefix}_LockLED", (cx - sx * 0.34, cy - sy / 2 - 0.002, base_z + sz - 0.018),
            (0.022, 0.006, 0.014), self.m_red if self.locked else self.m_grn, collision=False,
        )

        # Sliding drawer tray: low open sidewalls so Franka grabs items inside effortlessly once pulled open!
        dz = base_z + sz * 0.48
        dw, dd, dh = sx - 2 * t - 0.012, sy - 0.024, sz - 0.032
        base_local_z = -dh / 2 + 0.005
        wall_h = 0.044
        wall_zc = base_local_z + 0.005 + wall_h / 2
        self.drawer = SlidingMechanism(
            stage, f"{prefix}_Drawer", None, (cx, cy - 0.004, dz),
            axis="Y", limits=(-pull_dist, 0.0) if not self.locked else (-0.005, 0.0),
            mass=0.35, damping=6.0,
        )
        box(stage, f"{prefix}_Drawer/Base", (0, 0, base_local_z), (dw, dd, 0.010), m_drw)
        box(stage, f"{prefix}_Drawer/Front", (0, -dd / 2, -0.014), (dw + 0.008, 0.014, dh * 0.68), m_drw)
        box(stage, f"{prefix}_Drawer/Back", (0, +dd / 2 - 0.006, wall_zc), (dw, 0.010, wall_h), m_drw)
        box(stage, f"{prefix}_Drawer/SideL", (-dw / 2 + 0.005, 0, wall_zc), (0.010, dd - 0.012, wall_h), m_drw)
        box(stage, f"{prefix}_Drawer/SideR", (+dw / 2 - 0.005, 0, wall_zc), (0.010, dd - 0.012, wall_h), m_drw)

        # Front Y-axis rotary cam-lock handle parented to drawer!
        # Starts horizontal (0 deg -> locked); turning 90 deg DOWN (+90) or UP (-90) clears tabletop cleanly & unlocks!
        hy = cy - 0.004 - dd / 2 - 0.030
        self.handle_world_init = (cx, hy, dz + 0.004)
        init_deg = 0.0 if self.locked else +90.0
        self.handle = HingedMechanism(
            stage, f"{prefix}_RotaryHandle", str(self.drawer.body.GetPath()), self.handle_world_init,
            axis="Y", limits_deg=(-95.0, 95.0), mass=0.05,
            stiffness=0.035, damping=0.020, max_force=3.5, target_deg=init_deg, initial_deg=init_deg,
        )
        self.handle.joint.CreateCollisionEnabledAttr(False)
        # Hub stem + prominent horizontal lever bar extending +X (easy to rotate 90 deg UP or DOWN!)
        box(stage, f"{prefix}_RotaryHandle/Hub", (0.0, +0.010, 0.0), (0.022, 0.026, 0.022), m_hdl)
        box(stage, f"{prefix}_RotaryHandle/Arm", (+0.026, -0.004, 0.0), (0.054, 0.020, 0.020), m_hdl)
        box(stage, f"{prefix}_RotaryHandle/Knob", (+0.044, -0.008, 0.0), (0.022, 0.026, 0.022), m_tip)
        self.unlocked = not self.locked
        self.snapped_deg = init_deg

    def update(self) -> tuple[bool, float]:
        ang = self.handle.angle_deg()
        # Bistable 90-deg detent snap so handle never sags under gravity and stays cleanly unlocked once turned!
        if abs(ang) >= 34.0 and abs(self.snapped_deg) < 45.0:
            self.snapped_deg = 90.0 if ang > 0 else -90.0
            self.handle.set_target(self.snapped_deg, stiffness=0.22, damping=0.04)
        elif abs(ang) < 22.0 and abs(self.snapped_deg) >= 45.0 and self.drawer.displacement() > -0.015:
            self.snapped_deg = 0.0
            self.handle.set_target(0.0, stiffness=0.035, damping=0.020)

        if not self.unlocked and abs(ang) >= 65.0:
            self.unlocked = True
            self.drawer.set_limits(-self.pull_dist, 0.0)
            UsdShade.MaterialBindingAPI(self.led_prim).Bind(self.m_grn)
        return self.unlocked, max(0.0, -self.drawer.displacement())


class PushToOpenLatch:
    """Handleless push-to-open spring drawer/cabinet (pulling fails; push inward >= 1.0 cm to pop open!)."""

    def __init__(
        self,
        stage,
        prefix: str,
        center_xy: tuple[float, float],
        base_z: float = 0.75,
        size: tuple[float, float, float] = (0.24, 0.22, 0.14),
        pop_dist: float = 0.10,
        max_pull: float = 0.18,
        latched: bool = True,
        shell_color: tuple[float, float, float] = (0.30, 0.33, 0.38),
        front_color: tuple[float, float, float] = (0.58, 0.42, 0.26),
    ):
        self.stage = stage
        self.prefix = prefix
        self.pop_dist = max(float(pop_dist), 0.138)
        self.max_pull = max(float(max_pull), 0.175)
        self.latched = bool(latched)
        self.pop_timer = 0.0
        self.popped = not latched
        cx, cy = center_xy
        sx, sy, sz = size
        pfx = prefix.split("/")[-1]

        m_shell = material(stage, f"{pfx}_Shell", shell_color, friction=0.02, dynamic_friction=0.02, friction_combine="min")
        m_drw = material(stage, f"{pfx}_Front", front_color, friction=0.85, roughness=0.42)
        m_groove = material(stage, f"{pfx}_FakeGroove", (0.14, 0.15, 0.18), friction=0.20)

        t = 0.012
        box(stage, f"{prefix}_Top", (cx, cy, base_z + sz - t / 2), (sx, sy, t), m_shell)
        box(stage, f"{prefix}_Back", (cx, cy + sy / 2 - t / 2, base_z + sz / 2), (sx, t, sz), m_shell)
        box(stage, f"{prefix}_Left", (cx - sx / 2 + t / 2, cy, base_z + sz / 2), (t, sy, sz), m_shell)
        box(stage, f"{prefix}_Right", (cx + sx / 2 - t / 2, cy, base_z + sz / 2), (t, sy, sz), m_shell)

        dz = base_z + sz * 0.44
        dw, dd, dh = sx - 2 * t - 0.016, sy - 0.028, sz - 0.028
        # Proud front panel sits 2.0 cm forward of cabinet front edge so straight down_quat fist push triggers latch cleanly without touching cabinet shell!
        init_off = 0.0 if latched else -self.pop_dist
        lims = (-0.003, 0.024) if latched else (-self.max_pull, 0.024)
        self.drawer = SlidingMechanism(
            stage, f"{prefix}_Drawer", None, (cx, cy - 0.032, dz),
            axis="Y", limits=lims, mass=0.30,
            stiffness=110.0 if latched else 0.0, damping=6.0 if latched else 3.0,
            max_force=220.0, initial_offset=init_off,
        )
        base_local_z = -dh / 2 + 0.005
        wall_h = 0.042
        wall_zc = base_local_z + 0.005 + wall_h / 2
        box(stage, f"{prefix}_Drawer/Base", (0, 0, base_local_z), (dw, dd, 0.010), m_drw)
        box(stage, f"{prefix}_Drawer/Front", (0, -dd / 2, 0.0), (dw - 0.002, 0.018, dh - 0.004), m_drw)
        box(stage, f"{prefix}_Drawer/Back", (0, +dd / 2 - 0.006, wall_zc), (dw, 0.010, wall_h), m_drw)
        box(stage, f"{prefix}_Drawer/SideL", (-dw / 2 + 0.005, 0, wall_zc), (0.010, dd - 0.012, wall_h), m_drw)
        box(stage, f"{prefix}_Drawer/SideR", (+dw / 2 - 0.005, 0, wall_zc), (0.010, dd - 0.012, wall_h), m_drw)
        # Flush decorative fake-groove stripe (non-graspable, looks like a handleless modern cabinet!)
        box(stage, f"{prefix}_Drawer/FakeGroove", (0, -dd / 2 - 0.010, +dh * 0.22), (dw * 0.55, 0.003, 0.012), m_groove, collision=False)
        self.front_world_y = cy - 0.032 - dd / 2 - 0.009
        self.center_z = dz

    def update(self, dt: float) -> tuple[bool, float]:
        disp = self.drawer.displacement()
        if self.latched and disp >= 0.008:
            self.latched = False
            self.popped = True
            self.pop_timer = 1.25
            self.drawer.set_limits(-self.max_pull, 0.024)
            self.drawer.set_target(-self.pop_dist, stiffness=850.0, damping=14.0)
        elif self.pop_timer > 0.0:
            self.pop_timer -= dt
            if self.pop_timer <= 0.0:
                # Release spring drive so agent can pull drawer even further open freely
                self.drawer.set_target(-self.pop_dist, stiffness=1e-4, damping=5.0)
        return self.popped, max(0.0, -disp)


class ElectromagneticChuck:
    """Powered electromagnetic chuck welding a light metal workpiece to the bench until switched OFF (E12, M13, H14, P13, P19)."""

    def __init__(
        self,
        stage,
        prefix: str,
        pad_xy: tuple[float, float],
        switch_xy: tuple[float, float],
        workpiece_prim,
        base_z: float = 0.75,
        powered: bool = True,
    ):
        self.stage = stage
        self.powered = bool(powered)
        px, py = pad_xy
        sx, sy = switch_xy
        pfx = prefix.split("/")[-1]

        m_chuck = material(stage, f"{pfx}_Chuck", (0.22, 0.24, 0.28), friction=0.85, metallic=0.7)
        m_coil = material(stage, f"{pfx}_Coil", (0.76, 0.44, 0.16), metallic=0.85, roughness=0.25)
        m_wire = material(stage, f"{pfx}_Wire", (0.12, 0.12, 0.14), friction=0.8)
        self.m_led_on = material(stage, f"{pfx}_LedOn", (0.98, 0.14, 0.14), emissive=(0.95, 0.12, 0.12))
        self.m_led_off = material(stage, f"{pfx}_LedOff", (0.18, 0.20, 0.22))

        # Flush metallic electromagnetic chuck plate + copper coil ring + bright red powered LED strip
        box(stage, f"{prefix}_Pad", (px, py, base_z + 0.008), (0.13, 0.13, 0.016), m_chuck)
        box(stage, f"{prefix}_Coil", (px, py, base_z + 0.0165), (0.092, 0.092, 0.002), m_coil, collision=False)
        self.led_prim = box(
            stage, f"{prefix}_LED", (px, py - 0.056, base_z + 0.0175), (0.068, 0.012, 0.004),
            self.m_led_on if powered else self.m_led_off, collision=False,
        )
        # Flush cable connecting chuck base to rocker switch
        mid_x, mid_y = 0.5 * (px + sx), 0.5 * (py + sy)
        wire_len = max(0.04, math.hypot(sx - px, sy - py) - 0.06)
        ang = math.atan2(sy - py, sx - px)
        box(stage, f"{prefix}_Cable", (mid_x, mid_y, base_z + 0.005), (wire_len, 0.012, 0.010), m_wire, orientation=yaw_quat(ang), collision=False)

        self.switch = RockerSwitch(
            stage, f"{prefix}_Switch", (sx, sy, base_z),
            initial_on=powered, led_on_mat=self.m_led_on, led_off_mat=self.m_led_off,
        )
        self.workpiece_prim = workpiece_prim
        # Real PhysX FixedJoint locking workpiece to world while chuck is energized -> 100% unliftable until switched OFF!
        p_wp, _ = get_prim_world_pose(workpiece_prim)
        self.lock_joint = joint(
            stage, UsdPhysics.FixedJoint, f"{prefix}_MagWeld",
            None, str(workpiece_prim.GetPath()),
            tuple(float(v) for v in p_wp), (0.0, 0.0, 0.0),
        )
        if not powered:
            self.lock_joint.CreateJointEnabledAttr(False)

    def update(self) -> bool:
        on = self.switch.update()
        if on != self.powered:
            self.powered = on
            self.lock_joint.CreateJointEnabledAttr(bool(on))
            UsdShade.MaterialBindingAPI(self.led_prim).Bind(self.m_led_on if on else self.m_led_off)
        return self.powered


def build_eccentric_body(
    stage,
    path: str,
    pos: Sequence[float],
    size: Sequence[float],
    mass: float,
    com_offset: Sequence[float],
    mat_mid,
    mat_ends=None,
    orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
):
    """Visually symmetric rigid bar/box with hidden offset Center of Mass (real PhysX MassAPI CoM shift!).
    When com_offset[0] is non-zero and mat_ends is supplied, ONLY the heavy CoM end (~30% length) receives
    mat_ends (grippy) while BOTH the center AND light opposite end receive mat_mid (slippery) with identical visual color,
    preventing vertical 90-deg dangling hacks from the light end!"""
    sx, sy, sz = size
    root = rigid_body(stage, path, pos, mass, orientation=orientation, com=com_offset)
    if mat_ends is None:
        box(stage, f"{path}/Body", (0, 0, 0), size, mat_mid)
    elif abs(float(com_offset[0])) > 0.005:
        heavy_w = sx * 0.30
        slip_w = sx - heavy_w
        sign = 1.0 if float(com_offset[0]) > 0.0 else -1.0
        heavy_cx = sign * (0.5 * sx - 0.5 * heavy_w)
        slip_cx = -sign * (0.5 * sx - 0.5 * slip_w)
        box(stage, f"{path}/BodySlip", (slip_cx, 0.0, 0.0), (slip_w, sy, sz), mat_mid)
        box(stage, f"{path}/BodyHeavy", (heavy_cx, 0.0, 0.0), (heavy_w, sy, sz), mat_ends)
    else:
        box(stage, f"{path}/Body", (0, 0, 0), size, mat_ends)
    return root


class TareSpringScale(SpringScale):
    """Physical electronic scale with TARE button — requires placing bowl -> pressing TARE (0.00 kg) -> adding target net weight!"""

    def __init__(
        self,
        stage,
        path: str,
        base_pos: Sequence[float],
        tare_btn_xy: tuple[float, float],
        plate_size: tuple[float, float] = (0.18, 0.18),
        spring_k: float = 980.0,
        ok_range_kg: tuple[float, float] = (0.22, 0.36),
        min_tare_kg: float = 0.25,
        max_kg: float = 1.4,
        plate_tilt_deg: float = 5.0,
    ):
        super().__init__(stage, path, base_pos, plate_size=plate_size, spring_k=spring_k, ok_range_kg=ok_range_kg, max_kg=max_kg)
        if abs(plate_tilt_deg) > 0.1:
            # Subtle tilt so bare rolling spheres roll straight off the scale plate while flat-bottomed high-friction bowls sit rock-solid!
            plate_geom = stage.GetPrimAtPath(f"{path}/Plate")
            if plate_geom.IsValid():
                transform(plate_geom, (0, 0, 0), euler_xyz_quat(math.radians(plate_tilt_deg), 0.0, 0.0), scale=(plate_size[0], plate_size[1], 0.012))
        self.min_tare_kg = float(min_tare_kg)
        self.tare_offset_kg = 0.0
        self.tared = False
        self.raw_kg = 0.0
        self.net_kg = 0.0
        m_cyan = material(stage, f"{path.split('/')[-1]}_TareCap", (0.12, 0.58, 0.92), friction=1.0)
        self.tare_btn = SpringPushButton(stage, f"{path}_TareBtn", (tare_btn_xy[0], tare_btn_xy[1], base_z := base_pos[2]), radius=0.026, cap_mat=m_cyan)
        self._last_key = ""

    def update(self, allow_tare: bool = True) -> tuple[float, bool, bool]:
        raw = -self.plate.displacement()
        disp = max(0.0, raw - self.tare_disp)
        self.raw_kg = max(0.0, disp * self.spring_k / 9.81)
        if allow_tare and self.tare_btn.is_pressed(0.008) and self.raw_kg >= self.min_tare_kg:
            self.tare_offset_kg = self.raw_kg
            self.tared = True
        self.net_kg = max(0.0, self.raw_kg - self.tare_offset_kg)
        self.measured_kg = self.net_kg
        lo, hi = self.ok_range_kg
        in_ok = lo <= self.net_kg <= hi
        bucket = int(round(min(self.max_kg, self.net_kg) / 0.05))
        key = f"{int(self.tared)}_{bucket}_{int(in_ok)}"
        if key != self._last_key:
            self._last_key = key
            if in_ok:
                label, bg = "OK", (18, 128, 48)
            elif self.net_kg < lo:
                label, bg = ("TARE 0" if self.tared else "LOW"), (28, 92, 160) if self.tared else (120, 32, 32)
            else:
                label, bg = "OVER", (175, 25, 25)
            prefix = "NET" if self.tared else "RAW"
            img = render_status_banner(
                label,
                bg,
                subtitle=f"{prefix} {self.net_kg:.2f} kg",
                bar_frac=self.net_kg / self.max_kg,
                bar_ok_range=(lo / self.max_kg, hi / self.max_kg),
            )
            self.panel.set_dynamic_image(key, img)
        return self.net_kg, in_ok, self.tared


class BoundConveyor:
    """Motorized conveyor sled with high-force position hold & optional FixedJoint binding parcel+pad (anti-push-cheat!)."""

    def __init__(
        self,
        stage,
        prefix: str,
        start_xyz: Sequence[float],
        travel_x: float = 0.56,
        pad_size: tuple[float, float, float] = (0.13, 0.14, 0.014),
        speed_mps: float = 0.22,
        bind_prim=None,
    ):
        self.stage = stage
        self.travel_x = float(travel_x)
        self.speed_mps = float(speed_mps)
        self.motor_pos = 0.0
        pfx = prefix.split("/")[-1]
        m_belt = material(stage, f"{pfx}_BeltPad", (0.16, 0.18, 0.20), friction=1.3)
        self.sled = SlidingMechanism(
            stage, f"{prefix}_Sled", None, start_xyz,
            axis="X", limits=(0.0, self.travel_x), mass=1.2,
            stiffness=2800.0, damping=140.0, max_force=420.0,
        )
        box(stage, f"{prefix}_Sled/Pad", (0.0, 0.0, 0.0), pad_size, m_belt)
        self.bind_joint = None
        if bind_prim is not None:
            p_b, _ = get_prim_world_pose(bind_prim)
            sx, sy, sz = start_xyz
            rel = (float(p_b[0] - sx), float(p_b[1] - sy), float(p_b[2] - sz))
            self.bind_joint = joint(
                stage, UsdPhysics.FixedJoint, f"{prefix}_BindParcel",
                str(self.sled.body.GetPath()), str(bind_prim.GetPath()),
                rel, (0.0, 0.0, 0.0),
            )
            self.bind_joint.CreateCollisionEnabledAttr(False)

    def step(self, dt: float, drive_active: bool) -> float:
        if drive_active:
            self.motor_pos = min(self.travel_x, self.motor_pos + self.speed_mps * dt)
        # Hard lockstep prismatic limits around motor_pos make manual push bypass physically impossible (< 2 mm)!
        lo = max(0.0, self.motor_pos - 0.002)
        hi = min(self.travel_x, self.motor_pos + 0.002)
        self.sled.set_limits(lo, hi)
        self.sled.set_target(self.motor_pos, stiffness=2800.0, damping=140.0)
        return self.sled.displacement()


class RotatableCarousel:
    """Single-exit enclosed turntable (lazy susan) — rotate perimeter pegs ~180 deg to bring rear object to front exit!"""

    def __init__(
        self,
        stage,
        prefix: str,
        center_xy: tuple[float, float],
        base_z: float = 0.75,
        radius: float = 0.135,
        wall_h: float = 0.16,
        locked: bool = False,
    ):
        self.stage = stage
        self.center_xy = center_xy
        self.radius = float(radius)
        cx, cy = center_xy
        pfx = prefix.split("/")[-1]
        m_disk = material(stage, f"{pfx}_Disk", (0.62, 0.45, 0.28), friction=1.15, roughness=0.45)
        m_peg = material(stage, f"{pfx}_Peg", (0.94, 0.62, 0.10), friction=1.25)
        m_gl = material(stage, f"{pfx}_Glass", (0.76, 0.90, 0.96), opacity=0.32, friction=0.25)

        # Static 240-deg glass wall enclosure with wide front-right exit open (leaving angle in [-112, +20] deg open!)
        for i, ang_deg in enumerate([36, 78, 120, 162, 202, 236]):
            rad = math.radians(ang_deg)
            wr = radius + 0.018
            wx = cx + wr * math.cos(rad)
            wy = cy + wr * math.sin(rad)
            box(stage, f"{prefix}_Wall{i}", (wx, wy, base_z + wall_h / 2), (0.012, 0.115, wall_h), m_gl, orientation=yaw_quat(rad))
        # Rear transparent roof covering ONLY y >= cy + 0.015 (100% blocks vertical lift of rear target at cy+0.072 while leaving front pegs wide open!)
        box(stage, f"{prefix}_Roof", (cx, cy + 0.088, base_z + wall_h + 0.007), (radius * 2.25, radius * 1.12, 0.014), m_gl)

        # Rotating turntable disk (free revolute around Z) with 6 tall perimeter upright turn-pegs + rear pocket!
        lims = (-4.0, 4.0) if locked else (-720.0, 720.0)
        self.disk = HingedMechanism(
            stage, f"{prefix}_Turntable", None, (cx, cy, base_z + 0.012),
            axis="Z", limits_deg=lims, mass=0.60, stiffness=0.0, damping=0.14, max_force=8.0,
        )
        cylinder(stage, f"{prefix}_Turntable/Platter", (0, 0, 0), radius, 0.018, "Z", m_disk)
        # 6 tall grab pegs every 60 deg so there is ALWAYS an unobstructed peg in the open front arc [-85, -20] deg!
        for idx, deg in enumerate([-30, -90, 30, 90, 150, 210]):
            r_peg = radius - 0.016
            rad = math.radians(deg)
            cylinder(stage, f"{prefix}_Turntable/Peg{idx}", (r_peg * math.cos(rad), r_peg * math.sin(rad), 0.044), 0.012, 0.068, "Z", m_peg)
        # Low cradle pocket at local (0, +0.075) keeping target centered as disk rotates!
        box(stage, f"{prefix}_Turntable/PocketL", (-0.044, +0.072, 0.020), (0.008, 0.072, 0.024), m_disk)
        box(stage, f"{prefix}_Turntable/PocketR", (+0.044, +0.072, 0.020), (0.008, 0.072, 0.024), m_disk)
        box(stage, f"{prefix}_Turntable/PocketB", (0.0, +0.106, 0.020), (0.088, 0.008, 0.024), m_disk)

    def unlock(self):
        # PhysX revolute limits MUST use finite large bounds (float('-inf') does NOT unlock a limited joint!)
        self.disk.joint.GetLowerLimitAttr().Set(-720.0)
        self.disk.joint.GetUpperLimitAttr().Set(720.0)

    def angle_deg(self) -> float:
        return self.disk.angle_deg()


class DovetailSlideBox:
    """Wooden/metal box whose lid is trapped under overhanging side dovetail rails — vertical lift fails, must slide horizontally!"""

    def __init__(
        self,
        stage,
        prefix: str,
        center_xy: tuple[float, float],
        base_z: float = 0.75,
        size: tuple[float, float, float] = (0.18, 0.16, 0.10),
        slide_axis: str = "X",
        slide_range: tuple[float, float] = (-0.17, 0.0),
        box_color: tuple[float, float, float] = (0.56, 0.38, 0.22),
        lid_color: tuple[float, float, float] = (0.72, 0.52, 0.32),
        open_initially: bool = False,
    ):
        self.stage = stage
        cx, cy = center_xy
        sx, sy, sz = max(float(size[0]), 0.185), max(float(size[1]), 0.175), min(float(size[2]), 0.072)
        pfx = prefix.split("/")[-1]
        m_box = material(stage, f"{pfx}_Box", box_color, friction=0.80)
        m_lid = material(stage, f"{pfx}_Lid", lid_color, friction=1.15)
        m_rail = material(stage, f"{pfx}_Rail", (0.28, 0.30, 0.34), metallic=0.65)
        m_grip = material(stage, f"{pfx}_Grip", (0.18, 0.20, 0.24), friction=1.35)

        t = 0.012
        box(stage, f"{prefix}_Base", (cx, cy, base_z + 0.005), (sx, sy, 0.010), m_box)
        box(stage, f"{prefix}_Front", (cx, cy - sy / 2 + t / 2, base_z + sz / 2), (sx, t, sz), m_box)
        box(stage, f"{prefix}_Back", (cx, cy + sy / 2 - t / 2, base_z + sz / 2), (sx, t, sz), m_box)
        box(stage, f"{prefix}_Left", (cx - sx / 2 + t / 2, cy, base_z + sz / 2), (t, sy, sz), m_box)
        box(stage, f"{prefix}_Right", (cx + sx / 2 - t / 2, cy, base_z + sz / 2), (t, sy, sz), m_box)
        # Overhanging dovetail retention rails along the non-sliding sides (visually & physically lock vertical lift!)
        if slide_axis == "X":
            box(stage, f"{prefix}_RailF", (cx, cy - sy / 2 + 0.008, base_z + sz + 0.018), (sx + 0.01, 0.016, 0.010), m_rail)
            box(stage, f"{prefix}_RailB", (cx, cy + sy / 2 - 0.008, base_z + sz + 0.018), (sx + 0.01, 0.016, 0.010), m_rail)
        else:
            box(stage, f"{prefix}_RailL", (cx - sx / 2 + 0.008, cy, base_z + sz + 0.018), (0.016, sy + 0.01, 0.010), m_rail)
            box(stage, f"{prefix}_RailR", (cx + sx / 2 - 0.008, cy, base_z + sz + 0.018), (0.016, sy + 0.01, 0.010), m_rail)

        init_off = slide_range[0] if (open_initially and abs(slide_range[0]) > abs(slide_range[1])) else (slide_range[1] if open_initially else 0.0)
        self.lid = SlidingMechanism(
            stage, f"{prefix}_SlideLid", None, (cx, cy, base_z + sz + 0.007),
            axis=slide_axis, limits=slide_range, mass=0.18, damping=5.0, initial_offset=init_off,
        )
        box(stage, f"{prefix}_SlideLid/Panel", (0, 0, 0), (sx - 0.008, sy - 0.008, 0.012), m_lid)
        # Low-profile finger grip cleat on top of lid (looks like a lift knob -> vertical pull fails; horizontal slide glides!)
        box(stage, f"{prefix}_SlideLid/Grip", (0, 0, 0.018), (0.044, 0.036, 0.024), m_grip)

    def open_dist(self) -> float:
        return abs(self.lid.displacement())


# ---------------------------------------------------------------------------
# Decoupled Tool & Valve Primitives (Open-End Wrench, Mallet, High-Torque Rotary Valve)
# ---------------------------------------------------------------------------

def build_open_wrench(
    stage,
    path: str,
    pos: Sequence[float],
    handle_len: float,
    jaw_gap: float,
    jaw_depth: float,
    thickness: float,
    mass: float,
    mat,
    handle_mat=None,
    orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
):
    """Chunky open-end wrench lying in XY: U-jaw opens toward +Y, long handle extends along -Y."""
    root = rigid_body(stage, path, pos, mass, orientation=orientation, linear_damping=0.06, angular_damping=0.08)
    jaw_wall = 0.022
    outer_w = jaw_gap + 2.0 * jaw_wall
    box(stage, f"{path}/Handle", (0.0, -handle_len / 2.0, 0.0), (0.036, handle_len, thickness), handle_mat or mat)
    box(stage, f"{path}/JawBack", (0.0, jaw_wall / 2.0, 0.0), (outer_w, jaw_wall, thickness * 1.15), mat)
    px = jaw_gap / 2.0 + jaw_wall / 2.0
    py = jaw_wall + jaw_depth / 2.0
    box(stage, f"{path}/JawLeft", (-px, py, 0.0), (jaw_wall, jaw_depth, thickness * 1.15), mat)
    box(stage, f"{path}/JawRight", (+px, py, 0.0), (jaw_wall, jaw_depth, thickness * 1.15), mat)
    return root


def build_mallet(
    stage,
    path: str,
    pos: Sequence[float],
    handle_len: float,
    head_len: float,
    head_r: float,
    mass: float,
    head_mat,
    handle_mat,
    orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
):
    """Chunky workshop mallet distractor."""
    root = rigid_body(stage, path, pos, mass, orientation=orientation)
    box(stage, f"{path}/Handle", (0.0, -handle_len / 2.0, 0.0), (0.034, handle_len, 0.034), handle_mat)
    cylinder(stage, f"{path}/Head", (0.0, 0.02, 0.0), head_r, head_len, "X", head_mat)
    return root


class HighTorqueRotaryValve:
    """High-torque rotary valve lock requiring a properly sized open-end wrench to break torque and rotate past unlock_deg."""

    def __init__(
        self,
        stage,
        path: str,
        hub_world: Sequence[float],
        style: str = "square_boss",
        boss_w: float = 0.052,
        unlock_deg: float = 56.0,
        hub_mat=None,
        accent_mat=None,
    ):
        self.stage = stage
        self.path = path
        self.hub_world = np.array(hub_world, dtype=np.float64)
        self.style = style
        self.unlock_deg = float(unlock_deg)
        hm = hub_mat or material(stage, f"ValveHub_{path.split('/')[-1]}", (0.28, 0.30, 0.34), friction=0.45, metallic=0.75, roughness=0.35)
        am = accent_mat or material(stage, f"ValveAcc_{path.split('/')[-1]}", (0.86, 0.24, 0.14), friction=0.50, metallic=0.3, roughness=0.40)

        self.hinge = HingedMechanism(
            stage, path, None, hub_world, axis="Z",
            limits_deg=(-120.0, 120.0), mass=0.45,
            stiffness=8000.0, damping=400.0, max_force=5000.0, target_deg=0.0,
        )
        cylinder(stage, f"{path}/Collar", (0, 0, -0.012), 0.044, 0.024, "Z", hm)
        if style == "square_boss":
            box(stage, f"{path}/Boss", (0, 0, 0.018), (boss_w, boss_w, 0.036), am)
        else:
            slot_w = 0.048
            lug_w = 0.020
            box(stage, f"{path}/LugLeft", (-(slot_w / 2.0 + lug_w / 2.0), 0.0, 0.024), (lug_w, 0.068, 0.048), am)
            box(stage, f"{path}/LugRight", (+(slot_w / 2.0 + lug_w / 2.0), 0.0, 0.024), (lug_w, 0.068, 0.048), am)
            box(stage, f"{path}/CapFloor", (0.0, 0.0, 0.004), (slot_w + 2 * lug_w, 0.068, 0.010), hm)

        self.engaged_tool: str | None = None
        self.unlocked = False
        self._drive_is_locked = True

    def update(self, valid_tools: Sequence[tuple[str, object, float]]) -> bool:
        engaged = None
        for name, prim, max_d in valid_tools:
            pts = [get_prim_world_pose(prim)[0]]
            for child in prim.GetChildren():
                if child.GetName() in ("JawBack", "JawLeft", "JawRight", "Body", "Shaft"):
                    pts.append(get_prim_world_pose(child)[0])
            min_d = min(float(np.linalg.norm(pt[:2] - self.hub_world[:2])) for pt in pts)
            min_dz = min(abs(float(pt[2] - (self.hub_world[2] + 0.020))) for pt in pts)
            if min_d <= max_d and min_dz <= 0.065:
                engaged = name
                break
        self.engaged_tool = engaged
        if not self.unlocked:
            want_lock = engaged is None
            if want_lock != self._drive_is_locked:
                self._drive_is_locked = want_lock
                if want_lock:
                    cur = self.hinge.angle_deg()
                    self.hinge.set_drive(stiffness=8000.0, damping=400.0, target_deg=cur, max_force=5000.0)
                else:
                    self.hinge.set_drive(stiffness=1e-4, damping=0.10, target_deg=0.0, max_force=0.05)
            if abs(self.hinge.angle_deg()) >= self.unlock_deg and engaged is not None:
                self.unlocked = True
                self._drive_is_locked = False
                self.hinge.set_drive(stiffness=1e-4, damping=0.25, target_deg=self.hinge.angle_deg(), max_force=0.05)
        return self.unlocked

