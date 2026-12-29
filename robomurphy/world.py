"""Standard Dual Franka Panda tabletop world (240 Hz physics, 30 Hz control, 4 robot cameras + overview)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux

from robomurphy.sim.primitives import box, material, transform
from robomurphy.sim.robot import DualFrankaTabletop, GRIPPER_OPEN, IKFailure, TABLE_Z

PHYSICS_HZ = 240
CONTROL_HZ = 30
SUBSTEPS = PHYSICS_HZ // CONTROL_HZ

TABLE_W = 1.44
TABLE_D = 0.90
TABLE_X0, TABLE_X1 = -TABLE_W / 2.0, TABLE_W / 2.0
TABLE_Y0, TABLE_Y1 = -0.08, TABLE_D - 0.08  # [-0.08, +0.82]


class MurphyWorld:
    """Isaac Sim 5.1 tabletop environment hosting Dual Franka Panda + task scene + 1-Main / 2-Wrist cameras."""

    def __init__(
        self,
        asset_usd: str,
        build_fn: Callable[["MurphyWorld"], None] | None = None,
        table_friction: float = 0.55,
        table_color: tuple[float, float, float] = (0.72, 0.65, 0.56),
        enable_cameras: bool = True,
        main_res: tuple[int, int] = (960, 540),
        wrist_res: tuple[int, int] = (480, 320),
        pathtracing: bool = False,
        pt_spp: int = 32,
    ):
        from isaacsim.core.api import World

        self.asset_usd = str(asset_usd)
        self.enable_cameras = enable_cameras
        self.main_res = main_res
        self.wrist_res = wrist_res
        self.pathtracing = pathtracing
        self.pt_spp = int(pt_spp)
        self.world = World(
            stage_units_in_meters=1.0,
            physics_dt=1.0 / PHYSICS_HZ,
            rendering_dt=1.0 / CONTROL_HZ,
        )
        self.stage = self.world.stage
        self.time_s = 0.0
        self.step_callbacks: list[Callable[[float], None]] = []
        self.cameras: dict[str, object] = {}

        # Ground, studio lights, and standard guarded workbench
        self._build_environment(table_friction=table_friction, table_color=table_color)
        self.robot = DualFrankaTabletop(self.world, self.asset_usd)

        # Let task/test populate objects before world.reset()
        if build_fn is not None:
            build_fn(self)

        self.world.reset()
        self.robot.initialize()
        if self.enable_cameras:
            self._configure_renderer()
            self._init_cameras()

        # Settle initial physics cleanly for 0.2 s
        for _ in range(6):
            self.step()

    def _configure_renderer(self):
        """Configure cinema-grade ACES tonemapping and optional high-sample RTX PathTracing + OptiX denoiser."""
        try:
            import carb.settings

            s = carb.settings.get_settings()
            # ACES Filmic tonemap + crisp exposure for rich photorealism
            s.set("/rtx/post/tonemap/op", 6)
            s.set("/rtx/post/histogram/enabled", True)
            s.set("/rtx/post/aa/op", 3)
            if self.pathtracing:
                s.set("/rtx/rendermode", "PathTracing")
                s.set("/rtx/pathtracing/spp", max(8, self.pt_spp))
                s.set("/rtx/pathtracing/totalSpp", max(16, self.pt_spp))
                s.set("/rtx/pathtracing/maxBounces", 4)
                s.set("/rtx/pathtracing/maxSpecularAndTransmissionBounces", 6)
                s.set("/rtx/pathtracing/optixDenoiser/enabled", True)
                s.set("/rtx/pathtracing/fireflyFilter/enable", True)
            else:
                s.set("/rtx/rendermode", "RayTracedLighting")
        except Exception:
            pass

    def _build_environment(self, table_friction: float, table_color: tuple[float, float, float]):
        # Clean balanced studio lighting (later upgraded per theme by realism.py)
        dome = UsdLux.DomeLight.Define(self.stage, "/World/Lights/DomeLight")
        dome.CreateIntensityAttr(240.0)
        dome.CreateColorAttr(Gf.Vec3f(0.95, 0.96, 0.98))

        key = UsdLux.RectLight.Define(self.stage, "/World/Lights/OverheadKey")
        key.CreateWidthAttr(1.6)
        key.CreateHeightAttr(1.0)
        key.CreateIntensityAttr(3200.0)
        key.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.95))
        transform(key.GetPrim(), (0.0, 0.35, TABLE_Z + 1.45))

        # Room floor + subtle back wall
        floor_m = material(self.stage, "StudioFloor", (0.28, 0.30, 0.33), friction=0.9, roughness=0.75)
        wall_m = material(self.stage, "StudioWall", (0.82, 0.83, 0.85), friction=0.7, roughness=0.85)
        box(self.stage, "/World/Environment/Floor", (0.0, 0.4, -0.05), (6.0, 6.0, 0.10), floor_m)
        box(self.stage, "/World/Environment/BackWall", (0.0, 1.35, 1.35), (6.0, 0.10, 2.8), wall_m)
        box(self.stage, "/World/Environment/LeftWall", (-2.2, 0.4, 1.35), (0.10, 4.0, 2.8), wall_m)
        box(self.stage, "/World/Environment/RightWall", (2.2, 0.4, 1.35), (0.10, 4.0, 2.8), wall_m)

        # Standard guarded workbench slab + legs
        self.table_mat = material(
            self.stage,
            "WorkbenchTop",
            table_color,
            friction=table_friction,
            roughness=0.52,
            friction_combine="average",
        )
        rail_m = material(self.stage, "WorkbenchRail", (0.22, 0.24, 0.27), friction=0.6, roughness=0.45, metallic=0.3)
        leg_m = material(self.stage, "WorkbenchLeg", (0.18, 0.19, 0.21), friction=0.6, roughness=0.4, metallic=0.5)

        slab_t = 0.05
        cy = 0.5 * (TABLE_Y0 + TABLE_Y1)
        box(self.stage, "/World/Workbench/Top", (0.0, cy, TABLE_Z - slab_t / 2.0), (TABLE_W, TABLE_D, slab_t), self.table_mat)
        for lx in (-0.64, 0.64):
            for ly in (0.02, 0.72):
                box(self.stage, f"/World/Workbench/Leg_{lx:+.2f}_{ly:+.2f}".replace(".", "_").replace("+", "p").replace("-", "m"),
                    (lx, ly, (TABLE_Z - slab_t) / 2.0), (0.06, 0.06, TABLE_Z - slab_t), leg_m)

        # Protective 4.5 cm guardrails on Left, Right, Back (guarantee zero permanent drop-off!)
        rh = 0.045
        rt = 0.020
        box(self.stage, "/World/Workbench/RailBack", (0.0, TABLE_Y1 + rt / 2.0, TABLE_Z + rh / 2.0), (TABLE_W + 2 * rt, rt, rh), rail_m)
        box(self.stage, "/World/Workbench/RailLeft", (TABLE_X0 - rt / 2.0, cy, TABLE_Z + rh / 2.0), (rt, TABLE_D, rh), rail_m)
        box(self.stage, "/World/Workbench/RailRight", (TABLE_X1 + rt / 2.0, cy, TABLE_Z + rh / 2.0), (rt, TABLE_D, rh), rail_m)

    def _aim_camera(self, camera, eye: Sequence[float], target: Sequence[float], fovy_deg: float = 55.0):
        xf = UsdGeom.Xformable(self.stage.GetPrimAtPath(camera.prim_path))
        xf.ClearXformOpOrder()
        mat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)), Gf.Vec3d(0, 0, 1)).GetInverse()
        xf.AddTransformOp().Set(mat)
        camera.set_clipping_range(0.02, 50.0)
        camera.set_focal_length(camera.get_vertical_aperture() / (2.0 * math.tan(math.radians(fovy_deg) / 2.0)))

    def _init_cameras(self):
        import time
        from isaacsim.sensors.camera import Camera

        # 1 Large Panoramic Main Front View elevated cleanly inside the 72 cm corridor (minimal arm foreground, full room backdrop!)
        mw, mh = self.main_res
        main_cam = Camera("/World/Cameras/MainFront", resolution=(mw, mh))
        main_cam.initialize()
        self._aim_camera(main_cam, (0.0, -0.26, TABLE_Z + 0.96), (0.0, 0.44, TABLE_Z + 0.08), 54.0)
        self.cameras["main_front"] = main_cam

        # 2 Wrist Views (left_wrist + right_wrist) mounted on panda_hand
        ww, wh = self.wrist_res
        for name, prim_path, pos, quat, fovy in self.robot.camera_specs:
            cam = Camera(prim_path, resolution=(ww, wh))
            cam.initialize()
            transform(self.stage.GetPrimAtPath(prim_path), pos, quat)
            cam.set_clipping_range(0.01, 50.0)
            cam.set_focal_length(cam.get_vertical_aperture() / (2.0 * math.tan(math.radians(fovy) / 2.0)))
            self.cameras[name] = cam

        # Warm up renderer until every camera produces valid RGB frames
        deadline = time.monotonic() + 300.0
        while not all(
            getattr(cam.get_rgba(), "ndim", 0) == 3 and cam.get_rgba().shape[0] > 0
            for cam in self.cameras.values()
        ):
            if time.monotonic() > deadline:
                raise RuntimeError("Cameras failed to produce RGB frames before timeout")
            self.world.render()
            time.sleep(0.02)

    def step(
        self,
        left_arm: np.ndarray | None = None,
        left_grip: float | None = None,
        right_arm: np.ndarray | None = None,
        right_grip: float | None = None,
        render: bool = False,
    ):
        """Advance one 30 Hz control step (8 x 240 Hz PhysX substeps)."""
        self.robot.apply(left_arm=left_arm, left_grip=left_grip, right_arm=right_arm, right_grip=right_grip)
        dt_sub = 1.0 / PHYSICS_HZ
        for k in range(SUBSTEPS):
            for cb in self.step_callbacks:
                cb(dt_sub)
            self.world.step(render=(render and k == SUBSTEPS - 1))
            self.time_s += dt_sub

    def wait(self, seconds: float, render: bool = False):
        frames = max(1, int(round(seconds * CONTROL_HZ)))
        for _ in range(frames):
            self.step(render=render)

    def set_grippers(self, left_width_m: float | None = None, right_width_m: float | None = None, seconds: float = 0.45, render: bool = False):
        lg = None if left_width_m is None else float(left_width_m) / 2.0
        rg = None if right_width_m is None else float(right_width_m) / 2.0
        frames = max(1, int(round(seconds * CONTROL_HZ)))
        for _ in range(frames):
            self.step(left_grip=lg, right_grip=rg, render=render)

    def move_arms_ik(
        self,
        left_target: tuple[Sequence[float], Sequence[float] | None] | None = None,
        right_target: tuple[Sequence[float], Sequence[float] | None] | None = None,
        seconds: float = 1.0,
        render: bool = False,
        on_frame: Callable[[], None] | None = None,
    ) -> dict[str, str]:
        """Interpolate left and/or right gripper poses via continuous 14-DoF IK joint trajectories."""
        from scipy.spatial.transform import Rotation, Slerp

        frames = max(1, int(round(seconds * CONTROL_HZ)))
        status = {"left": "ok", "right": "ok"}
        plans = {}
        for side, spec in (("left", left_target), ("right", right_target)):
            if spec is None:
                continue
            t_pos, t_quat = spec
            arm = self.robot.arms[side]
            s_pos, s_R = arm.hand_pose()
            s_rot = Rotation.from_matrix(s_R)
            if t_quat is None:
                e_rot = s_rot
            else:
                # wxyz -> xyzw
                e_rot = Rotation.from_quat([t_quat[1], t_quat[2], t_quat[3], t_quat[0]])
            slerp = Slerp([0.0, 1.0], Rotation.concatenate([s_rot, e_rot]))
            plans[side] = (s_pos, np.asarray(t_pos, dtype=np.float64), slerp, arm.joint_positions().copy())

        q_cmd = {
            "left": self.robot.left.commanded_arm.copy(),
            "right": self.robot.right.commanded_arm.copy(),
        }
        for i in range(frames):
            frac = (i + 1) / frames
            for side, (sp, ep, slerp, ws) in plans.items():
                if status[side] != "ok":
                    continue
                wp = sp + frac * (ep - sp)
                rq = slerp([frac])[0].as_quat()
                wq = np.array([rq[3], rq[0], rq[1], rq[2]], dtype=np.float64)
                try:
                    q_sol = self.robot.arms[side].solve_ik(wp, wq, warm_start=q_cmd[side])
                    q_cmd[side] = q_sol
                except IKFailure:
                    status[side] = "unreachable"
            self.step(left_arm=q_cmd["left"], right_arm=q_cmd["right"], render=render)
            if on_frame is not None:
                on_frame()

        # Let rate-limited commanded targets & PD drives finish converging to the final waypoint (up to 24 frames = 0.8 s)
        for _ in range(24):
            done = True
            for side in plans:
                if status[side] != "ok":
                    continue
                arm = self.robot.arms[side]
                if np.max(np.abs(arm.commanded_arm - q_cmd[side])) > 0.015 or np.max(np.abs(arm.joint_positions() - q_cmd[side])) > 0.035:
                    done = False
                    break
            if done:
                break
            self.step(left_arm=q_cmd["left"], right_arm=q_cmd["right"], render=render)
            if on_frame is not None:
                on_frame()
        return status

    def move_joints_delta(
        self,
        left_delta: Sequence[float] | None = None,
        right_delta: Sequence[float] | None = None,
        seconds: float = 0.8,
        render: bool = False,
        on_frame: Callable[[], None] | None = None,
    ):
        """Directly drive 14-DoF joint targets smoothly by delta radians."""
        frames = max(1, int(round(seconds * CONTROL_HZ)))
        ql0 = self.robot.left.joint_positions()
        qr0 = self.robot.right.joint_positions()
        ql1 = ql0 if left_delta is None else ql0 + np.asarray(left_delta, dtype=np.float64)
        qr1 = qr0 if right_delta is None else qr0 + np.asarray(right_delta, dtype=np.float64)
        for i in range(frames):
            frac = (i + 1) / frames
            self.step(
                left_arm=ql0 + frac * (ql1 - ql0),
                right_arm=qr0 + frac * (qr1 - qr0),
                render=render,
            )
            if on_frame is not None:
                on_frame()

    def render_views(self, names: Sequence[str] = ("main_front", "left_wrist", "right_wrist"), flush_frames: int | None = None) -> dict[str, np.ndarray]:
        if not self.enable_cameras:
            return {}
        # Flush the multi-frame RTX/PathTracing render queue so buffers match the exact live PhysX state
        n_flush = flush_frames if flush_frames is not None else (10 if self.pathtracing else 6)
        self.world.step(render=True)
        for _ in range(n_flush):
            self.world.render()
        out = {}
        for n in names:
            if n in self.cameras:
                rgba = self.cameras[n].get_rgba()
                out[n] = np.asarray(rgba[:, :, :3], dtype=np.uint8)
        return out

    def render_grid_image(self, include_overview: bool = False, high_quality_pt: bool = False, flush_frames: int | None = None) -> Image.Image:
        """Compose the canonical 1-Large-Main + 2-Wrist layout:
        Top: main_front (960 x 540)
        Bottom: left_wrist (480 x 320) | right_wrist (480 x 320)
        Total: 960 x 860 with subtle 2 px dividers and crisp corner labels.
        """
        from PIL import ImageDraw

        if high_quality_pt and not self.pathtracing:
            old_pt = self.pathtracing
            self.pathtracing = True
            self._configure_renderer()
            views = self.render_views(("main_front", "left_wrist", "right_wrist"), flush_frames=flush_frames or 12)
            self.pathtracing = old_pt
            self._configure_renderer()
        else:
            views = self.render_views(("main_front", "left_wrist", "right_wrist"), flush_frames=flush_frames)

        main_im = Image.fromarray(views["main_front"])
        lw_im = Image.fromarray(views["left_wrist"])
        rw_im = Image.fromarray(views["right_wrist"])
        mw, mh = main_im.size
        half_w = mw // 2
        wh = lw_im.size[1]
        if lw_im.size != (half_w, wh):
            lw_im = lw_im.resize((half_w, wh), Image.LANCZOS)
        if rw_im.size != (mw - half_w, wh):
            rw_im = rw_im.resize((mw - half_w, wh), Image.LANCZOS)

        canvas = Image.new("RGB", (mw, mh + wh), (18, 20, 24))
        canvas.paste(main_im, (0, 0))
        canvas.paste(lw_im, (0, mh))
        canvas.paste(rw_im, (half_w, mh))

        draw = ImageDraw.Draw(canvas)
        # Subtle clean dividers between the 3 views
        draw.line([(0, mh), (mw, mh)], fill=(26, 28, 34), width=2)
        draw.line([(half_w, mh), (half_w, mh + wh)], fill=(26, 28, 34), width=2)
        # Clean non-intrusive translucent-style corner badges
        for (x0, y0, label) in (
            (8, 8, "MAIN VIEW"),
            (8, mh + 8, "LEFT WRIST"),
            (half_w + 8, mh + 8, "RIGHT WRIST"),
        ):
            bw = 8 * len(label) + 12
            draw.rectangle([x0, y0, x0 + bw, y0 + 20], fill=(16, 18, 22))
            draw.text((x0 + 6, y0 + 4), label, fill=(235, 240, 245))
        return canvas

    def close(self):
        import omni.usd
        from isaacsim.core.api import SimulationContext, World

        self.step_callbacks.clear()
        self.cameras.clear()
        try:
            self.world.stop()
        except Exception:
            pass
        try:
            self.world.clear()
        except Exception:
            pass
        World.clear_instance()
        SimulationContext.clear_instance()
        omni.usd.get_context().new_stage()
