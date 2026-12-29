"""Dual Franka Panda Tabletop robot (14-DoF arm joint control + 2 parallel grippers + Lula IK)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

try:
    from pxr import PhysxSchema
except ImportError:
    PhysxSchema = None

from robomurphy.sim.primitives import box, cylinder, joint, material, transform, yaw_quat

TABLE_Z = 0.75
LEFT_MOUNT = np.array([-0.36, -0.05, TABLE_Z], dtype=np.float64)
RIGHT_MOUNT = np.array([+0.36, -0.05, TABLE_Z], dtype=np.float64)
MOUNT_YAW = math.pi / 2.0  # Both Frankas face +Y across the tabletop

# Clean tabletop home pose: elbow bent cleanly, gripper pointing straight down (-Z)
HOME_ARM = np.array([0.0, -0.58, 0.0, -2.28, 0.0, 1.72, 0.7854], dtype=np.float64)
GRIPPER_OPEN = 0.04   # per finger (0.08 m total)
GRIPPER_CLOSED = 0.00

# Realistic joint max efforts (N*m) so lifting <=2.5 kg works cleanly while 8.5 kg crates stall vertically,
# yet horizontal sliding on mu=0.14 (~12 N) pushes smoothly!
ARM_MAX_EFFORTS = np.array([52.0, 44.0, 52.0, 44.0, 14.0, 14.0, 14.0], dtype=np.float64)
MAX_JOINT_STEP_RAD = 0.16  # per 30 Hz control frame (~4.8 rad/s max joint slew)


class IKFailure(RuntimeError):
    """Raised when Lula IK cannot reach a requested end-effector world pose."""


class _SingleFrankaArm:
    """One fixed-base Franka Panda arm mounted on the workbench."""

    def __init__(self, world, stage, side: str, asset_usd: str, mount_pos: np.ndarray, mount_yaw: float):
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver, interface_config_loader

        self.side = side
        self.root_path = f"/World/Robots/{side.capitalize()}Franka"
        self.mount_pos = np.array(mount_pos, dtype=np.float64)
        self.mount_quat = np.array(yaw_quat(mount_yaw), dtype=np.float64)

        # Low pedestal collar visually seating panda_link0 on tabletop
        ped_mat = material(stage, f"Pedestal_{side}", (0.16, 0.18, 0.21), metallic=0.4, roughness=0.4)
        cylinder(stage, f"/World/Robots/Pedestal_{side}", (mount_pos[0], mount_pos[1], mount_pos[2] - 0.008), 0.095, 0.016, "Z", ped_mat, collision=False)

        add_reference_to_stage(str(asset_usd), self.root_path)
        root_prim = stage.GetPrimAtPath(self.root_path)
        transform(root_prim, self.mount_pos.tolist(), self.mount_quat.tolist())

        # Cleanly fix inertias, solver iterations, and contact reporting
        for prim in Usd.PrimRange(root_prim):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                mass = UsdPhysics.MassAPI(prim)
                mass.GetDiagonalInertiaAttr().Set(Gf.Vec3f(0))
                mass.GetCenterOfMassAttr().Set(Gf.Vec3f(-float("inf")))
                mass.GetPrincipalAxesAttr().Set(Gf.Quatf(0, 0, 0, 0))
                if PhysxSchema is not None:
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
                    p = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
                    p.CreateSolverPositionIterationCountAttr(32)
                    p.CreateSolverVelocityIterationCountAttr(8)
            if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
                art = PhysxSchema.PhysxArticulationAPI(prim)
                art.CreateEnabledSelfCollisionsAttr(False)
                art.CreateSolverPositionIterationCountAttr(32)
                art.CreateSolverVelocityIterationCountAttr(8)

        # Grippy finger pads with max friction combine mode (prevents tapered finger squeeze-out on normal blocks,
        # while H04 explicitly uses min-combine mu=0.03 tapered block!)
        pad = material(stage, f"FingerPad_{side}", (0.04, 0.05, 0.06), friction=1.4, friction_combine="average")
        for fside in ("left", "right"):
            gpath = f"{self.root_path}/panda_{fside}finger/geometry"
            gprim = stage.GetPrimAtPath(gpath)
            if gprim.IsValid():
                gprim.SetInstanceable(False)
                fprim = stage.GetPrimAtPath(f"{gpath}/panda_{fside}finger")
                if fprim.IsValid():
                    UsdShade.MaterialBindingAPI.Apply(fprim).Bind(pad, materialPurpose="physics")

        # Strong 45 N parallel finger drive (default asset is 7.2 N which drops 1 kg objects)
        for jname in ("panda_finger_joint1", "panda_finger_joint2"):
            jprim = stage.GetPrimAtPath(f"{self.root_path}/panda_hand/{jname}")
            if jprim.IsValid():
                fdrv = UsdPhysics.DriveAPI.Get(jprim, "linear")
                if fdrv:
                    fdrv.GetMaxForceAttr().Set(45.0)
                    fdrv.GetStiffnessAttr().Set(4000.0)
                    fdrv.GetDampingAttr().Set(80.0)

        # Crisp PD tracking gains (franka.usd defaults to overdamped 400/80) + realistic effort caps
        # so 0.1-2.5 kg lifts accurately with sub-mm tracking while 8.5 kg stalls vertically!
        for idx in range(1, 8):
            jprim = stage.GetPrimAtPath(f"{self.root_path}/panda_link{idx - 1}/panda_joint{idx}")
            if jprim.IsValid():
                adrv = UsdPhysics.DriveAPI.Get(jprim, "angular")
                if adrv:
                    adrv.GetMaxForceAttr().Set(float(ARM_MAX_EFFORTS[idx - 1]))
                    adrv.GetStiffnessAttr().Set(2400.0 if idx <= 4 else 1200.0)
                    adrv.GetDampingAttr().Set(120.0 if idx <= 4 else 60.0)

        self.articulation = world.scene.add(SingleArticulation(self.root_path, name=f"franka_{side}"))
        self.base_prim = SingleRigidPrim(f"{self.root_path}/panda_link0")
        config = interface_config_loader.load_supported_lula_kinematics_solver_config("Franka")
        self.ik = LulaKinematicsSolver(**config)
        self.commanded_arm = HOME_ARM.copy()
        self.commanded_gripper = GRIPPER_OPEN
        self.arm_indices = None
        self.finger_indices = None

    def initialize(self):
        self.base_prim.initialize()
        names = list(self.articulation.dof_names)
        self.arm_indices = np.array([names.index(f"panda_joint{i}") for i in range(1, 8)])
        self.finger_indices = np.array([names.index(f"panda_finger_joint{i}") for i in (1, 2)])
        pos = np.zeros(self.articulation.num_dof, dtype=np.float64)
        pos[self.arm_indices] = HOME_ARM
        pos[self.finger_indices] = GRIPPER_OPEN
        self.articulation.set_joints_default_state(positions=pos, velocities=np.zeros_like(pos))
        self.articulation.set_joint_positions(pos)
        self.articulation.set_joint_velocities(np.zeros_like(pos))
        self.commanded_arm = HOME_ARM.copy()
        self.commanded_gripper = GRIPPER_OPEN

    def reset(self):
        pos = np.zeros(self.articulation.num_dof, dtype=np.float64)
        pos[self.arm_indices] = HOME_ARM
        pos[self.finger_indices] = GRIPPER_OPEN
        self.articulation.set_joint_positions(pos)
        self.articulation.set_joint_velocities(np.zeros_like(pos))
        self.commanded_arm = HOME_ARM.copy()
        self.commanded_gripper = GRIPPER_OPEN

    def joint_positions(self) -> np.ndarray:
        return np.asarray(self.articulation.get_joint_positions()[self.arm_indices], dtype=np.float64)

    def joint_velocities(self) -> np.ndarray:
        return np.asarray(self.articulation.get_joint_velocities()[self.arm_indices], dtype=np.float64)

    def gripper_width(self) -> float:
        return float(np.sum(self.articulation.get_joint_positions()[self.finger_indices]))

    def hand_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (world_pos[3], world_rot_matrix[3,3]) of the gripper center frame."""
        bp, bq = self.base_prim.get_world_pose()
        self.ik.set_robot_base_pose(bp, bq)
        pos, rot = self.ik.compute_forward_kinematics("right_gripper", self.joint_positions())
        return np.asarray(pos, dtype=np.float64), np.asarray(rot, dtype=np.float64)

    def solve_ik(
        self,
        target_pos: Sequence[float],
        target_quat_wxyz: Sequence[float] | None = None,
        warm_start: np.ndarray | None = None,
    ) -> np.ndarray:
        bp, bq = self.base_prim.get_world_pose()
        self.ik.set_robot_base_pose(bp, bq)
        ws = self.joint_positions() if warm_start is None else np.asarray(warm_start, dtype=np.float64)
        tp = np.asarray(target_pos, dtype=np.float64)
        tq = None if target_quat_wxyz is None else np.asarray(target_quat_wxyz, dtype=np.float64)
        # Try current warm_start first (staying in same continuous IK branch), then pick the closest fallback branch
        for seed, ptol, otol in (
            (ws, 0.005, 0.08),
            (ws, 0.008, 0.12),
            (ws, 0.012, 0.16),
        ):
            q_res, ok = self.ik.compute_inverse_kinematics(
                "right_gripper",
                tp,
                tq,
                warm_start=seed,
                position_tolerance=ptol,
                orientation_tolerance=otol,
            )
            if ok:
                return np.asarray(q_res, dtype=np.float64)
        best_q = None
        best_dist = float("inf")
        for seed, ptol, otol in (
            (HOME_ARM, 0.006, 0.09),
            (None, 0.008, 0.10),
            (None, 0.008, 0.12),
        ):
            q_res, ok = self.ik.compute_inverse_kinematics(
                "right_gripper",
                tp,
                tq,
                warm_start=seed,
                position_tolerance=ptol,
                orientation_tolerance=otol,
            )
            if ok:
                qa = np.asarray(q_res, dtype=np.float64)
                dist = float(np.max(np.abs(qa - ws)))
                if dist < best_dist:
                    best_dist = dist
                    best_q = qa
        if best_q is not None:
            return best_q
        raise IKFailure(f"{self.side} Franka IK failed at world target {list(map(float, target_pos))}")

    def apply(self, arm_target: np.ndarray, gripper_finger_m: float):
        from isaacsim.core.utils.types import ArticulationAction

        self.commanded_arm = self.commanded_arm + np.clip(
            np.asarray(arm_target, dtype=np.float64) - self.commanded_arm,
            -MAX_JOINT_STEP_RAD,
            MAX_JOINT_STEP_RAD,
        )
        self.commanded_gripper = float(np.clip(gripper_finger_m, 0.0, 0.04))
        positions = np.concatenate([self.commanded_arm, [self.commanded_gripper, self.commanded_gripper]])
        indices = np.concatenate([self.arm_indices, self.finger_indices])
        self.articulation.apply_action(ArticulationAction(joint_positions=positions, joint_indices=indices))


class DualFrankaTabletop:
    """Dual Franka Panda fixed-base tabletop station (14-DoF continuous arm control + dual grippers)."""

    def __init__(self, world, asset_usd: str):
        self.world = world
        stage = world.stage
        UsdGeom.Xform.Define(stage, "/World/Robots")
        self.left = _SingleFrankaArm(world, stage, "left", asset_usd, LEFT_MOUNT, MOUNT_YAW)
        self.right = _SingleFrankaArm(world, stage, "right", asset_usd, RIGHT_MOUNT, MOUNT_YAW)
        self.arms = {"left": self.left, "right": self.right}
        self.down_quat_wxyz: dict[str, np.ndarray] = {}

    @property
    def camera_specs(self) -> list[tuple[str, str, list[float], list[float], float]]:
        """4 robot cameras (left_front, right_front, left_wrist, right_wrist)."""
        return [
            ("left_wrist", f"{self.left.root_path}/panda_hand/LeftWristCam", [0.05, 0.0, 0.02], [0.0, 0.707107, 0.707107, 0.0], 72.0),
            ("right_wrist", f"{self.right.root_path}/panda_hand/RightWristCam", [0.05, 0.0, 0.02], [0.0, 0.707107, 0.707107, 0.0], 72.0),
        ]

    def initialize(self):
        from scipy.spatial.transform import Rotation

        self.left.initialize()
        self.right.initialize()
        for side, arm in self.arms.items():
            _, R = arm.hand_pose()
            q_xyzw = Rotation.from_matrix(R).as_quat()
            self.down_quat_wxyz[side] = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)

    def reset(self):
        self.left.reset()
        self.right.reset()

    def apply(
        self,
        left_arm: np.ndarray | None = None,
        left_grip: float | None = None,
        right_arm: np.ndarray | None = None,
        right_grip: float | None = None,
    ):
        self.left.apply(
            self.left.commanded_arm if left_arm is None else left_arm,
            self.left.commanded_gripper if left_grip is None else left_grip,
        )
        self.right.apply(
            self.right.commanded_arm if right_arm is None else right_arm,
            self.right.commanded_gripper if right_grip is None else right_grip,
        )

    def proprioception(self) -> dict:
        from scipy.spatial.transform import Rotation

        out = {}
        for side, arm in self.arms.items():
            pos, R = arm.hand_pose()
            rot = Rotation.from_matrix(R)
            q_xyzw = rot.as_quat()
            euler = rot.as_euler("xyz")
            out[side] = {
                "joint_positions_rad": np.round(arm.joint_positions(), 4).tolist(),
                "joint_velocities_rad_s": np.round(arm.joint_velocities(), 4).tolist(),
                "eef_pos_m": np.round(pos, 4).tolist(),
                "eef_quat_wxyz": np.round([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], 4).tolist(),
                "eef_euler_xyz_rad": np.round(euler, 4).tolist(),
                "gripper_width_m": round(arm.gripper_width(), 4),
            }
        return out
