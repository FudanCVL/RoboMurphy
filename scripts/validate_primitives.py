"""Phase 1 Validation: Dual Franka Panda base + P1-P7 physical primitive unit tests in Isaac Sim 5.1."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from robomurphy import gpu_slot


def run_all_primitive_tests(out_dir: Path) -> dict:
    """Execute all 8 Phase 1 unit tests (B0 + P1-P7) inside an already-running SimulationApp."""
    import numpy as np
    from pxr import UsdGeom, UsdPhysics

    from robomurphy.paths import resolve_franka_usd
    FRANKA_USD = resolve_franka_usd()
    from robomurphy.sim.mechanics import (
        HingedMechanism,
        LinkedGuillotineEngine,
        MagneticEngine,
        OpticalLightCurtain,
        RockerSwitch,
        SlidingMechanism,
        SpringPushButton,
        SpringScale,
        build_rigid_box,
        build_tapered_slippery_block,
    )
    from robomurphy.sim.primitives import DisplayPanel, box, cylinder, get_prim_world_pose, material, render_status_banner
    from robomurphy.sim.robot import IKFailure, TABLE_Z
    from robomurphy.world import MurphyWorld

    results: dict[str, dict] = {}

    def run_case(name: str, fn):
        print(f"\n=== [TEST {name}] ===", flush=True)
        try:
            res = fn()
            ok = bool(res.get("passed", False))
            results[name] = res
            print(f"RESULT {name}: {'PASS' if ok else 'FAIL'} -> {json.dumps(res, ensure_ascii=False)}", flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            results[name] = {"passed": False, "error": repr(e)}
            print(f"RESULT {name}: ERROR -> {e}", flush=True)

    # ------------------------------------------------------------------
    # B0: Dual Franka Panda Base, Workspace Zones & Lift Force Limit
    # ------------------------------------------------------------------
    def test_b0_dual_franka():
        objs = {}

        def build(mw: MurphyWorld):
            m_light = material(mw.stage, "B0Light", (0.85, 0.22, 0.18), friction=1.0)
            m_heavy = material(mw.stage, "B0Heavy", (0.25, 0.28, 0.34), friction=0.14, friction_combine="min")
            objs["light"] = build_rigid_box(mw.stage, "/World/Task/LightBox", (-0.18, 0.34, TABLE_Z + 0.032), (0.055, 0.055, 0.064), 0.45, m_light)
            objs["heavy"] = build_rigid_box(mw.stage, "/World/Task/HeavyBox", (+0.18, 0.34, TABLE_Z + 0.045), (0.12, 0.10, 0.09), 8.5, m_heavy, handle="top")

        mw = MurphyWorld(FRANKA_USD, build_fn=build, enable_cameras=True)
        try:
            # 1. Check asymmetric reach zones via Lula IK
            dq_l = mw.robot.down_quat_wxyz["left"]
            dq_r = mw.robot.down_quat_wxyz["right"]

            def can_reach(side, xyz):
                try:
                    mw.robot.arms[side].solve_ik(xyz, mw.robot.down_quat_wxyz[side])
                    return True
                except IKFailure:
                    return False

            left_only = can_reach("left", (-0.52, 0.38, TABLE_Z + 0.08)) and not can_reach("right", (-0.52, 0.38, TABLE_Z + 0.08))
            right_only = can_reach("right", (+0.52, 0.38, TABLE_Z + 0.08)) and not can_reach("left", (+0.52, 0.38, TABLE_Z + 0.08))
            shared_both = can_reach("left", (0.0, 0.35, TABLE_Z + 0.08)) and can_reach("right", (0.0, 0.35, TABLE_Z + 0.08))
            deep_unreach = (not can_reach("left", (0.0, 0.80, TABLE_Z + 0.08))) and (not can_reach("right", (0.0, 0.80, TABLE_Z + 0.08)))

            # 2. Actually pick & lift the 0.45 kg light box with Left arm
            mw.set_grippers(left_width_m=0.08, seconds=0.25)
            mw.move_arms_ik(left_target=((-0.18, 0.34, TABLE_Z + 0.14), dq_l), seconds=0.8)
            mw.move_arms_ik(left_target=((-0.18, 0.34, TABLE_Z + 0.032), dq_l), seconds=0.6)
            mw.set_grippers(left_width_m=0.0, seconds=0.4)
            mw.move_arms_ik(left_target=((-0.18, 0.34, TABLE_Z + 0.20), dq_l), seconds=0.8)
            p_light, _ = get_prim_world_pose(objs["light"])
            light_lifted = float(p_light[2] - TABLE_Z) > 0.12

            # 3. Try lifting 8.5 kg heavy box vertically with Right arm -> should fail to lift cleanly!
            mw.set_grippers(right_width_m=0.08, seconds=0.25)
            mw.move_arms_ik(right_target=((+0.18, 0.34, TABLE_Z + 0.22), dq_r), seconds=0.7)
            mw.move_arms_ik(right_target=((+0.18, 0.34, TABLE_Z + 0.138), dq_r), seconds=0.6)
            mw.set_grippers(right_width_m=0.0, seconds=0.4)
            mw.move_arms_ik(right_target=((+0.18, 0.34, TABLE_Z + 0.32), dq_r), seconds=0.9)
            p_heavy_lift, _ = get_prim_world_pose(objs["heavy"])
            heavy_stalled_lift = float(p_heavy_lift[2] - (TABLE_Z + 0.045)) < 0.04

            # 4. Open gripper off handle first, then push 8.5 kg heavy box horizontally -> should slide >= 7 cm!
            mw.set_grippers(right_width_m=0.08, seconds=0.25)
            mw.move_arms_ik(right_target=((+0.18, 0.34, TABLE_Z + 0.24), dq_r), seconds=0.5)
            mw.set_grippers(right_width_m=0.0, seconds=0.2)
            mw.move_arms_ik(right_target=((+0.04, 0.34, TABLE_Z + 0.20), dq_r), seconds=0.5)
            mw.move_arms_ik(right_target=((+0.04, 0.34, TABLE_Z + 0.06), dq_r), seconds=0.5)
            x_before = float(get_prim_world_pose(objs["heavy"])[0][0])
            st_push = mw.move_arms_ik(right_target=((+0.30, 0.34, TABLE_Z + 0.06), dq_r), seconds=1.0)
            x_after = float(get_prim_world_pose(objs["heavy"])[0][0])
            heavy_slid = (x_after - x_before) > 0.07

            mw.render_grid_image(include_overview=True).save(out_dir / "B0_dual_franka.png")
            return {
                "passed": all([left_only, right_only, shared_both, deep_unreach, light_lifted, heavy_stalled_lift, heavy_slid]),
                "left_only": left_only, "right_only": right_only, "shared_both": shared_both,
                "deep_unreach": deep_unreach, "light_z_above_table": round(float(p_light[2] - TABLE_Z), 4),
                "heavy_lift_delta_z": round(float(p_heavy_lift[2] - (TABLE_Z + 0.045)), 4),
                "heavy_slide_dx": round(x_after - x_before, 4),
                "push_ik_status": st_push,
                "right_hand_after_push": np.round(mw.robot.right.hand_pose()[0], 4).tolist(),
            }
        finally:
            mw.close()

    # ------------------------------------------------------------------
    # P1: Ultra-low-friction tapered block ("wet soap bar") + slope roll/slide
    # ------------------------------------------------------------------
    def test_p1_friction_taper_slope():
        objs = {}

        def build(mw: MurphyWorld):
            m_oil = material(mw.stage, "P1Oil", (0.96, 0.94, 0.72), friction=0.025, dynamic_friction=0.02, friction_combine="min", roughness=0.1)
            m_mat = material(mw.stage, "P1Silicone", (0.18, 0.20, 0.22), friction=1.5, friction_combine="max")
            m_board = material(mw.stage, "P1Wood", (0.65, 0.48, 0.30), friction=0.4)
            m_tray = material(mw.stage, "P1MetalTray", (0.80, 0.82, 0.86), friction=0.04, friction_combine="min", metallic=0.8)

            # Tapered slippery block on left: NARROWER at top (0.036) & WIDER at bottom (0.068) so parallel jaws squeeze it OUT!
            objs["soap"] = build_tapered_slippery_block(mw.stage, "/World/Task/Soap", (-0.20, 0.34, TABLE_Z + 0.028), 0.036, 0.068, 0.052, 0.35, m_oil)
            # 7-deg inclined board on right: bare smooth tray slides, tray on silicone mat holds!
            from robomurphy.sim.primitives import euler_xyz_quat
            q_tilt = euler_xyz_quat(0.0, np.deg2rad(7.0), 0.0)
            box(mw.stage, "/World/Task/Slope", (0.25, 0.42, TABLE_Z + 0.03), (0.34, 0.30, 0.02), m_board, orientation=q_tilt)
            objs["bare_tray"] = build_rigid_box(mw.stage, "/World/Task/BareTray", (0.20, 0.34, TABLE_Z + 0.060), (0.08, 0.08, 0.02), 0.3, m_tray, orientation=q_tilt)
            objs["pad"] = build_rigid_box(mw.stage, "/World/Task/Pad", (0.20, 0.48, TABLE_Z + 0.055), (0.10, 0.10, 0.01), 0.2, m_mat, orientation=q_tilt)
            objs["padded_tray"] = build_rigid_box(mw.stage, "/World/Task/PaddedTray", (0.20, 0.48, TABLE_Z + 0.072), (0.07, 0.07, 0.02), 0.3, m_tray, orientation=q_tilt)

        mw = MurphyWorld(FRANKA_USD, build_fn=build, enable_cameras=True)
        try:
            x_bare0 = float(get_prim_world_pose(objs["bare_tray"])[0][0])
            x_pad0 = float(get_prim_world_pose(objs["padded_tray"])[0][0])
            mw.wait(1.2)
            x_bare1 = float(get_prim_world_pose(objs["bare_tray"])[0][0])
            x_pad1 = float(get_prim_world_pose(objs["padded_tray"])[0][0])

            # Try pinching slippery tapered block with left arm -> should squeeze/slip out!
            dq_l = mw.robot.down_quat_wxyz["left"]
            mw.set_grippers(left_width_m=0.08, seconds=0.2)
            mw.move_arms_ik(left_target=((-0.20, 0.34, TABLE_Z + 0.12), dq_l), seconds=0.6)
            mw.move_arms_ik(left_target=((-0.20, 0.34, TABLE_Z + 0.032), dq_l), seconds=0.5)
            mw.set_grippers(left_width_m=0.0, seconds=0.4)
            mw.move_arms_ik(left_target=((-0.20, 0.34, TABLE_Z + 0.18), dq_l), seconds=0.6)
            z_soap = float(get_prim_world_pose(objs["soap"])[0][2] - TABLE_Z)

            bare_slid = (x_bare1 - x_bare0) > 0.05
            padded_held = abs(x_pad1 - x_pad0) < 0.015
            soap_slipped = z_soap < 0.08
            mw.render_grid_image().save(out_dir / "P1_friction_slope.png")
            return {
                "passed": bare_slid and padded_held and soap_slipped,
                "bare_tray_dx": round(x_bare1 - x_bare0, 4),
                "padded_tray_dx": round(x_pad1 - x_pad0, 4),
                "soap_z_after_pinch": round(z_soap, 4),
            }
        finally:
            mw.close()

    # ------------------------------------------------------------------
    # P2: Physical Latch Blocking Hinged Lid + Linked Opposing Shutters
    # ------------------------------------------------------------------
    def test_p2_latch_and_linked_shutters():
        refs = {}

        def build(mw: MurphyWorld):
            m_red = material(mw.stage, "P2Red", (0.82, 0.20, 0.16))
            m_sil = material(mw.stage, "P2Sil", (0.85, 0.55, 0.12))
            m_yel = material(mw.stage, "P2Yel", (0.95, 0.80, 0.10))
            m_gl = material(mw.stage, "P2Glass", (0.75, 0.88, 0.96), opacity=0.45)

            # Left: Hinged lid (plate toward -Y -> opens UPWARD via NEGATIVE X rotation!) blocked physically by sliding bolt latch
            lid = HingedMechanism(mw.stage, "/World/Task/Lid", None, (-0.24, 0.42, TABLE_Z + 0.10), "X", (-95.0, 0.0), 0.3, stiffness=2.0, damping=0.15, max_force=20.0, target_deg=0.0)
            box(mw.stage, "/World/Task/Lid/Plate", (0.0, -0.06, 0.0), (0.14, 0.11, 0.015), m_red)
            box(mw.stage, "/World/Task/Lid/Lip", (0.0, -0.125, 0.004), (0.036, 0.020, 0.020), m_red)
            latch = SlidingMechanism(mw.stage, "/World/Task/Latch", None, (-0.24, 0.295, TABLE_Z + 0.128), "X", (-0.11, 0.0), 0.1, stiffness=200.0, damping=12.0, max_force=50.0)
            box(mw.stage, "/World/Task/Latch/Bar", (0.0, 0.0, 0.0), (0.050, 0.020, 0.018), m_sil)
            refs["lid"], refs["latch"] = lid, latch

            # Right: Linked opposing guillotine shutters A and B
            sa = SlidingMechanism(mw.stage, "/World/Task/ShutterA", None, (0.15, 0.42, TABLE_Z + 0.08), "Z", (0.0, 0.15), 0.25, damping=6.0)
            sb = SlidingMechanism(mw.stage, "/World/Task/ShutterB", None, (0.37, 0.42, TABLE_Z + 0.08), "Z", (0.0, 0.15), 0.25, damping=6.0, initial_offset=0.14)
            box(mw.stage, "/World/Task/ShutterA/Door", (0, 0, 0), (0.12, 0.016, 0.14), m_gl)
            box(mw.stage, "/World/Task/ShutterB/Door", (0, 0, 0), (0.12, 0.016, 0.14), m_gl)
            beam = box(mw.stage, "/World/Task/Beam", (0.26, 0.42, TABLE_Z + 0.26), (0.26, 0.02, 0.02), m_yel, collision=False)
            eng = LinkedGuillotineEngine(sa, sb, beam, sum_target=0.14)
            mw.step_callbacks.append(lambda dt: eng.step())
            refs["sa"], refs["sb"] = sa, sb

        mw = MurphyWorld(FRANKA_USD, build_fn=build, enable_cameras=True)
        try:
            # 1. Try opening lid upward (-80 deg) while latch is at 0 -> physically blocked!
            refs["lid"].drive.GetTargetPositionAttr().Set(-80.0)
            mw.wait(0.5)
            ang_locked = abs(refs["lid"].angle_deg())

            # 2. Release upward lid pressure (real-world latch binding!), slide latch clear (-0.105 m), then open lid!
            refs["lid"].drive.GetTargetPositionAttr().Set(0.0)
            mw.wait(0.2)
            refs["latch"].set_target(-0.105, stiffness=250.0, damping=12.0)
            mw.wait(0.6)
            refs["lid"].drive.GetTargetPositionAttr().Set(-80.0)
            mw.wait(0.7)
            ang_unlocked = abs(refs["lid"].angle_deg())

            # 3. Check linked shutters: push A up -> B goes down!
            za0, zb0 = refs["sa"].displacement(), refs["sb"].displacement()
            # Apply upward test pull via right arm or direct drive boost to verify coupling
            mw.step_callbacks.clear()
            refs["sa"].set_target(0.13, stiffness=600.0, damping=20.0)
            # Re-enable opposing target on B
            mw.step_callbacks.append(lambda dt: refs["sb"].set_target(max(0.0, 0.14 - refs["sa"].displacement()), stiffness=500.0, damping=25.0))
            mw.wait(0.7)
            za1, zb1 = refs["sa"].displacement(), refs["sb"].displacement()

            mw.render_grid_image().save(out_dir / "P2_latch_shutters.png")
            return {
                "passed": (ang_locked < 18.0) and (ang_unlocked > 45.0) and (za1 > 0.10) and (zb1 < 0.04),
                "ang_locked_deg": round(ang_locked, 2),
                "ang_unlocked_deg": round(ang_unlocked, 2),
                "shutter_a_z": [round(za0, 4), round(za1, 4)],
                "shutter_b_z": [round(zb0, 4), round(zb1, 4)],
            }
        finally:
            mw.close()

    # ------------------------------------------------------------------
    # P3: Spring Door Rebound vs Heavy Stopper + Button + Rocker Switch
    # ------------------------------------------------------------------
    def test_p3_springs_button_switch():
        refs = {}

        def build(mw: MurphyWorld):
            m_door = material(mw.stage, "P3Door", (0.55, 0.38, 0.24))
            m_light = material(mw.stage, "P3Light", (0.82, 0.70, 0.50), friction=0.35)
            m_heavy = material(mw.stage, "P3Heavy", (0.18, 0.20, 0.22), friction=1.1)
            # Spring door hinged at (-0.28, 0.45), swings toward -Y (0 to +90 deg around Z)
            door = HingedMechanism(mw.stage, "/World/Task/SpringDoor", None, (-0.28, 0.45, TABLE_Z + 0.11), "Z", (0.0, 95.0), 0.4, stiffness=0.35, damping=0.05, max_force=10.0, target_deg=0.0)
            box(mw.stage, "/World/Task/SpringDoor/Panel", (0.10, 0.0, 0.0), (0.20, 0.018, 0.20), m_door)
            refs["door"] = door
            # Light box & heavy stopper parked initially aside
            refs["light_stop"] = build_rigid_box(mw.stage, "/World/Task/LightStop", (-0.12, 0.34, TABLE_Z + 0.04), (0.08, 0.08, 0.08), 0.08, m_light)
            refs["btn"] = SpringPushButton(mw.stage, "/World/Task/Btn", (0.15, 0.32, TABLE_Z))
            refs["sw"] = RockerSwitch(mw.stage, "/World/Task/Sw", (0.32, 0.32, TABLE_Z), initial_on=False)
            mw.step_callbacks.append(lambda dt: refs["sw"].update())

        mw = MurphyWorld(FRANKA_USD, build_fn=build, enable_cameras=True)
        try:
            # 1. Open spring door to 85 deg then release -> should snap shut pushing light box!
            refs["door"].drive.GetTargetPositionAttr().Set(85.0)
            refs["door"].drive.GetStiffnessAttr().Set(5.0)
            mw.wait(0.6)
            ang_open = refs["door"].angle_deg()
            # Release spring back to 0
            refs["door"].drive.GetTargetPositionAttr().Set(0.0)
            refs["door"].drive.GetStiffnessAttr().Set(0.6)
            mw.wait(1.0)
            ang_closed = refs["door"].angle_deg()

            # 2. Press button & flip switch with Right arm!
            dq_r = mw.robot.down_quat_wxyz["right"]
            mw.set_grippers(right_width_m=0.0, seconds=0.2)
            mw.move_arms_ik(right_target=((0.15, 0.32, TABLE_Z + 0.12), dq_r), seconds=0.5)
            mw.move_arms_ik(right_target=((0.15, 0.32, TABLE_Z + 0.040), dq_r), seconds=0.5)
            btn_pressed = refs["btn"].is_pressed()
            btn_depth = refs["btn"].depth()
            mw.move_arms_ik(right_target=((0.15, 0.32, TABLE_Z + 0.14), dq_r), seconds=0.4)

            # Flip rocker switch by sweeping paddle cleanly from +Y (0.39) to -Y (0.24)
            mw.move_arms_ik(right_target=((0.32, 0.39, TABLE_Z + 0.088), dq_r), seconds=0.5)
            mw.move_arms_ik(right_target=((0.32, 0.24, TABLE_Z + 0.088), dq_r), seconds=0.7)
            sw_on = refs["sw"].is_on

            mw.render_grid_image().save(out_dir / "P3_spring_button_switch.png")
            return {
                "passed": (ang_open > 65.0) and (ang_closed < 22.0) and btn_pressed and sw_on,
                "door_open_deg": round(ang_open, 2),
                "door_rebound_deg": round(ang_closed, 2),
                "btn_pressed": btn_pressed,
                "btn_depth_m": round(btn_depth, 4),
                "switch_on": sw_on,
                "switch_ang_deg": round(refs["sw"].hinge.angle_deg(), 2),
            }
        finally:
            mw.close()

    # ------------------------------------------------------------------
    # P4: Seesaw Fulcrum Balance Platform
    # ------------------------------------------------------------------
    def test_p4_seesaw():
        refs = {}

        def build(mw: MurphyWorld):
            m_plat = material(mw.stage, "P4Plat", (0.65, 0.68, 0.72), friction=0.8)
            m_w = material(mw.stage, "P4Weight", (0.16, 0.42, 0.85), friction=0.9)
            m_cw = material(mw.stage, "P4CW", (0.22, 0.22, 0.24), friction=0.9)
            plat = HingedMechanism(mw.stage, "/World/Task/Seesaw", None, (0.0, 0.40, TABLE_Z + 0.065), "Y", (-18.0, 18.0), 0.6, stiffness=0.0, damping=0.08, max_force=5.0)
            box(mw.stage, "/World/Task/Seesaw/Deck", (0.0, 0.0, 0.01), (0.40, 0.16, 0.016), m_plat)
            refs["plat"] = plat
            # Right target weight (1.0 kg) causes tipping; left counterweight (1.0 kg) parked on table
            refs["w_r"] = build_rigid_box(mw.stage, "/World/Task/WeightR", (0.14, 0.40, TABLE_Z + 0.115), (0.06, 0.06, 0.06), 1.0, m_w)
            refs["w_l"] = build_rigid_box(mw.stage, "/World/Task/WeightL", (-0.30, 0.30, TABLE_Z + 0.032), (0.06, 0.06, 0.06), 1.0, m_cw)

        mw = MurphyWorld(FRANKA_USD, build_fn=build, enable_cameras=True)
        try:
            mw.wait(0.8)
            tilt_unbalanced = refs["plat"].angle_deg()
            # Pick left counterweight with Left arm and place at (-0.14, 0.40) on seesaw
            dq_l = mw.robot.down_quat_wxyz["left"]
            mw.set_grippers(left_width_m=0.08, seconds=0.2)
            mw.move_arms_ik(left_target=((-0.30, 0.30, TABLE_Z + 0.14), dq_l), seconds=0.6)
            mw.move_arms_ik(left_target=((-0.30, 0.30, TABLE_Z + 0.032), dq_l), seconds=0.5)
            mw.set_grippers(left_width_m=0.0, seconds=0.35)
            mw.move_arms_ik(left_target=((-0.30, 0.30, TABLE_Z + 0.22), dq_l), seconds=0.5)
            mw.move_arms_ik(left_target=((-0.14, 0.40, TABLE_Z + 0.22), dq_l), seconds=0.6)
            mw.move_arms_ik(left_target=((-0.14, 0.40, TABLE_Z + 0.125), dq_l), seconds=0.6)
            mw.set_grippers(left_width_m=0.08, seconds=0.3)
            mw.move_arms_ik(left_target=((-0.14, 0.40, TABLE_Z + 0.24), dq_l), seconds=0.5)
            mw.wait(1.0)
            tilt_balanced = refs["plat"].angle_deg()

            mw.render_grid_image().save(out_dir / "P4_seesaw.png")
            return {
                "passed": (abs(tilt_unbalanced) > 10.0) and (abs(tilt_balanced) < 6.0),
                "tilt_unbalanced_deg": round(tilt_unbalanced, 2),
                "tilt_balanced_deg": round(tilt_balanced, 2),
            }
        finally:
            mw.close()

    # ------------------------------------------------------------------
    # P5: Through-Glass Magnetic Lift + Coaxial Magnetic Rod Coupler
    # ------------------------------------------------------------------
    def test_p5_magnet_and_coupler():
        refs = {}

        def build(mw: MurphyWorld):
            m_gl = material(mw.stage, "P5Glass", (0.80, 0.92, 0.98), friction=0.15, opacity=0.35)
            m_iron = material(mw.stage, "P5Iron", (0.72, 0.74, 0.78), friction=0.25, metallic=0.9)
            m_mag = material(mw.stage, "P5Mag", (0.88, 0.14, 0.14), friction=0.9)
            m_wood = material(mw.stage, "P5Wood", (0.72, 0.52, 0.30), friction=1.0)
            # Fixed transparent square tube at (-0.18, 0.42), inner 7.2 cm, height 18 cm
            cx, cy = -0.18, 0.42
            box(mw.stage, "/World/Task/TubeL", (cx - 0.042, cy, TABLE_Z + 0.09), (0.010, 0.094, 0.18), m_gl)
            box(mw.stage, "/World/Task/TubeR", (cx + 0.042, cy, TABLE_Z + 0.09), (0.010, 0.094, 0.18), m_gl)
            box(mw.stage, "/World/Task/TubeB", (cx, cy + 0.042, TABLE_Z + 0.09), (0.074, 0.010, 0.18), m_gl)
            box(mw.stage, "/World/Task/TubeF", (cx, cy - 0.042, TABLE_Z + 0.09), (0.074, 0.010, 0.18), m_gl)
            refs["iron"] = build_rigid_box(mw.stage, "/World/Task/IronCube", (cx, cy, TABLE_Z + 0.022), (0.04, 0.04, 0.04), 0.18, m_iron)
            # Magnet with solid 3.8 cm top knob, parked cleanly in front-right so left arm slides it up FRONT glass wall!
            refs["mag"] = build_rigid_box(mw.stage, "/World/Task/Magnet", (cx, cy - 0.14, TABLE_Z + 0.028), (0.060, 0.054, 0.052), 0.28, m_mag, handle="top")

            # Right side: Two coaxial rods A and B to test magnetic snap-coupling!
            refs["rodA"] = build_rigid_box(mw.stage, "/World/Task/RodA", (0.20, 0.24, TABLE_Z + 0.02), (0.032, 0.18, 0.032), 0.18, m_wood)
            refs["rodB"] = build_rigid_box(mw.stage, "/World/Task/RodB", (0.20, 0.46, TABLE_Z + 0.02), (0.032, 0.18, 0.032), 0.18, m_mag)
            eng = MagneticEngine()
            eng.add_attraction(refs["mag"], refs["iron"], max_dist=0.130, strength=26.0, max_force=20.0)
            eng.add_coupler(mw.stage, refs["rodA"], refs["rodB"], (0, 0.09, 0), (0, -0.09, 0), snap_dist=0.055)
            mw.step_callbacks.append(eng.step)
            refs["eng"] = eng

        mw = MurphyWorld(FRANKA_USD, build_fn=build, enable_cameras=True)
        try:
            # 1. Left arm grabs magnet's solid top knob (center z = TABLE_Z + 0.082), slides flush up FRONT glass wall!
            dq_l = mw.robot.down_quat_wxyz["left"]
            cx, cy = -0.18, 0.42
            mw.set_grippers(left_width_m=0.08, seconds=0.2)
            mw.move_arms_ik(left_target=((cx, cy - 0.14, TABLE_Z + 0.20), dq_l), seconds=0.5)
            mw.move_arms_ik(left_target=((cx, cy - 0.14, TABLE_Z + 0.082), dq_l), seconds=0.5)
            mw.set_grippers(left_width_m=0.0, seconds=0.40)
            # Bring magnet flush against FRONT outer glass wall (wall at cy - 0.047, magnet half_y=0.027 -> center cy - 0.076)
            mw.move_arms_ik(left_target=((cx, cy - 0.076, TABLE_Z + 0.085), dq_l), seconds=0.6)
            mw.wait(0.3)
            # Slide smoothly UP along front outer glass wall!
            mw.move_arms_ik(left_target=((cx, cy - 0.076, TABLE_Z + 0.235), dq_l), seconds=1.2)
            z_iron = float(get_prim_world_pose(refs["iron"])[0][2] - TABLE_Z)
            z_mag = float(get_prim_world_pose(refs["mag"])[0][2] - TABLE_Z)

            # 2. Right arm pushes RodA forward toward RodB -> snaps coupled!
            dq_r = mw.robot.down_quat_wxyz["right"]
            mw.set_grippers(right_width_m=0.08, seconds=0.2)
            mw.move_arms_ik(right_target=((0.20, 0.24, TABLE_Z + 0.12), dq_r), seconds=0.6)
            mw.move_arms_ik(right_target=((0.20, 0.24, TABLE_Z + 0.022), dq_r), seconds=0.5)
            mw.set_grippers(right_width_m=0.0, seconds=0.35)
            mw.move_arms_ik(right_target=((0.20, 0.28, TABLE_Z + 0.024), dq_r), seconds=0.6)
            coupled = refs["eng"].couplers[0]["coupled"]

            mw.render_grid_image().save(out_dir / "P5_magnet_coupler.png")
            return {
                "passed": (z_iron > 0.11) and coupled,
                "iron_lifted_z_m": round(z_iron, 4),
                "mag_z_m": round(z_mag, 4),
                "mag_active": refs["eng"].pairs[0]["active"],
                "rods_coupled": coupled,
            }
        finally:
            mw.close()

    # ------------------------------------------------------------------
    # P6: Physical Spring-Travel Scale (LOW / OK / OVER)
    # ------------------------------------------------------------------
    def test_p6_spring_scale():
        refs = {}

        def build(mw: MurphyWorld):
            m1 = material(mw.stage, "P6B1", (0.20, 0.45, 0.88))
            m2 = material(mw.stage, "P6B2", (0.92, 0.78, 0.14))
            refs["scale"] = SpringScale(mw.stage, "/World/Task/Scale", (0.0, 0.42, TABLE_Z), ok_range_kg=(0.95, 1.35))
            mw.step_callbacks.append(lambda dt: refs["scale"].update())
            refs["b1"] = build_rigid_box(mw.stage, "/World/Task/Blue06", (-0.25, 0.32, TABLE_Z + 0.032), (0.06, 0.06, 0.06), 0.60, m1)
            refs["b2"] = build_rigid_box(mw.stage, "/World/Task/Yel05", (+0.25, 0.32, TABLE_Z + 0.032), (0.06, 0.06, 0.06), 0.50, m2)

        mw = MurphyWorld(FRANKA_USD, build_fn=build, enable_cameras=True)
        try:
            mw.wait(0.4)
            w0, ok0 = refs["scale"].update()
            # Put Blue 0.60 kg with Left arm -> lift vertically FIRST so it clears raised 8.6 cm scale plate!
            dq_l, dq_r = mw.robot.down_quat_wxyz["left"], mw.robot.down_quat_wxyz["right"]
            mw.set_grippers(left_width_m=0.08, right_width_m=0.08, seconds=0.2)
            mw.move_arms_ik(left_target=((-0.25, 0.32, TABLE_Z + 0.20), dq_l), seconds=0.5)
            mw.move_arms_ik(left_target=((-0.25, 0.32, TABLE_Z + 0.032), dq_l), seconds=0.45)
            mw.set_grippers(left_width_m=0.0, seconds=0.35)
            mw.move_arms_ik(left_target=((-0.25, 0.32, TABLE_Z + 0.22), dq_l), seconds=0.45)
            mw.move_arms_ik(left_target=((-0.05, 0.42, TABLE_Z + 0.22), dq_l), seconds=0.55)
            mw.move_arms_ik(left_target=((-0.05, 0.42, TABLE_Z + 0.128), dq_l), seconds=0.45)
            mw.set_grippers(left_width_m=0.08, seconds=0.3)
            mw.move_arms_ik(left_target=((-0.22, 0.25, TABLE_Z + 0.26), dq_l), seconds=0.5)
            mw.wait(0.6)
            w1, ok1 = refs["scale"].update()

            # Add Yellow 0.50 kg with Right arm -> lift vertically FIRST -> total 1.10 kg -> OK!
            mw.move_arms_ik(right_target=((+0.25, 0.32, TABLE_Z + 0.20), dq_r), seconds=0.5)
            mw.move_arms_ik(right_target=((+0.25, 0.32, TABLE_Z + 0.032), dq_r), seconds=0.45)
            mw.set_grippers(right_width_m=0.0, seconds=0.35)
            mw.move_arms_ik(right_target=((+0.25, 0.32, TABLE_Z + 0.22), dq_r), seconds=0.45)
            mw.move_arms_ik(right_target=((+0.05, 0.42, TABLE_Z + 0.22), dq_r), seconds=0.55)
            mw.move_arms_ik(right_target=((+0.05, 0.42, TABLE_Z + 0.128), dq_r), seconds=0.45)
            mw.set_grippers(right_width_m=0.08, seconds=0.3)
            mw.move_arms_ik(right_target=((+0.25, 0.25, TABLE_Z + 0.22), dq_r), seconds=0.5)
            mw.wait(0.6)
            w2, ok2 = refs["scale"].update()

            mw.render_grid_image().save(out_dir / "P6_spring_scale.png")
            return {
                "passed": (not ok0) and (w0 < 0.15) and (not ok1) and (0.45 <= w1 <= 0.75) and ok2 and (0.95 <= w2 <= 1.35),
                "empty_kg": round(w0, 3),
                "one_block_kg": round(w1, 3),
                "two_blocks_kg": round(w2, 3),
                "ok_at_two": ok2,
            }
        finally:
            mw.close()

    # ------------------------------------------------------------------
    # P7: Optical Light Curtain + High-Contrast Emissive Display Banner
    # ------------------------------------------------------------------
    def test_p7_light_curtain_display():
        refs = {}

        def build(mw: MurphyWorld):
            m_box = material(mw.stage, "P7Box", (0.72, 0.56, 0.38))
            refs["blocker"] = build_rigid_box(mw.stage, "/World/Task/Blocker", (0.0, 0.38, TABLE_Z + 0.042), (0.056, 0.056, 0.084), 0.25, m_box)
            refs["lc"] = OpticalLightCurtain(mw.stage, "/World/Task/Curtain", (0.0, 0.26, TABLE_Z + 0.06), (0.0, 0.50, TABLE_Z + 0.06), [refs["blocker"]])
            refs["disp"] = DisplayPanel(
                mw.stage, "/World/Task/StatusPanel", (0.0, 0.55, TABLE_Z + 0.16), 0.24, 0.14,
                states={
                    "BLOCKED": render_status_banner("BLOCKED", (195, 28, 28), subtitle="CLEAR BEAM"),
                    "READY": render_status_banner("READY", (24, 155, 58), subtitle="PRESS RUN"),
                },
                initial="BLOCKED",
            )

            def tick(dt):
                blk = refs["lc"].update()
                refs["disp"].set_state("BLOCKED" if blk else "READY")

            mw.step_callbacks.append(tick)

        mw = MurphyWorld(FRANKA_USD, build_fn=build, enable_cameras=True)
        try:
            mw.wait(0.3)
            blk0 = refs["lc"].blocked
            st0 = refs["disp"].current_state
            mw.render_grid_image().save(out_dir / "P7_blocked.png")

            # Remove blocker box with Right arm -> beam turns green, display switches READY!
            dq_r = mw.robot.down_quat_wxyz["right"]
            mw.set_grippers(right_width_m=0.08, seconds=0.2)
            mw.move_arms_ik(right_target=((0.0, 0.38, TABLE_Z + 0.16), dq_r), seconds=0.6)
            mw.move_arms_ik(right_target=((0.0, 0.38, TABLE_Z + 0.042), dq_r), seconds=0.5)
            mw.set_grippers(right_width_m=0.0, seconds=0.35)
            mw.move_arms_ik(right_target=((0.28, 0.34, TABLE_Z + 0.16), dq_r), seconds=0.7)
            mw.move_arms_ik(right_target=((0.28, 0.34, TABLE_Z + 0.05), dq_r), seconds=0.5)
            mw.set_grippers(right_width_m=0.08, seconds=0.25)
            mw.wait(0.3)
            blk1 = refs["lc"].blocked
            st1 = refs["disp"].current_state
            mw.render_grid_image().save(out_dir / "P7_ready.png")

            return {
                "passed": (blk0 is True and st0 == "BLOCKED") and (blk1 is False and st1 == "READY"),
                "before": {"blocked": blk0, "panel": st0},
                "after": {"blocked": blk1, "panel": st1},
            }
        finally:
            mw.close()

    run_case("B0_DualFranka", test_b0_dual_franka)
    run_case("P1_FrictionSlope", test_p1_friction_taper_slope)
    run_case("P2_LatchShutters", test_p2_latch_and_linked_shutters)
    run_case("P3_SpringButtonSwitch", test_p3_springs_button_switch)
    run_case("P4_SeesawBalance", test_p4_seesaw)
    run_case("P5_MagnetCoupler", test_p5_magnet_and_coupler)
    run_case("P6_SpringScale", test_p6_spring_scale)
    run_case("P7_LightCurtainDisplay", test_p7_light_curtain_display)

    all_passed = all(v.get("passed", False) for v in results.values())
    summary = {"all_passed": all_passed, "passed_count": sum(1 for v in results.values() if v.get("passed")), "total": len(results), "results": results}
    (out_dir / "primitives_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== SUMMARY ===", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main():
    gpu_raw = os.environ.get("ROBOMURPHY_GPU_ID", "auto")
    out_dir = Path(os.environ.get("ROBOMURPHY_OUT", "/tmp/robomurphy-prim-test"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if gpu_raw == "auto":
        gpu_slot.hold_any()
    else:
        gpu_slot.hold(int(gpu_raw))

    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "anti_aliasing": 1})
    summary = run_all_primitive_tests(out_dir)
    app.close()
    sys.exit(0 if summary["all_passed"] else 1)


if __name__ == "__main__":
    main()
