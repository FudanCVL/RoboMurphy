"""Zero-physics-regression 3D visual skinning & OmniPBR material upgrader for RoboMurphy.

Keeps every PhysX rigid body, collider, joint, drive, and friction material 100% untouched
as an invisible physics skeleton while clothing hero tabletop objects with verified real 3D
meshes from RoboDojo / RoboWild / GenieSim and upgrading all remaining mechanisms/surfaces
to Poly Haven CC0 OmniPBR MDL materials.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from robomurphy.paths import GENIESIM_ASSETS, REALISM_ASSETS, ROBODOJO_ASSETS, ROBOWILD_ASSETS

LIB_DIR = REALISM_ASSETS / "library"
RD_OBJ = ROBODOJO_ASSETS / "Object" / "RoboDojo"
RW_OBJ = ROBOWILD_ASSETS / "objects"
GS_OBJ = GENIESIM_ASSETS / "objects"

# Curated verified RoboDojo (.usdz) + RoboWild (.usda) hero 3D models (all mpu=1.0, up=Z)
# Each entry: (path, aspect_mode, preserve_native_texture, yaw_deg)
#   aspect_mode: "exact" fits collider box per-axis; "cylinder" fits uniform XY + exact Z; "uniform" fits min-axis
HERO_SHELLS: dict[str, tuple[Path, str, bool, float]] = {
    "bottle": (RD_OBJ / "Rigid/bottle/00000/object.usdz", "cylinder", False, 0.0),
    "thermos": (RD_OBJ / "Rigid/bottle/00002/object.usdz", "cylinder", False, 0.0),
    "wine_bottle": (RD_OBJ / "Rigid/wine_bottle/00000/object.usdz", "cylinder", False, 0.0),
    "can": (RD_OBJ / "Rigid/can/00000/object.usdz", "cylinder", False, 0.0),
    "cup": (RD_OBJ / "Rigid/cup/00001/object.usdz", "cylinder", False, 0.0),
    "mug": (RD_OBJ / "Rigid/mug/00000/object.usdz", "exact", False, 0.0),
    "bowl": (RD_OBJ / "Clutter/bowl/00000/object.usdz", "cylinder", True, 0.0),
    "plate": (RD_OBJ / "Clutter/plate/00000/object.usdz", "cylinder", True, 0.0),
    "ceramic_plate": (GS_OBJ / "benchmark/plate/benchmark_plate_000/Aligned.usd", "cylinder_yup", True, 0.0),
    "stainless_pan": (RD_OBJ / "Rigid/plate/00002/object.usdz", "cylinder", False, 0.0),
    "burger": (RD_OBJ / "Clutter/sandwich/00000/object.usdz", "exact", True, 0.0),
    "bread": (RD_OBJ / "Clutter/croissant/00000/object.usdz", "exact", True, 0.0),
    "toast": (RD_OBJ / "Rigid/bread/00000/object.usdz", "exact", True, 0.0),
    "cardboard": (RD_OBJ / "Clutter/box/00000/object.usdz", "exact", True, 0.0),
    "filebox": (RD_OBJ / "Rigid/jewelry_box/00000/object.usdz", "exact", False, 0.0),
    "parcel": (RD_OBJ / "Rigid/box/00000/object.usdz", "exact", False, 0.0),
    "toolbox": (RD_OBJ / "Rigid/jewelry_box/00000/object.usdz", "exact", False, 0.0),
    "basket": (RD_OBJ / "Rigid/basket_grasp/00002/object.usdz", "exact", False, 0.0),
    "book": (RD_OBJ / "Clutter/book/00000/object.usdz", "exact", True, 0.0),
    "cube_metal": (RD_OBJ / "Rigid/cube/00000/object.usdz", "exact", False, 0.0),
    "brick": (RD_OBJ / "Rigid/brick/00000/object.usdz", "exact", False, 0.0),
    "soap": (RD_OBJ / "Rigid/brick/00000/object.usdz", "exact", False, 0.0),
    "ball": (RD_OBJ / "Clutter/ball/00000/object.usdz", "uniform", False, 0.0),
    "hammer": (RD_OBJ / "Clutter/hammer/00000/object.usdz", "exact", True, 0.0),
    "wrench": (RD_OBJ / "Clutter/wrench/00000/object.usdz", "exact", True, 0.0),
    "stapler": (RD_OBJ / "Clutter/stapler/00000/object.usdz", "exact", True, 0.0),
    "power_bank": (RD_OBJ / "Clutter/power_bank/00000/object.usdz", "exact", False, 0.0),
    "key": (RD_OBJ / "Clutter/key/00000/object.usdz", "exact", False, 0.0),
    "carton_drink": (RD_OBJ / "Rigid/juice_carton/00000/object.usdz", "exact", True, 0.0),
    # Additional verified 3D hero shells (RoboDojo Rigid & Clutter)
    "camera": (RD_OBJ / "Rigid/camera/00002/object.usdz", "exact", True, 0.0),
    "action_camera": (RD_OBJ / "Rigid/action_camera/00000/object.usdz", "exact", True, 0.0),
    "donut": (RD_OBJ / "Rigid/donut/00000/object.usdz", "cylinder", True, 0.0),
    "kettle": (RD_OBJ / "Clutter/kettle/00000/object.usdz", "cylinder", True, 0.0),
    "alarm": (RD_OBJ / "Rigid/alarm/00000/object.usdz", "exact", True, 0.0),
    "office_mail": (RD_OBJ / "Clutter/office_mail/00000/object.usdz", "exact", False, 0.0),
    "tape_measure": (RD_OBJ / "Rigid/tape_measure/00000/object.usdz", "exact", True, 0.0),
    "calculator": (RD_OBJ / "Clutter/calculator/00000/object.usdz", "exact", True, 0.0),
    "factory_nut": (RD_OBJ / "Rigid/factory_nut/00000/object.usdz", "cylinder", False, 0.0),
    "test_tube": (RD_OBJ / "Rigid/test_tube/00002/object.usdz", "cylinder", True, 0.0),
    "glasses": (RD_OBJ / "Rigid/glasses/00000/object.usdz", "exact", True, 0.0),
    "speaker": (RD_OBJ / "Rigid/speaker/00000/object.usdz", "exact", True, 0.0),
    "coffee_bag": (RD_OBJ / "Clutter/coffee_bag/00000/object.usdz", "exact", True, 0.0),
    "mallet": (RD_OBJ / "Rigid/mallet/00000/object.usdz", "exact", True, 0.0),
    "gamepad": (RD_OBJ / "Clutter/gamepad/00000/object.usdz", "exact", True, 0.0),
    "graphics_card": (RD_OBJ / "Clutter/graphics_card/00000/object.usdz", "exact", True, 0.0),
    "pliers": (RD_OBJ / "Rigid/pliers/00000/object.usdz", "exact", True, 0.0),
    "waffle": (RD_OBJ / "Rigid/waffle/00000/object.usdz", "exact", True, 0.0),
    "magic_potion": (RD_OBJ / "Clutter/magic_potion/00000/object.usdz", "cylinder", True, 0.0),
    "earbuds": (RD_OBJ / "Rigid/earbuds/00000/object.usdz", "exact", True, 0.0),
    "cake": (RD_OBJ / "Clutter/cake/00000/object.usdz", "cylinder", True, 0.0),
    "chocolate_bar": (RD_OBJ / "Rigid/chocolate_bar/00000/object.usdz", "exact", True, 0.0),
    "tissue": (RD_OBJ / "Clutter/tissue/00000/object.usdz", "exact", True, 0.0),
    "trophy": (RD_OBJ / "Rigid/trophy/00000/object.usdz", "cylinder", True, 0.0),
    "watch": (RD_OBJ / "Rigid/watch/00000/object.usdz", "exact", True, 0.0),
    "walkie_talkie": (RD_OBJ / "Clutter/walkie_talkie/00000/object.usdz", "exact", True, 0.0),
    "nvlink": (RD_OBJ / "Clutter/nvlink/00000/object.usdz", "exact", True, 0.0),
    "chessman": (RD_OBJ / "Rigid/chessman/00000/object.usdz", "cylinder", False, 0.0),
    "mini_fan": (RD_OBJ / "Clutter/mini_fan/00000/object.usdz", "exact", True, 0.0),
    "pencil_case": (RD_OBJ / "Clutter/pencil_case/00000/object.usdz", "exact", True, 0.0),
    "pot": (RD_OBJ / "Rigid/pot/00001/object.usdz", "cylinder", True, 0.0),
}

# Semantic regex matchers mapping task rigid body names -> hero 3D shell key
# Only matches standalone hero rigid bodies (never rails/walls/doors/buttons/displays!)
NAME_TO_SHELL: list[tuple[str, str]] = [
    (r"(actioncam|action_cam)", "action_camera"),
    (r"(camera|camcase)", "camera"),
    (r"(winebottle|wine_bottle)", "wine_bottle"),
    (r"(tallbottle|thermos|flask)", "thermos"),
    (r"(testtube|test_tube)", "test_tube"),
    (r"(potion|magic_potion)", "magic_potion"),
    (r"(bottle|vial)", "bottle"),
    (r"(kettle)", "kettle"),
    (r"(ironpot|castpot|cookpot)", "pot"),
    (r"(donut)", "donut"),
    (r"(waffle)", "waffle"),
    (r"(cake|pastry)", "cake"),
    (r"(choc|chocolate)", "chocolate_bar"),
    (r"(coffeebag|coffee_bag)", "coffee_bag"),
    (r"(tissue)", "tissue"),
    (r"(alarm|clockweight)", "alarm"),
    (r"(mail|envelope|officemail)", "office_mail"),
    (r"(tapemeasure|tape_measure)", "tape_measure"),
    (r"(calculator|calc)", "calculator"),
    (r"(factorynut|rednut|hexnut)", "factory_nut"),
    (r"(glasses|eyewear)", "glasses"),
    (r"(speaker)", "speaker"),
    (r"(gamepad)", "gamepad"),
    (r"(gpu|graphicscard)", "graphics_card"),
    (r"(pliers)", "pliers"),
    (r"(earbuds)", "earbuds"),
    (r"(trophy)", "trophy"),
    (r"(watch)", "watch"),
    (r"(walkie|radio)", "walkie_talkie"),
    (r"(nvlink)", "nvlink"),
    (r"(chessman|chess)", "chessman"),
    (r"(minifan|fan)", "mini_fan"),
    (r"(pencilcase|pencil_case)", "pencil_case"),
    (r"(mallet)", "mallet"),
    (r"(redcan|can|tin|cylinder|capsule)", "can"),
    (r"(burger|cheeseburger|sandwich)", "burger"),
    (r"(bread|croissant|roll)", "bread"),
    (r"(toast)", "toast"),
    (r"(mug|cup)", "cup"),
    (r"(bowl)", "bowl"),
    (r"(blocker|carton|emptybox|emptypaperbox|paperbox|flourbox|crate|woodcrate)", "cardboard"),
    (r"(filebox|targetbox|targetfile|samplebox|drivebox|harddrive)", "filebox"),
    (r"(parcel|package|battery|module|chip|instrument|core|powerbank)", "power_bank"),
    (r"(toolbox|heavybox|heavyiron|paperweight|castiron|doorstop)", "toolbox"),
    (r"(book|binder|folder|manual)", "book"),
    (r"(soap|butter|iceblock|creamblock)", "soap"),
    (r"(ball|sphere|marble|orb)", "ball"),
    (r"(key|fob|redfob)", "key"),
    (r"(socket|part|specimen|sample|weight|steel|iron|foam|gold|secret|yellowcube|cube)", "cube_metal"),
    (r"(stapler)", "stapler"),
    (r"(hammer)", "hammer"),
    (r"(wrench)", "wrench"),
]

# Explicit exact-name overrides checked BEFORE SKIP_SKIN_RE (works for BOTH dynamic RigidBody AND static plates/bowls!)
EXACT_SHELL_OVERRIDES: dict[str, str] = {
    "CeramicPlate": "ceramic_plate",
    "StainlessBox": "stainless_pan",
    "SteelTray": "stainless_pan",
    "StainlessPlate": "stainless_pan",
    "StainlessBowl": "stainless_pan",
    "CeramicBowl": "bowl",
    "ScaleBowl": "bowl",
    "EmptyBowl": "bowl",
    "LightBowl": "bowl",
    "HeavyBowl": "bowl",
    "ServePlate": "ceramic_plate",
    "BakePlate": "ceramic_plate",
}

# Never skin these functional / articulated / high-contrast mechanism prims with third-party meshes
SKIP_SKIN_RE = re.compile(
    r"(panel|display|banner|led|beam|curtain|sensor|button|switch|latch|lid|door|shutter|"
    r"tray|plate|mat|pad|coaster|zone|mark|patch|wall|post|rail|tube|beaker|dome|shaft|"
    r"cabinet|drawer|shelf|ramp|slope|seesaw|scale|wire|cable|hook|rod|stick|ruler|paddle|"
    r"magnet|handle|knob|lever|cam|microw|oven|toaster|housing|shell|frame|gate|arch|pillar|bridge|"
    r"slider|roller|cone|linkage|stopblock|bumper|catchbin|chock|curb|jig|tick|"
    r"wrench|valve|boss|vault|rolldrum|rollcyl|topmount|masonrybrick|foamdecoy|carriage|"
    r"liftplatform|gantry|yieldflap|weightpad|ironkeyweight|dockgate|maze|wand|fuse|rubberstopper|deck|dock)",
    re.IGNORECASE,
)


@lru_cache(maxsize=256)
def _asset_local_bounds(asset_str: str) -> tuple[np.ndarray, np.ndarray] | None:
    p = Path(asset_str)
    if not p.exists():
        return None
    st = Usd.Stage.Open(str(p))
    root = st.GetDefaultPrim() or st.GetPseudoRoot()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bb = cache.ComputeWorldBound(root).ComputeAlignedRange()
    if bb.IsEmpty():
        return None
    lo = np.array(bb.GetMin(), dtype=np.float64)
    hi = np.array(bb.GetMax(), dtype=np.float64)
    if np.any(hi - lo < 1e-5):
        return None
    return lo, hi


def strip_visual_only(stage, root_path: str) -> None:
    """Guarantee an imported 3D visual shell has ZERO physics bodies, colliders, joints, or scripts."""
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        return
    for prim in Usd.PrimRange(root):
        if prim.IsInstanceProxy():
            continue
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.MassAPI):
            prim.RemoveAPI(UsdPhysics.MassAPI)
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr().Set("none")
            prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        if prim.HasAttribute("omni:scripting:scripts"):
            prim.GetAttribute("omni:scripting:scripts").Set([])


def _read_preview_surface(prim) -> dict | None:
    """Read color/roughness/metallic/opacity/emissive from a prim's bound UsdPreviewSurface."""
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not mat or not mat.GetPrim().IsValid():
        return None
    mpath = str(mat.GetPath())
    # Skip emissive DisplayPanel / texture-mapped materials
    if "Display" in mpath or "Banner" in mpath or "Realism" in mpath:
        return None
    shader_prim = mat.GetPrim().GetStage().GetPrimAtPath(mpath + "/Shader")
    if not shader_prim.IsValid():
        return None
    sh = UsdShade.Shader(shader_prim)
    def _val(name, default):
        inp = sh.GetInput(name)
        if inp and inp.Get() is not None:
            return inp.Get()
        return default
    diff = _val("diffuseColor", Gf.Vec3f(0.5, 0.5, 0.5))
    emis = _val("emissiveColor", None)
    # Skip textured shaders (e.g. DisplayPanel)
    diff_inp = sh.GetInput("diffuseColor")
    if diff_inp and diff_inp.HasConnectedSource():
        return None
    return {
        "mat_path": mpath,
        "mat": mat,
        "color": (float(diff[0]), float(diff[1]), float(diff[2])),
        "roughness": float(_val("roughness", 0.5)),
        "metallic": float(_val("metallic", 0.0)),
        "opacity": float(_val("opacity", 1.0)),
        "emissive": None if emis is None else (float(emis[0]), float(emis[1]), float(emis[2])),
    }


def _choose_pbr_texture(mat_name: str, info: dict) -> tuple[str, float, float]:
    """Select an appropriate Poly Haven CC0 PBR texture set + scale + roughness blend for a material."""
    low = mat_name.lower()
    if any(k in low for k in ("wood", "hook", "stick", "rod", "beam", "cab", "door", "shelf", "crate", "table", "desk")):
        return "wood_table_001", 0.40, 0.50
    if any(k in low for k in ("iron", "steel", "metal", "tool", "gold", "silver", "magnet", "weight", "dumb", "plat", "lift", "frame", "rail", "leg", "wire")):
        return "brushed_steel", 0.22, 0.32
    if any(k in low for k in ("rubber", "grip", "mat", "pad", "coaster", "silicone", "handle", "knob")):
        return "rubber", 0.16, 0.72
    if any(k in low for k in ("concrete", "stone", "brick", "wall", "plaster")):
        return "plaster_wall", 0.60, 0.78
    if any(k in low for k in ("card", "box", "carton", "paper", "foam")):
        return "plaster_wall", 0.35, 0.82
    if info["metallic"] >= 0.45:
        return "brushed_steel", 0.22, max(0.18, info["roughness"] * 0.85)
    if info["roughness"] <= 0.35:
        return "plastic", 0.25, max(0.16, info["roughness"])
    return "painted_metal", 0.30, min(0.65, max(0.28, info["roughness"]))


def _make_colored_omnipbr_mdl(stage, mat_path: str, info: dict, dynamic: bool = True) -> UsdShade.Material:
    """Upgrade an existing UsdShade.Material with a realistic OmniPBR MDL shader while preserving exact color & PhysX friction!"""
    mat = info["mat"]
    shader_path = f"{mat_path}/RealismMDL"
    if stage.GetPrimAtPath(shader_path).IsValid():
        return mat

    T = Sdf.ValueTypeNames
    shader = UsdShade.Shader.Define(stage, shader_path)
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateOutput("out", T.Token)

    def _s(k, tn, val, cs=None):
        a = shader.CreateInput(k, tn)
        a.Set(val)
        if cs:
            a.GetAttr().SetColorSpace(cs)

    color = info["color"]
    opacity = info["opacity"]
    emissive = info["emissive"]

    # Emissive LEDs / laser beams: crisp self-luminous PBR
    if emissive is not None and max(emissive) > 0.05:
        _s("diffuse_color_constant", T.Color3f, Gf.Vec3f(*color))
        _s("reflection_roughness_constant", T.Float, 0.20)
        _s("metallic_constant", T.Float, 0.0)
        _s("enable_emission", T.Bool, True)
        _s("emissive_color", T.Color3f, Gf.Vec3f(*emissive))
        _s("emissive_intensity", T.Float, 900.0)
        if opacity < 0.98:
            _s("enable_opacity", T.Bool, True)
            _s("opacity_constant", T.Float, opacity)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        return mat

    # Transparent glass / acrylic domes, cylinders, beakers: clean realistic frosted/clear acrylic
    if opacity < 0.95:
        _s("diffuse_color_constant", T.Color3f, Gf.Vec3f(*color))
        _s("reflection_roughness_constant", T.Float, 0.08)
        _s("metallic_constant", T.Float, 0.05)
        _s("enable_opacity", T.Bool, True)
        _s("opacity_constant", T.Float, max(0.18, min(0.42, opacity)))
        _s("specular_level", T.Float, 0.85)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        return mat

    # Opaque hero/mechanism surfaces: attach Poly Haven normal + roughness detail + exact design color!
    tex_name, tile_m, rough_const = _choose_pbr_texture(mat_path.split("/")[-1], info)
    tex_dir = LIB_DIR / tex_name
    _s("diffuse_color_constant", T.Color3f, Gf.Vec3f(*color))
    _s("diffuse_tint", T.Color3f, Gf.Vec3f(*color))
    if (tex_dir / "rough.jpg").exists():
        _s("reflectionroughness_texture", T.Asset, Sdf.AssetPath(str(tex_dir / "rough.jpg")), "raw")
        _s("reflection_roughness_texture_influence", T.Float, 0.55)
    _s("reflection_roughness_constant", T.Float, float(rough_const))
    if (tex_dir / "nor_gl.jpg").exists():
        _s("normalmap_texture", T.Asset, Sdf.AssetPath(str(tex_dir / "nor_gl.jpg")), "raw")
        _s("bump_factor", T.Float, 0.45)
    _s("metallic_constant", T.Float, float(info["metallic"]))
    _s("project_uvw", T.Bool, True)
    _s("world_or_object", T.Bool, not dynamic)
    _s("texture_scale", T.Float2, Gf.Vec2f(1.0 / tile_m, 1.0 / tile_m))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return mat


def _child_geom_local_bounds(parent_prim) -> tuple[list, np.ndarray, np.ndarray] | None:
    """Compute local AABB of primary physics collider shape(s) (Body/Cyl/Ball or rimmed tray Floor+W_*) under a rigid body."""
    geom_prims = []
    for child in parent_prim.GetChildren():
        name = child.GetName()
        if (name in ("Body", "Cyl", "Ball", "Floor", "Base") or name.startswith(("W_", "Wall"))) and child.IsA(UsdGeom.Gprim):
            geom_prims.append(child)
    if not geom_prims:
        return None
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    parent_xf = UsdGeom.Xformable(parent_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    inv_parent = parent_xf.GetInverse()
    pts = []
    for gp in geom_prims:
        wb = cache.ComputeWorldBound(gp).ComputeAlignedRange()
        if wb.IsEmpty():
            continue
        wlo, whi = wb.GetMin(), wb.GetMax()
        for x in (wlo[0], whi[0]):
            for y in (wlo[1], whi[1]):
                for z in (wlo[2], whi[2]):
                    lp = inv_parent.Transform(Gf.Vec3d(float(x), float(y), float(z)))
                    pts.append([lp[0], lp[1], lp[2]])
    if not pts:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    return geom_prims, arr.min(axis=0), arr.max(axis=0)


def _attach_shell_to_rigid_body(stage, body_prim, shell_key: str) -> bool:
    """Attach a collider-free real 3D USD shell aligned to the rigid body's primary collider, hiding the box/cyl proxy."""
    if shell_key not in HERO_SHELLS:
        return False
    asset_path, aspect_mode, preserve_native, yaw_deg = HERO_SHELLS[shell_key]
    if not asset_path.exists():
        return False
    ab = _asset_local_bounds(str(asset_path))
    if ab is None:
        return False
    res = _child_geom_local_bounds(body_prim)
    if res is None:
        return False
    geom_prims, t_lo, t_hi = res
    t_size = t_hi - t_lo
    t_center = 0.5 * (t_lo + t_hi)
    if np.any(t_size < 1e-4):
        return False

    a_lo, a_hi = ab
    a_size = a_hi - a_lo
    a_center = 0.5 * (a_lo + a_hi)

    if aspect_mode == "cylinder_yup":
        # Asset is Y-up (e.g., GenieSim benchmark_plate_000): after +90 deg X rotation, local (X, Y, Z) -> (X, -Z, Y)
        sxy = min(t_size[0] / a_size[0], t_size[1] / a_size[2])
        scale = np.array([sxy, t_size[2] / a_size[1], sxy], dtype=np.float64)
    elif aspect_mode == "cylinder":
        sxy = min(t_size[0] / a_size[0], t_size[1] / a_size[1])
        scale = np.array([sxy, sxy, t_size[2] / a_size[2]], dtype=np.float64)
    elif aspect_mode == "uniform":
        su = float(np.min(t_size / a_size))
        scale = np.array([su, su, su], dtype=np.float64)
    else:
        scale = t_size / a_size

    # Read original design color BEFORE hiding proxy, for optional color-preserving tint
    orig_info = _read_preview_surface(geom_prims[0])

    shell_path = f"{body_prim.GetPath()}/VisualShell"
    if stage.GetPrimAtPath(shell_path).IsValid():
        return False
    shell = stage.DefinePrim(shell_path, "Xform")
    shell.GetReferences().AddReference(str(asset_path))
    xf = UsdGeom.Xformable(shell)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, t_center)))
    if abs(yaw_deg) > 1e-3:
        xf.AddRotateZOp().Set(float(yaw_deg))
    if aspect_mode == "cylinder_yup":
        xf.AddRotateXOp().Set(90.0)
    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))
    xf.AddTranslateOp(opSuffix="pivot").Set(Gf.Vec3d(*map(float, -a_center)))

    strip_visual_only(stage, shell_path)

    # When instruction-critical color differs from native asset texture (e.g., RedCan, BlueBox, YellowParcel),
    # apply a clean color-preserving OmniPBR tint while keeping the full realistic 3D mesh geometry!
    if not preserve_native and orig_info is not None:
        mat = _make_colored_omnipbr_mdl(stage, orig_info["mat_path"], orig_info, dynamic=True)
        for p in Usd.PrimRange(shell):
            if p.IsInstanceProxy():
                continue
            if p.IsA(UsdGeom.Gprim):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants)

    # Hide ONLY the visual proxy primitive(s); PhysX continues using their exact colliders!
    for gp in geom_prims:
        UsdGeom.Imageable(gp).MakeInvisible()
    return True


def apply_visual_skinning(stage, theme: str = "office") -> dict:
    """Skin hero tabletop objects with RoboDojo/RoboWild 3D meshes and upgrade all remaining task materials to OmniPBR."""
    task_root = stage.GetPrimAtPath("/World/Task")
    if not task_root.IsValid():
        return {"skinned": [], "materials_upgraded": 0}

    skinned = []
    # 1. Attach real 3D shells to matched hero rigid bodies (AND explicit static bowl/plate overrides!) under /World/Task/*
    for prim in task_root.GetChildren():
        name = prim.GetName()
        chosen = EXACT_SHELL_OVERRIDES.get(name)
        if chosen is None:
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            if SKIP_SKIN_RE.search(name):
                continue
            low = name.lower()
            for pattern, skey in NAME_TO_SHELL:
                if re.search(pattern, low):
                    chosen = skey
                    break
        if chosen is not None:
            if _attach_shell_to_rigid_body(stage, prim, chosen):
                skinned.append(f"{name}->{chosen}")

    # 2. Upgrade EVERY remaining visible task primitive's material to realistic Poly Haven OmniPBR MDL
    #    (When the optional Poly Haven texture library is absent, preserve native UsdPreviewSurface materials.)
    upgraded_mats = set()
    if not LIB_DIR.exists():
        return {"skinned": skinned, "materials_upgraded": 0}
    for prim in Usd.PrimRange(task_root):
        if prim.IsInstanceProxy() or not prim.IsA(UsdGeom.Gprim):
            continue
        # Skip hidden physics skeletons and visual shells (already styled)
        if "/VisualShell" in str(prim.GetPath()):
            continue
        vis = UsdGeom.Imageable(prim).GetVisibilityAttr().Get()
        if vis == UsdGeom.Tokens.invisible:
            continue
        info = _read_preview_surface(prim)
        if info is None:
            continue
        if info["mat_path"] not in upgraded_mats:
            is_dyn = False
            cur = prim
            while cur and cur.IsValid() and str(cur.GetPath()) != "/World/Task":
                if cur.HasAPI(UsdPhysics.RigidBodyAPI):
                    is_dyn = True
                    break
                cur = cur.GetParent()
            _make_colored_omnipbr_mdl(stage, info["mat_path"], info, dynamic=is_dyn)
            upgraded_mats.add(info["mat_path"])

    return {"skinned": skinned, "materials_upgraded": len(upgraded_mats)}
