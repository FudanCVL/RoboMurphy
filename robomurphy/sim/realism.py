"""Full-room photorealistic environment layer for RoboMurphy.

Replaces the bare studio gray walls with real GenieSim / RoboWild indoor rooms
(kitchen, office, workshop/factory, lab, warehouse), real Poly Haven 4K HDRI DomeLight
illumination, Poly Haven CC0 OmniPBR workbench finishes (preserving PhysX friction!),
RoboDojo/RoboWild hero 3D visual skinning, and perimeter set dressing.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from robomurphy.paths import GENIESIM_ASSETS, HDRI_FILES, REALISM_ASSETS, ROBODOJO_ASSETS, ROBOWILD_ASSETS
from robomurphy.sim.robot import TABLE_Z
from robomurphy.sim.skinning import apply_visual_skinning, strip_visual_only

LIB_DIR = REALISM_ASSETS / "library"
RW_OBJ = ROBOWILD_ASSETS / "objects"
RD_OBJ = ROBODOJO_ASSETS / "Object" / "RoboDojo"

# 5 Realistic Themes -> GenieSim Full Indoor Room + Poly Haven 4K HDRI + Workbench PBR Finish + Accent Props
# Each room tuple: (usd_path, pos_xyz, yaw_deg, scale)
THEME_CONFIGS = {
    "kitchen": {
        "room": (GENIESIM_ASSETS / "background/kitchen/kitchen_1/background.usda", (0.0, 0.35, 0.0), 0.0, 1.0),
        "fallback_room": (RW_OBJ / "background/home_001/background.usda", (0.0, 0.60, 0.0), 0.0, 1.0),
        "hdri": "brown_studio",
        "hdri_intensity": 1.15,
        "hdri_yaw": 35.0,
        "key_kelvin": 3800.0,
        "key_intensity": 2800.0,
        "table_tex": "wood_table_001",
        "table_tint": (0.88, 0.78, 0.66),
        "table_scale": 0.75,
        "rail_tex": "brushed_steel",
        "rail_tint": (0.72, 0.74, 0.76),
        # Grounded floor-level kitchen background props only (zero floating tabletop overhangs!)
        "props": [],
    },
    "office": {
        # RoboWild home_001 warm plaster & oak interior + grounded office furniture (clean unobstructed backdrop!)
        "room": (RW_OBJ / "background/home_001/background.usda", (0.0, 0.85, 0.0), 0.0, 1.0),
        "fallback_room": (GENIESIM_ASSETS / "background/room/room_1/background.usda", (0.0, 0.60, 0.0), 0.0, 1.0),
        "hdri": "photo_studio",
        "hdri_intensity": 1.10,
        "hdri_yaw": 15.0,
        "key_kelvin": 4600.0,
        "key_intensity": 2700.0,
        "table_tex": "wood_table_worn",
        "table_tint": (0.86, 0.78, 0.68),
        "table_scale": 0.70,
        "rail_tex": "powder_coat_dark",
        "rail_tint": (0.28, 0.30, 0.34),
        "props": [
            (REALISM_ASSETS / "assets_mirror/Isaac/5.1/Isaac/Environments/Office/Props/SM_FileCabinet_01.usd", (-1.35, 1.65, 0.0), 18.0, 1.0),
            (REALISM_ASSETS / "assets_mirror/Isaac/5.1/Isaac/Environments/Office/Props/SM_ChairOffice.usd", (1.25, 1.55, 0.0), -145.0, 1.0),
            (RW_OBJ / "extwin/floor lamp001/model_floor_lamp_001.usd", (1.65, 1.95, 0.0), -25.0, 1.0),
        ],
    },
    "workshop": {
        "room": (GENIESIM_ASSETS / "background/common/factory/background.usd", (0.0, 1.20, 0.0), 0.0, 1.0),
        "fallback_room": (RW_OBJ / "background/home_001/background.usda", (0.0, 0.60, 0.0), 0.0, 1.0),
        "hdri": "industrial",
        "hdri_intensity": 1.25,
        "hdri_yaw": 80.0,
        "key_kelvin": 4300.0,
        "key_intensity": 3200.0,
        "table_tex": "wood_table_worn",
        "table_tint": (0.74, 0.64, 0.52),
        "table_scale": 0.65,
        "rail_tex": "brushed_steel",
        "rail_tint": (0.42, 0.44, 0.48),
        "props": [
            (RW_OBJ / "imagine/industrial_shelving_unit/1.0.0/industrial_shelving_unit.usd", (-1.55, 1.50, 0.0), 18.0, 1.0),
            (RW_OBJ / "imagine/parcel_box_4ft_x_2ft/parcel_box_4ft_x_2ft.usd", (1.50, 1.55, 0.0), -22.0, 0.55),
        ],
    },
    "lab": {
        "room": (GENIESIM_ASSETS / "background/laboratory/laboratory_2/background.usda", (0.0, 0.35, 0.0), 0.0, 1.0),
        "fallback_room": (RW_OBJ / "background/home_001/background.usda", (0.0, 0.60, 0.0), 0.0, 1.0),
        "hdri": "photo_studio",
        "hdri_intensity": 1.10,
        "hdri_yaw": 120.0,
        "key_kelvin": 5600.0,
        "key_intensity": 2900.0,
        "table_tex": "powder_coat_dark",
        "table_tint": (0.24, 0.27, 0.31),
        "table_scale": 0.60,
        "rail_tex": "chrome",
        "rail_tint": (0.78, 0.80, 0.84),
        # laboratory_2 already contains rich real lab chairs, shelves, boxes, and instruments!
        "props": [],
    },
    "warehouse": {
        "room": (GENIESIM_ASSETS / "background/market/market_1/background.usda", (0.0, 0.55, 0.0), 90.0, 1.0),
        "fallback_room": (GENIESIM_ASSETS / "background/common/factory/background.usd", (0.0, 1.20, 0.0), 90.0, 1.0),
        "hdri": "industrial",
        "hdri_intensity": 1.25,
        "hdri_yaw": 190.0,
        "key_kelvin": 4600.0,
        "key_intensity": 3100.0,
        "table_tex": "diamond_plate",
        "table_tint": (0.56, 0.59, 0.63),
        "table_scale": 0.45,
        "rail_tex": "powder_coat_dark",
        "rail_tint": (0.82, 0.62, 0.10),
        "props": [
            (RW_OBJ / "imagine/industrial_shelving_unit/1.0.0/industrial_shelving_unit.usd", (1.55, 1.55, 0.0), -25.0, 1.0),
            (RW_OBJ / "imagine/parcel_box_4ft_x_2ft/parcel_box_4ft_x_2ft.usd", (-1.50, 1.45, 0.0), 20.0, 0.65),
        ],
    },
}


def _blackbody_rgb(kelvin: float) -> tuple[float, float, float]:
    t = kelvin / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    srgb = [min(max(c, 0.0), 255.0) / 255.0 for c in (r, g, b)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    mx = max(linear) or 1.0
    return tuple(c / mx for c in linear)


def _upgrade_material_omnipbr(stage, mat_path: str, tex_name: str, tint: tuple[float, float, float], scale_m: float = 0.7):
    """Attach an OmniPBR MDL shader to an existing UsdShade.Material without altering its PhysX friction!"""
    if not (LIB_DIR / tex_name / "diff.jpg").exists():
        return
    mat_prim = stage.GetPrimAtPath(mat_path)
    if not mat_prim.IsValid():
        return
    mat = UsdShade.Material(mat_prim)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/RealismMDL")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
    shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)

    T = Sdf.ValueTypeNames

    def _s(k, tn, val, cs=None):
        a = shader.CreateInput(k, tn)
        a.Set(val)
        if cs:
            a.GetAttr().SetColorSpace(cs)

    _s("diffuse_texture", T.Asset, Sdf.AssetPath(str(LIB_DIR / tex_name / "diff.jpg")), "sRGB")
    _s("diffuse_tint", T.Color3f, Gf.Vec3f(*map(float, tint)))
    rough_p = LIB_DIR / tex_name / "rough.jpg"
    if rough_p.exists():
        _s("reflectionroughness_texture", T.Asset, Sdf.AssetPath(str(rough_p)), "raw")
        _s("reflection_roughness_texture_influence", T.Float, 0.85)
    nor_p = LIB_DIR / tex_name / "nor_gl.jpg"
    if nor_p.exists():
        _s("normalmap_texture", T.Asset, Sdf.AssetPath(str(nor_p)), "raw")
        _s("bump_factor", T.Float, 0.65)
    metal_p = LIB_DIR / tex_name / "metal.jpg"
    if metal_p.exists():
        _s("metallic_texture", T.Asset, Sdf.AssetPath(str(metal_p)), "raw")
        _s("metallic_texture_influence", T.Float, 1.0)
    _s("project_uvw", T.Bool, True)
    _s("world_or_object", T.Bool, False)
    _s("texture_scale", T.Float2, Gf.Vec2f(1.0 / scale_m, 1.0 / scale_m))
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")


def _clear_room_workbench_overlap(stage, room_root_path: str) -> int:
    """Hide any room furniture prims whose AABB overlaps our Dual Franka workbench/camera safety volume,
    while preserving room walls, floors, ceilings, windows, and distant cabinetry!"""
    root = stage.GetPrimAtPath(room_root_path)
    if not root.IsValid():
        return 0
    # Safety volume covering Dual Franka bases, full workbench, and main camera sightline
    safe_lo = np.array([-0.96, -0.78, 0.06], dtype=np.float64)
    safe_hi = np.array([+0.96, +1.05, 1.95], dtype=np.float64)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    hidden = 0

    for prim in Usd.PrimRange(root):
        if prim.IsInstanceProxy() or not prim.IsA(UsdGeom.Gprim):
            continue
        pname = str(prim.GetPath()).lower()
        # Never hide room floor, walls, ceilings, windows, lights
        if any(k in pname for k in ("floor", "ground", "wall", "ceiling", "roof", "top", "window", "curtain", "skirting", "pipe")):
            continue
        bb = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if bb.IsEmpty():
            continue
        lo = np.array(bb.GetMin(), dtype=np.float64)
        hi = np.array(bb.GetMax(), dtype=np.float64)
        span = hi - lo
        # Never hide large architectural shells (> 3.0 m in X or Y) or flat floor slabs (hi[2] < 0.08)
        if span[0] > 3.0 or span[1] > 3.0 or hi[2] < 0.08 or lo[2] > 2.05:
            continue
        # Hide if overlapping our workbench/camera safety volume!
        if np.all(hi > safe_lo) and np.all(lo < safe_hi):
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden += 1
    return hidden


def _mount_indoor_room(stage, cfg: dict) -> tuple[str | None, int]:
    """Hide plain gray walls and reference a complete GenieSim/RoboWild indoor room around the workbench."""
    room_spec = cfg["room"]
    room_path = Path(room_spec[0])
    if not room_path.exists():
        room_spec = cfg["fallback_room"]
        room_path = Path(room_spec[0])
    if not room_path.exists():
        return None, 0

    # Hide plain studio walls & gray floor visuals (keep Floor collider invisible as safety catch plane!)
    for p in ("/World/Environment/BackWall", "/World/Environment/LeftWall", "/World/Environment/RightWall", "/World/Environment/Floor"):
        prim = stage.GetPrimAtPath(p)
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()
            if p != "/World/Environment/Floor" and prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)

    pos, yaw, scale = room_spec[1], room_spec[2], room_spec[3]
    root_path = "/World/RealismRoom"
    room_prim = stage.DefinePrim(root_path, "Xform")
    room_prim.GetReferences().AddReference(str(room_path))
    xf = UsdGeom.Xformable(room_prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    if abs(yaw) > 1e-3:
        xf.AddRotateZOp().Set(float(yaw))
    if abs(scale - 1.0) > 1e-3:
        xf.AddScaleOp().Set(Gf.Vec3f(float(scale), float(scale), float(scale)))

    # Strip all physics/scripts from the architectural room shell and disable duplicate internal room DomeLights
    strip_visual_only(stage, root_path)
    for prim in Usd.PrimRange(room_prim):
        if prim.IsInstanceProxy():
            continue
        if prim.IsA(UsdLux.DomeLight):
            UsdGeom.Imageable(prim).MakeInvisible()
            UsdLux.DomeLight(prim).CreateIntensityAttr(0.0)

    hidden_cnt = _clear_room_workbench_overlap(stage, root_path)
    return room_path.parent.name, hidden_cnt


def _configure_hdri_lighting(stage, cfg: dict) -> str | None:
    """Apply Poly Haven 4K HDRI to DomeLight + warm/cool architectural overhead key light."""
    hdri_key = cfg.get("hdri", "photo_studio")
    hdri_path = HDRI_FILES.get(hdri_key)
    dome_prim = stage.GetPrimAtPath("/World/Lights/DomeLight")
    used_hdri = None
    if dome_prim.IsValid():
        dome = UsdLux.DomeLight(dome_prim)
        if hdri_path is not None and hdri_path.exists():
            dome.CreateTextureFileAttr(Sdf.AssetPath(str(hdri_path)))
            dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
            dome.CreateIntensityAttr(float(cfg.get("hdri_intensity", 1.1)))
            dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
            xf = UsdGeom.Xformable(dome_prim)
            xf.ClearXformOpOrder()
            xf.AddRotateZOp().Set(float(cfg.get("hdri_yaw", 0.0)))
            used_hdri = hdri_path.name
        else:
            dome.CreateIntensityAttr(260.0)

    key_prim = stage.GetPrimAtPath("/World/Lights/OverheadKey")
    if key_prim.IsValid():
        key = UsdLux.RectLight(key_prim)
        key.CreateIntensityAttr(float(cfg["key_intensity"]))
        key.CreateColorAttr(Gf.Vec3f(*_blackbody_rgb(cfg["key_kelvin"])))
        key.CreateWidthAttr(1.5)
        key.CreateHeightAttr(0.95)
    return used_hdri


def apply_theme_realism(stage, theme: str, enable_props: bool = True, enable_skinning: bool = True) -> dict:
    """Apply full GenieSim indoor room, Poly Haven 4K HDRI, OmniPBR workbench, hero 3D skinning, and accent props."""
    cfg = THEME_CONFIGS.get(theme, THEME_CONFIGS["office"])

    # 1. Full GenieSim / RoboWild Indoor Room + Auto-Clear Workbench Volume
    room_name, hidden_furniture = _mount_indoor_room(stage, cfg)

    # 2. Poly Haven 4K HDRI DomeLight + Architectural Key Light
    used_hdri = _configure_hdri_lighting(stage, cfg)

    # 3. Workbench Surface & Frame OmniPBR Upgrade (preserving PhysX friction!)
    _upgrade_material_omnipbr(stage, "/World/Materials/WorkbenchTop", cfg["table_tex"], cfg["table_tint"], cfg["table_scale"])
    _upgrade_material_omnipbr(stage, "/World/Materials/WorkbenchRail", cfg["rail_tex"], cfg["rail_tint"], 0.35)
    _upgrade_material_omnipbr(stage, "/World/Materials/WorkbenchLeg", "powder_coat_dark", (0.20, 0.22, 0.25), 0.40)

    # 4. Zero-Physics-Regression 3D Hero Object Skinning + Universal Task Material OmniPBR Upgrade
    skin_info = apply_visual_skinning(stage, theme=theme) if enable_skinning else {"skinned": [], "materials_upgraded": 0}

    # 5. Subtle Perimeter Accent Props (strictly outside active workbench manipulation corridor!)
    loaded_props = []
    if enable_props:
        UsdGeom.Xform.Define(stage, "/World/RealismProps")
        for idx, (asset_path, pos, yaw, scale) in enumerate(cfg["props"]):
            if not Path(asset_path).exists():
                continue
            p_path = f"/World/RealismProps/{theme}_{idx}"
            prim = stage.DefinePrim(p_path, "Xform")
            prim.GetReferences().AddReference(str(asset_path))
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
            xf.AddRotateZOp().Set(float(yaw))
            xf.AddScaleOp().Set(Gf.Vec3f(float(scale), float(scale), float(scale)))
            strip_visual_only(stage, p_path)
            loaded_props.append(Path(asset_path).parent.name)

    if room_name is None and used_hdri is None and not skin_info["skinned"] and skin_info["materials_upgraded"] == 0:
        print(
            "[robomurphy.realism] Optional external realism assets not found; "
            "running cleanly with native Isaac Sim geometry and materials "
            "(see docs/ASSETS.md to enable photorealistic rooms and 3D skins).",
            flush=True,
        )

    return {
        "theme": theme,
        "room": room_name,
        "hidden_overlap_furniture": hidden_furniture,
        "hdri": used_hdri,
        "skinned": skin_info["skinned"],
        "materials_upgraded": skin_info["materials_upgraded"],
        "props_loaded": loaded_props,
    }
