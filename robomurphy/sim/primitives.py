"""USD geometry, rigid bodies, joints, drives, friction materials, and high-contrast emissive panels."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

try:
    from pxr import PhysxSchema
except ImportError:
    PhysxSchema = None

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
)


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def yaw_quat(yaw_rad: float) -> tuple[float, float, float, float]:
    """Quaternion (w, x, y, z) for rotation around +Z by yaw_rad."""
    half = 0.5 * yaw_rad
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def euler_xyz_quat(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    """Intrinsic/extrinsic XYZ Euler angles -> quaternion (w, x, y, z)."""
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    w = cx * cy * cz + sx * sy * sz
    x = sx * cy * cz - cx * sy * sz
    y = cx * sy * cz + sx * cy * sz
    z = cx * cy * sz - sx * sy * cz
    return (w, x, y, z)


def transform(prim, position: Sequence[float], orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0), scale: Sequence[float] | None = None):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Quatd(float(orientation[0]), Gf.Vec3d(*map(float, orientation[1:])))
    )
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))


def material(
    stage,
    name: str,
    color: tuple[float, float, float],
    friction: float = 0.8,
    dynamic_friction: float | None = None,
    restitution: float = 0.0,
    roughness: float = 0.55,
    metallic: float = 0.0,
    opacity: float = 1.0,
    emissive: tuple[float, float, float] | None = None,
    friction_combine: str = "average",
):
    """Create or update a UsdPreviewSurface + PhysX material."""
    path = "/World/Materials/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if emissive is not None:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, emissive)))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

    phys = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    phys.CreateStaticFrictionAttr(float(friction))
    phys.CreateDynamicFrictionAttr(float(friction if dynamic_friction is None else dynamic_friction))
    phys.CreateRestitutionAttr(float(restitution))
    if PhysxSchema is not None:
        px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
        px.CreateFrictionCombineModeAttr(friction_combine)
        px.CreateRestitutionCombineModeAttr("min")
    return mat


def collider(prim, mat=None, approximation: str | None = None, contact_offset: float = 0.002):
    UsdPhysics.CollisionAPI.Apply(prim)
    if PhysxSchema is not None:
        api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        api.CreateContactOffsetAttr(float(contact_offset))
        api.CreateRestOffsetAttr(0.0)
    if approximation is not None:
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
        UsdShade.MaterialBindingAPI(prim).Bind(mat, materialPurpose="physics")


def box(
    stage,
    path: str,
    pos: Sequence[float],
    size: Sequence[float],
    mat,
    orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    collision: bool = True,
):
    geom = UsdGeom.Cube.Define(stage, path)
    geom.CreateSizeAttr(1.0)
    transform(geom.GetPrim(), pos, orientation, scale=size)
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    if collision:
        collider(geom.GetPrim(), mat)
    return geom.GetPrim()


def cylinder(
    stage,
    path: str,
    pos: Sequence[float],
    radius: float,
    height: float,
    axis: str,
    mat,
    orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    collision: bool = True,
):
    geom = UsdGeom.Cylinder.Define(stage, path)
    geom.CreateRadiusAttr(float(radius))
    geom.CreateHeightAttr(float(height))
    geom.CreateAxisAttr(axis)
    transform(geom.GetPrim(), pos, orientation)
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    if collision:
        collider(geom.GetPrim(), mat)
    return geom.GetPrim()


def sphere(
    stage,
    path: str,
    pos: Sequence[float],
    radius: float,
    mat,
    collision: bool = True,
):
    geom = UsdGeom.Sphere.Define(stage, path)
    geom.CreateRadiusAttr(float(radius))
    transform(geom.GetPrim(), pos)
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
    if collision:
        collider(geom.GetPrim(), mat)
    return geom.GetPrim()


def tapered_prism(
    stage,
    path: str,
    bottom_xy: Sequence[tuple[float, float]],
    top_xy: Sequence[tuple[float, float]],
    z0: float,
    z1: float,
    mat,
    collision: bool = True,
):
    """Convex prism from bottom 2D CCW outline at z0 to top 2D CCW outline at z1."""
    n = len(bottom_xy)
    mesh = UsdGeom.Mesh.Define(stage, path)
    pts = [Gf.Vec3f(float(x), float(y), float(z0)) for x, y in bottom_xy] + [
        Gf.Vec3f(float(x), float(y), float(z1)) for x, y in top_xy
    ]
    sides = [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)]
    faces = [list(range(n))[::-1], list(range(n, 2 * n))] + sides
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    if mat is not None:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    if collision:
        collider(mesh.GetPrim(), mat, approximation=UsdPhysics.Tokens.convexHull)
    return mesh.GetPrim()


def rigid_body(
    stage,
    path: str,
    pos: Sequence[float],
    mass: float,
    orientation: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    linear_damping: float = 0.05,
    angular_damping: float = 0.08,
    ccd: bool = True,
    com: Sequence[float] | None = None,
):
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    transform(prim, pos, orientation)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr(float(mass))
    if com is not None:
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
    if PhysxSchema is not None:
        api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        api.CreateSolverPositionIterationCountAttr(32)
        api.CreateSolverVelocityIterationCountAttr(8)
        api.CreateEnableCCDAttr(bool(ccd))
        api.CreateLinearDampingAttr(float(linear_damping))
        api.CreateAngularDampingAttr(float(angular_damping))
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
    return prim


def joint(
    stage,
    cls,
    path: str,
    body0: str | None,
    body1: str,
    pos0: Sequence[float],
    pos1: Sequence[float],
    axis: str | None = None,
    limits: tuple[float, float] | None = None,
    rot0: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    rot1: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    collision_enabled: bool = False,
):
    obj = cls.Define(stage, path)
    if body0 is not None:
        obj.CreateBody0Rel().SetTargets([body0])
    obj.CreateBody1Rel().SetTargets([body1])
    obj.CreateLocalPos0Attr(Gf.Vec3f(*map(float, pos0)))
    obj.CreateLocalPos1Attr(Gf.Vec3f(*map(float, pos1)))
    obj.CreateLocalRot0Attr(Gf.Quatf(float(rot0[0]), Gf.Vec3f(*map(float, rot0[1:]))))
    obj.CreateLocalRot1Attr(Gf.Quatf(float(rot1[0]), Gf.Vec3f(*map(float, rot1[1:]))))
    obj.CreateCollisionEnabledAttr(bool(collision_enabled))
    if axis is not None:
        obj.CreateAxisAttr(axis)
    if limits is not None:
        obj.CreateLowerLimitAttr(float(limits[0]))
        obj.CreateUpperLimitAttr(float(limits[1]))
    return obj


def drive(
    joint_obj,
    kind: str,
    stiffness: float,
    damping: float,
    max_force: float,
    target_pos: float = 0.0,
    target_vel: float = 0.0,
):
    api = UsdPhysics.DriveAPI.Apply(joint_obj.GetPrim(), kind)
    api.CreateTypeAttr("force")
    api.CreateStiffnessAttr(float(stiffness))
    api.CreateDampingAttr(float(damping))
    api.CreateMaxForceAttr(float(max_force))
    api.CreateTargetPositionAttr(float(target_pos))
    api.CreateTargetVelocityAttr(float(target_vel))
    return api


def cabinet_light(
    stage,
    path: str,
    pos: Sequence[float],
    width: float = 0.18,
    height: float = 0.14,
    intensity: float = 2400.0,
    color: tuple[float, float, float] = (1.0, 0.96, 0.90),
):
    """Add a compact downward-facing interior LED RectLight inside a cabinet/shelf (no physics collider)."""
    light = UsdLux.RectLight.Define(stage, path)
    light.CreateWidthAttr(float(width))
    light.CreateHeightAttr(float(height))
    light.CreateIntensityAttr(float(intensity))
    light.CreateColorAttr(Gf.Vec3f(*map(float, color)))
    # RectLight emits along -Z by default in USD, pointing straight down into the compartment!
    transform(light.GetPrim(), pos)
    return light.GetPrim()


def render_indicator_panel(
    led_rgb: tuple[int, int, int],
    icon: str = "dot",
    bg_rgb: tuple[int, int, int] = (24, 27, 32),
    size: tuple[int, int] = (256, 144),
) -> Image.Image:
    """Render a compact dark-bezel LED status lamp + vector icon (ZERO spoiler text!)."""
    w, h = size
    img = Image.new("RGBA", (w, h), (*bg_rgb, 255))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([4, 4, w - 5, h - 5], radius=16, outline=(120, 128, 140, 255), width=5)

    # Glowing circular status LED on left/center
    cx = w // 2 if icon == "dot" else int(w * 0.34)
    cy = h // 2
    r = int(min(w, h) * 0.28)
    # Soft outer halo ring
    halo = tuple(min(255, int(c * 0.55 + 20)) for c in led_rgb)
    draw.ellipse([cx - r - 8, cy - r - 8, cx + r + 8, cy + r + 8], fill=(*halo, 255))
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*led_rgb, 255), outline=(245, 248, 252, 255), width=4)

    if icon == "dot":
        return img

    # Clean neutral vector icon on right side (no words!)
    ix = int(w * 0.72)
    iy = h // 2
    ir = int(min(w, h) * 0.24)
    fg = (*led_rgb, 255)
    if icon == "power":
        draw.arc([ix - ir, iy - ir, ix + ir, iy + ir], start=-55, end=235, fill=fg, width=7)
        draw.line([ix, iy - ir - 4, ix, iy - 2], fill=fg, width=7)
    elif icon == "heat":
        for dx in (-16, 0, 16):
            draw.line([ix + dx, iy + ir - 4, ix + dx - 5, iy, ix + dx + 5, iy - 10, ix + dx, iy - ir + 4], fill=fg, width=6)
    elif icon == "check":
        draw.line([ix - ir + 2, iy + 2, ix - 4, iy + ir - 6, ix + ir, iy - ir + 6], fill=fg, width=8)
    elif icon == "warn":
        pts = [(ix, iy - ir), (ix - ir, iy + ir - 2), (ix + ir, iy + ir - 2)]
        draw.polygon(pts, outline=fg, width=6)
        draw.line([ix, iy - ir + 16, ix, iy + 6], fill=fg, width=6)
        draw.ellipse([ix - 4, iy + 12, ix + 4, iy + 20], fill=fg)
    elif icon == "stop":
        draw.ellipse([ix - ir, iy - ir, ix + ir, iy + ir], outline=fg, width=7)
        draw.line([ix - ir + 8, iy + ir - 8, ix + ir - 8, iy - ir + 8], fill=fg, width=7)
    elif icon == "up":
        draw.line([ix - ir + 4, iy + 8, ix, iy - ir + 4, ix + ir - 4, iy + 8], fill=fg, width=8)
        draw.line([ix, iy - ir + 8, ix, iy + ir - 2], fill=fg, width=8)
    return img


def render_status_banner(
    text: str,
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int] = (255, 255, 255),
    subtitle: str = "",
    bar_frac: float | None = None,
    bar_ok_range: tuple[float, float] | None = None,
    icons: list[tuple[str, bool | None]] | None = None,
    size: tuple[int, int] = (512, 320),
) -> Image.Image:
    """Render a huge high-contrast status display legible even at 224x224 VLA camera resolution."""
    w, h = size
    img = Image.new("RGBA", (w, h), (*bg_rgb, 255))
    draw = ImageDraw.Draw(img)
    # Thick outer border for contrast against any background
    draw.rectangle([6, 6, w - 7, h - 7], outline=(245, 245, 245, 255), width=8)

    if icons is not None:
        # Multi-lamp dashboard (e.g. H10: [PWR], [DOOR], [VENT])
        n = len(icons)
        pad = 22
        slot_w = (w - pad * (n + 1)) // n
        for idx, (label, state) in enumerate(icons):
            x0 = pad + idx * (slot_w + pad)
            y0 = 36
            x1 = x0 + slot_w
            y1 = h - 96
            if state is None:
                c = (50, 55, 62, 255)
            elif state:
                c = (28, 195, 72, 255)
            else:
                c = (225, 42, 42, 255)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=18, fill=c, outline=(255, 255, 255, 255), width=5)
            font = _load_font(44)
            draw.text(((x0 + x1) / 2, (y0 + y1) / 2), label, fill=(255, 255, 255, 255), font=font, anchor="mm")
        if text:
            font_b = _load_font(56)
            draw.text((w / 2, h - 48), text, fill=(*fg_rgb, 255), font=font_b, anchor="mm")
        return img

    if bar_frac is not None:
        # Three-zone weight gauge (M09 electronic scale)
        font_t = _load_font(62)
        draw.text((w / 2, 68), text, fill=(*fg_rgb, 255), font=font_t, anchor="mm")
        bx0, by0, bx1, by1 = 36, 140, w - 36, 235
        bw = bx1 - bx0
        lo, hi = bar_ok_range if bar_ok_range else (0.4, 0.65)
        lo = max(0.0, min(1.0, float(lo)))
        hi = max(lo, min(1.0, float(hi)))
        draw.rectangle([bx0, by0, int(bx0 + lo * bw), by1], fill=(210, 48, 48, 255))
        draw.rectangle([int(bx0 + lo * bw), by0, int(bx0 + hi * bw), by1], fill=(32, 190, 74, 255))
        draw.rectangle([int(bx0 + hi * bw), by0, bx1, by1], fill=(210, 48, 48, 255))
        draw.rectangle([bx0, by0, bx1, by1], outline=(255, 255, 255, 255), width=5)
        cx = int(bx0 + max(0.0, min(1.0, bar_frac)) * bw)
        draw.rectangle([cx - 8, by0 - 16, cx + 8, by1 + 16], fill=(255, 240, 60, 255), outline=(20, 20, 20, 255), width=3)
        if subtitle:
            draw.text((w / 2, 278), subtitle, fill=(240, 240, 240, 255), font=_load_font(34), anchor="mm")
        return img

    # Classic giant banner text (+ optional subtitle)
    font_size = 110
    while font_size > 28:
        f = _load_font(font_size)
        if draw.textlength(text, font=f) <= w - 48:
            break
        font_size -= 6
    cy = h * (0.42 if subtitle else 0.50)
    draw.text((w / 2, cy), text, fill=(*fg_rgb, 255), font=_load_font(font_size), anchor="mm")
    if subtitle:
        draw.text((w / 2, h * 0.76), subtitle, fill=(*fg_rgb, 255), font=_load_font(40), anchor="mm")
    return img


class DisplayPanel:
    """High-contrast emissive quad display whose state texture can swap cleanly at runtime."""

    def __init__(
        self,
        stage,
        path: str,
        center: Sequence[float],
        width: float,
        height: float,
        facing: tuple[float, float] = (0.0, -1.0),
        states: dict[str, Image.Image] | None = None,
        initial: str = "OFF",
    ):
        self.stage = stage
        self.path = path
        self.textures: dict[str, str] = {}
        self.current_state = None
        if states is None:
            states = {"OFF": render_status_banner("OFF", (25, 28, 34))}
        for key, img in states.items():
            with tempfile.NamedTemporaryFile(prefix=f"murphy-disp-{key}-", suffix=".png", delete=False) as f:
                img.save(f, format="PNG")
                self.textures[key] = f.name

        mat_name = "Disp_" + path.strip("/").replace("/", "_")
        mat_path = "/World/Materials/" + mat_name
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, mat_path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        uv = UsdShade.Shader.Define(stage, mat_path + "/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        self.tex = UsdShade.Shader.Define(stage, mat_path + "/Tex")
        self.tex.CreateIdAttr("UsdUVTexture")
        self.tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        self.tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        self.tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(self.tex.ConnectableAPI(), "rgb")
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(self.tex.ConnectableAPI(), "rgb")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

        norm = math.hypot(facing[0], facing[1]) or 1.0
        fx, fy = facing[0] / norm, facing[1] / norm
        rx, ry = -fy * width / 2.0, fx * width / 2.0
        x, y, z = map(float, center)
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([
            Gf.Vec3f(x - rx, y - ry, z - height / 2.0),
            Gf.Vec3f(x + rx, y + ry, z - height / 2.0),
            Gf.Vec3f(x + rx, y + ry, z + height / 2.0),
            Gf.Vec3f(x - rx, y - ry, z + height / 2.0),
        ])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        ).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        self.prim = mesh.GetPrim()
        self.set_state(initial if initial in self.textures else next(iter(self.textures)))

    def set_state(self, state: str):
        if state == self.current_state or state not in self.textures:
            return
        self.tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(self.textures[state]))
        self.current_state = state

    def set_dynamic_image(self, key: str, img: Image.Image):
        """Cache and switch to a newly rendered state image."""
        if key not in self.textures:
            with tempfile.NamedTemporaryFile(prefix=f"murphy-dyn-{key}-", suffix=".png", delete=False) as f:
                img.save(f, format="PNG")
                self.textures[key] = f.name
        self.set_state(key)


def get_prim_world_pose(prim) -> tuple[np.ndarray, np.ndarray]:
    """Read (position[3], rot_matrix[3,3]) of a prim in world coordinates via UsdGeom.Xformable."""
    xform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    pos = np.array(xform.ExtractTranslation(), dtype=np.float64)
    rot_m = xform.ExtractRotationMatrix()
    # USD GfMatrix3d is row-vector convention; transpose for column-vector rotation matrix
    R = np.array([[rot_m[j][i] for j in range(3)] for i in range(3)], dtype=np.float64)
    return pos, R
