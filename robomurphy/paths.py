"""Environment-driven asset and runtime path configuration for RoboMurphy.

All external realism 3D asset paths (GenieSim / RoboDojo / RoboWild / Poly Haven HDRIs)
are optional and configured via environment variables. When absent, ``robomurphy.sim.realism``
and ``robomurphy.sim.skinning`` gracefully fall back to Isaac Sim native geometry and preview
materials so users can run the full 101-task physics benchmark out of the box.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(key: str, default: str | Path) -> Path:
    val = os.environ.get(key, "").strip()
    return Path(val).expanduser() if val else Path(default).expanduser()


def _discover_isaac_bundled_franka() -> str | None:
    """Best-effort discovery of a local Franka Panda USD installed alongside Isaac Sim."""
    candidates = (
        Path.home() / "isaacsim_assets/Assets/Isaac/5.1/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd",
        Path.home() / "isaacsim_assets/Assets/Isaac/4.5/Isaac/Robots/Franka/franka.usd",
        Path("/isaac-sim/assets/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"),
    )
    for path in candidates:
        if path.exists():
            return str(path)
    return None


def _discover_isaac_bundled_hdri() -> Path | None:
    """Locate Isaac Sim's built-in studio HDRI without hardcoding a Python minor version."""
    try:
        import isaacsim  # type: ignore

        pkg_root = Path(isaacsim.__file__).resolve().parent
        matches = sorted(
            pkg_root.glob("extscache/omni.kit.widget.material_preview-*/data/domeLight/photo_studio_01_4k.hdr")
        )
        if matches:
            return matches[-1]
    except Exception:
        pass
    return None


# Root directory for local assets (Franka USD, realism textures, RoboWild, etc.)
ASSETS_DIR: Path = _env_path("ROBOMURPHY_ASSETS_DIR", Path.cwd() / "assets")
CACHE_DIR: Path = _env_path("ROBOMURPHY_CACHE_DIR", Path.home() / ".cache" / "robomurphy")

# Default Franka Panda USD location (can be overridden by ROBOMURPHY_FRANKA_USD)
_DEFAULT_LOCAL_FRANKA = ASSETS_DIR / "nvidia/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
FRANKA_USD: str = os.environ.get("ROBOMURPHY_FRANKA_USD", "").strip() or (
    str(_DEFAULT_LOCAL_FRANKA)
    if _DEFAULT_LOCAL_FRANKA.exists()
    else (_discover_isaac_bundled_franka() or str(_DEFAULT_LOCAL_FRANKA))
)


def resolve_franka_usd() -> str:
    """Resolve the Franka Panda USD path or Nucleus URL at runtime.

    Resolution order:
    1. ``ROBOMURPHY_FRANKA_USD`` environment variable (local path or ``https://`` / ``omniverse://`` URL)
    2. ``$ROBOMURPHY_ASSETS_DIR/nvidia/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd``
    3. Common local Isaac Sim asset pack directories
    4. Isaac Sim's built-in ``get_assets_root_path()`` helper (when running inside SimulationApp)
    """
    explicit = os.environ.get("ROBOMURPHY_FRANKA_USD", "").strip()
    if explicit:
        return explicit
    if _DEFAULT_LOCAL_FRANKA.exists():
        return str(_DEFAULT_LOCAL_FRANKA)
    discovered = _discover_isaac_bundled_franka()
    if discovered:
        return discovered
    try:
        from isaacsim.storage.native import get_assets_root_path  # type: ignore

        root = get_assets_root_path()
        if root:
            return f"{root.rstrip('/')}/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
    except Exception:
        pass
    return FRANKA_USD


# Optional photorealistic 3D asset packs (gracefully skipped when absent)
REALISM_ASSETS: Path = _env_path("ROBOMURPHY_REALISM_DIR", ASSETS_DIR / "realism")
ROBOWILD_ASSETS: Path = _env_path("ROBOMURPHY_ROBOWILD_DIR", ASSETS_DIR / "robowild")
GENIESIM_ASSETS: Path = _env_path("GENIESIM_ASSETS_DIR", ASSETS_DIR / "GenieSimAssets")
ROBODOJO_ASSETS: Path = _env_path("ROBODOJO_ASSETS_DIR", ASSETS_DIR / "RoboDojo_Assets")

# Optional Poly Haven 4K HDRI DomeLight maps (falls back to studio DomeLight when absent)
HDRI_FILES: dict[str, Path | None] = {
    "brown_studio": _env_path(
        "ROBOMURPHY_HDRI_BROWN_STUDIO",
        ROBODOJO_ASSETS / "Background/brown_photostudio_02_4k.hdr",
    ),
    "photo_studio": (
        Path(os.environ["ROBOMURPHY_HDRI_PHOTO_STUDIO"]).expanduser()
        if os.environ.get("ROBOMURPHY_HDRI_PHOTO_STUDIO", "").strip()
        else (_discover_isaac_bundled_hdri() or (REALISM_ASSETS / "hdri/photo_studio_01_4k.hdr"))
    ),
    "industrial": _env_path(
        "ROBOMURPHY_HDRI_INDUSTRIAL",
        ROBODOJO_ASSETS / "Room/Simple_Room/SubUSDs/textures/abandoned_parking_4k.hdr",
    ),
}
