# External 3D Assets & Fallback Guide

RoboMurphy separates **physics skeletons** (OpenUSD rigid bodies, joints, drives, and contact materials generated procedurally in code) from **photorealistic visual assets** (3D hero meshes, indoor room environments, 4K HDRI lighting, and PBR workbench textures).

> **Zero-External-Realism Quick Start:** All realism asset packs (GenieSim, RoboDojo, RoboWild, Poly Haven HDRI/PBR) are **strictly optional**. Only the **Franka Panda USD** robot model (bundled with NVIDIA Isaac Sim's official asset server or local asset pack) is required to run physics simulations. When realism packs are absent—or when `--no-realism` is passed—`robomurphy/sim/realism.py` and `robomurphy/sim/skinning.py` automatically fall back to clean native Isaac Sim geometry and `UsdPreviewSurface` materials without raising `FileNotFoundError`.

---

## 1. Summary of Assets & Upstream Licenses

RoboMurphy's **code** is released under the **Apache-2.0 License** (`LICENSE`). All third-party 3D models, textures, and HDRI maps are **not redistributed** in this repository and remain subject to their respective upstream licenses:

| Asset Pack | Role in RoboMurphy | Required? | Environment Variable | Upstream Source & License |
| :--- | :--- | :---: | :--- | :--- |
| **NVIDIA Isaac Sim Franka Panda USD** | Dual Franka Panda 14-DoF articulated robot arms & grippers | **Required** (for sim) | `ROBOMURPHY_FRANKA_USD` (or auto-discovered via Isaac Sim) | NVIDIA Isaac Sim 5.1 Official Assets — [NVIDIA Omniverse / Isaac Sim License](https://docs.isaacsim.omniverse.nvidia.com/) |
| **Poly Haven 4K HDRI & PBR Textures** | DomeLight environment illumination & OmniPBR workbench/object detail | Optional | `ROBOMURPHY_REALISM_DIR` / `ROBOMURPHY_HDRI_*` | [Poly Haven](https://polyhaven.com/) — **CC0 1.0 Public Domain** |
| **GenieSim Assets** | Full indoor background rooms (`kitchen`, `factory`, `laboratory`, `market`, `room`) & ceramic plate shell | Optional | `GENIESIM_ASSETS_DIR` | [GenieSim / AgiBot World](https://huggingface.co/datasets/agibot-world/GenieSimAssets) — Upstream dataset license (non-commercial research) |
| **RoboDojo Assets** | Hero tabletop `.usdz` 3D object skins (`Rigid/` & `Clutter/`) and background HDRIs | Optional | `ROBODOJO_ASSETS_DIR` | RoboDojo 3D Asset Library — Upstream dataset license |
| **RoboWild Assets** | Office indoor room (`home_001`), fallback room, and perimeter background furniture props | Optional | `ROBOMURPHY_ROBOWILD_DIR` | RoboWild 3D Scene Assets — Upstream dataset license |

---

## 2. How Franka Panda USD Is Resolved

At runtime, `robomurphy.paths.resolve_franka_usd()` resolves `franka.usd` in the following order:

1. Explicit `ROBOMURPHY_FRANKA_USD` environment variable (supports both a local file path and an `https://` / `omniverse://` Isaac Sim Nucleus URL).
2. Local asset root: `$ROBOMURPHY_ASSETS_DIR/nvidia/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd`.
3. Standard local Isaac Sim asset pack locations (`~/isaacsim_assets/Assets/Isaac/5.1/...` or `/isaac-sim/assets/...`).
4. Isaac Sim's built-in `isaacsim.storage.native.get_assets_root_path()` (automatically pulls NVIDIA's public S3/Nucleus asset root when Isaac Sim is running with internet access).

To download NVIDIA's Isaac Sim 5.1 asset pack locally for offline execution, follow the official [Isaac Sim Assets Installation Guide](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_faq.html#assets-pack) and point `ROBOMURPHY_FRANKA_USD` (or `ROBOMURPHY_ASSETS_DIR`) to your downloaded directory.

---

## 3. Expected Directory Layout (Full Photorealistic Mode)

If you want to enable the full photorealistic RTX PathTracing visuals used in the paper and 15 fps demo videos, organize your local assets as follows (or point each pack to an existing directory via its environment variable):

```text
$ROBOMURPHY_ASSETS_DIR/                  # Default: ./assets
├── nvidia/
│   └── Isaac/Robots/FrankaRobotics/FrankaPanda/
│       └── franka.usd
├── realism/                             # Override with ROBOMURPHY_REALISM_DIR
│   ├── library/                         # Poly Haven CC0 PBR textures
│   │   ├── wood_table_001/{diff.jpg,rough.jpg,nor_gl.jpg}
│   │   ├── wood_table_worn/{diff.jpg,rough.jpg,nor_gl.jpg}
│   │   ├── brushed_steel/{diff.jpg,rough.jpg,nor_gl.jpg,metal.jpg}
│   │   ├── powder_coat_dark/{diff.jpg,rough.jpg,nor_gl.jpg}
│   │   ├── diamond_plate/{diff.jpg,rough.jpg,nor_gl.jpg,metal.jpg}
│   │   ├── chrome/{diff.jpg,rough.jpg,nor_gl.jpg,metal.jpg}
│   │   ├── rubber/{diff.jpg,rough.jpg,nor_gl.jpg}
│   │   ├── plastic/{diff.jpg,rough.jpg,nor_gl.jpg}
│   │   ├── painted_metal/{diff.jpg,rough.jpg,nor_gl.jpg}
│   │   └── plaster_wall/{diff.jpg,rough.jpg,nor_gl.jpg}
│   ├── hdri/
│   │   └── photo_studio_01_4k.hdr       # Optional fallback if not found in Isaac Sim extscache
│   └── assets_mirror/Isaac/5.1/Isaac/Environments/Office/Props/
│       ├── SM_FileCabinet_01.usd
│       └── SM_ChairOffice.usd
├── robowild/                            # Override with ROBOMURPHY_ROBOWILD_DIR
│   └── objects/
│       ├── background/home_001/background.usda
│       ├── extwin/floor lamp001/model_floor_lamp_001.usd
│       └── imagine/
│           ├── industrial_shelving_unit/1.0.0/industrial_shelving_unit.usd
│           └── parcel_box_4ft_x_2ft/parcel_box_4ft_x_2ft.usd
├── GenieSimAssets/                      # Override with GENIESIM_ASSETS_DIR
│   ├── background/
│   │   ├── kitchen/kitchen_1/background.usda
│   │   ├── room/room_1/background.usda
│   │   ├── common/factory/background.usd
│   │   ├── laboratory/laboratory_2/background.usda
│   │   └── market/market_1/background.usda
│   └── objects/benchmark/plate/benchmark_plate_000/Aligned.usd
└── RoboDojo_Assets/                     # Override with ROBODOJO_ASSETS_DIR
    ├── Background/brown_photostudio_02_4k.hdr
    ├── Room/Simple_Room/SubUSDs/textures/abandoned_parking_4k.hdr
    └── Object/RoboDojo/{Rigid,Clutter}/...
```

---

## 4. Environment Variables Reference

```bash
# Core asset & cache directories
export ROBOMURPHY_ASSETS_DIR=/path/to/assets
export ROBOMURPHY_CACHE_DIR=~/.cache/robomurphy
export ROBOMURPHY_FRANKA_USD=/path/to/franka.usd

# Optional realism asset packs (can live anywhere on disk)
export ROBOMURPHY_REALISM_DIR=/path/to/realism
export ROBOMURPHY_ROBOWILD_DIR=/path/to/robowild
export GENIESIM_ASSETS_DIR=/path/to/GenieSimAssets
export ROBODOJO_ASSETS_DIR=/path/to/RoboDojo_Assets

# Optional custom 4K HDRIs
export ROBOMURPHY_HDRI_BROWN_STUDIO=/path/to/brown_photostudio_02_4k.hdr
export ROBOMURPHY_HDRI_PHOTO_STUDIO=/path/to/photo_studio_01_4k.hdr
export ROBOMURPHY_HDRI_INDUSTRIAL=/path/to/abandoned_parking_4k.hdr
```

---

## 5. Graceful Fallback Behavior Without Realism Packs

When any optional asset pack is missing, RoboMurphy degrades cleanly component-by-component with **zero physics change**:

1. **Indoor Room (`_mount_indoor_room`)**: Checks the primary room USD, then the theme fallback room USD. If neither exists, the clean built-in studio walls and floor remain visible.
2. **HDRI Lighting (`_configure_hdri_lighting`)**: If the requested 4K `.hdr` file is missing, the scene falls back to a balanced studio `DomeLight` (`intensity=260`) plus the theme-tinted overhead `RectLight`.
3. **Hero 3D Skins (`apply_visual_skinning`)**: Each object in `HERO_SHELLS` checks `asset_path.exists()` before attaching a collider-free `VisualShell`. Missing meshes leave the color-coded native Isaac Sim collision geometry visible.
4. **OmniPBR Materials (`_upgrade_material_omnipbr` / `apply_visual_skinning`)**: If `$ROBOMURPHY_REALISM_DIR/library` does not exist, native `UsdPreviewSurface` materials (with exact colors, roughness, metallic, opacity, and emissive banners) are preserved intact.
5. **Perimeter Props**: Missing perimeter prop USDs are silently skipped.

You can also explicitly skip all realism layers at any time with `--no-realism` (and switch from RTX PathTracing to faster raster/ray-traced lighting with `--no-pathtracing`).
