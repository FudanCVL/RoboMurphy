"""Auto-generate docs/TASKS.md directly from robomurphy/specs.py (single source of truth).

Usage:
    PYTHONPATH=. python3 scripts/generate_tasks_doc.py
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robomurphy.specs import TASK_SPECS

TIER_ORDER = ("easy", "medium", "hard", "pro")
TIER_META = {
    "easy": ("Easy Tier", "1 Trap", "E01–E26"),
    "medium": ("Medium Tier", "2 Chained Traps", "M01–M25"),
    "hard": ("Hard Tier", "3 Chained Traps", "H01–H25"),
    "pro": ("Pro Tier", "4 Chained Traps", "P01–P25"),
}
PILLAR_ORDER = ("K", "D", "M", "T", "S")
PILLAR_NAMES = {
    "K": "Kinematics & Geometry (运动学与几何)",
    "D": "Implicit Dynamics & Stability (隐式动力学与力学)",
    "M": "Articulated Mechanisms & Interlocks (机械机构联锁)",
    "T": "Tools & Non-Contact Fields (工具与非接触物理场)",
    "S": "System State & Causality (系统状态与因果排障)",
}
THEME_NAMES = {
    "kitchen": "Kitchen",
    "office": "Office",
    "workshop": "Workshop",
    "lab": "Lab",
    "warehouse": "Warehouse",
}


def _esc_md(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def render_tasks_markdown() -> str:
    specs = list(TASK_SPECS.values())
    total = len(specs)
    tier_counts = Counter(s.difficulty for s in specs)
    pillar_counts = Counter(s.pillar for s in specs)
    theme_counts = Counter(s.theme for s in specs)
    pair_counts = Counter(s.normal_type for s in specs)

    lines: list[str] = [
        "# RoboMurphy Task Catalog (101 Tasks × 2 Modes = 202 Scenes)",
        "",
        "> Auto-generated directly from [`robomurphy/specs.py`](../robomurphy/specs.py) via `PYTHONPATH=. python3 scripts/generate_tasks_doc.py`.",
        "> Do not edit by hand — update `robomurphy/specs.py` and re-run the generator to keep this catalog synchronized.",
        "",
        "## Overview Statistics",
        "",
        f"- **Total Tasks**: **{total}** original bimanual tasks (**{total * 2}** paired Trap + Normal counterfactual scenes)",
        f"- **Counterfactual Pair Types**: **{pair_counts['latent']}** `latent` (visually indistinguishable before interaction) · **{pair_counts['parametric']}** `parametric` (matched scene with relaxed geometric/state constraint)",
        f"- **Call Budget Range**: `{min(s.max_calls for s in specs)}` – `{max(s.max_calls for s in specs)}` robot tool calls (mean `{sum(s.max_calls for s in specs) / total:.1f}`)",
        "",
        "### By Difficulty Tier",
        "",
        "| Tier | ID Range | Tasks | Scenes | Traps | Latent / Parametric | Call Budget |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for tier in TIER_ORDER:
        sub = [s for s in specs if s.difficulty == tier]
        label, trap_desc, id_range = TIER_META[tier]
        lat = sum(1 for s in sub if s.normal_type == "latent")
        par = sum(1 for s in sub if s.normal_type == "parametric")
        lo, hi = min(s.max_calls for s in sub), max(s.max_calls for s in sub)
        lines.append(
            f"| **{label}** | `{id_range}` | {len(sub)} | {len(sub) * 2} | {trap_desc} | {lat} / {par} | {lo}–{hi} |"
        )

    lines.extend([
        "",
        "### By Capability Pillar",
        "",
        "| Code | Pillar | Tasks | Latent / Parametric |",
        "| :---: | :--- | :---: | :---: |",
    ])
    for pil in PILLAR_ORDER:
        sub = [s for s in specs if s.pillar == pil]
        lat = sum(1 for s in sub if s.normal_type == "latent")
        par = sum(1 for s in sub if s.normal_type == "parametric")
        lines.append(f"| **`{pil}`** | {PILLAR_NAMES[pil]} | {pillar_counts[pil]} | {lat} / {par} |")

    lines.extend([
        "",
        "### By Indoor Theme",
        "",
        "| Theme | Tasks |",
        "| :--- | :---: |",
    ])
    for theme_key in ("kitchen", "office", "workshop", "lab", "warehouse"):
        lines.append(f"| **{THEME_NAMES[theme_key]}** (`{theme_key}`) | {theme_counts[theme_key]} |")

    lines.append("")
    lines.append("---")
    lines.append("")

    for tier in TIER_ORDER:
        sub = [s for s in specs if s.difficulty == tier]
        label, trap_desc, id_range = TIER_META[tier]
        lines.extend([
            f"## {label} ({len(sub)} Tasks · {trap_desc} · `{id_range}`)",
            "",
            "| ID | Pillar | Theme | Pair | Traps | Budget | Task Name & Physical Trap Summary |",
            "| :---: | :---: | :--- | :---: | :---: | :---: | :--- |",
        ])
        for s in sub:
            theme_disp = THEME_NAMES.get(s.theme, s.theme)
            desc = f"**{_esc_md(s.name)}** — {_esc_md(s.summary)}" if s.summary else f"**{_esc_md(s.name)}**"
            lines.append(
                f"| `{s.task_id}` | `{s.pillar}` | {theme_disp} | `{s.normal_type}` | {s.trap_count} | {s.max_calls} | {desc} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    out_path = ROOT / "docs" / "TASKS.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    md = render_tasks_markdown()
    out_path.write_text(md, encoding="utf-8")
    print(f"[generate_tasks_doc] Wrote {out_path} ({len(TASK_SPECS)} tasks)")


if __name__ == "__main__":
    main()
