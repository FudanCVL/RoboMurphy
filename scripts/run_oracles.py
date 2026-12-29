"""Local runner to verify (or record 15 fps PathTracing videos for) RoboMurphy's 101 14-DoF oracles.

Run inside your Isaac Sim 5.1 Python environment:

    # Fast physics-only verification of 1 task in pure-geometry mode (no external realism assets needed)
    PYTHONPATH=. python3 scripts/run_oracles.py --tasks E01 --mode trap --no-realism

    # Verify all 101 tasks in both Trap and Normal modes
    PYTHONPATH=. python3 scripts/run_oracles.py --tasks all --mode both --no-realism

    # Record 15 fps PathTracing oracle demonstrations
    PYTHONPATH=. python3 scripts/run_oracles.py --tasks E01,M01 --mode both --record --out-dir runs/oracle_demos_15fps
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robomurphy import gpu_slot
from robomurphy.specs import TASK_SPECS


def _expand_tasks(expr: str) -> list[str]:
    e = expr.strip().lower()
    if e in ("all", "all101"):
        return list(TASK_SPECS.keys())
    if e in ("easy", "medium", "hard", "pro"):
        return [tid for tid, sp in TASK_SPECS.items() if sp.difficulty == e]
    tids = [t.strip().upper() for t in expr.split(",") if t.strip()]
    for tid in tids:
        if tid not in TASK_SPECS:
            raise ValueError(f"Unknown task ID {tid!r}. Valid IDs: {list(TASK_SPECS.keys())}")
    return tids


def run_oracle_one(
    task_id: str,
    mode: str,
    seed: int,
    *,
    record_mp4: Path | None = None,
    meta_path: Path | None = None,
    realism: bool = True,
    pathtracing: bool = True,
    step_stride: int = 2,
    pt_spp: int = 16,
    flush_renders: int = 1,
    crf: int = 20,
) -> dict:
    from robomurphy.oracle_helpers import TRACE_EVENTS, reset_trace
    from robomurphy.oracles import ALL_ORACLES
    from robomurphy.paths import resolve_franka_usd
    from robomurphy.sim.realism import apply_theme_realism
    from robomurphy.tasks.registry import make_task
    from robomurphy.world import CONTROL_HZ, MurphyWorld

    t0 = time.monotonic()
    task = make_task(task_id, mode=mode, seed=seed)
    enable_cams = record_mp4 is not None

    def build(mw: MurphyWorld):
        task.build(mw)
        if enable_cams and realism:
            apply_theme_realism(mw.stage, task.spec.theme, enable_props=True, enable_skinning=True)

    mw = MurphyWorld(
        resolve_franka_usd(),
        build_fn=build,
        enable_cameras=enable_cams,
        main_res=(960, 540),
        wrist_res=(480, 320),
        pathtracing=(enable_cams and pathtracing),
        pt_spp=pt_spp,
    )
    mw.step_callbacks.append(task.on_step)

    video = None
    step_counter = {"n": 0}
    fps = max(1, CONTROL_HZ // step_stride)

    if enable_cams and record_mp4 is not None:
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from rerender_videos import SmoothVideoWriter, _render_no_step_grid

        record_mp4.parent.mkdir(parents=True, exist_ok=True)
        video = SmoothVideoWriter(record_mp4, 960, 860, fps=fps, crf=crf)
        orig_step = mw.step

        def hooked_step(left_arm=None, left_grip=None, right_arm=None, right_grip=None, render=False):
            step_counter["n"] += 1
            orig_step(left_arm=left_arm, left_grip=left_grip, right_arm=right_arm, right_grip=right_grip, render=False)
            if step_counter["n"] % step_stride == 0:
                img = _render_no_step_grid(mw, flush_renders=max(1, flush_renders))
                video.write(img)

        mw.step = hooked_step
        init_img = _render_no_step_grid(mw, flush_renders=6)
        video.write(init_img)

    try:
        reset_trace()
        ALL_ORACLES[task_id](mw, task)
        ev = task.evaluate()
        sanity = task.sanity_check_bodies()
        if video is not None:
            from rerender_videos import _render_no_step_grid

            final_img = _render_no_step_grid(mw, flush_renders=6)
            for _ in range(max(1, int(round(0.8 * fps)))):
                video.write(final_img)
        elapsed_s = time.monotonic() - t0
        res = {
            "task_id": task_id,
            "mode": mode,
            "seed": seed,
            "solved": bool(ev["solved"]),
            "mps": float(ev["mps"]),
            "milestones": ev["milestones"],
            "diagnostics": ev["diagnostics"],
            "sanity_ok": bool(sanity["ok"]),
            "sim_time_s": round(mw.time_s, 2),
            "wall_s": round(elapsed_s, 2),
            "frames": video.frames_written if video is not None else 0,
            "fps": fps if video is not None else 0,
            "trace": [] if ev["solved"] else list(TRACE_EVENTS),
            "final_positions": {} if ev["solved"] else sanity.get("positions", {}),
        }
        if meta_path is not None:
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return res
    finally:
        if video is not None:
            video.close()
        mw.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="all", help="'all', 'easy', 'medium', 'hard', 'pro', or comma-separated IDs (e.g. E01,M03)")
    parser.add_argument("--mode", default="trap", choices=("trap", "normal", "both"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record", action="store_true", help="Enable cameras and record 15 fps oracle_demo.mp4")
    parser.add_argument("--no-realism", action="store_true", help="Disable optional external 3D skinning/rooms (pure native Isaac Sim geometry)")
    parser.add_argument("--no-pathtracing", action="store_true", help="Use RayTracedLighting instead of PathTracing when --record is set")
    parser.add_argument("--step-stride", type=int, default=2, help="Record 1 frame every N control steps (2=15fps, 1=30fps)")
    parser.add_argument("--pt-spp", type=int, default=16)
    parser.add_argument("--flush-renders", type=int, default=1)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (default: runs/oracle_demos_15fps or runs/oracle_verify)")
    parser.add_argument("--gpu", default=None, help="GPU index or 'auto' (default: $ROBOMURPHY_GPU_ID or 'auto')")
    parser.add_argument("--no-gpu-lock", action="store_true", help="Skip cooperative GPU slot file locking")
    args = parser.parse_args()

    tids = _expand_tasks(args.tasks)
    modes = ["trap", "normal"] if args.mode == "both" else [args.mode]
    out_root = (args.out_dir or Path("runs/oracle_demos_15fps" if args.record else "runs/oracle_verify")).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    gpu_raw = (args.gpu if args.gpu is not None else os.environ.get("ROBOMURPHY_GPU_ID", "auto")).strip().lower()
    if not args.no_gpu_lock and gpu_raw not in ("none", "off", "false"):
        if gpu_raw == "auto":
            gpu_slot.hold_any()
        else:
            gpu_slot.hold(int(gpu_raw))

    from isaacsim import SimulationApp

    use_pt = args.record and not args.no_pathtracing
    renderer = "PathTracing" if use_pt else "RayTracedLighting"
    app = SimulationApp({"headless": True, "renderer": renderer, "anti_aliasing": 3 if use_pt else 1})

    t0 = time.monotonic()
    results = []
    try:
        for mode in modes:
            for tid in tids:
                rec_mp4 = (out_root / f"{tid}_{mode}" / "oracle_demo.mp4") if args.record else None
                meta_p = out_root / f"{tid}_{mode}" / "oracle_meta.json"
                try:
                    r = run_oracle_one(
                        tid,
                        mode,
                        args.seed,
                        record_mp4=rec_mp4,
                        meta_path=meta_p,
                        realism=not args.no_realism,
                        pathtracing=use_pt,
                        step_stride=args.step_stride,
                        pt_spp=args.pt_spp,
                        flush_renders=args.flush_renders,
                        crf=args.crf,
                    )
                    results.append(r)
                    print(
                        f"[oracle] {tid}_{mode}: {'PASS' if r['solved'] else 'FAIL'} "
                        f"mps={r['mps']:.2f} sim={r['sim_time_s']}s wall={r['wall_s']}s "
                        f"ms={r['milestones']}",
                        flush=True,
                    )
                except Exception as exc:
                    import traceback

                    traceback.print_exc()
                    results.append({"task_id": tid, "mode": mode, "seed": args.seed, "solved": False, "mps": 0.0, "error": repr(exc)})
                    try:
                        import omni.usd
                        from isaacsim.core.api import SimulationContext, World

                        World.clear_instance()
                        SimulationContext.clear_instance()
                        omni.usd.get_context().new_stage()
                    except Exception:
                        pass
    finally:
        passed = [r for r in results if r.get("solved")]
        failed = [r for r in results if not r.get("solved")]
        summary = {
            "passed": len(passed),
            "total": len(results),
            "failed": [f"{r['task_id']}_{r['mode']}" for r in failed],
            "wall_time_s": round(time.monotonic() - t0, 1),
            "results": results,
        }
        (out_root / "oracle_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== ORACLE SUMMARY: {len(passed)}/{len(results)} PASSED ({summary['wall_time_s']}s) ===", flush=True)
        if failed:
            print(f"FAILED: {summary['failed']}", flush=True)
        app.close()
    sys.exit(0 if len(passed) == len(results) else 1)


if __name__ == "__main__":
    main()
