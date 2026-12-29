"""Replay recorded RoboMurphy sim/actions.jsonl trajectories into smooth 15-30 fps PathTracing MP4 videos.

Runs locally inside a single Isaac Sim 5.1 process (paying SimulationApp startup only once).
Captures frames strictly via ``world.render()`` (never injecting extra physics steps) at every
``step_stride`` control steps (CONTROL_HZ=30 -> stride=1 is 30 fps, stride=2 is 15 fps) across
all tools (arms, joints, grippers, wait, finish settle window), preserving exact 1.0x pacing.

Supports two input modes:
  1. ``--run-dir runs/<my_run>``: auto-discovers episodes locally (supports ``--episodes``, ``--mode``,
     ``--seed``, ``--replace-episode-mp4``, ``--skip-existing``, and a replay fidelity guard).
  2. ``--manifest jobs.json``: explicit JSON list of replay job dictionaries.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robomurphy import gpu_slot


class SmoothVideoWriter:
    def __init__(self, path: Path, width: int, height: int, fps: int = 15, crf: int = 20):
        self.path = path
        self.width = width
        self.height = height
        self.frames_written = 0
        self.proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "fast", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, rgb_img):
        if self.proc.stdin is not None:
            if rgb_img.size != (self.width, self.height):
                rgb_img = rgb_img.resize((self.width, self.height))
            self.proc.stdin.write(rgb_img.tobytes())
            self.frames_written += 1

    def close(self):
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        self.proc.wait()


def _render_no_step_grid(mw, flush_renders: int = 1):
    """Render the 960x860 1-Main + 2-Wrist composite WITHOUT advancing physics."""
    import numpy as np
    from PIL import Image, ImageDraw

    for _ in range(max(0, flush_renders)):
        mw.world.render()

    views = {}
    for n in ("main_front", "left_wrist", "right_wrist"):
        rgba = mw.cameras[n].get_rgba()
        views[n] = np.asarray(rgba[:, :, :3], dtype=np.uint8)

    main_im = Image.fromarray(views["main_front"])
    lw_im = Image.fromarray(views["left_wrist"])
    rw_im = Image.fromarray(views["right_wrist"])
    mw_w, mw_h = main_im.size
    half_w = mw_w // 2
    wh = lw_im.size[1]
    if lw_im.size != (half_w, wh):
        lw_im = lw_im.resize((half_w, wh), Image.LANCZOS)
    if rw_im.size != (mw_w - half_w, wh):
        rw_im = rw_im.resize((mw_w - half_w, wh), Image.LANCZOS)

    canvas = Image.new("RGB", (mw_w, mw_h + wh), (18, 20, 24))
    canvas.paste(main_im, (0, 0))
    canvas.paste(lw_im, (0, mw_h))
    canvas.paste(rw_im, (half_w, mw_h))

    draw = ImageDraw.Draw(canvas)
    draw.line([(0, mw_h), (mw_w, mw_h)], fill=(26, 28, 34), width=2)
    draw.line([(half_w, mw_h), (half_w, mw_h + wh)], fill=(26, 28, 34), width=2)
    for (x0, y0, label) in (
        (8, 8, "MAIN VIEW"),
        (8, mw_h + 8, "LEFT WRIST"),
        (half_w + 8, mw_h + 8, "RIGHT WRIST"),
    ):
        bw = 8 * len(label) + 12
        draw.rectangle([x0, y0, x0 + bw, y0 + 20], fill=(16, 18, 22))
        draw.text((x0 + 6, y0 + 4), label, fill=(235, 240, 245))
    return canvas


def replay_one_episode(
    task_id: str,
    mode: str,
    seed: int,
    actions_path: Path,
    out_mp4: Path,
    meta_path: Path,
    step_stride: int = 2,
    pt_spp: int = 16,
    flush_renders: int = 2,
    crf: int = 20,
    save_sample_frames: Path | None = None,
    finish_settle_s: float = 0.0,
    realism: bool = True,
    pathtracing: bool = True,
) -> dict:
    import numpy as np
    from scipy.spatial.transform import Rotation

    from robomurphy.paths import resolve_franka_usd
    from robomurphy.sim.realism import apply_theme_realism
    from robomurphy.tasks.registry import make_task
    from robomurphy.world import CONTROL_HZ, MurphyWorld

    t_start = time.monotonic()
    actions = [json.loads(line) for line in actions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    fps = max(1, CONTROL_HZ // step_stride)

    task = make_task(task_id, mode=mode, seed=seed)

    def build(mw: MurphyWorld):
        task.build(mw)
        if realism:
            apply_theme_realism(mw.stage, task.spec.theme, enable_props=True, enable_skinning=True)

    mw = MurphyWorld(
        resolve_franka_usd(),
        build_fn=build,
        enable_cameras=True,
        main_res=(960, 540),
        wrist_res=(480, 320),
        pathtracing=pathtracing,
        pt_spp=pt_spp,
    )
    mw.step_callbacks.append(task.on_step)

    video = SmoothVideoWriter(out_mp4, 960, 860, fps=fps, crf=crf)
    step_counter = {"n": 0}
    sample_indices = set()
    if save_sample_frames is not None:
        save_sample_frames.mkdir(parents=True, exist_ok=True)
        sample_indices = {1, 40, 120, 240, 360}

    orig_step = mw.step
    arms_frame_counter = {"n": 0}

    def hooked_step(left_arm=None, left_grip=None, right_arm=None, right_grip=None, render=False):
        step_counter["n"] += 1
        orig_step(
            left_arm=left_arm,
            left_grip=left_grip,
            right_arm=right_arm,
            right_grip=right_grip,
            render=False,
        )
        if step_counter["n"] % step_stride == 0:
            img = _render_no_step_grid(mw, flush_renders=max(1, flush_renders))
            video.write(img)
            if video.frames_written in sample_indices and save_sample_frames is not None:
                img.save(save_sample_frames / f"frame_{video.frames_written:04d}.jpg", quality=92)

    mw.step = hooked_step

    try:
        mw.world.step(render=True)
        init_img = _render_no_step_grid(mw, flush_renders=6)
        video.write(init_img)
        if save_sample_frames is not None:
            init_img.save(save_sample_frames / "frame_0000_init.jpg", quality=92)

        applied_finish_settle_s = 0.0
        for row in actions:
            tool = row.get("tool")
            args = row.get("arguments") or {}
            if tool == "finish":
                raw_settle = row.get("settle_s")
                settle_s = float(raw_settle) if raw_settle is not None else float(finish_settle_s)
                if settle_s > 0.0:
                    mw.wait(settle_s)
                    mw.world.step(render=True)
                    applied_finish_settle_s = settle_s
                break
            elif tool == "observe":
                mw.world.step(render=True)
                img = _render_no_step_grid(mw, flush_renders=max(1, flush_renders))
                video.write(img)
            elif tool == "arms":
                ld = np.asarray(args.get("left_delta_m", [0, 0, 0]), dtype=np.float64)
                lr = np.asarray(args.get("left_rot_rad", [0, 0, 0]), dtype=np.float64)
                rd = np.asarray(args.get("right_delta_m", [0, 0, 0]), dtype=np.float64)
                rr = np.asarray(args.get("right_rot_rad", [0, 0, 0]), dtype=np.float64)
                sec = float(args.get("seconds", 1.0))

                def _make_target(side, d, r):
                    if np.linalg.norm(d) < 1e-4 and np.linalg.norm(r) < 1e-4:
                        return None
                    p, R = mw.robot.arms[side].hand_pose()
                    t_pos = p + d
                    t_R = Rotation.from_euler("xyz", r).as_matrix() @ R
                    q_xyzw = Rotation.from_matrix(t_R).as_quat()
                    return (t_pos, [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])

                lt = _make_target("left", ld, lr)
                rt = _make_target("right", rd, rr)

                def _on_arms_frame():
                    arms_frame_counter["n"] += 1
                    if arms_frame_counter["n"] % 18 == 0:
                        mw.world.step(render=True)

                mw.move_arms_ik(left_target=lt, right_target=rt, seconds=sec, on_frame=_on_arms_frame)
                mw.world.step(render=True)
            elif tool == "joints":
                ld = args.get("left_delta_rad")
                rd = args.get("right_delta_rad")
                sec = float(args.get("seconds", 0.8))
                mw.move_joints_delta(left_delta=ld, right_delta=rd, seconds=sec)
                mw.world.step(render=True)
            elif tool == "grippers":
                lw = args.get("left_width_m")
                rw = args.get("right_width_m")
                sec = float(args.get("seconds", 0.45))
                mw.set_grippers(left_width_m=lw, right_width_m=rw, seconds=sec)
                mw.world.step(render=True)
            elif tool == "wait":
                sec = float(args.get("seconds", 1.0))
                mw.wait(sec)
                mw.world.step(render=True)

        final_img = _render_no_step_grid(mw, flush_renders=6)
        for _ in range(max(1, int(round(0.6 * fps)))):
            video.write(final_img)
        if save_sample_frames is not None:
            final_img.save(save_sample_frames / "frame_final.jpg", quality=92)

        ev = task.evaluate()
        elapsed_s = time.monotonic() - t_start
        frames = video.frames_written
        meta = {
            "task_id": task_id,
            "mode": mode,
            "seed": seed,
            "fps": fps,
            "step_stride": step_stride,
            "pt_spp": pt_spp,
            "flush_renders": flush_renders,
            "frames": frames,
            "video_duration_s": round(frames / fps, 2),
            "sim_time_s": round(mw.time_s, 3),
            "render_wall_s": round(elapsed_s, 2),
            "ms_per_frame": round(1000.0 * elapsed_s / max(1, frames), 1),
            "replayed_solved": bool(ev["solved"]),
            "replayed_mps": float(ev["mps"]),
            "replayed_milestones": ev["milestones"],
            "replayed_diagnostics": ev.get("diagnostics", {}),
            "finish_settle_s": applied_finish_settle_s,
            "actions_count": len(actions),
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta
    finally:
        video.close()
        mw.close()


def _discover_run_jobs(
    run_dir: Path,
    episodes: str,
    mode: str,
    seed: int | None,
    target_fps: int,
    step_stride: int,
    skip_existing: bool,
) -> list[dict]:
    jobs: list[dict] = []
    filter_set = None if episodes in ("all", "solved", "seed0") else {x.strip() for x in episodes.split(",") if x.strip()}
    for ep_dir in sorted(run_dir.iterdir()):
        if not ep_dir.is_dir() or ep_dir.name.startswith("_"):
            continue
        act_path = ep_dir / "sim" / "actions.jsonl"
        verdict_path = ep_dir / "sim" / "verdict.json"
        if not act_path.exists() or not verdict_path.exists():
            continue
        verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
        ep_mode = verdict.get("mode", "normal" if "_normal" in ep_dir.name else "trap")
        ep_seed = int(verdict.get("seed", 0))
        if mode != "all" and ep_mode != mode:
            continue
        if seed is not None and ep_seed != seed:
            continue
        if episodes == "seed0" and ep_seed != 0:
            continue
        if episodes == "solved" and not verdict.get("solved"):
            continue
        if filter_set is not None and ep_dir.name not in filter_set and verdict.get("task_id") not in filter_set:
            continue
        out_mp4 = ep_dir / "sim" / "episode_smooth.mp4"
        meta_path = ep_dir / "sim" / "replay_meta.json"
        if skip_existing and meta_path.exists() and out_mp4.exists() and out_mp4.stat().st_size > 50_000:
            try:
                m = json.loads(meta_path.read_text(encoding="utf-8"))
                if m.get("fps") == target_fps and m.get("step_stride") == step_stride:
                    print(f"[rerender] SKIP existing {ep_dir.name} ({m.get('frames')} frames @ {m.get('fps')}fps)", flush=True)
                    continue
            except Exception:
                pass
        jobs.append(
            {
                "tag": ep_dir.name,
                "task_id": verdict["task_id"],
                "mode": ep_mode,
                "seed": ep_seed,
                "actions_path": str(act_path),
                "out_mp4": str(out_mp4),
                "meta_path": str(meta_path),
                "orig_solved": bool(verdict.get("solved", False)),
                "orig_mps": float(verdict.get("mps", 0.0)),
            }
        )
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", type=Path, help="Local benchmark run directory (e.g. runs/my_run)")
    src.add_argument("--manifest", type=Path, help="Explicit JSON list of replay job dictionaries")
    parser.add_argument("--episodes", default="all", help="'all', 'solved', 'seed0', or comma-separated tags/IDs")
    parser.add_argument("--mode", default="all", choices=("all", "trap", "normal"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--step-stride", type=int, default=2, help="Capture 1 frame every N control steps (1=30fps, 2=15fps)")
    parser.add_argument("--pt-spp", type=int, default=16)
    parser.add_argument("--flush-renders", type=int, default=2)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--no-realism", action="store_true", help="Disable optional external realism assets")
    parser.add_argument("--no-pathtracing", action="store_true", help="Use RayTracedLighting instead of PathTracing")
    parser.add_argument("--save-samples", action="store_true")
    parser.add_argument("--replace-episode-mp4", action="store_true", help="Replace sim/episode.mp4 when replay matches live outcome")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--finish-settle-s", type=float, default=0.0, help="Fallback finish settle seconds if actions.jsonl lacks settle_s")
    parser.add_argument("--no-gpu-lock", action="store_true")
    args = parser.parse_args()

    target_fps = max(1, 30 // args.step_stride)
    if args.manifest is not None:
        jobs = json.loads(args.manifest.read_text(encoding="utf-8"))
        summary_out = Path(os.environ.get("ROBOMURPHY_OUT", str(args.manifest.parent))) / "rerender_summary.json"
    else:
        run_dir = args.run_dir.resolve()
        jobs = _discover_run_jobs(run_dir, args.episodes, args.mode, args.seed, target_fps, args.step_stride, args.skip_existing)
        summary_out = run_dir / f"rerender_summary_{target_fps}fps.json"

    if not jobs:
        print("[rerender] Nothing to render.", flush=True)
        return

    gpu_id = 0
    gpu_raw = os.environ.get("ROBOMURPHY_GPU_ID", "auto").strip().lower()
    if not args.no_gpu_lock and gpu_raw not in ("none", "off", "false"):
        if gpu_raw == "auto":
            gpu_id = gpu_slot.hold_any()
        else:
            gpu_id = int(gpu_raw)
            gpu_slot.hold(gpu_id)

    print(
        f"[rerender] GPU {gpu_id} starting {len(jobs)} episodes "
        f"(stride={args.step_stride}, fps={target_fps}, spp={args.pt_spp}, flush={args.flush_renders})",
        flush=True,
    )

    from isaacsim import SimulationApp

    renderer = "RayTracedLighting" if args.no_pathtracing else "PathTracing"
    app = SimulationApp({"headless": True, "renderer": renderer, "anti_aliasing": 3})

    results = []
    try:
        for idx, job in enumerate(jobs, 1):
            tag = job["tag"]
            actions_path = Path(job["actions_path"])
            out_mp4 = Path(job["out_mp4"])
            meta_path = Path(job["meta_path"])
            sample_dir = (out_mp4.parent / "samples") if args.save_samples else None
            print(f"[rerender] ({idx}/{len(jobs)}) {tag} -> {out_mp4.name} ...", flush=True)
            try:
                meta = replay_one_episode(
                    task_id=job["task_id"],
                    mode=job["mode"],
                    seed=int(job.get("seed", 0)),
                    actions_path=actions_path,
                    out_mp4=out_mp4,
                    meta_path=meta_path,
                    step_stride=args.step_stride,
                    pt_spp=args.pt_spp,
                    flush_renders=args.flush_renders,
                    crf=args.crf,
                    save_sample_frames=sample_dir,
                    finish_settle_s=args.finish_settle_s,
                    realism=not args.no_realism,
                    pathtracing=not args.no_pathtracing,
                )
                orig_solved = job.get("orig_solved")
                orig_mps = job.get("orig_mps")
                diverged = (
                    orig_solved is not None
                    and (
                        bool(meta["replayed_solved"]) != bool(orig_solved)
                        or (orig_mps is not None and abs(float(meta["replayed_mps"]) - float(orig_mps)) > 0.15)
                    )
                )
                meta["replay_diverged"] = bool(diverged)
                if args.replace_episode_mp4 and out_mp4.exists() and out_mp4.stat().st_size > 20_000:
                    orig_mp4 = out_mp4.parent / "episode.mp4"
                    bak_mp4 = out_mp4.parent / "episode_5fps_orig.mp4"
                    if orig_mp4.exists() and not bak_mp4.exists():
                        shutil.copy2(orig_mp4, bak_mp4)
                    if diverged:
                        print(
                            f"[rerender] WARN replay diverged on {tag} "
                            f"(live solved={orig_solved}/mps={orig_mps} vs replay solved={meta['replayed_solved']}/mps={meta['replayed_mps']}) "
                            "-> keeping original episode.mp4",
                            flush=True,
                        )
                    else:
                        shutil.copy2(out_mp4, orig_mp4)
                meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
                results.append(meta)
                print(
                    f"[rerender] DONE {tag}: {meta['frames']} frames @ {meta['fps']}fps "
                    f"({meta['video_duration_s']}s) in {meta['render_wall_s']}s ({meta['ms_per_frame']} ms/f) "
                    f"solved={meta['replayed_solved']} mps={meta['replayed_mps']}",
                    flush=True,
                )
            except Exception as exc:
                import traceback

                traceback.print_exc()
                results.append({"tag": tag, "error": repr(exc)})
                try:
                    import omni.usd
                    from isaacsim.core.api import SimulationContext, World

                    World.clear_instance()
                    SimulationContext.clear_instance()
                    omni.usd.get_context().new_stage()
                except Exception:
                    pass
    finally:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps({"gpu": gpu_id, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        app.close()


if __name__ == "__main__":
    main()
