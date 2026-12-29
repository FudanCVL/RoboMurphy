"""Isaac Sim 5.1 HTTP server exposing Dual Franka 14-DoF continuous control for RoboMurphy."""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import shutil
import subprocess

from robomurphy import gpu_slot

FINISH_SETTLE_SECONDS = 2.0


def _json_default(obj):
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


class VideoWriter:
    def __init__(self, path: Path, width: int, height: int, fps: int = 15):
        self.path = path
        self.width = width
        self.height = height
        self.proc = None
        if shutil.which("ffmpeg") is None:
            print("[robomurphy.serve] WARN ffmpeg not found on PATH; skipping episode.mp4 recording.", flush=True)
            return
        self.proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                "-an", "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, rgb_img):
        if self.proc is not None and self.proc.stdin is not None:
            if rgb_img.size != (self.width, self.height):
                rgb_img = rgb_img.resize((self.width, self.height))
            self.proc.stdin.write(rgb_img.tobytes())

    def close(self):
        if self.proc is not None:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            self.proc.wait()


class MurphySession:
    def __init__(
        self,
        task_id: str,
        mode: str,
        seed: int,
        output: Path,
        realism: bool = True,
        pathtracing: bool = True,
        pt_spp: int = 24,
    ):
        import numpy as np
        from scipy.spatial.transform import Rotation

        from robomurphy.paths import resolve_franka_usd
        from robomurphy.sim.realism import apply_theme_realism
        from robomurphy.tasks.registry import make_task
        from robomurphy.world import MurphyWorld

        self.np = np
        self.Rotation = Rotation
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.task = make_task(task_id, mode=mode, seed=seed)

        def build(mw: MurphyWorld):
            self.task.build(mw)
            if realism:
                apply_theme_realism(mw.stage, self.task.spec.theme, enable_props=True, enable_skinning=True)

        self.mw = MurphyWorld(
            resolve_franka_usd(),
            build_fn=build,
            enable_cameras=True,
            main_res=(960, 540),
            wrist_res=(480, 320),
            pathtracing=pathtracing,
            pt_spp=pt_spp,
        )
        self.mw.step_callbacks.append(self.task.on_step)
        self.actions_log: list[dict] = []
        self.actions_fp = (self.output / "actions.jsonl").open("w", encoding="utf-8")
        self.calls = 0
        self.finished = False
        self.frame_counter = 0

        # Video recorder: 1 Large Main (960x540) + 2 Wrist (480x320 each) = 960 x 860
        self.video = VideoWriter(self.output / "episode.mp4", 960, 860, fps=5)
        self._capture_video_frame(fast=False)

    def _capture_video_frame(self, fast: bool = True):
        img = self.mw.render_grid_image(flush_frames=3 if fast else None)
        self.video.write(img)

    def observe(self) -> dict:
        grid = self.mw.render_grid_image()
        buf = io.BytesIO()
        grid.save(buf, format="JPEG", quality=88)
        self.video.write(grid)
        return {
            "time_s": round(self.mw.time_s, 3),
            "proprioception": self.mw.robot.proprioception(),
            "camera_order": [
                "main_front (large top 960x540)",
                "left_wrist (bottom-left 480x320)",
                "right_wrist (bottom-right 480x320)",
            ],
            "image": base64.b64encode(buf.getvalue()).decode("ascii"),
        }

    def execute(self, tool: str, args: dict) -> dict:
        self.calls += 1
        t0 = self.mw.time_s
        control_error = None

        if tool == "finish":
            self.finished = True
            # Hold current arm & gripper poses for a 2.0s physical settle verification window
            # before final evaluation so immediate finish calls after release/retract still allow
            # hands-off hold timers and object settling to complete cleanly.
            self.mw.wait(FINISH_SETTLE_SECONDS)
            self._capture_video_frame(fast=False)
            ev = self.task.evaluate()
            row = {
                "call": self.calls,
                "tool": tool,
                "arguments": args,
                "time_s": round(self.mw.time_s, 3),
                "settle_s": FINISH_SETTLE_SECONDS,
                "eval": ev,
            }
            self.actions_log.append(row)
            self.actions_fp.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
            self.actions_fp.flush()
            return {
                "finished": True,
                "solved": ev["solved"],
                "mps": ev["mps"],
                "settle_s": FINISH_SETTLE_SECONDS,
            }

        if tool == "observe":
            resp = self.observe()
        elif tool == "arms":
            ld = self.np.asarray(args.get("left_delta_m", [0, 0, 0]), dtype=self.np.float64)
            lr = self.np.asarray(args.get("left_rot_rad", [0, 0, 0]), dtype=self.np.float64)
            rd = self.np.asarray(args.get("right_delta_m", [0, 0, 0]), dtype=self.np.float64)
            rr = self.np.asarray(args.get("right_rot_rad", [0, 0, 0]), dtype=self.np.float64)
            sec = float(args.get("seconds", 1.0))

            def _make_target(side, d, r):
                if self.np.linalg.norm(d) < 1e-4 and self.np.linalg.norm(r) < 1e-4:
                    return None
                p, R = self.mw.robot.arms[side].hand_pose()
                t_pos = p + d
                t_R = self.Rotation.from_euler("xyz", r).as_matrix() @ R
                q_xyzw = self.Rotation.from_matrix(t_R).as_quat()
                return (t_pos, [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])

            lt = _make_target("left", ld, lr)
            rt = _make_target("right", rd, rr)

            def _on_frame():
                self.frame_counter += 1
                if self.frame_counter % 18 == 0:
                    self._capture_video_frame(fast=True)

            st = self.mw.move_arms_ik(left_target=lt, right_target=rt, seconds=sec, on_frame=_on_frame)
            bad = [s for s, v in st.items() if v != "ok"]
            if bad:
                control_error = f"IK unreachable along requested path for arm(s): {', '.join(bad)}; partial motion executed."
            resp = self.observe()
        elif tool == "joints":
            ld = args.get("left_delta_rad")
            rd = args.get("right_delta_rad")
            sec = float(args.get("seconds", 0.8))
            self.mw.move_joints_delta(left_delta=ld, right_delta=rd, seconds=sec)
            resp = self.observe()
        elif tool == "grippers":
            lw = args.get("left_width_m")
            rw = args.get("right_width_m")
            sec = float(args.get("seconds", 0.45))
            self.mw.set_grippers(left_width_m=lw, right_width_m=rw, seconds=sec)
            resp = self.observe()
        elif tool == "wait":
            sec = float(args.get("seconds", 1.0))
            self.mw.wait(sec)
            resp = self.observe()
        else:
            control_error = f"Unknown tool: {tool}"
            resp = self.observe()

        if control_error:
            resp["control_error"] = control_error

        ev = self.task.evaluate()
        row = {
            "call": self.calls,
            "tool": tool,
            "arguments": args,
            "time_s": round(t0, 3),
            "control_error": control_error,
            "eval": ev,
        }
        self.actions_log.append(row)
        self.actions_fp.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
        self.actions_fp.flush()
        return resp

    def close(self):
        from robomurphy.tasks.base import compute_episode_metrics

        final_eval = self.task.evaluate()
        metrics = compute_episode_metrics(self.actions_log, final_eval)
        verdict = {
            "task_id": self.task.spec.task_id,
            "name": self.task.spec.name,
            "difficulty": self.task.spec.difficulty,
            "pillar": self.task.spec.pillar,
            "theme": self.task.spec.theme,
            "mode": self.task.mode,
            "seed": self.task.seed,
            "robot": "DualFrankaPanda",
            "control_interface": "14-DoF continuous",
            "calls": self.calls,
            "sim_time_s": round(self.mw.time_s, 3),
            "solved": final_eval["solved"],
            "mps": final_eval["mps"],
            "milestones": final_eval["milestones"],
            "metrics": metrics,
            "final_eval": final_eval,
        }
        (self.output / "verdict.json").write_text(
            json.dumps(verdict, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )
        self.actions_fp.close()
        self.video.close()
        self.mw.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--mode", choices=("trap", "normal"), default="trap")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8510)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-realism", action="store_true", help="Disable external 3D skinning/room realism and use native Isaac Sim geometry")
    parser.add_argument("--no-pathtracing", action="store_true", help="Use fast RayTracedLighting instead of RTX PathTracing")
    parser.add_argument("--pt-spp", type=int, default=24)
    parser.add_argument("--no-gpu-lock", action="store_true", help="Skip cooperative GPU slot file locking")
    args = parser.parse_args()

    gpu_raw = os.environ.get("ROBOMURPHY_GPU_ID", "auto").strip().lower()
    if not args.no_gpu_lock and gpu_raw not in ("none", "off", "false"):
        if gpu_raw == "auto":
            gpu_slot.hold_any()
        else:
            gpu_slot.hold(int(gpu_raw))

    from isaacsim import SimulationApp

    renderer = "RayTracedLighting" if args.no_pathtracing else "PathTracing"
    app = SimulationApp({"headless": True, "renderer": renderer, "anti_aliasing": 3})

    session = MurphySession(
        args.task,
        args.mode,
        args.seed,
        args.output,
        realism=not args.no_realism,
        pathtracing=not args.no_pathtracing,
        pt_spp=args.pt_spp,
    )

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
                out = session.execute(req["tool"], req.get("arguments", {}))
                body = json.dumps(out, default=_json_default).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                import traceback

                traceback.print_exc()
                err = json.dumps({"error": repr(exc)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)

        def log_message(self, fmt, *a):
            pass

    server = HTTPServer((args.host, args.port), Handler)
    server.timeout = 0.5
    (args.output / "ready").write_text(f"host={args.host}\nport={args.port}\npid={os.getpid()}\n", encoding="utf-8")
    print(f"[robomurphy.serve] READY on {args.host}:{args.port} task={args.task} mode={args.mode}", flush=True)
    try:
        while not session.finished:
            server.handle_request()
    finally:
        server.server_close()
        session.close()
        app.close()


if __name__ == "__main__":
    main()
