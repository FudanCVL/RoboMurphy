"""Local standalone benchmark evaluation runner for RoboMurphy.

Spawns ``python -m robomurphy.serve`` locally for each episode, waits for the
simulation server to report ready, drives the agent through ``agents.run_episode``
(OpenAI-compatible, Anthropic Messages API, or Claude Code MCP), saves full
trajectories + videos + verdicts under ``runs/<run-name>/``, and aggregates
per-difficulty, per-pillar, and Trap/Normal counterfactual summaries.

Examples:
    # Single-task smoke evaluation in pure-geometry mode (zero external realism assets)
    OPENAI_API_KEY=... PYTHONPATH=. python3 scripts/eval_agent.py \\
        --episodes E01 --mode trap --model gpt-4o --no-realism --no-pathtracing

    # Full 101-task Trap + Normal benchmark with resume support
    OPENAI_API_KEY=... PYTHONPATH=. python3 scripts/eval_agent.py \\
        --run-name gpt4o_all101 --episodes all --mode both --seed 0 \\
        --model gpt-4o --skip-existing
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import re
import shlex
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import DEFAULT_OPENAI_MODEL, run_episode
from robomurphy import gpu_slot
from robomurphy.specs import TASK_SPECS, get_spec


def _episode_tag(task_id: str, mode: str, seed: int) -> str:
    return f"{task_id}_{mode}" if int(seed) == 0 else f"{task_id}_{mode}_s{int(seed)}"


def _parse_tag(tag: str) -> tuple[str, str, int]:
    m = re.match(r"^([A-Z]\d+)_(trap|normal)(?:_s(\d+))?$", tag)
    if m:
        return m.group(1), m.group(2), int(m.group(3) or 0)
    parts = tag.split("_")
    return parts[0], (parts[1] if len(parts) > 1 else "trap"), 0


def expand_episodes(expr: str, default_mode: str = "trap", seeds: list[int] | None = None) -> list[tuple[str, str, int]]:
    seed_list = list(seeds) if seeds else [0]
    mode_list = ["trap", "normal"] if default_mode == "both" else [default_mode]
    e = expr.strip().lower()

    def _fanout(tids: list[str], forced_modes: list[str] | None = None) -> list[tuple[str, str, int]]:
        ms = forced_modes or mode_list
        return [(tid, m, s) for s in seed_list for m in ms for tid in tids]

    if e in ("all", "all101"):
        return _fanout(list(TASK_SPECS.keys()))
    if e in ("all_both", "all101_both"):
        return _fanout(list(TASK_SPECS.keys()), ["trap", "normal"])
    if e in ("easy", "medium", "hard", "pro"):
        return _fanout([tid for tid, sp in TASK_SPECS.items() if sp.difficulty == e])

    triples: list[tuple[str, str, int]] = []
    for tok in expr.split(","):
        tok = tok.strip()
        if not tok:
            continue
        parts = [p.strip() for p in tok.split(":")]
        tid = parts[0].upper()
        if tid not in TASK_SPECS:
            raise ValueError(f"Unknown task ID {tid!r}. Valid IDs: E01-E26, M01-M25, H01-H25, P01-P25.")
        if len(parts) == 3:
            triples.append((tid, parts[1], int(parts[2])))
        elif len(parts) == 2:
            for s in seed_list:
                triples.append((tid, parts[1], s))
        else:
            for s in seed_list:
                for m in mode_list:
                    triples.append((tid, m, s))
    return triples


def _is_completed_episode(ep_dir: Path) -> dict | None:
    vp = ep_dir / "sim" / "verdict.json"
    ap = ep_dir / "agent" / "agent_metrics.json"
    if not vp.exists():
        return None
    try:
        verdict = json.loads(vp.read_text(encoding="utf-8"))
        agent = json.loads(ap.read_text(encoding="utf-8")) if ap.exists() else {}
    except Exception:
        return None
    if agent.get("termination_reason") == "api_error" and not verdict.get("solved"):
        return None
    if int(verdict.get("calls", 0)) == 0 and not verdict.get("solved"):
        return None
    tid_f, mode_f, seed_f = _parse_tag(ep_dir.name)
    return {
        "tag": ep_dir.name,
        "task_id": verdict.get("task_id", tid_f),
        "mode": verdict.get("mode", mode_f),
        "seed": int(verdict.get("seed", seed_f)),
        "agent": agent,
        "verdict": verdict,
        "resumed": True,
    }


def _wait_for_server_ready(proc: subprocess.Popen, ready_file: Path, log_path: Path, timeout_s: float = 600.0) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        if ready_file.exists():
            return
        ec = proc.poll()
        if ec is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"robomurphy.serve exited early with code {ec}:\n{tail}")
        if time.monotonic() > deadline:
            proc.terminate()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"Timed out waiting for robomurphy.serve ready marker ({ready_file}):\n{tail}")
        time.sleep(1.0)


def run_one_episode(
    task_id: str,
    mode: str,
    seed: int,
    gpu: int | str,
    host: str,
    port: int,
    local_root: Path,
    model: str,
    backend: str,
    effort: str,
    max_calls: int,
    *,
    isaac_cmd: list[str],
    realism: bool = True,
    pathtracing: bool = True,
    pt_spp: int = 24,
    external_server: bool = False,
    mock: bool = False,
) -> dict:
    tag = _episode_tag(task_id, mode, seed)
    ep_dir = local_root / tag
    sim_dir = ep_dir / "sim"
    agent_dir = ep_dir / "agent"
    sim_dir.mkdir(parents=True, exist_ok=True)
    agent_dir.mkdir(parents=True, exist_ok=True)

    ready_file = sim_dir / "ready"
    if ready_file.exists():
        ready_file.unlink()

    server_proc: subprocess.Popen | None = None
    log_fh = None
    try:
        if not external_server and not mock:
            cmd = [
                *isaac_cmd,
                "-m",
                "robomurphy.serve",
                "--task",
                task_id,
                "--mode",
                mode,
                "--seed",
                str(seed),
                "--host",
                host,
                "--port",
                str(port),
                "--pt-spp",
                str(pt_spp),
                "--output",
                str(sim_dir),
            ]
            if not realism:
                cmd.append("--no-realism")
            if not pathtracing:
                cmd.append("--no-pathtracing")

            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            env["OMNI_KIT_ACCEPT_EULA"] = "YES"
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(ROOT)
            env["ROBOMURPHY_GPU_ID"] = str(gpu)
            if str(gpu) != "auto":
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)

            log_path = sim_dir / "serve.log"
            log_fh = log_path.open("w", encoding="utf-8")
            print(
                f"[eval] starting local robomurphy.serve for {tag} (gpu={gpu}, port={port}, "
                f"realism={realism}, pathtracing={pathtracing}, budget={max_calls})",
                flush=True,
            )
            server_proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            _wait_for_server_ready(server_proc, ready_file, log_path)
            print(f"[eval] {tag} serve READY -> starting {model} (backend={backend}, effort={effort})", flush=True)

        agent_summary = run_episode(
            task_id=task_id,
            host=host,
            port=port,
            output=agent_dir,
            model=model,
            effort=effort,
            max_calls=max_calls,
            backend=backend,
            mock=mock,
        )

        if server_proc is not None:
            try:
                server_proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                server_proc.terminate()
                server_proc.wait(timeout=15)
    except Exception:
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server_proc.kill()
        raise
    finally:
        if log_fh is not None:
            log_fh.close()

    verdict_path = sim_dir / "verdict.json"
    verdict = json.loads(verdict_path.read_text(encoding="utf-8")) if verdict_path.exists() else {}
    return {
        "tag": tag,
        "task_id": task_id,
        "mode": mode,
        "seed": int(seed),
        "agent": agent_summary,
        "verdict": verdict,
    }


def _aggregate_group(rows: list[dict]) -> dict:
    valid = [r for r in rows if r.get("verdict")]
    n = len(valid)
    if n == 0:
        return {"total": len(rows), "valid": 0, "solved": 0, "sr": 0.0, "mean_mps": 0.0}
    solved = sum(1 for r in valid if r["verdict"].get("solved"))
    mean_mps = sum(float(r["verdict"].get("mps", 0.0)) for r in valid) / n
    mean_calls = sum(int(r["verdict"].get("calls", 0)) for r in valid) / n
    adls = [
        float(r["verdict"]["metrics"]["ADL_steps"])
        for r in valid
        if r["verdict"].get("metrics", {}).get("ADL_steps") is not None
    ]
    crr_vals = [
        float(r["verdict"]["metrics"]["CRR_success"])
        for r in valid
        if r["verdict"].get("metrics", {}).get("CRR_success") is not None
    ]
    mean_slr = sum(float(r["verdict"].get("metrics", {}).get("SLR_flag", 0.0)) for r in valid) / n
    return {
        "total": len(rows),
        "valid": n,
        "solved": solved,
        "sr": round(solved / n, 4),
        "mean_mps": round(mean_mps, 4),
        "mean_calls": round(mean_calls, 2),
        "mean_adl": round(sum(adls) / len(adls), 2) if adls else None,
        "mean_slr": round(mean_slr, 4),
        "mean_crr": round(sum(crr_vals) / len(crr_vals), 4) if crr_vals else None,
    }


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    v = sum((x - m) ** 2 for x in vals) / len(vals)
    return round(m, 4), round(math.sqrt(v), 4)


def _build_summary(run_name: str, model: str, backend: str, effort: str, results: list[dict]) -> dict:
    order = {tid: i for i, tid in enumerate(TASK_SPECS)}
    results_sorted = sorted(
        results,
        key=lambda r: (int(r.get("seed", 0)), r.get("mode", ""), order.get(r.get("task_id", ""), 999)),
    )
    by_diff = {
        d: _aggregate_group([r for r in results_sorted if TASK_SPECS.get(r.get("task_id", "")) and TASK_SPECS[r["task_id"]].difficulty == d])
        for d in ("easy", "medium", "hard", "pro")
        if any(TASK_SPECS.get(r.get("task_id", "")) and TASK_SPECS[r["task_id"]].difficulty == d for r in results_sorted)
    }
    by_pillar = {
        p: _aggregate_group([r for r in results_sorted if TASK_SPECS.get(r.get("task_id", "")) and TASK_SPECS[r["task_id"]].pillar == p])
        for p in ("K", "D", "M", "T", "S")
        if any(TASK_SPECS.get(r.get("task_id", "")) and TASK_SPECS[r["task_id"]].pillar == p for r in results_sorted)
    }
    by_mode = {
        m: _aggregate_group([r for r in results_sorted if r.get("mode") == m])
        for m in ("trap", "normal")
        if any(r.get("mode") == m for r in results_sorted)
    }
    seeds_seen = sorted({int(r.get("seed", 0)) for r in results_sorted})
    by_seed = {str(s): _aggregate_group([r for r in results_sorted if int(r.get("seed", 0)) == s]) for s in seeds_seen}
    sr_mean, sr_std = _mean_std([by_seed[str(s)]["sr"] for s in seeds_seen if by_seed[str(s)]["valid"] > 0])
    mps_mean, mps_std = _mean_std([by_seed[str(s)]["mean_mps"] for s in seeds_seen if by_seed[str(s)]["valid"] > 0])
    overall = _aggregate_group(results_sorted)

    return {
        "run_name": run_name,
        "model": model,
        "backend": backend,
        "effort": effort,
        "seeds": seeds_seen,
        "episodes_total": len(results_sorted),
        "solved_count": overall["solved"],
        "sr": overall["sr"],
        "sr_seed_mean": sr_mean,
        "sr_seed_std": sr_std,
        "mean_mps": overall["mean_mps"],
        "mps_seed_mean": mps_mean,
        "mps_seed_std": mps_std,
        "overall": overall,
        "by_mode": by_mode,
        "by_seed": by_seed,
        "by_difficulty": by_diff,
        "by_pillar": by_pillar,
        "results": results_sorted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", default="E01", help="'all', 'easy', 'medium', 'hard', 'pro', or comma-separated IDs (e.g. E01,M03 or E01:trap)")
    parser.add_argument("--mode", default="trap", choices=("trap", "normal", "both"), help="Evaluation mode")
    parser.add_argument("--seed", type=int, default=0, help="Primary random seed (ignored if --seeds is set)")
    parser.add_argument("--seeds", default="", help="Optional comma-separated seeds (e.g. '0,1,2')")
    parser.add_argument("--model", default=DEFAULT_OPENAI_MODEL, help="Model ID (defaults to $MODEL or gpt-4o)")
    parser.add_argument("--backend", default="auto", choices=("auto", "openai", "anthropic", "claude-code"))
    parser.add_argument("--effort", default="medium", help="Reasoning effort hint (none/low/medium/high)")
    parser.add_argument("--max-calls", type=int, default=0, help="Override tool-call budget (0 = use official TaskSpec.max_calls)")
    parser.add_argument("--no-realism", action="store_true", help="Disable optional external 3D assets (pure native Isaac Sim geometry)")
    parser.add_argument("--no-pathtracing", action="store_true", help="Use fast RayTracedLighting instead of PathTracing")
    parser.add_argument("--pt-spp", type=int, default=16, help="PathTracing samples per pixel")
    parser.add_argument("--run-name", default="", help="Run folder name under runs/ (auto-generated if omitted)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Explicit output root directory (overrides runs/<run-name>)")
    parser.add_argument("--host", default="127.0.0.1", help="Host address for robomurphy.serve")
    parser.add_argument("--base-port", type=int, default=8510, help="Starting TCP port for local robomurphy.serve instances")
    parser.add_argument("--gpus", default="auto", help="'auto' or comma-separated GPU indices (e.g. '0' or '0,1')")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent local episodes")
    parser.add_argument("--isaac-python", default=sys.executable, help="Python executable/command for Isaac Sim (e.g. '/isaac-sim/python.sh')")
    parser.add_argument("--external-server", action="store_true", help="Connect to an already-running robomurphy.serve at --host:--base-port")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already-completed episodes in the run directory")
    parser.add_argument("--mock", action="store_true", help="Offline mock robot smoke test (no Isaac Sim required)")
    args = parser.parse_args()

    run_name = args.run_name.strip() or f"{datetime.now().strftime('%Y%m%d-%H%M')}_{re.sub(r'[^a-zA-Z0-9._-]+', '_', args.model)}"
    local_root = (args.output_dir or (Path("runs") / run_name)).resolve()
    local_root.mkdir(parents=True, exist_ok=True)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] if args.seeds.strip() else [int(args.seed)]
    eps = expand_episodes(args.episodes, default_mode=args.mode, seeds=seeds)
    isaac_cmd = shlex.split(args.isaac_python)

    if args.gpus.strip().lower() == "auto":
        gpu_list: list[int | str] = gpu_slot.detect_gpus()
    else:
        gpu_list = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]

    results: list[dict] = []
    pending: list[tuple[int, str, str, int, int]] = []
    for idx, (tid, mode, seed) in enumerate(eps):
        tag = _episode_tag(tid, mode, seed)
        budget = args.max_calls if args.max_calls > 0 else get_spec(tid).max_calls
        if args.skip_existing:
            existing = _is_completed_episode(local_root / tag)
            if existing is not None:
                results.append(existing)
                v = existing["verdict"]
                print(f"[eval] SKIP existing {tag}: solved={v.get('solved')} mps={v.get('mps')} calls={v.get('calls')}", flush=True)
                continue
        pending.append((idx, tid, mode, seed, budget))

    lock = threading.Lock()

    def _save_snapshot() -> None:
        with lock:
            summary = _build_summary(run_name, args.model, args.backend, args.effort, results)
            (local_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    _save_snapshot()
    if pending:
        gpu_pool: queue.Queue[int | str] = queue.Queue()
        for i in range(max(1, args.workers)):
            gpu_pool.put(gpu_list[i % len(gpu_list)])

        def _worker(idx: int, tid: str, mode: str, seed: int, budget: int) -> dict:
            gpu = gpu_pool.get()
            port = args.base_port if args.external_server else (args.base_port + idx)
            try:
                return run_one_episode(
                    tid,
                    mode,
                    seed,
                    gpu,
                    args.host,
                    port,
                    local_root,
                    args.model,
                    args.backend,
                    args.effort,
                    budget,
                    isaac_cmd=isaac_cmd,
                    realism=not args.no_realism,
                    pathtracing=not args.no_pathtracing,
                    pt_spp=args.pt_spp,
                    external_server=args.external_server,
                    mock=args.mock,
                )
            finally:
                gpu_pool.put(gpu)

        max_w = 1 if args.external_server else min(len(pending), max(1, args.workers))
        with ThreadPoolExecutor(max_workers=max_w) as ex:
            futs = {ex.submit(_worker, idx, tid, mode, seed, budget): (tid, mode, seed) for idx, tid, mode, seed, budget in pending}
            for fut in as_completed(futs):
                tid, mode, seed = futs[fut]
                tag = _episode_tag(tid, mode, seed)
                try:
                    res = fut.result()
                    with lock:
                        results.append(res)
                    v = res.get("verdict") or {}
                    print(
                        f"[eval] DONE ({len(results)}/{len(eps)}) {tag}: solved={v.get('solved')} "
                        f"mps={v.get('mps')} calls={v.get('calls')} reason={res.get('agent', {}).get('termination_reason')}",
                        flush=True,
                    )
                except Exception as exc:
                    import traceback

                    traceback.print_exc()
                    with lock:
                        results.append({"tag": tag, "task_id": tid, "mode": mode, "seed": seed, "error": repr(exc)})
                _save_snapshot()

    summary = _build_summary(run_name, args.model, args.backend, args.effort, results)
    (local_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    compact = {k: v for k, v in summary.items() if k != "results"}
    print("\n=== ROBOMURPHY EVAL SUMMARY ===\n" + json.dumps(compact, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
