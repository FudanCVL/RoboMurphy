"""Compile RoboMurphy task specs, Chinese editorial copy, Trap & Normal oracle demos,
and multi-agent 3-seed (Trap + Normal counterfactual) runs into web/data/*.json.

Re-run this single script whenever you:
  - edit web/content/tasks_zh.json or web/content/*_analysis_zh.json
  - add a new agent entry to web/content/agents.json (supports trap + normal + multi-seed plug-and-play)
  - record or update oracle demo videos in runs/oracle_demos_15fps/
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robomurphy.specs import TASK_SPECS

WEB_DIR = ROOT / "web"
CONTENT_DIR = WEB_DIR / "content"
DATA_DIR = WEB_DIR / "data"
TASKS_DATA_DIR = DATA_DIR / "tasks"
THUMBS_DIR = WEB_DIR / "thumbs"
ORACLE_DIR = ROOT / "runs" / "oracle_demos_15fps"

DIFFICULTY_ORDER = ["easy", "medium", "hard", "pro"]
PILLAR_ORDER = ["K", "D", "M", "T", "S"]
PILLAR_NAMES_ZH = {
    "K": "运动学与几何",
    "D": "动力学与力学",
    "M": "机械机构联锁",
    "T": "工具使用与物理场",
    "S": "状态因果排障",
}
DIFFICULTY_NAMES_ZH = {
    "easy": "Easy 简单",
    "medium": "Medium 中等",
    "hard": "Hard 困难",
    "pro": "Pro 专家",
}


def _episode_tag(tid: str, mode: str, seed: int) -> str:
    return f"{tid}_{mode}" if int(seed) == 0 else f"{tid}_{mode}_s{int(seed)}"


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    v = sum((x - m) ** 2 for x in vals) / len(vals)
    return m, math.sqrt(v)


def _short_args(args: dict | None) -> str:
    if not args:
        return ""
    parts = []
    for k, v in args.items():
        if isinstance(v, list):
            v_str = "[" + ",".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in v) + "]"
        elif isinstance(v, float):
            v_str = f"{v:.2f}"
        else:
            v_str = str(v)
        parts.append(f"{k}={v_str}")
    s = ", ".join(parts)
    return s if len(s) <= 110 else s[:107] + "..."


def _versioned_url(rel_url: str, file_path: Path) -> str:
    """Append a content-based ?v=<mtime>-<size> stamp so browsers never play stale cached media."""
    st = file_path.stat()
    return f"{rel_url}?v={int(st.st_mtime)}-{st.st_size}"


def _ensure_thumb(tid: str, mp4_candidates: list[Path]) -> str | None:
    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    dst = THUMBS_DIR / f"{tid}.jpg"
    primary_src = next((src for src in mp4_candidates if src.exists() and src.stat().st_size > 20_000), None)
    if primary_src is None:
        return _versioned_url(f"thumbs/{tid}.jpg", dst) if (dst.exists() and dst.stat().st_size > 2000) else None
    if dst.exists() and dst.stat().st_size > 2000 and dst.stat().st_mtime >= primary_src.stat().st_mtime:
        return _versioned_url(f"thumbs/{tid}.jpg", dst)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return _versioned_url(f"thumbs/{tid}.jpg", dst) if (dst.exists() and dst.stat().st_size > 2000) else None
    for src in mp4_candidates:
        if src.exists() and src.stat().st_size > 20_000:
            try:
                subprocess.run(
                    [
                        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                        "-ss", "1.0", "-i", str(src),
                        "-vframes", "1", "-vf", "crop=960:540:0:0,scale=480:270",
                        "-q:v", "4", str(dst),
                    ],
                    check=True,
                    timeout=15,
                )
                if dst.exists() and dst.stat().st_size > 2000:
                    return _versioned_url(f"thumbs/{tid}.jpg", dst)
            except Exception:
                pass
    return _versioned_url(f"thumbs/{tid}.jpg", dst) if (dst.exists() and dst.stat().st_size > 2000) else None


def _video_url(rel_path: str, file_path: Path | None, video_base_url: str) -> str | None:
    """Resolve either a local versioned URL or an external static-hosted video URL."""
    base = video_base_url.rstrip("/")
    if base:
        return f"{base}/{rel_path.lstrip('/')}"
    if file_path is not None and file_path.exists() and file_path.stat().st_size > 20_000:
        return _versioned_url(rel_path, file_path)
    return None


def _load_episode_record(
    run_root: Path,
    aid: str,
    tid: str,
    mode: str,
    seed: int,
    spec,
    video_mount_prefix: str,
    ana: dict | None = None,
    include_full_calls: bool = True,
    video_base_url: str = "",
) -> dict | None:
    tag = _episode_tag(tid, mode, seed)
    ep_dir = run_root / tag
    verdict_p = ep_dir / "sim" / "verdict.json"
    if not verdict_p.exists():
        return None
    try:
        v = json.loads(verdict_p.read_text())
    except Exception:
        return None
    am_p = ep_dir / "agent" / "agent_metrics.json"
    if am_p.exists():
        try:
            am = json.loads(am_p.read_text())
            if am.get("termination_reason") == "api_error" and not v.get("solved"):
                return None
        except Exception:
            pass
    if int(v.get("calls", 0)) == 0 and not v.get("solved"):
        return None
    fe = v.get("final_eval", {})
    ep_mp4 = ep_dir / "sim" / "episode.mp4"
    replay_meta_p = ep_dir / "sim" / "replay_meta.json"
    replay_meta = json.loads(replay_meta_p.read_text()) if replay_meta_p.exists() else {}
    res_p = ep_dir / "agent" / "result.json"
    res_obj = json.loads(res_p.read_text()) if res_p.exists() else {}

    raw_calls = []
    milestone_events = []
    seen_ms: set[str] = set()
    act_p = ep_dir / "sim" / "actions.jsonl"
    if include_full_calls and act_p.exists():
        for line in act_p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                a = json.loads(line)
            except Exception:
                continue
            ev = a.get("eval", {})
            t_s = round(float(a.get("time_s", 0.0)), 2)
            c_num = int(a.get("call", len(raw_calls) + 1))
            ms = ev.get("milestones") or {}
            newly = [k for k, val in ms.items() if val and k not in seen_ms]
            for m in newly:
                seen_ms.add(m)
                milestone_events.append({
                    "t": t_s,
                    "call": c_num,
                    "milestone": m,
                    "mps": ev.get("mps"),
                })
            raw_calls.append({
                "call": c_num,
                "t": t_s,
                "tool": a.get("tool"),
                "args": _short_args(a.get("arguments")),
                "mps": ev.get("mps"),
                "unlocked": newly,
                "err": a.get("control_error"),
            })

    ana = ana or {}
    term = res_obj.get("termination_reason") or ("finish" if int(v.get("calls", 0)) < spec.max_calls else "max_calls")
    usage = res_obj.get("usage") or res_obj.get("tokens") or {}
    has_mp4 = ep_mp4.exists() and ep_mp4.stat().st_size > 20_000

    return {
        "agent_id": aid,
        "task_id": tid,
        "mode": mode,
        "seed": int(seed),
        "tag": tag,
        "solved": bool(v.get("solved", False)),
        "mps": round(float(v.get("mps", 0.0)), 4),
        "calls": int(v.get("calls", 0)),
        "max_calls": spec.max_calls,
        "sim_time_s": round(float(v.get("sim_time_s", 0.0)), 2),
        "fps": int(replay_meta.get("fps", 15)),
        "frames": int(replay_meta.get("frames", 0)),
        "milestones": v.get("milestones") or {},
        "diagnostics": fe.get("diagnostics") or {},
        "metrics": v.get("metrics") or {},
        "termination": term,
        "usage": usage,
        "video_url": _video_url(f"{video_mount_prefix}/{aid}/{tag}/sim/episode.mp4", ep_mp4, video_base_url),
        "summary_zh": ana.get("summary_zh", ""),
        "failure_reason_zh": ana.get("failure_reason_zh"),
        "success_highlight_zh": ana.get("success_highlight_zh"),
        "agent_final_msg": ana.get("agent_final_msg", ""),
        "segments": ana.get("segments", []),
        "milestone_events": milestone_events,
        "raw_calls": raw_calls,
    }


def _compute_single_seed_summary(task_records: list[dict]) -> dict:
    n = len(task_records)
    if n == 0:
        return {}
    solved = sum(1 for r in task_records if r["solved"])
    mean_mps = sum(r["mps"] for r in task_records) / n
    adls = [r["metrics"]["ADL_steps"] for r in task_records if r["metrics"].get("ADL_steps") is not None]
    slrs = [r["metrics"]["SLR_flag"] for r in task_records if r["metrics"].get("SLR_flag") is not None]
    crr_el = [r for r in task_records if r["metrics"].get("CRR_eligible")]
    crr_ok = [r for r in crr_el if r["metrics"].get("CRR_success")]
    mean_calls = sum(r["calls"] for r in task_records) / n
    mean_sim_s = sum(r["sim_time_s"] for r in task_records) / n

    by_diff = {}
    for d in DIFFICULTY_ORDER:
        sub = [r for r in task_records if r["difficulty"] == d]
        by_diff[d] = {
            "total": len(sub),
            "solved": sum(1 for r in sub if r["solved"]),
            "sr": round(sum(1 for r in sub if r["solved"]) / len(sub), 4) if sub else 0.0,
            "mean_mps": round(sum(r["mps"] for r in sub) / len(sub), 4) if sub else 0.0,
            "mean_calls": round(sum(r["calls"] for r in sub) / len(sub), 1) if sub else 0.0,
        }

    by_pillar = {}
    for p in PILLAR_ORDER:
        sub = [r for r in task_records if r["pillar"] == p]
        by_pillar[p] = {
            "name_zh": PILLAR_NAMES_ZH[p],
            "total": len(sub),
            "solved": sum(1 for r in sub if r["solved"]),
            "sr": round(sum(1 for r in sub if r["solved"]) / len(sub), 4) if sub else 0.0,
            "mean_mps": round(sum(r["mps"] for r in sub) / len(sub), 4) if sub else 0.0,
        }

    matrix = {}
    for d in DIFFICULTY_ORDER:
        matrix[d] = {}
        for p in PILLAR_ORDER:
            sub = [r for r in task_records if r["difficulty"] == d and r["pillar"] == p]
            matrix[d][p] = {
                "total": len(sub),
                "solved": sum(1 for r in sub if r["solved"]),
                "sr": round(sum(1 for r in sub if r["solved"]) / len(sub), 4) if sub else 0.0,
                "mean_mps": round(sum(r["mps"] for r in sub) / len(sub), 4) if sub else 0.0,
            }

    return {
        "total": n,
        "solved": solved,
        "sr": round(solved / n, 4),
        "mean_mps": round(mean_mps, 4),
        "mean_calls": round(mean_calls, 1),
        "mean_sim_time_s": round(mean_sim_s, 1),
        "mean_adl": round(sum(adls) / len(adls), 2) if adls else None,
        "slr_rate": round(sum(slrs) / len(slrs), 4) if slrs else 0.0,
        "crr_rate": round(len(crr_ok) / len(crr_el), 4) if crr_el else None,
        "crr_count": f"{len(crr_ok)}/{len(crr_el)}",
        "by_difficulty": by_diff,
        "by_pillar": by_pillar,
        "matrix": matrix,
    }


def _compute_multi_seed_summary(records_by_seed: dict[int, list[dict]], seeds: list[int]) -> dict:
    active_seeds = [s for s in seeds if records_by_seed.get(s)]
    if not active_seeds:
        return {}
    per_seed = {s: _compute_single_seed_summary(records_by_seed[s]) for s in active_seeds}
    all_recs = [r for s in active_seeds for r in records_by_seed[s]]
    s0 = per_seed.get(0) or per_seed[active_seeds[0]]

    sr_m, sr_sd = _mean_std([per_seed[s]["sr"] for s in active_seeds])
    mps_m, mps_sd = _mean_std([per_seed[s]["mean_mps"] for s in active_seeds])
    sol_m, sol_sd = _mean_std([float(per_seed[s]["solved"]) for s in active_seeds])
    calls_m, calls_sd = _mean_std([per_seed[s]["mean_calls"] for s in active_seeds])

    adls = [r["metrics"]["ADL_steps"] for r in all_recs if r["metrics"].get("ADL_steps") is not None]
    slrs = [r["metrics"]["SLR_flag"] for r in all_recs if r["metrics"].get("SLR_flag") is not None]
    crr_el = [r for r in all_recs if r["metrics"].get("CRR_eligible")]
    crr_ok = [r for r in crr_el if r["metrics"].get("CRR_success")]

    # Per-task stability across active_seeds
    by_task: dict[str, list[dict]] = {}
    for s in active_seeds:
        for r in records_by_seed[s]:
            by_task.setdefault(r["task_id"], []).append(r)
    k = len(active_seeds)
    full_tasks = [recs for recs in by_task.values() if len(recs) == k]
    always_pass = sum(1 for recs in full_tasks if all(r["solved"] for r in recs))
    always_fail = sum(1 for recs in full_tasks if not any(r["solved"] for r in recs))
    inconsistent = len(full_tasks) - always_pass - always_fail

    by_diff = {}
    for d in DIFFICULTY_ORDER:
        d_sr_m, d_sr_sd = _mean_std([per_seed[s]["by_difficulty"][d]["sr"] for s in active_seeds])
        d_mps_m, d_mps_sd = _mean_std([per_seed[s]["by_difficulty"][d]["mean_mps"] for s in active_seeds])
        d_sol_m, _ = _mean_std([float(per_seed[s]["by_difficulty"][d]["solved"]) for s in active_seeds])
        d_calls_m, _ = _mean_std([per_seed[s]["by_difficulty"][d]["mean_calls"] for s in active_seeds])
        by_diff[d] = {
            "total": s0["by_difficulty"][d]["total"],
            "solved": round(d_sol_m, 1),
            "solved_s0": s0["by_difficulty"][d]["solved"],
            "sr": round(d_sr_m, 4),
            "sr_std": round(d_sr_sd, 4),
            "mean_mps": round(d_mps_m, 4),
            "mps_std": round(d_mps_sd, 4),
            "mean_calls": round(d_calls_m, 1),
        }

    by_pillar = {}
    for p in PILLAR_ORDER:
        p_sr_m, p_sr_sd = _mean_std([per_seed[s]["by_pillar"][p]["sr"] for s in active_seeds])
        p_mps_m, p_mps_sd = _mean_std([per_seed[s]["by_pillar"][p]["mean_mps"] for s in active_seeds])
        p_sol_m, _ = _mean_std([float(per_seed[s]["by_pillar"][p]["solved"]) for s in active_seeds])
        by_pillar[p] = {
            "name_zh": PILLAR_NAMES_ZH[p],
            "total": s0["by_pillar"][p]["total"],
            "solved": round(p_sol_m, 1),
            "solved_s0": s0["by_pillar"][p]["solved"],
            "sr": round(p_sr_m, 4),
            "sr_std": round(p_sr_sd, 4),
            "mean_mps": round(p_mps_m, 4),
            "mps_std": round(p_mps_sd, 4),
        }

    matrix = {}
    for d in DIFFICULTY_ORDER:
        matrix[d] = {}
        for p in PILLAR_ORDER:
            m_sr_m, _ = _mean_std([per_seed[s]["matrix"][d][p]["sr"] for s in active_seeds])
            m_mps_m, _ = _mean_std([per_seed[s]["matrix"][d][p]["mean_mps"] for s in active_seeds])
            m_sol_m, _ = _mean_std([float(per_seed[s]["matrix"][d][p]["solved"]) for s in active_seeds])
            matrix[d][p] = {
                "total": s0["matrix"][d][p]["total"],
                "solved": round(m_sol_m, 1),
                "solved_s0": s0["matrix"][d][p]["solved"],
                "sr": round(m_sr_m, 4),
                "mean_mps": round(m_mps_m, 4),
            }

    return {
        "num_seeds": k,
        "seeds": active_seeds,
        "total": s0["total"],
        "total_episodes": len(all_recs),
        "solved": round(sol_m, 1),
        "solved_std": round(sol_sd, 2),
        "solved_s0": s0["solved"],
        "sr": round(sr_m, 4),
        "sr_std": round(sr_sd, 4),
        "sr_s0": s0["sr"],
        "mean_mps": round(mps_m, 4),
        "mps_std": round(mps_sd, 4),
        "mean_mps_s0": s0["mean_mps"],
        "mean_calls": round(calls_m, 1),
        "calls_std": round(calls_sd, 1),
        "mean_adl": round(sum(adls) / len(adls), 2) if adls else None,
        "slr_rate": round(sum(slrs) / len(slrs), 4) if slrs else 0.0,
        "crr_rate": round(len(crr_ok) / len(crr_el), 4) if crr_el else None,
        "crr_count": f"{len(crr_ok)}/{len(crr_el)}",
        "by_seed": [
            {
                "seed": s,
                "solved": per_seed[s]["solved"],
                "total": per_seed[s]["total"],
                "sr": per_seed[s]["sr"],
                "mean_mps": per_seed[s]["mean_mps"],
                "mean_calls": per_seed[s]["mean_calls"],
            }
            for s in active_seeds
        ],
        "stability": {
            "num_seeds": k,
            "total_tasks": len(full_tasks),
            "always_pass": always_pass,
            "inconsistent": inconsistent,
            "always_fail": always_fail,
            "consistency_rate": round((always_pass + always_fail) / len(full_tasks), 4) if full_tasks else 0.0,
        },
        "by_difficulty": by_diff,
        "by_pillar": by_pillar,
        "matrix": matrix,
    }


def _is_over_cautious_normal(norm_rec: dict, trap_rec: dict | None, oracle_norm_s: float) -> bool:
    """Objective over-caution flag on a Normal counterfactual episode:
    1) Reverse gap: failed Normal despite solving Trap on the same seed, OR
    2) Excess detour/probing on Normal: sim_time > 2.5x Normal Oracle AND calls > 25 (or >30 calls on a <=12s Normal task).
    """
    if trap_rec and trap_rec["solved"] and not norm_rec["solved"]:
        return True
    if oracle_norm_s > 0.5:
        if norm_rec["sim_time_s"] > 2.5 * oracle_norm_s and norm_rec["calls"] > 25:
            return True
        if oracle_norm_s <= 12.0 and norm_rec["calls"] > 30:
            return True
    return False


def _compute_counterfactual(
    trap_by_seed: dict[int, list[dict]],
    normal_by_seed: dict[int, list[dict]],
    oracle_normal_times: dict[str, float],
    seeds: list[int],
) -> dict:
    # Index by (seed, tid)
    t_idx: dict[tuple[int, str], dict] = {}
    n_idx: dict[tuple[int, str], dict] = {}
    for s in seeds:
        for r in trap_by_seed.get(s, []):
            t_idx[(s, r["task_id"])] = r
        for r in normal_by_seed.get(s, []):
            n_idx[(s, r["task_id"])] = r

    paired_keys = sorted(set(t_idx.keys()) & set(n_idx.keys()))
    if not paired_keys:
        return {}

    def _agg_pairs(keys: list[tuple[int, str]]) -> dict:
        m = len(keys)
        if m == 0:
            return {}
        t_sol = sum(1 for k in keys if t_idx[k]["solved"])
        n_sol = sum(1 for k in keys if n_idx[k]["solved"])
        t_mps = sum(t_idx[k]["mps"] for k in keys) / m
        n_mps = sum(n_idx[k]["mps"] for k in keys) / m
        pcs = sum(1 for k in keys if t_idx[k]["solved"] and n_idx[k]["solved"])
        trap_only = sum(1 for k in keys if (not t_idx[k]["solved"]) and n_idx[k]["solved"])
        base_fail = sum(1 for k in keys if (not t_idx[k]["solved"]) and (not n_idx[k]["solved"]))
        rev_gap = sum(1 for k in keys if t_idx[k]["solved"] and (not n_idx[k]["solved"]))
        oc_cnt = sum(
            1 for k in keys
            if _is_over_cautious_normal(n_idx[k], t_idx[k], oracle_normal_times.get(k[1], 0.0))
        )
        # Over-caution time ratio on Normal-solved episodes
        time_ratios = []
        for k in keys:
            nr = n_idx[k]
            ot = oracle_normal_times.get(k[1], 0.0)
            if nr["solved"] and ot > 0.5:
                time_ratios.append(nr["sim_time_s"] / ot)
        # Normal/Trap call ratio on PCS (both solved)
        pcs_keys = [k for k in keys if t_idx[k]["solved"] and n_idx[k]["solved"]]
        pcs_n_calls = sum(n_idx[k]["calls"] for k in pcs_keys) / len(pcs_keys) if pcs_keys else None
        pcs_t_calls = sum(t_idx[k]["calls"] for k in pcs_keys) / len(pcs_keys) if pcs_keys else None
        ocp_call_ratio = (pcs_n_calls / pcs_t_calls) if (pcs_n_calls is not None and pcs_t_calls and pcs_t_calls > 0) else None

        return {
            "paired_episodes": m,
            "trap_sr": round(t_sol / m, 4),
            "normal_sr": round(n_sol / m, 4),
            "delta_sr": round((n_sol - t_sol) / m, 4),
            "trap_mps": round(t_mps, 4),
            "normal_mps": round(n_mps, 4),
            "delta_mps": round(n_mps - t_mps, 4),
            "pcs_count": pcs,
            "pcs_rate": round(pcs / m, 4),
            "trap_only_fail_count": trap_only,
            "trap_only_fail_rate": round(trap_only / m, 4),
            "base_control_fail_count": base_fail,
            "base_control_fail_rate": round(base_fail / m, 4),
            "reverse_gap_count": rev_gap,
            "reverse_gap_rate": round(rev_gap / m, 4),
            "over_caution_count": oc_cnt,
            "far_rate": round(oc_cnt / m, 4),
            "ocp_time_ratio": round(sum(time_ratios) / len(time_ratios), 2) if time_ratios else None,
            "ocp_call_ratio": round(ocp_call_ratio, 2) if ocp_call_ratio is not None else None,
            "pcs_normal_calls": round(pcs_n_calls, 1) if pcs_n_calls is not None else None,
            "pcs_trap_calls": round(pcs_t_calls, 1) if pcs_t_calls is not None else None,
        }

    overall = _agg_pairs(paired_keys)
    paired_seeds = sorted({s for s, _ in paired_keys})
    dsr_per_seed = []
    dmps_per_seed = []
    for s in paired_seeds:
        sk = [k for k in paired_keys if k[0] == s]
        sub = _agg_pairs(sk)
        dsr_per_seed.append(sub["delta_sr"])
        dmps_per_seed.append(sub["delta_mps"])
    _, dsr_sd = _mean_std(dsr_per_seed)
    _, dmps_sd = _mean_std(dmps_per_seed)
    overall["paired_seeds"] = paired_seeds
    overall["delta_sr_std"] = round(dsr_sd, 4)
    overall["delta_mps_std"] = round(dmps_sd, 4)

    overall["by_difficulty"] = {
        d: _agg_pairs([k for k in paired_keys if t_idx[k]["difficulty"] == d])
        for d in DIFFICULTY_ORDER
    }
    overall["by_pillar"] = {
        p: {"name_zh": PILLAR_NAMES_ZH[p], **_agg_pairs([k for k in paired_keys if t_idx[k]["pillar"] == p])}
        for p in PILLAR_ORDER
    }
    overall["by_normal_type"] = {
        nt: _agg_pairs([k for k in paired_keys if TASK_SPECS[k[1]].normal_type == nt])
        for nt in ("latent", "parametric")
    }
    return overall


def _task_attribution_tag(trap_pass: int, trap_n: int, norm_pass: int, norm_n: int) -> str:
    if norm_n == 0 or trap_n == 0:
        return "trap_only"
    t_rate = trap_pass / trap_n
    n_rate = norm_pass / norm_n
    if t_rate >= 0.5 and n_rate >= 0.5:
        return "pcs"
    if n_rate >= 0.5 and t_rate < 0.5:
        return "trap_only_fail"
    if t_rate < 0.5 and n_rate < 0.5:
        return "base_control_fail"
    return "reverse_gap"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video-base-url",
        default=os.environ.get("ROBOMURPHY_VIDEO_BASE_URL", ""),
        help="Optional external CDN / Hugging Face / GitHub Releases base URL for static hosting of MP4 videos",
    )
    args = parser.parse_args()
    video_base_url = args.video_base_url.strip().rstrip("/")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TASKS_DATA_DIR.mkdir(parents=True, exist_ok=True)

    tasks_zh = json.loads((CONTENT_DIR / "tasks_zh.json").read_text())
    agents_cfg = json.loads((CONTENT_DIR / "agents.json").read_text())

    agent_analyses_trap: dict[str, dict] = {}
    agent_analyses_norm: dict[str, dict] = {}
    for ag in agents_cfg:
        aid = ag["id"]
        af = ROOT / ag["analysis_file"] if ag.get("analysis_file") else None
        agent_analyses_trap[aid] = json.loads(af.read_text()) if (af and af.exists()) else {}
        naf = ROOT / ag["normal_analysis_file"] if ag.get("normal_analysis_file") else None
        agent_analyses_norm[aid] = json.loads(naf.read_text()) if (naf and naf.exists()) else {}

    index_tasks = []
    trap_records_by_agent: dict[str, dict[int, list[dict]]] = {ag["id"]: {} for ag in agents_cfg}
    norm_records_by_agent: dict[str, dict[int, list[dict]]] = {ag["id"]: {} for ag in agents_cfg}
    oracle_normal_times: dict[str, float] = {}

    for tid, spec in TASK_SPECS.items():
        zh = tasks_zh.get(tid, {})

        # Trap Oracle
        oracle_mp4 = ORACLE_DIR / f"{tid}_trap" / "oracle_demo.mp4"
        oracle_meta_p = ORACLE_DIR / f"{tid}_trap" / "oracle_meta.json"
        oracle_meta = json.loads(oracle_meta_p.read_text()) if oracle_meta_p.exists() else None
        oracle_ready = oracle_mp4.exists() and oracle_mp4.stat().st_size > 20_000

        # Normal Oracle
        onorm_mp4 = ORACLE_DIR / f"{tid}_normal" / "oracle_demo.mp4"
        onorm_meta_p = ORACLE_DIR / f"{tid}_normal" / "oracle_meta.json"
        onorm_meta = json.loads(onorm_meta_p.read_text()) if onorm_meta_p.exists() else None
        onorm_ready = onorm_mp4.exists() and onorm_mp4.stat().st_size > 20_000
        onorm_sim_s = float(onorm_meta.get("sim_time_s", 0.0)) if onorm_meta else 0.0
        oracle_normal_times[tid] = onorm_sim_s

        task_agents: dict[str, dict] = {}
        thumb_candidates = [oracle_mp4, onorm_mp4]

        for ag in agents_cfg:
            aid = ag["id"]
            seeds = [int(s) for s in ag.get("seeds", [0])]
            trap_root = ROOT / ag["run_dir"]
            norm_root = (ROOT / ag["normal_run_dir"]) if ag.get("normal_run_dir") else None

            trap_seeds_list: list[dict] = []
            for s in seeds:
                ana_s = agent_analyses_trap[aid].get(tid, {}) if s == 0 else {}
                rec = _load_episode_record(trap_root, aid, tid, "trap", s, spec, "videos/agents", ana=ana_s, include_full_calls=True, video_base_url=video_base_url)
                if rec:
                    trap_seeds_list.append(rec)
                    trap_records_by_agent[aid].setdefault(s, []).append({
                        "task_id": tid,
                        "difficulty": spec.difficulty,
                        "pillar": spec.pillar,
                        "solved": rec["solved"],
                        "mps": rec["mps"],
                        "calls": rec["calls"],
                        "max_calls": spec.max_calls,
                        "sim_time_s": rec["sim_time_s"],
                        "metrics": rec["metrics"],
                    })

            norm_seeds_list: list[dict] = []
            if norm_root and norm_root.exists():
                for s in seeds:
                    ana_s = agent_analyses_norm[aid].get(tid, {}) if s == 0 else {}
                    rec = _load_episode_record(norm_root, aid, tid, "normal", s, spec, "videos/agents_normal", ana=ana_s, include_full_calls=True, video_base_url=video_base_url)
                    if rec:
                        norm_seeds_list.append(rec)
                        norm_records_by_agent[aid].setdefault(s, []).append({
                            "task_id": tid,
                            "difficulty": spec.difficulty,
                            "pillar": spec.pillar,
                            "solved": rec["solved"],
                            "mps": rec["mps"],
                            "calls": rec["calls"],
                            "max_calls": spec.max_calls,
                            "sim_time_s": rec["sim_time_s"],
                            "metrics": rec["metrics"],
                        })

            if not trap_seeds_list and not norm_seeds_list:
                continue

            primary_trap = next((r for r in trap_seeds_list if r["seed"] == 0), trap_seeds_list[0] if trap_seeds_list else None)
            primary_norm = next((r for r in norm_seeds_list if r["seed"] == 0), norm_seeds_list[0] if norm_seeds_list else None)

            t_pass = sum(1 for r in trap_seeds_list if r["solved"])
            n_pass = sum(1 for r in norm_seeds_list if r["solved"])
            t_mps_m = round(sum(r["mps"] for r in trap_seeds_list) / len(trap_seeds_list), 4) if trap_seeds_list else 0.0
            n_mps_m = round(sum(r["mps"] for r in norm_seeds_list) / len(norm_seeds_list), 4) if norm_seeds_list else 0.0
            attr_tag = _task_attribution_tag(t_pass, len(trap_seeds_list), n_pass, len(norm_seeds_list))
            oc_flag = (
                _is_over_cautious_normal(primary_norm, primary_trap, onorm_sim_s)
                if primary_norm is not None
                else False
            )

            ep_entry = dict(primary_trap) if primary_trap else {}
            ep_entry["trap_seeds"] = trap_seeds_list
            ep_entry["normal"] = primary_norm
            ep_entry["normal_seeds"] = norm_seeds_list
            ep_entry["summary_3s"] = {
                "trap_pass_count": t_pass,
                "trap_total_seeds": len(trap_seeds_list),
                "trap_mps_mean": t_mps_m,
                "normal_pass_count": n_pass,
                "normal_total_seeds": len(norm_seeds_list),
                "normal_mps_mean": n_mps_m,
                "delta_mps": round(n_mps_m - t_mps_m, 4) if (trap_seeds_list and norm_seeds_list) else None,
                "attribution_tag": attr_tag,
                "over_caution_flag": oc_flag,
            }
            task_agents[aid] = ep_entry

            if primary_trap:
                ep_mp4 = trap_root / f"{tid}_trap" / "sim" / "episode.mp4"
                thumb_candidates.append(ep_mp4)

        thumb_url = _ensure_thumb(tid, thumb_candidates)

        task_detail = {
            "task_id": tid,
            "name": spec.name,
            "title_zh": zh.get("title_zh", spec.name),
            "difficulty": spec.difficulty,
            "difficulty_zh": DIFFICULTY_NAMES_ZH[spec.difficulty],
            "pillar": spec.pillar,
            "pillar_zh": PILLAR_NAMES_ZH[spec.pillar],
            "theme": spec.theme,
            "normal_type": spec.normal_type,
            "trap_count": spec.trap_count,
            "max_calls": spec.max_calls,
            "instruction": spec.instruction,
            "plain_intro": zh.get("plain_intro", spec.summary or spec.instruction),
            "traps": zh.get("traps", []),
            "ideal_flow": zh.get("ideal_flow", []),
            "key_skills": zh.get("key_skills", []),
            "thumb_url": thumb_url,
            "oracle": {
                "ready": bool(oracle_ready or video_base_url),
                "video_url": _video_url(f"videos/oracle/{tid}_trap/oracle_demo.mp4", oracle_mp4, video_base_url),
                "solved": bool(oracle_meta.get("solved", False)) if oracle_meta else False,
                "mps": float(oracle_meta.get("mps", 0.0)) if oracle_meta else 0.0,
                "sim_time_s": float(oracle_meta.get("sim_time_s", 0.0)) if oracle_meta else 0.0,
                "fps": int(oracle_meta.get("fps", 15)) if oracle_meta else 15,
                "frames": int(oracle_meta.get("frames", 0)) if oracle_meta else 0,
            },
            "oracle_normal": {
                "ready": bool(onorm_ready or video_base_url),
                "video_url": _video_url(f"videos/oracle/{tid}_normal/oracle_demo.mp4", onorm_mp4, video_base_url),
                "solved": bool(onorm_meta.get("solved", False)) if onorm_meta else False,
                "mps": float(onorm_meta.get("mps", 0.0)) if onorm_meta else 0.0,
                "sim_time_s": onorm_sim_s,
                "fps": int(onorm_meta.get("fps", 15)) if onorm_meta else 15,
                "frames": int(onorm_meta.get("frames", 0)) if onorm_meta else 0,
            },
            "agents": task_agents,
        }
        (TASKS_DATA_DIR / f"{tid}.json").write_text(json.dumps(task_detail, indent=2, ensure_ascii=False))

        agent_briefs = {}
        for aid, rec in task_agents.items():
            s3 = rec.get("summary_3s", {})
            n0 = rec.get("normal") or {}
            agent_briefs[aid] = {
                "solved": rec.get("solved", False),
                "mps": rec.get("mps", 0.0),
                "calls": rec.get("calls", 0),
                "max_calls": rec.get("max_calls", spec.max_calls),
                "sim_time_s": rec.get("sim_time_s", 0.0),
                "milestones_done": sum(1 for v in (rec.get("milestones") or {}).values() if v),
                "milestones_total": len(rec.get("milestones") or {}),
                "summary_zh": rec.get("summary_zh", ""),
                "trap_pass_count": s3.get("trap_pass_count", 0),
                "trap_total_seeds": s3.get("trap_total_seeds", 0),
                "trap_mps_mean": s3.get("trap_mps_mean", 0.0),
                "normal_solved": n0.get("solved", False) if n0 else None,
                "normal_mps": n0.get("mps", 0.0) if n0 else None,
                "normal_calls": n0.get("calls", 0) if n0 else None,
                "normal_sim_time_s": n0.get("sim_time_s", 0.0) if n0 else None,
                "normal_pass_count": s3.get("normal_pass_count", 0),
                "normal_total_seeds": s3.get("normal_total_seeds", 0),
                "normal_mps_mean": s3.get("normal_mps_mean", 0.0),
                "delta_mps": s3.get("delta_mps"),
                "attribution_tag": s3.get("attribution_tag", "trap_only"),
                "over_caution_flag": s3.get("over_caution_flag", False),
            }
        index_tasks.append({
            "task_id": tid,
            "title_zh": task_detail["title_zh"],
            "difficulty": spec.difficulty,
            "pillar": spec.pillar,
            "pillar_zh": PILLAR_NAMES_ZH[spec.pillar],
            "theme": spec.theme,
            "normal_type": spec.normal_type,
            "trap_count": spec.trap_count,
            "max_calls": spec.max_calls,
            "plain_intro": task_detail["plain_intro"],
            "key_skills": task_detail["key_skills"],
            "thumb_url": thumb_url,
            "oracle_ready": oracle_ready,
            "oracle_solved": task_detail["oracle"]["solved"],
            "oracle_normal_ready": onorm_ready,
            "oracle_normal_solved": task_detail["oracle_normal"]["solved"],
            "agents": agent_briefs,
        })

    agents_out = []
    for ag in agents_cfg:
        aid = ag["id"]
        seeds = [int(s) for s in ag.get("seeds", [0])]
        trap_stats = _compute_multi_seed_summary(trap_records_by_agent.get(aid, {}), seeds)
        norm_stats = _compute_multi_seed_summary(norm_records_by_agent.get(aid, {}), seeds)
        cf_stats = _compute_counterfactual(
            trap_records_by_agent.get(aid, {}),
            norm_records_by_agent.get(aid, {}),
            oracle_normal_times,
            seeds,
        )
        agents_out.append({
            **{k: v for k, v in ag.items() if k not in ("run_dir", "normal_run_dir", "analysis_file", "normal_analysis_file")},
            "stats": trap_stats,
            "normal_stats": norm_stats,
            "counterfactual": cf_stats,
        })

    benchmark = {
        "name": "RoboMurphy",
        "version": "1.0.0",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "video_base_url": video_base_url,
        "subtitle_zh": f"{len(index_tasks)} 题双臂物理陷阱与 Normal 反事实对照评测平台（Trap / Normal Counterfactual Explorer）",
        "total_tasks": len(index_tasks),
        "oracle_ready_count": sum(1 for t in index_tasks if t["oracle_ready"]),
        "oracle_normal_ready_count": sum(1 for t in index_tasks if t["oracle_normal_ready"]),
        "difficulties": [{"id": d, "label_zh": DIFFICULTY_NAMES_ZH[d]} for d in DIFFICULTY_ORDER],
        "pillars": [{"id": p, "label_zh": PILLAR_NAMES_ZH[p]} for p in PILLAR_ORDER],
        "agents": agents_out,
        "tasks": index_tasks,
    }
    (DATA_DIR / "benchmark.json").write_text(json.dumps(benchmark, indent=2, ensure_ascii=False))
    print(f"[build_web_data] Generated {DATA_DIR / 'benchmark.json'} + {len(index_tasks)} task JSONs")
    print(f"[build_web_data] Oracle videos ready: trap={benchmark['oracle_ready_count']}/{benchmark['total_tasks']}, normal={benchmark['oracle_normal_ready_count']}/{benchmark['total_tasks']}")
    for ag in agents_out:
        st = ag["stats"]
        ns = ag["normal_stats"]
        cf = ag["counterfactual"]
        print(
            f"  Agent {ag['id']}: "
            f"Trap SR={st.get('sr',0)*100:.1f}%±{st.get('sr_std',0)*100:.1f}% ({st.get('num_seeds',0)}s, MPS={st.get('mean_mps',0):.3f}) | "
            f"Normal SR={ns.get('sr',0)*100:.1f}%±{ns.get('sr_std',0)*100:.1f}% ({ns.get('num_seeds',0)}s, MPS={ns.get('mean_mps',0):.3f}) | "
            f"ΔSR={cf.get('delta_sr',0)*100:+.1f}% PCS={cf.get('pcs_rate',0)*100:.1f}% FAR={cf.get('far_rate',0)*100:.1f}%"
        )


if __name__ == "__main__":
    main()
