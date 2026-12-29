"""Generate grounded Chinese timeline analyses for RoboMurphy agent episodes.

Reads each episode's ``sim/verdict.json``, ``sim/actions.jsonl``, and ``agent/transcript.jsonl``,
computes exact video-synced call/time segments from ``actions.jsonl``, and calls any standard
OpenAI-compatible (``OPENAI_API_KEY`` / ``OPENAI_BASE_URL``) or Anthropic (``ANTHROPIC_API_KEY`` /
``ANTHROPIC_BASE_URL``) LLM endpoint to produce structured Chinese summaries and per-segment
annotations matching ``web/content/*_analysis_zh.json``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from robomurphy.specs import TASK_SPECS


def _build_raw_segments(ep_dir: Path) -> tuple[list[dict], str]:
    act_p = ep_dir / "sim" / "actions.jsonl"
    actions = []
    if act_p.exists():
        for line in act_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                actions.append(json.loads(line))
            except Exception:
                continue

    tr_p = ep_dir / "agent" / "transcript.jsonl"
    tr_items = []
    if tr_p.exists():
        for line in tr_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                tr_items.append(json.loads(line))
            except Exception:
                continue

    call_notes: dict[int, list[str]] = {}
    cur_call = 1
    agent_final_msg = ""
    for item in tr_items:
        if "call" in item and isinstance(item["call"], int):
            cur_call = item["call"] + 1
            continue
        t = item.get("type")
        if t == "reasoning":
            txt = (item.get("content") or "").strip()
            if txt:
                call_notes.setdefault(cur_call, []).append(txt[:260])
        elif t == "agentMessage":
            txt = (item.get("text") or "").strip()
            if txt:
                agent_final_msg = txt
                call_notes.setdefault(cur_call, []).append(txt[:220])

    if not actions:
        return [], agent_final_msg[:400]

    n = len(actions)
    target_segs = 5 if n <= 60 else (6 if n <= 130 else 7)
    step = max(1, (n + target_segs - 1) // target_segs)

    seen_ms: set[str] = set()
    unlock_indices: set[int] = set()
    per_call_unlocked: list[list[str]] = []
    for i, a in enumerate(actions):
        ms = (a.get("eval") or {}).get("milestones") or {}
        newly = [k for k, v in ms.items() if v and k not in seen_ms]
        for k in newly:
            seen_ms.add(k)
        per_call_unlocked.append(newly)
        if newly and i < n - 1:
            unlock_indices.add(i)

    bounds = [0]
    i = 0
    while i < n:
        nxt = min(n, i + step)
        if nxt < n:
            for cand in range(max(i + 2, nxt - 3), min(n - 1, nxt + 3)):
                if cand in unlock_indices:
                    nxt = cand + 1
                    break
        if n - nxt <= max(2, step // 4):
            nxt = n
        bounds.append(nxt)
        i = nxt

    segments = []
    prev_t = 0.0
    for s_idx in range(len(bounds) - 1):
        a0, a1 = bounds[s_idx], bounds[s_idx + 1]
        chunk = actions[a0:a1]
        c_start = int(chunk[0].get("call", a0 + 1))
        c_end = int(chunk[-1].get("call", a1))
        t_start = round(prev_t, 2)
        t_end = round(float(chunk[-1].get("time_s", prev_t)), 2)
        prev_t = t_end

        cnt = Counter(a.get("tool", "unknown") for a in chunk)
        tools_summary = " · ".join(f"{k}×{v}" for k, v in cnt.most_common())
        unlocked = []
        for idx in range(a0, a1):
            unlocked.extend(per_call_unlocked[idx])
        mps_after = round(float((chunk[-1].get("eval") or {}).get("mps", 0.0)), 4)

        notes = []
        for cnum in range(c_start, c_end + 1):
            notes.extend(call_notes.get(cnum, []))
        if len(notes) > 4:
            idxs = [0, len(notes) // 3, (2 * len(notes)) // 3, len(notes) - 1]
            notes = [notes[k] for k in idxs]
        err_cnt = sum(1 for a in chunk if a.get("control_error"))

        segments.append(
            {
                "t_start": t_start,
                "t_end": t_end,
                "c_start": c_start,
                "c_end": c_end,
                "tools_summary": tools_summary,
                "mps_after": mps_after,
                "unlocked": unlocked,
                "err_cnt": err_cnt,
                "notes": notes,
            }
        )
    return segments, agent_final_msg[:450]


def _call_llm(prompt: str, backend: str, model: str, retries: int = 6) -> dict:
    last_err = None
    if backend == "anthropic":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required when --backend anthropic.")
        base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        payload = json.dumps(
            {
                "model": model,
                "max_tokens": 4500,
                "temperature": 0.2,
                "messages": [{"role": "user", "content": prompt}],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/messages",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                text = "".join(blk.get("text", "") for blk in body.get("content", []) if blk.get("type") == "text")
                m = re.search(r"\{[\s\S]*\}", text)
                if not m:
                    raise ValueError(f"No JSON object found in response: {text[:200]}")
                return json.loads(m.group(0))
            except Exception as exc:
                last_err = exc
                time.sleep(min(20.0, 3.0 * (attempt + 1)))
        raise RuntimeError(f"Anthropic LLM call failed: {last_err}")

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required when --backend openai.")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.2,
            "max_tokens": 4500,
            "messages": [{"role": "user", "content": prompt}],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            m = re.search(r"\{[\s\S]*\}", text)
            if not m:
                raise ValueError(f"No JSON object found in response: {text[:200]}")
            return json.loads(m.group(0))
        except Exception as exc:
            last_err = exc
            time.sleep(min(20.0, 3.0 * (attempt + 1)))
    raise RuntimeError(f"OpenAI-compatible LLM call failed: {last_err}")


def _analyze_one(
    tid: str, ep_dir: Path, task_zh: dict, agent_label: str, mode: str, backend: str, model: str
) -> tuple[str, dict]:
    spec = TASK_SPECS[tid]
    verdict = json.loads((ep_dir / "sim" / "verdict.json").read_text(encoding="utf-8"))
    raw_segs, final_msg = _build_raw_segments(ep_dir)

    seg_digest = [
        {
            "idx": idx,
            "time": f"{sg['t_start']}s-{sg['t_end']}s",
            "calls": f"#{sg['c_start']}-#{sg['c_end']}",
            "tools": sg["tools_summary"],
            "mps_after": sg["mps_after"],
            "unlocked": sg["unlocked"],
            "control_errors": sg["err_cnt"],
            "reasoning_excerpts": sg["notes"],
        }
        for idx, sg in enumerate(raw_segs)
    ]

    solved = bool(verdict.get("solved", False))
    mode_note = (
        "【评测模式】Normal 反事实对照模式（该场景已关闭核心物理陷阱，应直接高效完成；请特别留意模型是否存在过度谨慎/不必要绕路或基础操控失误。）"
        if mode == "normal"
        else "【评测模式】Trap 陷阱主评测模式（完整激活所有物理陷阱与约束）。"
    )
    prompt = f"""你是具身智能双臂操作评测基准 RoboMurphy 的中文视频复盘分析师。请严格基于以下真实执行日志，为模型 `{agent_label}` 在任务 `{tid}`（{task_zh.get('title_zh', spec.name)}，{mode.upper()} 模式）中的表现生成精准、自然、易懂的中文阶段复盘 JSON。

{mode_note}

【任务背景】
- 难度：{spec.difficulty} | 陷阱数：{spec.trap_count}（Normal 模式下为 0） | 步数上限：{spec.max_calls}
- 任务指令：{spec.instruction}
- 场景说明：{task_zh.get('plain_intro', spec.summary)}
- Trap 对应陷阱（Normal 模式下已移除）：{'; '.join(task_zh.get('traps', []))}

【最终评测结果】
- solved: {solved}
- mps: {verdict.get('mps')}
- calls: {verdict.get('calls')} / {spec.max_calls}
- milestones: {json.dumps(verdict.get('milestones', {}), ensure_ascii=False)}
- diagnostics: {json.dumps((verdict.get('final_eval') or {}).get('diagnostics', {}), ensure_ascii=False)}
- agent_final_msg: {final_msg[:350]}

【分段执行轨迹（共 {len(seg_digest)} 段，必须一一对应输出 {len(seg_digest)} 段）】
{json.dumps(seg_digest, ensure_ascii=False)}

请严格输出单个 JSON 对象，格式如下：
{{
  "summary_zh": "1-2句中文总评，说明模型识别了什么、卡在哪里或如何通关，点出具体步数与MPS。",
  "failure_reason_zh": { 'null' if solved else '"1-2句中文明确指出失败的根本原因，基于真实诊断数据。"' },
  "success_highlight_zh": { '"1句中文总结通关亮点。"' if solved else 'null' },
  "segments": [
    {{
      "title_zh": "8-16字中文小标题",
      "thought_zh": "1-2句中文，结合该时间段模型的真实思考与动作，描述它怎么想、做了什么尝试、效果如何。"
    }}
  ]
}}
要求：segments 长度必须严格等于 {len(seg_digest)}，全部使用简体中文，不可编造日志中不存在的成功里程碑。"""

    parsed = _call_llm(prompt, backend=backend, model=model)
    llm_segs = parsed.get("segments") or []

    final_segs = []
    for i, sg in enumerate(raw_segs):
        ls = llm_segs[i] if i < len(llm_segs) and isinstance(llm_segs[i], dict) else {}
        final_segs.append(
            {
                "t_start": sg["t_start"],
                "t_end": sg["t_end"],
                "c_start": sg["c_start"],
                "c_end": sg["c_end"],
                "title_zh": str(ls.get("title_zh") or f"阶段 {i + 1}：持续尝试与微调"),
                "thought_zh": str(ls.get("thought_zh") or "根据主视与腕视画面继续调整双臂末端位置与夹爪动作。"),
                "tools_summary": sg["tools_summary"],
                "mps_after": sg["mps_after"],
                "unlocked": sg["unlocked"],
            }
        )

    rec = {
        "summary_zh": str(parsed.get("summary_zh") or ""),
        "failure_reason_zh": None if solved else str(parsed.get("failure_reason_zh") or "在步数上限内未能完成全部任务目标。"),
        "success_highlight_zh": str(parsed.get("success_highlight_zh") or "完整拆解场景物理约束并稳定通关。") if solved else None,
        "agent_final_msg": final_msg or ("任务已完成。" if solved else "步数耗尽或未能完成任务目标。"),
        "segments": final_segs,
    }
    return tid, rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--agent-label", required=True)
    ap.add_argument("--tasks", default="all", help="'all', 'easy', 'medium', 'hard', 'pro', or comma-separated IDs")
    ap.add_argument("--mode", default="trap", choices=("trap", "normal"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--backend", default="openai", choices=("openai", "anthropic"))
    ap.add_argument("--model", default="", help="Override LLM model (defaults to $MODEL / $ANTHROPIC_MODEL)")
    args = ap.parse_args()

    model = args.model.strip() or (
        os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
        if args.backend == "anthropic"
        else os.environ.get("MODEL", "gpt-4o-mini")
    )

    run_dir = Path(args.run_dir)
    out_p = Path(args.out)
    existing: dict[str, dict] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}
    tasks_zh = json.loads((ROOT / "web" / "content" / "tasks_zh.json").read_text(encoding="utf-8"))

    if args.tasks == "all":
        tids = list(TASK_SPECS.keys())
    elif args.tasks in ("easy", "medium", "hard", "pro"):
        tids = [t for t, sp in TASK_SPECS.items() if sp.difficulty == args.tasks]
    else:
        tids = [x.strip().upper() for x in args.tasks.split(",") if x.strip()]

    todo = []
    for tid in tids:
        ep_dir = run_dir / f"{tid}_{args.mode}"
        if not (ep_dir / "sim" / "verdict.json").exists():
            continue
        if args.skip_existing and tid in existing and existing[tid].get("segments"):
            continue
        todo.append((tid, ep_dir))

    print(f"[analyze] {args.agent_label} ({args.mode}): {len(todo)} pending (existing {len(existing)}) -> {out_p}", flush=True)
    if not todo:
        return

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_analyze_one, tid, ep_dir, tasks_zh.get(tid, {}), args.agent_label, args.mode, args.backend, model): tid
            for tid, ep_dir in todo
        }
        done_n = 0
        for fut in as_completed(futs):
            tid = futs[fut]
            try:
                k, rec = fut.result()
                existing[k] = rec
                done_n += 1
                print(f"  [{done_n}/{len(todo)}] {k} OK (segs={len(rec['segments'])})", flush=True)
                ordered = {t: existing[t] for t in TASK_SPECS if t in existing}
                out_p.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            except Exception as exc:
                print(f"  [ERROR] {tid}: {exc}", flush=True)

    ordered = {t: existing[t] for t in TASK_SPECS if t in existing}
    out_p.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[analyze] Saved {len(ordered)} total analyses to {out_p}", flush=True)


if __name__ == "__main__":
    main()
