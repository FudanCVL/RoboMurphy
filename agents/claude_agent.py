"""Standard Anthropic Messages API & Claude Code MCP agent runner for RoboMurphy.

Driven purely by standard Anthropic environment variables:
  - ``ANTHROPIC_API_KEY`` (required)
  - ``ANTHROPIC_BASE_URL`` (optional, default: ``https://api.anthropic.com``)
  - ``ANTHROPIC_MODEL`` or ``--model`` (default: ``claude-sonnet-4-20250514``)

Supports two harnesses:
  1. ``anthropic-api`` (default): Direct zero-dependency HTTPS calls to ``/v1/messages``
     with native multimodal tool results (works out of the box with no extra CLI required).
  2. ``claude-code``: Launches the official ``claude`` CLI in ``--bare --tools ""`` mode
     connected exclusively to RoboMurphy's stdio MCP server (``agents.robot_mcp``).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from agents.robot_mcp import RobotMCPSession, _MockRobot
from robomurphy.client import RobotClient, ToolTransportError
from robomurphy.interface import TOOLS, build_task_prompt
from robomurphy.specs import get_spec

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-20250514"
ANTHROPIC_VERSION = "2023-06-01"

SYSTEM_PROMPT = (
    "You are an autonomous Dual Franka Panda tabletop robot agent. "
    "Solve physical manipulation tasks through visual feedback and dynamic replanning.\n"
    "Use only the provided continuous-control robot tools. Observe after every action, "
    "detect physical anomalies, diagnose causes, and adapt your strategy."
)


def _anthropic_tools() -> list[dict]:
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "input_schema": t["inputSchema"],
        }
        for t in TOOLS
    ]


def _prune_old_images(messages: list[dict], keep_last: int) -> None:
    """Replace older base64 image blocks in tool_result messages to bound context size."""
    img_locs: list[tuple[int, int, int]] = []
    for mi, msg in enumerate(messages):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for bi, blk in enumerate(content):
            if isinstance(blk, dict) and blk.get("type") == "tool_result" and isinstance(blk.get("content"), list):
                for ci, sub in enumerate(blk["content"]):
                    if isinstance(sub, dict) and sub.get("type") == "image":
                        img_locs.append((mi, bi, ci))
    if len(img_locs) <= keep_last:
        return
    for mi, bi, ci in img_locs[:-keep_last]:
        messages[mi]["content"][bi]["content"][ci] = {
            "type": "text",
            "text": "[Earlier 3-camera image omitted to stay within context budget.]",
        }


def _messages_request(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    tools: list[dict],
    max_tokens: int = 4096,
    retries: int = 6,
) -> dict:
    url = f"{base_url.rstrip('/')}/v1/messages"
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "system": SYSTEM_PROMPT,
        "tools": tools,
        "messages": messages,
    }
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": ANTHROPIC_VERSION,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_text = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            last_err = RuntimeError(f"Anthropic API HTTP {exc.code}: {err_text[:500]}")
            if exc.code in (429, 500, 502, 503, 504, 529) and attempt + 1 < retries:
                time.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            raise last_err from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            raise RuntimeError(f"Anthropic API request failed: {exc}") from exc
    assert last_err is not None
    raise last_err


def _run_anthropic_api(
    task_id: str,
    host: str,
    port: int,
    output: Path,
    model: str,
    effort: str,
    max_calls: int,
    max_images: int,
    mock: bool,
) -> dict:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is required for agents.claude_agent.")
    base_url = os.environ.get("ANTHROPIC_BASE_URL", DEFAULT_ANTHROPIC_BASE_URL).strip() or DEFAULT_ANTHROPIC_BASE_URL

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    spec = get_spec(task_id)
    prompt = build_task_prompt(spec.instruction, max_calls)
    tools = _anthropic_tools()

    robot = _MockRobot() if mock else RobotClient(host=host, port=port)
    started_at = time.time()
    t0 = time.monotonic()
    tool_calls = 0
    tool_time_s = 0.0
    finished = False
    solved = False
    mps = 0.0
    term_reason = None
    in_tokens = 0
    out_tokens = 0
    api_failed = False

    messages: list[dict] = [{"role": "user", "content": prompt}]

    try:
        with (output / "transcript.jsonl").open("w", encoding="utf-8") as trace:
            def auto_finish(reason: str) -> None:
                nonlocal finished, solved, mps, tool_calls, tool_time_s, term_reason
                if finished:
                    return
                ts = time.monotonic()
                res = robot.call("finish", {})
                tool_time_s += time.monotonic() - ts
                tool_calls += 1
                finished = True
                solved = bool(res.get("solved", False))
                mps = float(res.get("mps", 0.0))
                term_reason = reason
                trace.write(
                    json.dumps({"event": "finish", "reason": reason, "solved": solved, "mps": mps}, ensure_ascii=False)
                    + "\n"
                )
                trace.flush()

            for _turn in range(max_calls + 15):
                if finished:
                    break
                _prune_old_images(messages, keep_last=max_images)
                try:
                    data = _messages_request(base_url, api_key, model, messages, tools)
                except Exception as exc:
                    api_failed = True
                    trace.write(json.dumps({"event": "error", "error": str(exc)}, ensure_ascii=False) + "\n")
                    trace.flush()
                    break

                usage = data.get("usage") or {}
                in_tokens += int(usage.get("input_tokens", 0))
                out_tokens += int(usage.get("output_tokens", 0))

                blocks = data.get("content") or []
                messages.append({"role": "assistant", "content": blocks})

                tool_uses = []
                for blk in blocks:
                    btype = blk.get("type")
                    if btype == "thinking":
                        trace.write(
                            json.dumps({"type": "reasoning", "content": blk.get("thinking", "")}, ensure_ascii=False)
                            + "\n"
                        )
                    elif btype == "text" and blk.get("text"):
                        trace.write(
                            json.dumps({"type": "agentMessage", "text": blk.get("text", "")}, ensure_ascii=False)
                            + "\n"
                        )
                    elif btype == "tool_use":
                        tool_uses.append(blk)
                trace.flush()

                if not tool_uses:
                    break

                tool_results: list[dict] = []
                for tu in tool_uses:
                    tu_id = tu["id"]
                    name = tu["name"]
                    arguments = tu.get("input") or {}
                    if not finished:
                        ts = time.monotonic()
                        try:
                            resp = robot.call(name, arguments)
                        except ToolTransportError as exc:
                            resp = {"error": str(exc), "control_error": str(exc)}
                        tool_time_s += time.monotonic() - ts
                        tool_calls += 1
                        if name == "finish":
                            finished = True
                            solved = bool(resp.pop("solved", False))
                            mps = float(resp.pop("mps", 0.0))
                            term_reason = "model_finish"
                    else:
                        resp = {"finished": True, "message": "Episode already finished."}

                    img_b64 = resp.pop("image", None)
                    obs_dir = output / f"obs-{tool_calls:03d}"
                    obs_dir.mkdir(exist_ok=True)
                    (obs_dir / "state.json").write_text(json.dumps(resp, indent=2, ensure_ascii=False), encoding="utf-8")

                    content_items: list[dict] = [{"type": "text", "text": json.dumps(resp, ensure_ascii=False)}]
                    if img_b64 is not None:
                        (obs_dir / "cameras.jpg").write_bytes(base64.b64decode(img_b64))
                        content_items.append(
                            {
                                "type": "text",
                                "text": "3-camera layout: top large=main_front, bottom-left=left_wrist, bottom-right=right_wrist",
                            }
                        )
                        content_items.append(
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64},
                            }
                        )

                    trace.write(
                        json.dumps(
                            {
                                "call": tool_calls,
                                "tool": name,
                                "arguments": arguments,
                                "control_error": resp.get("control_error"),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    trace.flush()
                    print(
                        f"[{task_id}] call #{tool_calls:02d}/{max_calls} tool={name} err={resp.get('control_error')}",
                        flush=True,
                    )
                    tool_results.append({"type": "tool_result", "tool_use_id": tu_id, "content": content_items})

                    if not finished and tool_calls >= max_calls - 1:
                        auto_finish("tool_budget")

                messages.append({"role": "user", "content": tool_results})

            if not finished:
                auto_finish("api_error" if api_failed else "model_turn_end")
    finally:
        robot.close()

    summary = {
        "task_id": task_id,
        "model": model,
        "harness": "anthropic-api",
        "base_url": base_url,
        "effort": effort,
        "solved": solved,
        "mps": mps,
        "tool_calls": tool_calls,
        "max_calls": max_calls,
        "wall_time_s": round(time.monotonic() - t0, 2),
        "tool_time_s": round(tool_time_s, 2),
        "termination_reason": term_reason,
        "token_usage": {
            "total": {
                "inputTokens": in_tokens,
                "outputTokens": out_tokens,
                "totalTokens": in_tokens + out_tokens,
            }
        },
        "started_at": started_at,
    }
    (output / "agent_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _resolve_claude_bin() -> str:
    for cand in (os.environ.get("CLAUDE_BIN"), shutil.which("claude")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise RuntimeError("Claude Code CLI binary not found (set CLAUDE_BIN or install `claude` on PATH).")


def _append_transcript(output: Path, item: dict) -> None:
    with (output / "transcript.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(item, ensure_ascii=False) + "\n")


def _run_claude_code_mcp(
    task_id: str,
    host: str,
    port: int,
    output: Path,
    model: str,
    effort: str,
    max_calls: int,
    mock: bool,
) -> dict:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is required for Claude Code MCP harness.")
    base_url = os.environ.get("ANTHROPIC_BASE_URL", DEFAULT_ANTHROPIC_BASE_URL).strip() or DEFAULT_ANTHROPIC_BASE_URL

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    spec = get_spec(task_id)
    prompt = build_task_prompt(spec.instruction, max_calls)
    claude_bin = _resolve_claude_bin()
    claude_version = subprocess.run([claude_bin, "--version"], capture_output=True, text=True, check=True).stdout.strip()

    started_at = time.time()
    t0 = time.monotonic()
    exit_code = -1
    result_event: dict | None = None

    with tempfile.TemporaryDirectory(prefix="robomurphy-claude-") as home_dir:
        home = Path(home_dir)
        workspace = home / "workspace"
        workspace.mkdir()

        mcp_args = [
            "-m",
            "agents.robot_mcp",
            "--host",
            host,
            "--port",
            str(port),
            "--output",
            str(output),
            "--max-calls",
            str(max_calls),
            "--task-id",
            task_id,
        ]
        if mock:
            mcp_args.append("--mock")

        mcp_config = home / "mcp.json"
        mcp_config.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "robot": {
                            "type": "stdio",
                            "command": sys.executable,
                            "args": mcp_args,
                            "env": {"PYTHONPATH": str(REPO_ROOT)},
                        }
                    }
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        env = dict(os.environ)
        env.update(
            CLAUDE_CONFIG_DIR=str(home),
            ANTHROPIC_API_KEY=api_key,
            ANTHROPIC_BASE_URL=base_url,
            ANTHROPIC_MODEL=model,
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
            MCP_TIMEOUT="180000",
        )

        cmd = [
            claude_bin,
            "-p",
            prompt,
            "--bare",
            "--model",
            model,
            "--tools",
            "",
            "--mcp-config",
            str(mcp_config),
            "--strict-mcp-config",
            "--allowedTools",
            "mcp__robot",
            "--system-prompt",
            SYSTEM_PROMPT,
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        if effort in ("low", "medium", "high", "max"):
            cmd = [claude_bin, "-p", prompt, "--effort", effort, *cmd[3:]]

        with (output / "claude-stream.jsonl").open("w", encoding="utf-8") as stream_fh, (
            output / "claude.stderr"
        ).open("w", encoding="utf-8") as err_fh:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=err_fh,
                text=True,
                bufsize=1,
                env=env,
                cwd=workspace,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                stream_fh.write(line)
                stream_fh.flush()
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    ev = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                etype = ev.get("type")
                if etype == "assistant":
                    for blk in (ev.get("message") or {}).get("content") or []:
                        btype = blk.get("type")
                        if btype == "thinking":
                            _append_transcript(output, {"type": "reasoning", "content": blk.get("thinking", "")})
                        elif btype == "text" and blk.get("text"):
                            _append_transcript(output, {"type": "agentMessage", "text": blk.get("text", "")})
                elif etype == "result":
                    result_event = ev
            exit_code = proc.wait()

    summary_path = output / "tools-summary.json"
    cur_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if not cur_summary.get("finished"):
        robot = _MockRobot() if mock else RobotClient(host=host, port=port)
        try:
            sess = RobotMCPSession(robot, output, max_calls, task_id=task_id)
            is_err = bool((result_event or {}).get("is_error"))
            sess.auto_finish("api_error" if is_err else "model_turn_end")
            cur_summary = sess.save_summary()
        finally:
            robot.close()

    usage = (result_event or {}).get("usage") if isinstance(result_event, dict) else None
    summary = {
        "task_id": task_id,
        "model": model,
        "harness": "claude-code",
        "claude_code_version": claude_version,
        "base_url": base_url,
        "effort": effort,
        "solved": bool(cur_summary.get("solved", False)),
        "mps": float(cur_summary.get("mps", 0.0)),
        "tool_calls": int(cur_summary.get("tool_calls", 0)),
        "max_calls": max_calls,
        "wall_time_s": round(time.monotonic() - t0, 2),
        "tool_time_s": round(float(cur_summary.get("tool_time_s", 0.0)), 2),
        "termination_reason": cur_summary.get("termination_reason"),
        "claude_exit_code": exit_code,
        "token_usage": usage,
        "started_at": started_at,
    }
    (output / "agent_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_episode(
    task_id: str,
    port: int = 8510,
    output: Path = Path("runs/episode/agent"),
    model: str | None = None,
    effort: str = "medium",
    max_calls: int = 80,
    *,
    host: str = "127.0.0.1",
    harness: str = "anthropic-api",
    max_images: int = 6,
    mock: bool = False,
) -> dict:
    model_name = (model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)).strip()
    if harness == "claude-code":
        return _run_claude_code_mcp(task_id, host, port, output, model_name, effort, max_calls, mock)
    return _run_anthropic_api(task_id, host, port, output, model_name, effort, max_calls, max_images, mock)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8510)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=None, help="Model ID (defaults to $ANTHROPIC_MODEL)")
    parser.add_argument("--harness", choices=("anthropic-api", "claude-code"), default="anthropic-api")
    parser.add_argument("--effort", choices=("low", "medium", "high", "max"), default="medium")
    parser.add_argument("--max-calls", type=int, default=80)
    parser.add_argument("--max-images", type=int, default=6)
    parser.add_argument("--mock", action="store_true", help="Run against offline mock robot for smoke verification")
    args = parser.parse_args()
    res = run_episode(
        args.task,
        port=args.port,
        output=args.output,
        model=args.model,
        effort=args.effort,
        max_calls=args.max_calls,
        host=args.host,
        harness=args.harness,
        max_images=args.max_images,
        mock=args.mock,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
