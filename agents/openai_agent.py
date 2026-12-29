"""Standard OpenAI-compatible multimodal tool-calling agent for RoboMurphy.

Works with official OpenAI endpoints as well as any OpenAI-compatible provider
(vLLM, OpenRouter, Ollama, DeepSeek, Qwen, Gemini OpenAI-compat, etc.) using:
  - ``OPENAI_API_KEY`` (required)
  - ``OPENAI_BASE_URL`` (optional, default: ``https://api.openai.com/v1``)
  - ``MODEL`` or ``--model`` (default: ``gpt-4o``)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from agents.robot_mcp import _MockRobot
from robomurphy.client import RobotClient, ToolTransportError
from robomurphy.interface import TOOLS, build_task_prompt
from robomurphy.specs import get_spec

SYSTEM_PROMPT = (
    "You are an autonomous Dual Franka Panda tabletop robot agent. "
    "Solve physical manipulation tasks through visual feedback and dynamic replanning. "
    "Use only the provided continuous-control robot tools. Observe after every action, "
    "detect physical anomalies, diagnose their causes, and adapt your strategy."
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"


def _openai_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["inputSchema"],
            },
        }
        for t in TOOLS
    ]


def _prune_old_images(messages: list[dict], keep_last: int) -> None:
    """Replace older base64 image payloads with lightweight text placeholders to bound context size."""
    img_msg_indices = []
    for idx, msg in enumerate(messages):
        content = msg.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url" for part in content
        ):
            img_msg_indices.append(idx)
    if len(img_msg_indices) <= keep_last:
        return
    for idx in img_msg_indices[:-keep_last]:
        messages[idx] = {
            "role": messages[idx]["role"],
            "content": "[Earlier 3-camera observation omitted from context to stay within token budget.]",
        }


def _chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    tools: list[dict],
    effort: str | None = None,
    retries: int = 6,
) -> dict:
    url = f"{base_url.rstrip('/')}/chat/completions"
    body: dict = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
    }
    if effort and effort in ("low", "medium", "high"):
        body["reasoning_effort"] = effort

    last_err: Exception | None = None
    for attempt in range(retries):
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_text = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
            # Some OpenAI-compatible servers reject optional reasoning_effort; retry once without it
            if exc.code == 400 and "reasoning_effort" in body and "reasoning_effort" in err_text:
                body.pop("reasoning_effort", None)
                continue
            last_err = RuntimeError(f"OpenAI API HTTP {exc.code}: {err_text[:500]}")
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            raise last_err from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            raise RuntimeError(f"OpenAI API request failed: {exc}") from exc
    assert last_err is not None
    raise last_err


def run_episode(
    task_id: str,
    port: int = 8510,
    output: Path = Path("runs/episode/agent"),
    model: str | None = None,
    effort: str = "medium",
    max_calls: int = 80,
    *,
    host: str = "127.0.0.1",
    max_images: int = 6,
    mock: bool = False,
) -> dict:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is required for agents.openai_agent.")
    base_url = os.environ.get("OPENAI_BASE_URL", DEFAULT_BASE_URL).strip() or DEFAULT_BASE_URL
    model_name = (model or os.environ.get("MODEL", "gpt-4o")).strip()

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    spec = get_spec(task_id)
    prompt = build_task_prompt(spec.instruction, max_calls)
    tools = _openai_tools()

    robot = _MockRobot() if mock else RobotClient(host=host, port=port)
    started_at = time.time()
    t0 = time.monotonic()
    tool_calls = 0
    tool_time_s = 0.0
    finished = False
    solved = False
    mps = 0.0
    term_reason = None
    total_prompt_tokens = 0
    total_completion_tokens = 0
    api_failed = False

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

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

            max_turns = max_calls + 15
            for _turn in range(max_turns):
                if finished:
                    break
                _prune_old_images(messages, keep_last=max_images)
                try:
                    data = _chat_completion(base_url, api_key, model_name, messages, tools, effort=effort)
                except Exception as exc:
                    api_failed = True
                    trace.write(json.dumps({"event": "error", "error": str(exc)}, ensure_ascii=False) + "\n")
                    trace.flush()
                    break

                usage = data.get("usage") or {}
                total_prompt_tokens += int(usage.get("prompt_tokens", 0))
                total_completion_tokens += int(usage.get("completion_tokens", 0))

                choices = data.get("choices") or []
                if not choices:
                    api_failed = True
                    break
                msg = choices[0].get("message") or {}
                messages.append(msg)

                reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                if reasoning:
                    trace.write(json.dumps({"type": "reasoning", "content": str(reasoning)}, ensure_ascii=False) + "\n")
                text_content = msg.get("content")
                if isinstance(text_content, str) and text_content.strip():
                    trace.write(json.dumps({"type": "agentMessage", "text": text_content}, ensure_ascii=False) + "\n")
                trace.flush()

                tcalls = msg.get("tool_calls") or []
                if not tcalls:
                    break

                pending_images: list[tuple[int, str]] = []
                for tc in tcalls:
                    tc_id = tc.get("id", f"call_{tool_calls}")
                    fn = tc.get("function") or {}
                    name = fn.get("name", "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        arguments = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        arguments = {}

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
                    if img_b64 is not None:
                        (obs_dir / "cameras.jpg").write_bytes(base64.b64decode(img_b64))
                        pending_images.append((tool_calls, img_b64))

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

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": json.dumps(resp, ensure_ascii=False),
                        }
                    )

                    if not finished and tool_calls >= max_calls - 1:
                        auto_finish("tool_budget")

                if pending_images and not finished:
                    # Attach the latest observation image from this turn as a multimodal user turn
                    latest_call, latest_img = pending_images[-1]
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        f"Observation after call #{latest_call} "
                                        "(3-camera layout: top large=main_front, bottom-left=left_wrist, bottom-right=right_wrist):"
                                    ),
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{latest_img}"},
                                },
                            ],
                        }
                    )

            if not finished:
                auto_finish("api_error" if api_failed else "model_turn_end")
    finally:
        robot.close()

    summary = {
        "task_id": task_id,
        "model": model_name,
        "harness": "openai-compat",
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
                "inputTokens": total_prompt_tokens,
                "outputTokens": total_completion_tokens,
                "totalTokens": total_prompt_tokens + total_completion_tokens,
            }
        },
        "started_at": started_at,
    }
    (output / "agent_metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8510)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=None, help="Model ID (defaults to $MODEL or gpt-4o)")
    parser.add_argument("--effort", choices=("none", "low", "medium", "high"), default="medium")
    parser.add_argument("--max-calls", type=int, default=80)
    parser.add_argument("--max-images", type=int, default=6, help="Max recent observation images kept in context")
    parser.add_argument("--mock", action="store_true", help="Run against offline mock robot for smoke verification")
    args = parser.parse_args()
    effort = None if args.effort == "none" else args.effort
    res = run_episode(
        args.task,
        port=args.port,
        output=args.output,
        model=args.model,
        effort=effort or "",
        max_calls=args.max_calls,
        host=args.host,
        max_images=args.max_images,
        mock=args.mock,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
