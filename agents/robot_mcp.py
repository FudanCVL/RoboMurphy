"""Zero-dependency stdio MCP server exposing RoboMurphy's 6 continuous-control tools.

Communicates with any MCP-compatible agent client (e.g., Claude Code, custom MCP hosts)
over newline-delimited JSON-RPC 2.0 on stdin/stdout, forwards calls to a local or
network-reachable ``robomurphy.serve`` HTTP endpoint (or ``--mock`` for offline smoke
tests), saves ``obs-XXX/{state.json,cameras.jpg}``, appends to ``transcript.jsonl``,
and persists ``tools-summary.json`` across resumed sessions.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import sys
import time

from robomurphy.client import RobotClient, ToolTransportError
from robomurphy.interface import TOOLS

MCP_PROTOCOL_VERSION = "2024-11-05"


class _MockRobot:
    """Tiny offline robot stub used only when --mock is passed for smoke tests."""

    def __init__(self) -> None:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (40, 170, 70)).save(buf, format="JPEG")
        self._img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        self._calls = 0

    def call(self, tool: str, arguments: dict) -> dict:
        self._calls += 1
        if tool == "finish":
            return {
                "finished": True,
                "solved": True,
                "mps": 1.0,
                "control_error": None,
                "mock": True,
            }
        return {
            "step": self._calls,
            "tool": tool,
            "left_eef_pos_m": [-0.20, 0.30, 0.95],
            "right_eef_pos_m": [0.20, 0.30, 0.95],
            "left_gripper_width_m": 0.08,
            "right_gripper_width_m": 0.08,
            "control_error": None,
            "image": self._img_b64,
        }

    def close(self) -> None:
        pass


class RobotMCPSession:
    """Tracks tool calls, observations, budget enforcement, and transcript persistence."""

    def __init__(self, robot, output: Path, max_calls: int, task_id: str = "") -> None:
        self.robot = robot
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.max_calls = int(max_calls)
        self.task_id = task_id
        self.summary_path = self.output / "tools-summary.json"
        self.transcript_path = self.output / "transcript.jsonl"

        state = json.loads(self.summary_path.read_text(encoding="utf-8")) if self.summary_path.exists() else {}
        self.tool_calls = int(state.get("tool_calls", 0))
        self.tool_time_s = float(state.get("tool_time_s", 0.0))
        self.finished = bool(state.get("finished", False))
        self.solved = bool(state.get("solved", False))
        self.mps = float(state.get("mps", 0.0))
        self.termination_reason = state.get("termination_reason")

    def _append_trace(self, obj: dict) -> None:
        with self.transcript_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def save_summary(self) -> dict:
        data = {
            "tool_calls": self.tool_calls,
            "max_calls": self.max_calls,
            "tool_time_s": round(self.tool_time_s, 3),
            "finished": self.finished,
            "solved": self.solved,
            "mps": self.mps,
            "termination_reason": self.termination_reason,
        }
        self.summary_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return data

    def auto_finish(self, reason: str) -> None:
        if self.finished:
            return
        t0 = time.monotonic()
        res = self.robot.call("finish", {})
        self.tool_time_s += time.monotonic() - t0
        self.tool_calls += 1
        self.finished = True
        self.solved = bool(res.get("solved", False))
        self.mps = float(res.get("mps", 0.0))
        self.termination_reason = reason
        self._append_trace(
            {
                "event": "finish",
                "reason": reason,
                "solved": self.solved,
                "mps": self.mps,
            }
        )
        self.save_summary()

    def handle_tool_call(self, name: str, arguments: dict) -> tuple[list[dict], bool]:
        if self.finished:
            return (
                [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "finished": True,
                                "message": "Episode already finished. Do not call more tools; conclude your response.",
                            }
                        ),
                    }
                ],
                False,
            )

        t0 = time.monotonic()
        try:
            resp = self.robot.call(name, arguments or {})
        except ToolTransportError as exc:
            self._append_trace(
                {
                    "event": "tool_transport_error",
                    "tool": name,
                    "arguments": arguments or {},
                    "error": str(exc),
                }
            )
            return ([{"type": "text", "text": f"Tool transport error: {exc}"}], True)

        self.tool_time_s += time.monotonic() - t0
        self.tool_calls += 1
        if name == "finish":
            self.finished = True
            self.solved = bool(resp.pop("solved", False))
            self.mps = float(resp.pop("mps", 0.0))
            self.termination_reason = "model_finish"

        img_b64 = resp.pop("image", None)
        obs_dir = self.output / f"obs-{self.tool_calls:03d}"
        obs_dir.mkdir(exist_ok=True)
        (obs_dir / "state.json").write_text(json.dumps(resp, indent=2, ensure_ascii=False), encoding="utf-8")

        content: list[dict] = [{"type": "text", "text": json.dumps(resp, ensure_ascii=False)}]
        if img_b64 is not None:
            (obs_dir / "cameras.jpg").write_bytes(base64.b64decode(img_b64))
            content.append(
                {
                    "type": "text",
                    "text": "3-camera layout: top large=main_front, bottom-left=left_wrist, bottom-right=right_wrist",
                }
            )
            content.append(
                {
                    "type": "image",
                    "data": img_b64,
                    "mimeType": "image/jpeg",
                }
            )

        self._append_trace(
            {
                "call": self.tool_calls,
                "tool": name,
                "arguments": arguments or {},
                "control_error": resp.get("control_error"),
            }
        )
        prefix = f"[{self.task_id}] " if self.task_id else ""
        print(
            f"{prefix}call #{self.tool_calls:02d}/{self.max_calls} tool={name} err={resp.get('control_error')}",
            file=sys.stderr,
            flush=True,
        )

        if not self.finished and self.tool_calls >= self.max_calls - 1:
            self.auto_finish("tool_budget")
            content.append(
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "finished": True,
                            "message": "Tool budget exhausted; episode automatically finished. Stop calling tools.",
                        }
                    ),
                }
            )
        else:
            self.save_summary()

        return content, False


def _mcp_tools() -> list[dict]:
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "inputSchema": t["inputSchema"],
        }
        for t in TOOLS
    ]


def _write_jsonrpc(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def serve_stdio(session: RobotMCPSession) -> None:
    tools = _mcp_tools()
    tool_names = {t["name"] for t in tools}

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        method = req.get("method")
        rid = req.get("id")
        params = req.get("params") or {}

        # Notifications have no id and require no response
        if rid is None:
            continue

        if method == "initialize":
            client_proto = params.get("protocolVersion") or MCP_PROTOCOL_VERSION
            _write_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "protocolVersion": client_proto,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "robomurphy-robot", "version": "1.0.0"},
                    },
                }
            )
        elif method == "ping":
            _write_jsonrpc({"jsonrpc": "2.0", "id": rid, "result": {}})
        elif method == "tools/list":
            _write_jsonrpc({"jsonrpc": "2.0", "id": rid, "result": {"tools": tools}})
        elif method == "tools/call":
            name = params.get("name", "")
            arguments = params.get("arguments") or {}
            if name not in tool_names:
                _write_jsonrpc(
                    {
                        "jsonrpc": "2.0",
                        "id": rid,
                        "error": {"code": -32602, "message": f"Unknown tool: {name}"},
                    }
                )
                continue
            content, is_error = session.handle_tool_call(name, arguments)
            _write_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {"content": content, "isError": is_error},
                }
            )
        else:
            _write_jsonrpc(
                {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="robomurphy.serve host")
    parser.add_argument("--port", type=int, default=8510, help="robomurphy.serve port")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-calls", type=int, default=80)
    parser.add_argument("--task-id", default="")
    parser.add_argument("--mock", action="store_true", help="Use offline mock robot (smoke testing only)")
    args = parser.parse_args()

    robot = _MockRobot() if args.mock else RobotClient(host=args.host, port=args.port)
    session = RobotMCPSession(robot, args.output, args.max_calls, task_id=args.task_id)
    try:
        serve_stdio(session)
    finally:
        robot.close()


if __name__ == "__main__":
    main()
