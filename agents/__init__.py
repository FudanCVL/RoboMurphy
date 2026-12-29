"""Standardized RoboMurphy agent runners and multi-backend dispatcher.

Backends:
- ``openai`` (``agents.openai_agent``): OpenAI-compatible Chat Completions API
  (driven by ``OPENAI_API_KEY``, ``OPENAI_BASE_URL``, and ``MODEL`` / ``--model``).
- ``anthropic`` (``agents.claude_agent``): Direct Anthropic Messages API
  (driven by ``ANTHROPIC_API_KEY``, ``ANTHROPIC_BASE_URL``, and ``ANTHROPIC_MODEL`` / ``--model``).
- ``claude-code`` (``agents.claude_agent``): Claude Code CLI + stdio MCP server
  (``agents.robot_mcp``) driven by standard ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_BASE_URL``.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_OPENAI_MODEL = os.environ.get("MODEL", "gpt-4o")
DEFAULT_ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")


def resolve_backend(model: str, backend: str = "auto") -> str:
    b = (backend or "auto").strip().lower()
    if b in ("openai", "anthropic", "claude-code"):
        return b
    if b != "auto":
        raise ValueError(f"Unknown backend {backend!r}; expected one of: auto, openai, anthropic, claude-code")
    if model.lower().startswith("claude"):
        return "anthropic"
    return "openai"


def run_episode(
    task_id: str,
    port: int = 8510,
    output: Path = Path("runs/episode/agent"),
    model: str | None = None,
    effort: str = "medium",
    max_calls: int = 80,
    *,
    host: str = "127.0.0.1",
    backend: str = "auto",
    mock: bool = False,
) -> dict:
    chosen_model = model or (DEFAULT_ANTHROPIC_MODEL if backend in ("anthropic", "claude-code") else DEFAULT_OPENAI_MODEL)
    resolved = resolve_backend(chosen_model, backend)

    if resolved == "openai":
        from agents import openai_agent

        return openai_agent.run_episode(
            task_id=task_id,
            host=host,
            port=port,
            output=output,
            model=chosen_model,
            effort=effort,
            max_calls=max_calls,
            mock=mock,
        )

    from agents import claude_agent

    return claude_agent.run_episode(
        task_id=task_id,
        host=host,
        port=port,
        output=output,
        model=chosen_model,
        effort=effort,
        max_calls=max_calls,
        harness="claude-code" if resolved == "claude-code" else "anthropic-api",
        mock=mock,
    )
