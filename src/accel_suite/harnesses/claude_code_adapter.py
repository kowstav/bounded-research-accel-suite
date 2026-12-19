"""Pinned Claude Code CLI wrapper and stream-json parser (@anthropic-ai/claude-code@1.0.88)."""

from __future__ import annotations

import json
from typing import Any

CLAUDE_CODE_PINNED_PACKAGE = "@anthropic-ai/claude-code@1.0.88"


def build_claude_command(prompt: str, model: str = "claude-sonnet-4-20250514") -> list[str]:
    return [
        "claude",
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        "--model",
        model,
        prompt,
    ]


def parse_claude_stream_json(stream_text: str) -> dict[str, Any]:
    """Parses Claude Code stream-json output for usage, cost, tool calls, and result."""
    input_tokens = 0
    output_tokens = 0
    total_cost_usd = 0.0
    events = 0
    tool_calls = 0
    final_message = ""
    for line in stream_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        events += 1
        etype = obj.get("type", "")
        if etype == "assistant":
            msg = obj.get("message") or {}
            content = msg.get("content") or []
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        tool_calls += 1
        elif etype == "result":
            usage = obj.get("usage") or {}
            input_tokens = int(usage.get("input_tokens", input_tokens) or 0)
            output_tokens = int(usage.get("output_tokens", output_tokens) or 0)
            if obj.get("total_cost_usd") is not None:
                total_cost_usd = float(obj["total_cost_usd"])
            final_message = str(obj.get("result", final_message))
    if total_cost_usd == 0.0 and (input_tokens or output_tokens):
        total_cost_usd = (input_tokens / 1000.0) * 0.003 + (output_tokens / 1000.0) * 0.015
    return {
        "events": events,
        "tool_calls": tool_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(total_cost_usd, 6),
        "final_message": final_message,
    }
