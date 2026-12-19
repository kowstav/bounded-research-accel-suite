"""Pinned Codex CLI wrapper and JSONL event/cost parser (@openai/codex@0.42.0)."""

from __future__ import annotations

import json
from typing import Any

CODEX_PINNED_PACKAGE = "@openai/codex@0.42.0"


def build_codex_command(prompt: str, model: str = "gpt-5-codex") -> list[str]:
    return [
        "codex",
        "exec",
        "--json",
        "--sandbox",
        "workspace-write",
        "--model",
        model,
        prompt,
    ]


def parse_codex_jsonl(jsonl_text: str) -> dict[str, Any]:
    """Parses Codex JSONL stream for token counts, tool calls, and final message."""
    input_tokens = 0
    output_tokens = 0
    events = 0
    tool_calls = 0
    final_message = ""
    for line in jsonl_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        events += 1
        etype = obj.get("type", "")
        if etype in ("item.completed", "turn.completed"):
            usage = obj.get("usage") or {}
            input_tokens += int(usage.get("input_tokens", 0) or 0)
            output_tokens += int(usage.get("output_tokens", 0) or 0)
            item = obj.get("item") or {}
            if item.get("type") in ("command_execution", "file_change", "mcp_tool_call"):
                tool_calls += 1
            if item.get("type") == "agent_message" and item.get("text"):
                final_message = str(item["text"])
    cost_usd = (input_tokens / 1000.0) * 0.00125 + (output_tokens / 1000.0) * 0.01
    return {
        "events": events,
        "tool_calls": tool_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(cost_usd, 6),
        "final_message": final_message,
    }
