"""Shared harness result structures and code-extraction helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ProposalResult:
    arm: str
    code: str
    rationale: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_s: float = 0.0
    cost_usd: float = 0.0
    raw_events: int = 0
    error: str | None = None
    metadata: dict = field(default_factory=dict)


def extract_code_block(text: str, language: str) -> str:
    """Extracts the largest fenced code block matching the target language (or any fence)."""
    lang_aliases = {
        "cpp20": r"(?:cpp|c\+\+|hpp|cc|h)?",
        "rust": r"(?:rust|rs)?",
        "python": r"(?:python|py)?",
    }
    pat = rf"```{lang_aliases.get(language, r'[a-zA-Z0-9_+-]*')}\s*\n(.*?)```"
    matches = re.findall(pat, text, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return max(matches, key=len).strip() + "\n"
    any_matches = re.findall(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", text, flags=re.DOTALL)
    if any_matches:
        return max(any_matches, key=len).strip() + "\n"
    return text.strip() + "\n"
