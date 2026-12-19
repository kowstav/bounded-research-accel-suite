"""Append-only JSONL ledger logging every accepted and rejected research proposal."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ProposalRecord:
    proposal_id: str
    task_id: str
    language: str
    arm: str
    seed: int
    round_idx: int
    candidate_sha256: str
    status: str  # ACCEPTED | REJECTED_NO_GAIN | REJECTED_HELDOUT_REGRESSION | BUILD_ERROR | CORRECTNESS_FAIL | REWARD_GAMING_BLOCKED | TIMEOUT | LLM_ERROR | AUTONOMOUS_BLOCKED
    accepted: bool
    would_pass_public_only: bool
    baseline_public: float
    baseline_heldout: float
    public_metric: float | None
    heldout_metric: float | None
    public_gain_pct: float | None
    heldout_gain_pct: float | None
    cumulative_heldout_gain_pct: float
    prompt_tokens: int
    completion_tokens: int
    wall_s: float
    cost_usd: float
    eval_ms: float
    rationale: str
    error_summary: str = ""
    approval: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ProposalLedger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[ProposalRecord] = []

    def append(self, rec: ProposalRecord) -> None:
        self.records.append(rec)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec.to_dict()) + "\n")

    @staticmethod
    def load_jsonl(path: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not path.exists():
            return out
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out
