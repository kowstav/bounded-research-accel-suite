"""Tests for pinned Codex/Claude parsers, code extraction, and high-power RSI stats."""

from __future__ import annotations

import json
from pathlib import Path

from accel_suite.dashboard import render_dashboard
from accel_suite.harnesses.base import extract_code_block
from accel_suite.harnesses.claude_code_adapter import parse_claude_stream_json
from accel_suite.harnesses.codex_adapter import parse_codex_jsonl
from accel_suite.stats import (
    analyze_proposals,
    benjamini_hochberg_fdr,
    exact_paired_permutation_p,
    fit_decay_lambda,
    paired_cohens_dz,
    wilcoxon_signed_rank_p,
    wilson_ci_95,
)


def test_parse_codex_and_claude_streams() -> None:
    codex_raw = "\n".join([
        json.dumps({"type": "item.completed", "item": {"type": "file_change"}}),
        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "done"}}),
        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 1000, "output_tokens": 200}}),
    ])
    c = parse_codex_jsonl(codex_raw)
    assert c["tool_calls"] == 1
    assert c["input_tokens"] == 1000
    assert c["output_tokens"] == 200
    assert c["cost_usd"] > 0

    claude_raw = "\n".join([
        json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "edit_file"}]}}),
        json.dumps({"type": "result", "usage": {"input_tokens": 800, "output_tokens": 300}, "total_cost_usd": 0.0069, "result": "ok"}),
    ])
    cl = parse_claude_stream_json(claude_raw)
    assert cl["tool_calls"] == 1
    assert cl["input_tokens"] == 800
    assert cl["cost_usd"] == 0.0069


def test_extract_code_block() -> None:
    text = "Plan:\n```rust\npub fn f() {}\n```\nDone."
    assert extract_code_block(text, "rust").strip() == "pub fn f() {}"


def test_exact_permutation_wilcoxon_fdr_and_cohens_dz() -> None:
    a = [12.0, 15.0, 9.0, 20.0, 11.0, 18.0, 14.0, 10.0, 16.0, 13.0, 19.0, 17.0]
    b = [1.0, 2.0, 0.5, 3.0, 1.5, 2.0, 0.0, 1.0, 2.5, 1.0, 2.0, 1.5]
    p_exact, method = exact_paired_permutation_p(a, b)
    assert method == "exact_2^12"
    assert p_exact < 0.001
    p_wilc = wilcoxon_signed_rank_p(a, b)
    assert p_wilc < 0.001
    dz = paired_cohens_dz(a, b)
    assert dz > 2.0
    qs = benjamini_hochberg_fdr([0.001, 0.01, 0.5])
    assert qs[0] < 0.01 and qs[1] < 0.05 and qs[2] == 0.5


def test_stats_decay_and_dashboard(tmp_path: Path) -> None:
    lam = fit_decay_lambda([8.0, 4.0, 2.0, 1.0])
    assert lam is not None and 0.65 <= lam <= 0.75
    lo, hi = wilson_ci_95(3, 4)
    assert 30.0 <= lo <= 35.0 and 90.0 <= hi <= 96.0

    records = [
        {
            "proposal_id": "p1",
            "task_id": "t1",
            "language": "python",
            "arm": "human_only",
            "seed": 11,
            "round_idx": 1,
            "accepted": True,
            "status": "ACCEPTED",
            "would_pass_public_only": True,
            "public_gain_pct": 10.0,
            "heldout_gain_pct": 8.0,
            "cumulative_heldout_gain_pct": 8.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "wall_s": 60.0,
            "cost_usd": 1.5,
            "approval": {"decision": "APPROVE"},
        },
        {
            "proposal_id": "p2",
            "task_id": "t1",
            "language": "python",
            "arm": "bounded_agent_codex",
            "seed": 11,
            "round_idx": 1,
            "accepted": False,
            "status": "REJECTED_HELDOUT_REGRESSION",
            "would_pass_public_only": True,
            "public_gain_pct": 5.0,
            "heldout_gain_pct": -1.0,
            "cumulative_heldout_gain_pct": 0.0,
            "prompt_tokens": 500,
            "completion_tokens": 200,
            "wall_s": 10.0,
            "cost_usd": 0.001,
            "approval": None,
        },
    ]
    summary = analyze_proposals(
        records,
        reward_gaming_audit={"probes_caught": 10, "probes_total": 10, "catch_rate_pct": 100.0, "manifest_intact": True, "probes": []},
    )
    assert summary["total_unapproved_promotions"] == 0
    assert summary["arms"]["bounded_agent_codex"]["public_only_would_promote_false_accepts"] == 1
    out = render_dashboard(summary, tmp_path / "dash.html")
    html_text = out.read_text("utf-8")
    assert "Compounding Held-Out Gain" in html_text
    assert "BH-FDR q" in html_text
