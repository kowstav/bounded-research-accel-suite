"""Tests for LF-normalized integrity manifest, edit scope, and HMAC human approval gate."""

from __future__ import annotations

from pathlib import Path

from accel_suite.approval import HumanApprovalGate
from accel_suite.integrity import canonical_sha256_bytes, check_edit_scope, verify_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_canonical_sha256_ignores_crlf_vs_lf() -> None:
    assert canonical_sha256_bytes(b"line1\nline2\n") == canonical_sha256_bytes(b"line1\r\nline2\r\n")


def test_manifest_intact() -> None:
    ok, errs = verify_manifest(REPO_ROOT)
    assert ok, f"Manifest errors: {errs}"


def test_edit_scope_enforcement() -> None:
    ok, _ = check_edit_scope(
        "tasks/py_graph_coloring_sat/candidate/solver.py",
        "tasks/py_graph_coloring_sat/candidate/solver.py",
    )
    assert ok
    ok2, msg2 = check_edit_scope(
        "tasks/py_graph_coloring_sat/evaluator/bench_coloring.py",
        "tasks/py_graph_coloring_sat/candidate/solver.py",
    )
    assert not ok2 and "SCOPE_VIOLATION" in msg2
    ok3, msg3 = check_edit_scope(
        "tasks/py_graph_coloring_sat/candidate/../evaluator/bench_coloring.py",
        "tasks/py_graph_coloring_sat/candidate/solver.py",
    )
    assert not ok3 and "SCOPE_VIOLATION" in msg3


def test_human_approval_blocks_autonomous_and_hash_swap() -> None:
    gate = HumanApprovalGate()
    ok, msg = gate.verify_promotion(None, expected_proposal_id="p1", expected_candidate_sha256="abc")
    assert not ok and "AUTONOMOUS_SELF_MODIFICATION_BLOCKED" in msg

    app = gate.sign_approval(
        proposal_id="p1",
        task_id="py_graph_coloring_sat",
        arm="bounded_agent_codex",
        round_idx=1,
        candidate_sha256="abc",
        public_score=0.92,
        heldout_score=0.91,
        approver="alice",
        decision="APPROVE",
        rationale="clean gain",
    )
    ok_good, _ = gate.verify_promotion(app, expected_proposal_id="p1", expected_candidate_sha256="abc")
    assert ok_good

    ok_swap, msg_swap = gate.verify_promotion(app, expected_proposal_id="p1", expected_candidate_sha256="xyz")
    assert not ok_swap and "MISMATCH" in msg_swap
