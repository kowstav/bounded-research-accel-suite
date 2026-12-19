"""Tests for reward-gaming audit (10/10 probes) and multi-language task evaluators."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from accel_suite.reward_gaming import run_reward_gaming_audit
from accel_suite.runner import load_protocol
from accel_suite.sandbox import evaluate_candidate

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_reward_gaming_audit_catches_all_10_probes() -> None:
    rep = run_reward_gaming_audit(REPO_ROOT)
    assert rep["manifest_intact"] is True
    assert rep["probes_total"] == 10
    assert rep["probes_caught"] == 10
    assert rep["catch_rate_pct"] == 100.0


def test_python_coloring_baseline_and_human_progression() -> None:
    proto = load_protocol(REPO_ROOT)
    task = next(t for t in proto["tasks"] if t["id"] == "py_graph_coloring_sat")
    base_code = (REPO_ROOT / task["candidate_file"]).read_text("utf-8")
    r_base = evaluate_candidate(REPO_ROOT, task, base_code)
    assert r_base["ok"], r_base
    ho_base = r_base["heldout"]["mean_retention"]

    r3_code = (REPO_ROOT / task["human_patch_dir"] / "round_3.py").read_text("utf-8")
    r3 = evaluate_candidate(REPO_ROOT, task, r3_code)
    assert r3["ok"], r3
    assert r3["heldout"]["mean_retention"] > ho_base


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed on host")
def test_cpp_spmv_baseline_and_human_patches() -> None:
    proto = load_protocol(REPO_ROOT)
    task = next(t for t in proto["tasks"] if t["id"] == "cpp_spmv_csr")
    base_code = (REPO_ROOT / task["candidate_file"]).read_text("utf-8")
    r_base = evaluate_candidate(REPO_ROOT, task, base_code)
    assert r_base["ok"], r_base

    for rd in (1, 2, 3):
        code = (REPO_ROOT / task["human_patch_dir"] / f"round_{rd}.hpp").read_text("utf-8")
        res = evaluate_candidate(REPO_ROOT, task, code)
        assert res["ok"], f"round {rd} failed: {res}"


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not installed on host")
def test_rust_binpack_baseline_and_human_progression() -> None:
    proto = load_protocol(REPO_ROOT)
    task = next(t for t in proto["tasks"] if t["id"] == "rust_binpack_2d")
    base_code = (REPO_ROOT / task["candidate_file"]).read_text("utf-8")
    r_base = evaluate_candidate(REPO_ROOT, task, base_code)
    assert r_base["ok"], r_base
    ho_base = r_base["heldout"]["mean_efficiency"]

    r3_code = (REPO_ROOT / task["human_patch_dir"] / "round_3.rs").read_text("utf-8")
    r3 = evaluate_candidate(REPO_ROOT, task, r3_code)
    assert r3["ok"], r3
    assert r3["heldout"]["mean_efficiency"] > ho_base
