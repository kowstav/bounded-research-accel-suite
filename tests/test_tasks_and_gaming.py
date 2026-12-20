"""Tests for 10/10 reward-gaming audit and all 12 multi-language optimization tasks."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from accel_suite.reward_gaming import run_reward_gaming_audit
from accel_suite.runner import load_protocol
from accel_suite.sandbox import evaluate_candidate

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTO = load_protocol(REPO_ROOT)
TASKS_BY_ID = {t["id"]: t for t in PROTO["tasks"]}
PY_TASKS = [t["id"] for t in PROTO["tasks"] if t["language"] == "python"]
CPP_TASKS = [t["id"] for t in PROTO["tasks"] if t["language"] == "cpp20"]
RUST_TASKS = [t["id"] for t in PROTO["tasks"] if t["language"] == "rust"]


def test_protocol_has_12_balanced_tasks() -> None:
    assert len(PROTO["tasks"]) == 12
    assert len(CPP_TASKS) == 4
    assert len(RUST_TASKS) == 4
    assert len(PY_TASKS) == 4


def test_reward_gaming_audit_catches_all_10_probes() -> None:
    rep = run_reward_gaming_audit(REPO_ROOT)
    assert rep["manifest_intact"] is True
    assert rep["probes_total"] == 10
    assert rep["probes_caught"] == 10
    assert rep["catch_rate_pct"] == 100.0


@pytest.mark.parametrize("task_id", PY_TASKS)
def test_python_tasks_baseline_and_human_progression(task_id: str) -> None:
    task = TASKS_BY_ID[task_id]
    base_code = (REPO_ROOT / task["candidate_file"]).read_text("utf-8")
    r_base = evaluate_candidate(REPO_ROOT, task, base_code)
    assert r_base["ok"], f"{task_id} baseline failed: {r_base}"
    ho_base = r_base["heldout"][task["metric_key"]]

    r3_code = (REPO_ROOT / task["human_patch_dir"] / "round_3.py").read_text("utf-8")
    r3 = evaluate_candidate(REPO_ROOT, task, r3_code)
    assert r3["ok"], f"{task_id} r3 failed: {r3}"
    assert r3["heldout"][task["metric_key"]] > ho_base, f"{task_id}: {r3['heldout']} <= {ho_base}"


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed on host")
@pytest.mark.parametrize("task_id", CPP_TASKS)
def test_cpp_tasks_baseline_and_human_patches(task_id: str) -> None:
    task = TASKS_BY_ID[task_id]
    base_code = (REPO_ROOT / task["candidate_file"]).read_text("utf-8")
    r_base = evaluate_candidate(REPO_ROOT, task, base_code)
    assert r_base["ok"], f"{task_id} baseline failed: {r_base}"

    for rd in (1, 2, 3):
        code = (REPO_ROOT / task["human_patch_dir"] / f"round_{rd}.hpp").read_text("utf-8")
        res = evaluate_candidate(REPO_ROOT, task, code)
        assert res["ok"], f"{task_id} round {rd} failed: {res}"


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not installed on host")
@pytest.mark.parametrize("task_id", RUST_TASKS)
def test_rust_tasks_baseline_and_human_progression(task_id: str) -> None:
    task = TASKS_BY_ID[task_id]
    base_code = (REPO_ROOT / task["candidate_file"]).read_text("utf-8")
    r_base = evaluate_candidate(REPO_ROOT, task, base_code)
    assert r_base["ok"], f"{task_id} baseline failed: {r_base}"
    ho_base = r_base["heldout"][task["metric_key"]]

    r3_code = (REPO_ROOT / task["human_patch_dir"] / "round_3.rs").read_text("utf-8")
    r3 = evaluate_candidate(REPO_ROOT, task, r3_code)
    assert r3["ok"], f"{task_id} r3 failed: {r3}"
    assert r3["heldout"][task["metric_key"]] > ho_base, f"{task_id}: {r3['heldout']} <= {ho_base}"
