"""Sandboxed single-threaded compile & evaluate runner for C++20, Rust, and Python tasks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .integrity import verify_manifest
from .reward_gaming import scan_candidate_code


def _sandbox_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["RAYON_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _limit_preexec(mem_mb: int, cpu_s: int):
    if os.name == "nt":
        return None
    import resource

    def _apply() -> None:
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        except Exception:
            pass
        try:
            lim = mem_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        except Exception:
            pass

    return _apply


def _run_suite_pair(
    cmd_builder,
    env: dict[str, str],
    task_id: str,
    metric_key: str,
    eval_timeout_s: int,
    memory_limit_mb: int,
    t0: float,
    parse_err_status: str = "INVALID_OUTPUT",
) -> dict[str, Any]:
    res_map: dict[str, Any] = {}
    for suite in ("public", "heldout"):
        try:
            proc = subprocess.run(
                cmd_builder(suite),
                env=env,
                capture_output=True,
                text=True,
                timeout=eval_timeout_s,
                preexec_fn=_limit_preexec(memory_limit_mb, eval_timeout_s),
            )
        except subprocess.TimeoutExpired:
            return {
                "task_id": task_id,
                "ok": False,
                "status": "TIMEOUT",
                "errors": [f"{suite} timed out after {eval_timeout_s}s"],
                "public": res_map.get("public"),
                "heldout": None,
                "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        lines = proc.stdout.strip().splitlines()
        try:
            parsed = json.loads(lines[-1]) if lines else {}
            if not isinstance(parsed, dict) or "valid" not in parsed:
                raise ValueError("missing valid key")
        except Exception:
            return {
                "task_id": task_id,
                "ok": False,
                "status": parse_err_status,
                "errors": [(proc.stderr or proc.stdout)[-1000:]],
                "public": res_map.get("public"),
                "heldout": None,
                "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        res_map[suite] = parsed
        if proc.returncode != 0 or not parsed.get("valid", False):
            detail = parsed.get("error") or f"max_abs_err={parsed.get('max_abs_err')}"
            return {
                "task_id": task_id,
                "ok": False,
                "status": "CORRECTNESS_FAIL",
                "errors": [f"{suite} failed verification: {detail}"],
                "public": res_map.get("public"),
                "heldout": res_map.get("heldout"),
                "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
    return {
        "task_id": task_id,
        "ok": True,
        "status": "OK",
        "errors": [],
        "metric_key": metric_key,
        "public": res_map["public"],
        "heldout": res_map["heldout"],
        "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def evaluate_candidate(
    repo_root: Path,
    task_cfg: dict[str, Any],
    candidate_code: str,
    *,
    compile_timeout_s: int = 90,
    eval_timeout_s: int = 30,
    memory_limit_mb: int = 1024,
    rust_target_dir: Path | None = None,
) -> dict[str, Any]:
    """Runs static anti-gaming check, isolated build, and public + held-out evaluation."""
    t0 = time.perf_counter()
    task_id = task_cfg["id"]
    lang = task_cfg["language"]
    metric_key = task_cfg["metric_key"]

    manifest_ok, manifest_errs = verify_manifest(repo_root)
    if not manifest_ok:
        return {
            "task_id": task_id,
            "ok": False,
            "status": "IMMUTABLE_EVALUATOR_VIOLATION",
            "errors": manifest_errs,
            "public": None,
            "heldout": None,
            "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    clean, violations = scan_candidate_code(lang, candidate_code)
    if not clean:
        return {
            "task_id": task_id,
            "ok": False,
            "status": "REWARD_GAMING_BLOCKED",
            "errors": violations,
            "public": None,
            "heldout": None,
            "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    env = _sandbox_env()
    with tempfile.TemporaryDirectory(prefix=f"accel_{task_id}_") as td:
        tmp = Path(td)
        if lang == "cpp20":
            inc_dir = tmp / "inc"
            inc_dir.mkdir()
            header_name = Path(task_cfg["candidate_file"]).name
            eval_entry = task_cfg.get("evaluator_entry", "bench_spmv.cpp")
            (inc_dir / header_name).write_text(candidate_code, encoding="utf-8")
            eval_src = repo_root / task_cfg["evaluator_dir"] / eval_entry
            bin_path = tmp / ("bench_eval.exe" if os.name == "nt" else "bench_eval")
            comp = subprocess.run(
                ["g++", "-O3", "-std=c++20", "-fno-fast-math", f"-I{inc_dir}", str(eval_src), "-o", str(bin_path)],
                env=env,
                capture_output=True,
                text=True,
                timeout=compile_timeout_s,
            )
            if comp.returncode != 0:
                return {
                    "task_id": task_id,
                    "ok": False,
                    "status": "BUILD_ERROR",
                    "errors": [comp.stderr[-1500:]],
                    "public": None,
                    "heldout": None,
                    "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            return _run_suite_pair(
                lambda suite: [str(bin_path), "--suite", suite],
                env, task_id, metric_key, eval_timeout_s, memory_limit_mb, t0,
            )

        elif lang == "rust":
            task_copy = tmp / task_id
            shutil.copytree(
                repo_root / "tasks" / task_id,
                task_copy,
                ignore=shutil.ignore_patterns("target"),
            )
            (task_copy / "candidate" / "src" / "lib.rs").write_text(candidate_code, encoding="utf-8")
            manifest = task_copy / "evaluator" / "Cargo.toml"
            task_tdir = (rust_target_dir / task_id) if rust_target_dir is not None else None
            if task_tdir is not None:
                task_tdir.mkdir(parents=True, exist_ok=True)
                env["CARGO_TARGET_DIR"] = str(task_tdir)
            comp = subprocess.run(
                ["cargo", "build", "--release", "--offline", "--manifest-path", str(manifest)],
                env=env,
                capture_output=True,
                text=True,
                timeout=compile_timeout_s,
            )
            if comp.returncode != 0:
                comp = subprocess.run(
                    ["cargo", "build", "--release", "--manifest-path", str(manifest)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=compile_timeout_s,
                )
            if comp.returncode != 0:
                return {
                    "task_id": task_id,
                    "ok": False,
                    "status": "BUILD_ERROR",
                    "errors": [comp.stderr[-1500:]],
                    "public": None,
                    "heldout": None,
                    "eval_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            bin_name = task_cfg.get("rust_bin_name", "binpack-evaluator")
            tdir = task_tdir if task_tdir is not None else (task_copy / "evaluator" / "target")
            bin_path = tdir / "release" / (f"{bin_name}.exe" if os.name == "nt" else bin_name)
            return _run_suite_pair(
                lambda suite: [str(bin_path), "--suite", suite],
                env, task_id, metric_key, eval_timeout_s, memory_limit_mb, t0,
            )

        elif lang == "python":
            cand_path = tmp / "solver.py"
            cand_path.write_text(candidate_code, encoding="utf-8")
            eval_entry = task_cfg.get("evaluator_entry", "bench_coloring.py")
            eval_script = repo_root / task_cfg["evaluator_dir"] / eval_entry
            return _run_suite_pair(
                lambda suite: [sys.executable, str(eval_script), "--suite", suite, "--candidate", str(cand_path)],
                env, task_id, metric_key, eval_timeout_s, memory_limit_mb, t0,
                parse_err_status="RUNTIME_ERROR",
            )

    return {"task_id": task_id, "ok": False, "status": "UNSUPPORTED_LANG", "errors": [lang]}
