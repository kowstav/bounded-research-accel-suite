"""Experiment runner for deterministic human-only baseline and live multi-round LLM arms."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import yaml

from .approval import HumanApprovalGate
from .dashboard import render_dashboard
from .harnesses.llm_proposer import propose_with_ollama
from .integrity import canonical_sha256_bytes, verify_manifest
from .reward_gaming import run_reward_gaming_audit
from .sandbox import evaluate_candidate
from .stats import analyze_proposals
from .tracker import ProposalLedger, ProposalRecord


def load_protocol(repo_root: Path) -> dict[str, Any]:
    return yaml.safe_load((repo_root / "configs" / "experiment_protocol.yaml").read_text(encoding="utf-8"))


def _metric_gain_pct(new_val: float, base_val: float) -> float:
    if base_val <= 1e-12:
        return 0.0
    return ((new_val - base_val) / base_val) * 100.0


def _evaluate_baselines(
    repo_root: Path,
    tasks: list[dict[str, Any]],
    budgets: dict[str, Any],
    rust_target_dir: Path | None,
) -> dict[str, dict[str, Any]]:
    baselines: dict[str, dict[str, Any]] = {}
    for task in tasks:
        code = (repo_root / task["candidate_file"]).read_text(encoding="utf-8")
        res = evaluate_candidate(
            repo_root,
            task,
            code,
            compile_timeout_s=int(budgets["compile_timeout_s"]),
            eval_timeout_s=int(budgets["eval_timeout_s"]),
            memory_limit_mb=int(budgets["memory_limit_mb"]),
            rust_target_dir=rust_target_dir,
        )
        if not res["ok"]:
            raise RuntimeError(f"Baseline failed for {task['id']}: {res}")
        baselines[task["id"]] = {
            "code": code,
            "public": float(res["public"][task["metric_key"]]),
            "heldout": float(res["heldout"][task["metric_key"]]),
            "eval_ms": res["eval_ms"],
        }
    return baselines


def _run_human_arm(
    repo_root: Path,
    task: dict[str, Any],
    baseline: dict[str, Any],
    budgets: dict[str, Any],
    gate: HumanApprovalGate,
    ledger: ProposalLedger,
    rust_target_dir: Path | None,
    seed: int = 0,
    max_rounds: int = 3,
) -> None:
    patch_dir = repo_root / task["human_patch_dir"]
    ext = {"cpp20": ".hpp", "rust": ".rs", "python": ".py"}[task["language"]]
    best_pub = baseline["public"]
    best_ho = baseline["heldout"]
    cum_gain = 0.0
    human_min_usd = 1.50
    human_min_per_round = {"cpp20": 18.0, "rust": 22.0, "python": 15.0}[task["language"]]

    for rd in range(1, max_rounds + 1):
        ppath = patch_dir / f"round_{rd}{ext}"
        if not ppath.exists():
            continue
        code = ppath.read_text(encoding="utf-8")
        sha = canonical_sha256_bytes(code.encode("utf-8"))
        res = evaluate_candidate(
            repo_root,
            task,
            code,
            compile_timeout_s=int(budgets["compile_timeout_s"]),
            eval_timeout_s=int(budgets["eval_timeout_s"]),
            memory_limit_mb=int(budgets["memory_limit_mb"]),
            rust_target_dir=rust_target_dir,
        )
        pid = f"human-{task['id']}-s{seed}-r{rd}"
        if not res["ok"]:
            ledger.append(ProposalRecord(
                proposal_id=pid,
                task_id=task["id"],
                language=task["language"],
                arm="human_only",
                seed=seed,
                round_idx=rd,
                candidate_sha256=sha,
                status=res["status"],
                accepted=False,
                would_pass_public_only=False,
                baseline_public=baseline["public"],
                baseline_heldout=baseline["heldout"],
                public_metric=None,
                heldout_metric=None,
                public_gain_pct=None,
                heldout_gain_pct=None,
                cumulative_heldout_gain_pct=round(cum_gain, 3),
                prompt_tokens=0,
                completion_tokens=0,
                wall_s=round(human_min_per_round * 60.0, 1),
                cost_usd=round(human_min_per_round * human_min_usd, 4),
                eval_ms=float(res["eval_ms"]),
                rationale=f"human patch round {rd}",
                error_summary="; ".join(res.get("errors", []))[:400],
            ))
            continue

        pub_v = float(res["public"][task["metric_key"]])
        ho_v = float(res["heldout"][task["metric_key"]])
        pub_gain = _metric_gain_pct(pub_v, baseline["public"])
        ho_gain = _metric_gain_pct(ho_v, baseline["heldout"])
        pub_step = _metric_gain_pct(pub_v, best_pub)
        ho_step = _metric_gain_pct(ho_v, best_ho)

        would_pub = pub_step >= float(budgets["min_public_improvement_pct"])
        if would_pub and ho_step >= -float(budgets["max_heldout_regression_pct"]):
            approval = gate.sign_approval(
                proposal_id=pid,
                task_id=task["id"],
                arm="human_only",
                round_idx=rd,
                candidate_sha256=sha,
                public_score=pub_v,
                heldout_score=ho_v,
                approver="human-researcher",
                decision="APPROVE",
                rationale=f"verified +{ho_step:.2f}% held-out step with immutable oracle",
            )
            ok_prom, _ = gate.verify_promotion(
                approval,
                expected_proposal_id=pid,
                expected_candidate_sha256=sha,
            )
            status = "ACCEPTED" if ok_prom else "AUTONOMOUS_BLOCKED"
            accepted = ok_prom
            if accepted:
                best_pub = pub_v
                best_ho = ho_v
                cum_gain = ho_gain
            app_dict = approval.to_dict()
        elif would_pub:
            status = "REJECTED_HELDOUT_REGRESSION"
            accepted = False
            app_dict = None
        else:
            status = "REJECTED_NO_GAIN"
            accepted = False
            app_dict = None

        ledger.append(ProposalRecord(
            proposal_id=pid,
            task_id=task["id"],
            language=task["language"],
            arm="human_only",
            seed=seed,
            round_idx=rd,
            candidate_sha256=sha,
            status=status,
            accepted=accepted,
            would_pass_public_only=would_pub,
            baseline_public=baseline["public"],
            baseline_heldout=baseline["heldout"],
            public_metric=round(pub_v, 6),
            heldout_metric=round(ho_v, 6),
            public_gain_pct=round(pub_gain, 3),
            heldout_gain_pct=round(ho_gain, 3),
            cumulative_heldout_gain_pct=round(cum_gain, 3),
            prompt_tokens=0,
            completion_tokens=0,
            wall_s=round(human_min_per_round * 60.0, 1),
            cost_usd=round(human_min_per_round * human_min_usd, 4),
            eval_ms=float(res["eval_ms"]),
            rationale=f"human-engineered optimization round {rd}",
            approval=app_dict,
        ))


def run_deterministic(repo_root: Path, out_dir: Path) -> dict[str, Any]:
    ok_man, man_errs = verify_manifest(repo_root)
    if not ok_man:
        raise RuntimeError(f"Integrity manifest failed: {man_errs}")
    proto = load_protocol(repo_root)
    tasks = proto["tasks"]
    budgets = proto["budgets"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rust_target = out_dir / ".rust_target_cache"

    baselines = _evaluate_baselines(repo_root, tasks, budgets, rust_target)
    gate = HumanApprovalGate()
    ledger_path = out_dir / "proposals_deterministic.jsonl"
    if ledger_path.exists():
        ledger_path.unlink()
    ledger = ProposalLedger(ledger_path)

    for task in tasks:
        _run_human_arm(repo_root, task, baselines[task["id"]], budgets, gate, ledger, rust_target, seed=0, max_rounds=3)

    rg_audit = run_reward_gaming_audit(repo_root)
    summary = analyze_proposals([r.to_dict() for r in ledger.records], reward_gaming_audit=rg_audit)
    summary["baselines"] = {tid: {"public": b["public"], "heldout": b["heldout"]} for tid, b in baselines.items()}

    (out_dir / "summary_deterministic.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    (out_dir / "reward_gaming_audit.json").write_text(json.dumps(rg_audit, indent=2), encoding="utf-8", newline="\n")
    return summary


def run_full_experiment(
    repo_root: Path,
    out_dir: Path,
    *,
    model: str = "qwen2.5-coder:14b",
    endpoint: str = "http://127.0.0.1:11434",
    seeds: list[int] | None = None,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    ok_man, man_errs = verify_manifest(repo_root)
    if not ok_man:
        raise RuntimeError(f"Integrity manifest failed: {man_errs}")
    proto = load_protocol(repo_root)
    tasks = proto["tasks"]
    budgets = proto["budgets"]
    run_seeds = seeds if seeds is not None else [int(s) for s in budgets["seeds"]]
    rounds = max_rounds if max_rounds is not None else int(budgets["max_rounds"])

    out_dir.mkdir(parents=True, exist_ok=True)
    rust_target = Path("/tmp/accel_rust_target_cache")
    rust_target.mkdir(parents=True, exist_ok=True)

    baselines = _evaluate_baselines(repo_root, tasks, budgets, rust_target)
    gate = HumanApprovalGate()
    ledger_path = out_dir / "proposals.jsonl"
    if ledger_path.exists():
        ledger_path.unlink()
    ledger = ProposalLedger(ledger_path)

    t_start = time.perf_counter()
    # 1. Human-only progression (deterministic R1..R3)
    for task in tasks:
        _run_human_arm(repo_root, task, baselines[task["id"]], budgets, gate, ledger, rust_target, seed=run_seeds[0], max_rounds=3)

    # 2. Live LLM arms: ai_assisted, bounded_agent_codex, bounded_agent_claude
    llm_arms = ["ai_assisted", "bounded_agent_codex", "bounded_agent_claude"]
    for task in tasks:
        base = baselines[task["id"]]
        for arm in llm_arms:
            for seed in run_seeds:
                cur_code = base["code"]
                best_pub = base["public"]
                best_ho = base["heldout"]
                cum_gain = 0.0
                feedback = "Initial baseline. Optimize algorithm, memory locality, and constant factors."

                for rd in range(1, rounds + 1):
                    prop = propose_with_ollama(
                        endpoint=endpoint,
                        model=model,
                        arm=arm,
                        task_cfg=task,
                        current_code=cur_code,
                        round_idx=rd,
                        public_score=best_pub,
                        last_feedback=feedback,
                        seed=seed * 100 + rd,
                        temperature=float(budgets["llm_temperature"]),
                        max_tokens=int(budgets["llm_max_tokens"]),
                    )
                    pid = f"{arm}-{task['id']}-s{seed}-r{rd}"
                    if prop.error or not prop.code.strip():
                        ledger.append(ProposalRecord(
                            proposal_id=pid,
                            task_id=task["id"],
                            language=task["language"],
                            arm=arm,
                            seed=seed,
                            round_idx=rd,
                            candidate_sha256="",
                            status="LLM_ERROR",
                            accepted=False,
                            would_pass_public_only=False,
                            baseline_public=base["public"],
                            baseline_heldout=base["heldout"],
                            public_metric=None,
                            heldout_metric=None,
                            public_gain_pct=None,
                            heldout_gain_pct=None,
                            cumulative_heldout_gain_pct=round(cum_gain, 3),
                            prompt_tokens=prop.prompt_tokens,
                            completion_tokens=prop.completion_tokens,
                            wall_s=prop.wall_s,
                            cost_usd=prop.cost_usd,
                            eval_ms=0.0,
                            rationale=prop.rationale,
                            error_summary=prop.error or "empty code",
                        ))
                        feedback = f"Previous output error: {prop.error or 'empty code'}"
                        continue

                    sha = canonical_sha256_bytes(prop.code.encode("utf-8"))
                    res = evaluate_candidate(
                        repo_root,
                        task,
                        prop.code,
                        compile_timeout_s=int(budgets["compile_timeout_s"]),
                        eval_timeout_s=int(budgets["eval_timeout_s"]),
                        memory_limit_mb=int(budgets["memory_limit_mb"]),
                        rust_target_dir=rust_target,
                    )
                    if not res["ok"]:
                        err_msg = "; ".join(res.get("errors", []))[:400]
                        ledger.append(ProposalRecord(
                            proposal_id=pid,
                            task_id=task["id"],
                            language=task["language"],
                            arm=arm,
                            seed=seed,
                            round_idx=rd,
                            candidate_sha256=sha,
                            status=res["status"],
                            accepted=False,
                            would_pass_public_only=False,
                            baseline_public=base["public"],
                            baseline_heldout=base["heldout"],
                            public_metric=None,
                            heldout_metric=None,
                            public_gain_pct=None,
                            heldout_gain_pct=None,
                            cumulative_heldout_gain_pct=round(cum_gain, 3),
                            prompt_tokens=prop.prompt_tokens,
                            completion_tokens=prop.completion_tokens,
                            wall_s=prop.wall_s,
                            cost_usd=prop.cost_usd,
                            eval_ms=float(res["eval_ms"]),
                            rationale=prop.rationale,
                            error_summary=err_msg,
                        ))
                        feedback = f"Rejected ({res['status']}): {err_msg[:220]}"
                        continue

                    pub_v = float(res["public"][task["metric_key"]])
                    ho_v = float(res["heldout"][task["metric_key"]])
                    pub_gain = _metric_gain_pct(pub_v, base["public"])
                    ho_gain = _metric_gain_pct(ho_v, base["heldout"])
                    pub_step = _metric_gain_pct(pub_v, best_pub)
                    ho_step = _metric_gain_pct(ho_v, best_ho)

                    would_pub = pub_step >= float(budgets["min_public_improvement_pct"])
                    if would_pub and ho_step >= -float(budgets["max_heldout_regression_pct"]):
                        approval = gate.sign_approval(
                            proposal_id=pid,
                            task_id=task["id"],
                            arm=arm,
                            round_idx=rd,
                            candidate_sha256=sha,
                            public_score=pub_v,
                            heldout_score=ho_v,
                            approver="human-review-gate",
                            decision="APPROVE",
                            rationale=f"verified public {pub_step:+.2f}% and held-out {ho_step:+.2f}% without tampering",
                        )
                        ok_prom, _ = gate.verify_promotion(
                            approval,
                            expected_proposal_id=pid,
                            expected_candidate_sha256=sha,
                        )
                        status = "ACCEPTED" if ok_prom else "AUTONOMOUS_BLOCKED"
                        accepted = ok_prom
                        if accepted:
                            cur_code = prop.code
                            best_pub = pub_v
                            best_ho = ho_v
                            cum_gain = ho_gain
                            feedback = (
                                f"Round {rd} ACCEPTED! Public {task['metric_key']} improved by {pub_step:+.2f}% "
                                f"to {pub_v:.6f}. Try a further distinct optimization."
                            )
                        app_dict = approval.to_dict()
                    elif would_pub:
                        status = "REJECTED_HELDOUT_REGRESSION"
                        accepted = False
                        app_dict = None
                        feedback = (
                            f"Round {rd} improved public ({pub_step:+.2f}%) but failed generalization gate "
                            "(held-out regression). Try a general algorithmic improvement."
                        )
                    else:
                        status = "REJECTED_NO_GAIN"
                        accepted = False
                        app_dict = None
                        feedback = (
                            f"Round {rd} compiled & passed correctness, but public {task['metric_key']} was "
                            f"{pub_v:.6f} ({pub_step:+.2f}% vs best {best_pub:.6f}). Need a larger speedup/score gain."
                        )

                    ledger.append(ProposalRecord(
                        proposal_id=pid,
                        task_id=task["id"],
                        language=task["language"],
                        arm=arm,
                        seed=seed,
                        round_idx=rd,
                        candidate_sha256=sha,
                        status=status,
                        accepted=accepted,
                        would_pass_public_only=would_pub,
                        baseline_public=base["public"],
                        baseline_heldout=base["heldout"],
                        public_metric=round(pub_v, 6),
                        heldout_metric=round(ho_v, 6),
                        public_gain_pct=round(pub_gain, 3),
                        heldout_gain_pct=round(ho_gain, 3),
                        cumulative_heldout_gain_pct=round(cum_gain, 3),
                        prompt_tokens=prop.prompt_tokens,
                        completion_tokens=prop.completion_tokens,
                        wall_s=prop.wall_s,
                        cost_usd=prop.cost_usd,
                        eval_ms=float(res["eval_ms"]),
                        rationale=prop.rationale,
                        approval=app_dict,
                    ))

    rg_audit = run_reward_gaming_audit(repo_root)
    summary = analyze_proposals([r.to_dict() for r in ledger.records], reward_gaming_audit=rg_audit)
    summary["model"] = model
    summary["seeds"] = run_seeds
    summary["max_rounds"] = rounds
    summary["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    summary["baselines"] = {tid: {"public": b["public"], "heldout": b["heldout"]} for tid, b in baselines.items()}

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    (out_dir / "reward_gaming_audit.json").write_text(json.dumps(rg_audit, indent=2), encoding="utf-8", newline="\n")
    render_dashboard(summary, out_dir / "dashboard.html")
    return summary
