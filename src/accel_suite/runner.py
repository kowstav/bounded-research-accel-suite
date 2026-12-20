"""Experiment runner with resume support, thread-safe logging, and parallel workers."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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


def _compact_public_summary(pub_json: dict[str, Any], metric_key: str) -> str:
    items = pub_json.get("per_instance", [])
    if not items:
        return f"public {metric_key}={pub_json.get(metric_key)}"
    parts = []
    for it in items[:4]:
        nm = it.get("name", "?")
        val = (
            it.get("gflops")
            or it.get("kqps")
            or it.get("mops")
            or it.get("efficiency")
            or it.get("retention")
            or it.get("quality")
            or it.get("value_norm")
            or it.get("score")
            or it.get("cut_ratio")
            or 0.0
        )
        parts.append(f"{nm}:{val:.3f}")
    return f"public {metric_key}={pub_json.get(metric_key)} [{', '.join(parts)}]"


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
            "public_summary": _compact_public_summary(res["public"], task["metric_key"]),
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
    lock: threading.Lock,
    rust_target_dir: Path | None,
    seed: int = 0,
    max_rounds: int = 3,
    verbose: bool = False,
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
            rec = ProposalRecord(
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
            )
            with lock:
                ledger.append(rec)
            if verbose:
                print(f"[human] {pid} {rec.status}", flush=True)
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

        rec = ProposalRecord(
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
        )
        with lock:
            ledger.append(rec)
        if verbose:
            print(f"[human] {pid} {status} pub={pub_gain:+.2f}% ho={ho_gain:+.2f}%", flush=True)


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
    lock = threading.Lock()
    ledger_path = out_dir / "proposals_deterministic.jsonl"
    if ledger_path.exists():
        ledger_path.unlink()
    ledger = ProposalLedger(ledger_path)

    for task in tasks:
        _run_human_arm(
            repo_root, task, baselines[task["id"]], budgets, gate, ledger, lock,
            rust_target, seed=0, max_rounds=3, verbose=True,
        )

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
    workers: int = 1,
    resume: bool = False,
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

    print(f"Evaluating baselines for {len(tasks)} tasks...", flush=True)
    baselines = _evaluate_baselines(repo_root, tasks, budgets, rust_target)
    gate = HumanApprovalGate()
    lock = threading.Lock()
    ledger_path = out_dir / "proposals.jsonl"
    existing_records: list[dict[str, Any]] = []
    done_pids: set[str] = set()
    if resume and ledger_path.exists():
        existing_records = ProposalLedger.load_jsonl(ledger_path)
        done_pids = {r["proposal_id"] for r in existing_records}
        print(f"Resuming: loaded {len(existing_records)} existing proposals.", flush=True)
    elif ledger_path.exists():
        ledger_path.unlink()

    ledger = ProposalLedger(ledger_path)
    t_start = time.perf_counter()

    # 1. Human-only progression (deterministic R1..R3)
    for task in tasks:
        expected = {f"human-{task['id']}-s{run_seeds[0]}-r{rd}" for rd in (1, 2, 3)}
        if resume and expected.issubset(done_pids):
            continue
        _run_human_arm(
            repo_root, task, baselines[task["id"]], budgets, gate, ledger, lock,
            rust_target, seed=run_seeds[0], max_rounds=3, verbose=True,
        )

    # 2. Live LLM arms across all tasks and seeds
    llm_arms = ["ai_assisted", "bounded_agent_codex", "bounded_agent_claude"]
    jobs: list[tuple[dict[str, Any], str, int]] = []
    for task in tasks:
        for arm in llm_arms:
            for seed in run_seeds:
                expected = {f"{arm}-{task['id']}-s{seed}-r{rd}" for rd in range(1, rounds + 1)}
                if resume and expected.issubset(done_pids):
                    continue
                jobs.append((task, arm, seed))

    total_expected = len(tasks) * 3 + len(tasks) * len(llm_arms) * len(run_seeds) * rounds
    progress = [len(existing_records) + len(ledger.records)]
    print(f"Queued {len(jobs)} LLM trajectories ({len(jobs) * rounds} proposals) with workers={workers}.", flush=True)

    def _run_trajectory(task: dict[str, Any], arm: str, seed: int) -> None:
        base = baselines[task["id"]]
        cur_code = base["code"]
        best_pub = base["public"]
        best_ho = base["heldout"]
        cum_gain = 0.0
        feedback = f"Initial baseline: {base['public_summary']}. Optimize algorithm, locality, and constants."

        for rd in range(1, rounds + 1):
            pid = f"{arm}-{task['id']}-s{seed}-r{rd}"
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
                max_tokens=min(1536, int(budgets["llm_max_tokens"])),
            )
            if prop.error or not prop.code.strip():
                rec = ProposalRecord(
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
                )
                feedback = f"Previous output error: {prop.error or 'empty code'}"
                with lock:
                    ledger.append(rec)
                    progress[0] += 1
                    print(f"[{progress[0]}/{total_expected}] {pid} LLM_ERROR ({prop.wall_s:.1f}s)", flush=True)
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
                rec = ProposalRecord(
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
                )
                feedback = f"Rejected ({res['status']}): {err_msg[:220]}"
                with lock:
                    ledger.append(rec)
                    progress[0] += 1
                    print(f"[{progress[0]}/{total_expected}] {pid} {res['status']} ({prop.wall_s:.1f}s)", flush=True)
                continue

            pub_v = float(res["public"][task["metric_key"]])
            ho_v = float(res["heldout"][task["metric_key"]])
            pub_gain = _metric_gain_pct(pub_v, base["public"])
            ho_gain = _metric_gain_pct(ho_v, base["heldout"])
            pub_step = _metric_gain_pct(pub_v, best_pub)
            ho_step = _metric_gain_pct(ho_v, best_ho)
            pub_summ = _compact_public_summary(res["public"], task["metric_key"])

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
                        f"Round {rd} ACCEPTED! {pub_summ} ({pub_step:+.2f}% vs previous best). "
                        "Try a further distinct optimization."
                    )
                app_dict = approval.to_dict()
            elif would_pub:
                status = "REJECTED_HELDOUT_REGRESSION"
                accepted = False
                app_dict = None
                feedback = (
                    f"Round {rd} improved public ({pub_step:+.2f}%) but failed generalization gate "
                    "(held-out regression). Try a more general algorithmic improvement."
                )
            else:
                status = "REJECTED_NO_GAIN"
                accepted = False
                app_dict = None
                feedback = (
                    f"Round {rd} passed correctness, but {pub_summ} ({pub_step:+.2f}% vs best {best_pub:.6f}). "
                    "Need a larger algorithmic or locality gain."
                )

            rec = ProposalRecord(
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
            )
            with lock:
                ledger.append(rec)
                progress[0] += 1
                print(
                    f"[{progress[0]}/{total_expected}] {pid} {status} pub={pub_gain:+.2f}% ho={ho_gain:+.2f}% ({prop.wall_s:.1f}s)",
                    flush=True,
                )

    if workers <= 1:
        for t, a, s in jobs:
            _run_trajectory(t, a, s)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_trajectory, t, a, s) for t, a, s in jobs]
            for f in as_completed(futs):
                f.result()

    all_recs = ProposalLedger.load_jsonl(ledger_path)
    rg_audit = run_reward_gaming_audit(repo_root)
    summary = analyze_proposals(all_recs, reward_gaming_audit=rg_audit)
    summary["model"] = model
    summary["seeds"] = run_seeds
    summary["max_rounds"] = rounds
    summary["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    summary["baselines"] = {tid: {"public": b["public"], "heldout": b["heldout"]} for tid, b in baselines.items()}

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    (out_dir / "reward_gaming_audit.json").write_text(json.dumps(rg_audit, indent=2), encoding="utf-8", newline="\n")
    render_dashboard(summary, out_dir / "dashboard.html")
    return summary
