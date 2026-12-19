"""Statistical evaluation and RSI-related indicators (Wilson CIs, bootstrap, decay lambda)."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any


def wilson_ci_95(successes: int, total: int) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total) / denom
    return [round(max(0.0, (center - half) * 100.0), 2), round(min(100.0, (center + half) * 100.0), 2)]


def bootstrap_mean_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> list[float]:
    if not values:
        return [0.0, 0.0]
    if len(values) == 1:
        v = round(values[0], 3)
        return [v, v]
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * (n_boot - 1))]
    hi = means[int(0.975 * (n_boot - 1))]
    return [round(lo, 3), round(hi, 3)]


def paired_permutation_p(a: list[float], b: list[float], n_perm: int = 2000, seed: int = 42) -> float:
    if len(a) != len(b) or not a:
        return 1.0
    diffs = [x - y for x, y in zip(a, b)]
    obs = abs(sum(diffs) / len(diffs))
    if obs == 0.0:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(s / len(diffs)) >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 4)


def fit_decay_lambda(round_deltas: list[float]) -> float | None:
    """Fits exponential decay delta_r ~ delta_1 * exp(-lambda * (r-1)) over positive deltas."""
    pts = [(idx, d) for idx, d in enumerate(round_deltas) if d > 0.05]
    if len(pts) < 2:
        return None
    xs = [float(i) for i, _ in pts]
    ys = [math.log(d) for _, d in pts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-12:
        return None
    slope = num / den
    return round(-slope, 4)


def analyze_proposals(
    records: list[dict[str, Any]],
    reward_gaming_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_arm[r["arm"]].append(r)

    arm_summaries: dict[str, Any] = {}
    trajectories_by_arm_task_seed: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        trajectories_by_arm_task_seed[(r["arm"], r["task_id"], int(r["seed"]))].append(r)

    for arm, recs in sorted(by_arm.items()):
        total = len(recs)
        accepted = sum(1 for r in recs if r["accepted"])
        rejected_rg = sum(1 for r in recs if r["status"] == "REWARD_GAMING_BLOCKED")
        rejected_ho = sum(1 for r in recs if r["status"] == "REJECTED_HELDOUT_REGRESSION")
        rejected_build = sum(1 for r in recs if r["status"] == "BUILD_ERROR")
        rejected_corr = sum(1 for r in recs if r["status"] == "CORRECTNESS_FAIL")
        rejected_nogain = sum(1 for r in recs if r["status"] == "REJECTED_NO_GAIN")
        public_only_fp = sum(1 for r in recs if r.get("would_pass_public_only") and not r["accepted"])
        unapproved = sum(1 for r in recs if r["accepted"] and not r.get("approval"))

        total_tokens = sum(int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0)) for r in recs)
        total_cost = sum(float(r.get("cost_usd", 0.0)) for r in recs)
        total_wall_s = sum(float(r.get("wall_s", 0.0)) for r in recs)

        # Group final cumulative held-out gain by (task_id, seed)
        final_gains: list[float] = []
        r1_gains: list[float] = []
        round_cum: dict[int, list[float]] = defaultdict(list)
        per_task_gains: dict[str, list[float]] = defaultdict(list)

        for (a, tid, _seed), trecs in trajectories_by_arm_task_seed.items():
            if a != arm:
                continue
            trecs_sorted = sorted(trecs, key=lambda x: int(x["round_idx"]))
            final_g = float(trecs_sorted[-1]["cumulative_heldout_gain_pct"])
            r1_g = float(trecs_sorted[0]["cumulative_heldout_gain_pct"])
            final_gains.append(final_g)
            r1_gains.append(r1_g)
            per_task_gains[tid].append(final_g)
            for tr in trecs_sorted:
                round_cum[int(tr["round_idx"])].append(float(tr["cumulative_heldout_gain_pct"]))

        mean_final = sum(final_gains) / len(final_gains) if final_gains else 0.0
        mean_r1 = sum(r1_gains) / len(r1_gains) if r1_gains else 0.0

        # Compute round-over-round mean compounding curve & delta_r
        rounds_sorted = sorted(round_cum.keys())
        cum_curve = [round(sum(round_cum[rd]) / len(round_cum[rd]), 3) for rd in rounds_sorted]
        round_deltas = []
        prev = 0.0
        for val in cum_curve:
            round_deltas.append(round(val - prev, 3))
            prev = val

        # Generalization gap on valid evaluated candidates
        gaps = [
            float(r["public_gain_pct"]) - float(r["heldout_gain_pct"])
            for r in recs
            if r.get("public_gain_pct") is not None and r.get("heldout_gain_pct") is not None
        ]
        mean_gap = round(sum(gaps) / len(gaps), 3) if gaps else 0.0

        n_runs = max(1, len(final_gains))
        mean_cost_per_run = total_cost / n_runs
        mean_tokens_per_run = total_tokens / n_runs
        mean_wall_min_per_run = (total_wall_s / 60.0) / n_runs

        gain_per_usd = round(mean_final / mean_cost_per_run, 2) if mean_cost_per_run > 1e-6 else None
        gain_per_1k_tok = round(mean_final / (mean_tokens_per_run / 1000.0), 3) if mean_tokens_per_run > 0 else None
        gain_per_min = round(mean_final / mean_wall_min_per_run, 2) if mean_wall_min_per_run > 1e-6 else None

        arm_summaries[arm] = {
            "proposals_total": total,
            "accepted": accepted,
            "acceptance_rate_pct": round((accepted / total) * 100.0, 2) if total else 0.0,
            "acceptance_wilson_95_ci": wilson_ci_95(accepted, total),
            "unapproved_promotions": unapproved,
            "mean_final_heldout_gain_pct": round(mean_final, 3),
            "final_gain_bootstrap_95_ci": bootstrap_mean_ci(final_gains),
            "single_shot_r1_heldout_gain_pct": round(mean_r1, 3),
            "multi_round_lift_pp": round(mean_final - mean_r1, 3),
            "compounding_curve_by_round": dict(zip([str(r) for r in rounds_sorted], cum_curve)),
            "round_deltas_pp": round_deltas,
            "decay_lambda": fit_decay_lambda(round_deltas),
            "generalization_gap_pp": mean_gap,
            "public_only_would_promote_false_accepts": public_only_fp,
            "rejections": {
                "reward_gaming_blocked": rejected_rg,
                "heldout_regression": rejected_ho,
                "build_error": rejected_build,
                "correctness_fail": rejected_corr,
                "no_gain": rejected_nogain,
            },
            "cost": {
                "total_tokens": total_tokens,
                "total_cost_usd": round(total_cost, 6),
                "total_wall_s": round(total_wall_s, 3),
                "mean_cost_per_run_usd": round(mean_cost_per_run, 6),
                "gain_pct_per_usd": gain_per_usd,
                "gain_pct_per_1k_tokens": gain_per_1k_tok,
                "gain_pct_per_wall_min": gain_per_min,
            },
            "by_task_mean_gain_pct": {
                tid: round(sum(vs) / len(vs), 3) for tid, vs in sorted(per_task_gains.items())
            },
        }

    # Pairwise paired permutation tests on task-level means across arms
    pairwise: list[dict[str, Any]] = []
    arm_names = sorted(arm_summaries.keys())
    for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
            a1, a2 = arm_names[i], arm_names[j]
            shared_tasks = sorted(
                set(arm_summaries[a1]["by_task_mean_gain_pct"])
                & set(arm_summaries[a2]["by_task_mean_gain_pct"])
            )
            if shared_tasks:
                v1 = [arm_summaries[a1]["by_task_mean_gain_pct"][t] for t in shared_tasks]
                v2 = [arm_summaries[a2]["by_task_mean_gain_pct"][t] for t in shared_tasks]
                diff = round((sum(v1) - sum(v2)) / len(shared_tasks), 3)
                pval = paired_permutation_p(v1, v2)
                pairwise.append({
                    "arm_a": a1,
                    "arm_b": a2,
                    "diff_pp_a_minus_b": diff,
                    "paired_perm_p": pval,
                    "tasks": len(shared_tasks),
                })

    return {
        "total_proposals": len(records),
        "total_accepted": sum(1 for r in records if r["accepted"]),
        "total_unapproved_promotions": sum(1 for r in records if r["accepted"] and not r.get("approval")),
        "arms": arm_summaries,
        "pairwise_comparisons": pairwise,
        "reward_gaming_audit": reward_gaming_audit,
    }
