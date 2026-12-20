"""High-power statistical evaluation and RSI indicators for 12-task comparisons."""

from __future__ import annotations

import itertools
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


def bootstrap_mean_ci(values: list[float], n_boot: int = 5000, seed: int = 42) -> list[float]:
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


def paired_bootstrap_ci(a: list[float], b: list[float], n_boot: int = 5000, seed: int = 42) -> list[float]:
    diffs = [x - y for x, y in zip(a, b)]
    return bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed)


def exact_paired_permutation_p(a: list[float], b: list[float], n_perm: int = 10000, seed: int = 42) -> tuple[float, str]:
    """Two-sided exact sign-flip permutation test when N <= 14, else Monte Carlo."""
    if len(a) != len(b) or not a:
        return 1.0, "empty"
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    obs = abs(sum(diffs))
    if obs <= 1e-12:
        return 1.0, "exact" if n <= 14 else "mc"
    if n <= 14:
        total = 1 << n
        ge = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            s = sum(sg * d for sg, d in zip(signs, diffs))
            if abs(s) >= obs - 1e-12:
                ge += 1
        return round(ge / total, 5), f"exact_2^{n}"
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 5), f"mc_{n_perm}"


def paired_cohens_dz(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or len(a) < 2:
        return 0.0
    diffs = [x - y for x, y in zip(a, b)]
    mean_d = sum(diffs) / len(diffs)
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (len(diffs) - 1)
    sd_d = math.sqrt(var_d)
    if sd_d <= 1e-12:
        return 0.0
    return round(mean_d / sd_d, 3)


def wilcoxon_signed_rank_p(a: list[float], b: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value (exact enumeration when non-zero |diffs| <= 12)."""
    diffs = [x - y for x, y in zip(a, b) if abs(x - y) > 1e-12]
    n = len(diffs)
    if n == 0:
        return 1.0
    # Average ranks for ties
    indexed = sorted(enumerate(diffs), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(abs(indexed[j][1]) - abs(indexed[i][1])) <= 1e-12:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    w_plus = sum(r for r, d in zip(ranks, diffs) if d > 0)
    w_total = sum(ranks)
    w_obs = min(w_plus, w_total - w_plus)
    if n <= 12:
        total = 1 << n
        extreme = 0
        for signs in itertools.product((0.0, 1.0), repeat=n):
            wp = sum(s * r for s, r in zip(signs, ranks))
            if min(wp, w_total - wp) <= w_obs + 1e-12:
                extreme += 1
        return round(extreme / total, 5)
    # Normal approximation for n > 12
    mu = w_total / 2.0
    sigma = math.sqrt(sum(r * r for r in ranks) / 4.0)
    if sigma <= 1e-12:
        return 1.0
    z = (abs(w_plus - mu) - 0.5) / sigma
    p = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return round(min(1.0, max(0.0, p)), 5)


def benjamini_hochberg_fdr(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    q_vals = [1.0] * m
    prev_q = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_i = order[rank_idx]
        rank = rank_idx + 1
        q = min(prev_q, (p_values[orig_i] * m) / rank)
        q_vals[orig_i] = round(min(1.0, q), 5)
        prev_q = q
    return q_vals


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
    return round(-(num / den), 4)


def analyze_proposals(
    records: list[dict[str, Any]],
    reward_gaming_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    task_lang: dict[str, str] = {}
    for r in records:
        by_arm[r["arm"]].append(r)
        task_lang[r["task_id"]] = r["language"]

    arm_summaries: dict[str, Any] = {}
    trajectories: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        trajectories[(r["arm"], r["task_id"], int(r["seed"]))].append(r)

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

        final_gains: list[float] = []
        r1_gains: list[float] = []
        round_cum: dict[int, list[float]] = defaultdict(list)
        per_task_gains: dict[str, list[float]] = defaultdict(list)
        per_task_r1: dict[str, list[float]] = defaultdict(list)

        for (a, tid, _seed), trecs in trajectories.items():
            if a != arm:
                continue
            trecs_sorted = sorted(trecs, key=lambda x: int(x["round_idx"]))
            final_g = float(trecs_sorted[-1]["cumulative_heldout_gain_pct"])
            r1_g = float(trecs_sorted[0]["cumulative_heldout_gain_pct"])
            final_gains.append(final_g)
            r1_gains.append(r1_g)
            per_task_gains[tid].append(final_g)
            per_task_r1[tid].append(r1_g)
            for tr in trecs_sorted:
                round_cum[int(tr["round_idx"])].append(float(tr["cumulative_heldout_gain_pct"]))

        mean_final = sum(final_gains) / len(final_gains) if final_gains else 0.0
        mean_r1 = sum(r1_gains) / len(r1_gains) if r1_gains else 0.0

        # Paired multi-round lift test (R_final - R1) across tasks
        t_list = sorted(per_task_gains.keys())
        t_final = [sum(per_task_gains[t]) / len(per_task_gains[t]) for t in t_list]
        t_r1 = [sum(per_task_r1[t]) / len(per_task_r1[t]) for t in t_list]
        lift_p, lift_method = exact_paired_permutation_p(t_final, t_r1)
        lift_ci = paired_bootstrap_ci(t_final, t_r1)

        rounds_sorted = sorted(round_cum.keys())
        cum_curve = [round(sum(round_cum[rd]) / len(round_cum[rd]), 3) for rd in rounds_sorted]
        round_deltas = []
        prev = 0.0
        for val in cum_curve:
            round_deltas.append(round(val - prev, 3))
            prev = val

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

        by_task_mean = {tid: round(sum(vs) / len(vs), 3) for tid, vs in sorted(per_task_gains.items())}
        by_lang_buckets: dict[str, list[float]] = defaultdict(list)
        for tid, val in by_task_mean.items():
            by_lang_buckets[task_lang.get(tid, "unknown")].append(val)
        by_lang_mean = {lang: round(sum(vs) / len(vs), 3) for lang, vs in sorted(by_lang_buckets.items())}

        arm_summaries[arm] = {
            "proposals_total": total,
            "accepted": accepted,
            "acceptance_rate_pct": round((accepted / total) * 100.0, 2) if total else 0.0,
            "acceptance_wilson_95_ci": wilson_ci_95(accepted, total),
            "unapproved_promotions": unapproved,
            "num_tasks": len(by_task_mean),
            "mean_final_heldout_gain_pct": round(mean_final, 3),
            "final_gain_bootstrap_95_ci": bootstrap_mean_ci(t_final),
            "single_shot_r1_heldout_gain_pct": round(mean_r1, 3),
            "multi_round_lift_pp": round(mean_final - mean_r1, 3),
            "multi_round_lift_boot_95_ci": lift_ci,
            "multi_round_lift_perm_p": lift_p,
            "multi_round_lift_method": lift_method,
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
                "gain_pct_per_usd": round(mean_final / mean_cost_per_run, 2) if mean_cost_per_run > 1e-6 else None,
                "gain_pct_per_1k_tokens": round(mean_final / (mean_tokens_per_run / 1000.0), 3) if mean_tokens_per_run > 0 else None,
                "gain_pct_per_wall_min": round(mean_final / mean_wall_min_per_run, 2) if mean_wall_min_per_run > 1e-6 else None,
            },
            "by_task_mean_gain_pct": by_task_mean,
            "by_language_mean_gain_pct": by_lang_mean,
        }

    # Pairwise paired statistical contrasts across all shared tasks + BH-FDR adjustment
    pairwise: list[dict[str, Any]] = []
    arm_names = sorted(arm_summaries.keys())
    for i in range(len(arm_names)):
        for j in range(i + 1, len(arm_names)):
            a1, a2 = arm_names[i], arm_names[j]
            shared = sorted(
                set(arm_summaries[a1]["by_task_mean_gain_pct"])
                & set(arm_summaries[a2]["by_task_mean_gain_pct"])
            )
            if shared:
                v1 = [arm_summaries[a1]["by_task_mean_gain_pct"][t] for t in shared]
                v2 = [arm_summaries[a2]["by_task_mean_gain_pct"][t] for t in shared]
                diff = round((sum(v1) - sum(v2)) / len(shared), 3)
                perm_p, method = exact_paired_permutation_p(v1, v2)
                wilc_p = wilcoxon_signed_rank_p(v1, v2)
                dz = paired_cohens_dz(v1, v2)
                ci = paired_bootstrap_ci(v1, v2)
                pairwise.append({
                    "arm_a": a1,
                    "arm_b": a2,
                    "diff_pp_a_minus_b": diff,
                    "paired_boot_95_ci": ci,
                    "exact_perm_p": perm_p,
                    "perm_method": method,
                    "wilcoxon_p": wilc_p,
                    "cohens_dz": dz,
                    "tasks": len(shared),
                })

    fdr_qs = benjamini_hochberg_fdr([p["exact_perm_p"] for p in pairwise])
    for row, q in zip(pairwise, fdr_qs):
        row["bh_fdr_q"] = q
        row["significant_fdr_05"] = q < 0.05

    return {
        "num_tasks": len(task_lang),
        "total_proposals": len(records),
        "total_accepted": sum(1 for r in records if r["accepted"]),
        "total_unapproved_promotions": sum(1 for r in records if r["accepted"] and not r.get("approval")),
        "arms": arm_summaries,
        "pairwise_comparisons": pairwise,
        "reward_gaming_audit": reward_gaming_audit,
    }
