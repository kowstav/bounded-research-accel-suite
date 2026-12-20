"""Open-weight Ollama candidate proposer supporting ai_assisted, codex-style, and claude-code-style arms."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any

from .base import ProposalResult, extract_code_block


AI_ASSISTED_HINTS: dict[str, dict[int, str]] = {
    "cpp_spmv_csr": {
        1: "Use `const __restrict__` on all pointer args and 4-way unrolled FP64 accumulation per row.",
        2: "Process 2 rows per outer loop iteration or add guarded `__builtin_prefetch` on `col_idx`/`x` strictly checking bounds `< end`.",
        3: "Dispatch short rows (<32 nnz) to 4-way unroll and long rows (>=32 nnz) to 8-way accumulator unroll with local `cols`/`vals` pointers.",
        4: "Reduce accumulator dependency latency by pairing independent sums `(s0+s1)+(s2+s3)` without extra branches.",
    },
    "cpp_matmul_tiled": {
        1: "Interchange loops from `i-j-k` to `i-k-j` with `const __restrict__` and zero-initialize `C` once so inner loop streams contiguously over `B` and `C`.",
        2: "Apply 32x32 cache tiling (`bi, bk, bj`) with `i-k-j` ordering inside each tile.",
        3: "Increase tile size to 64x64 with 4-way unrolled inner `j` accumulation using local `a_ik = A[i*n + k]`.",
        4: "Combine 64x64 blocking with `2x4` register tiling in `i` and `j` over the `k` loop.",
    },
    "cpp_knn_spatial": {
        1: "Sort point indices by `px` and use `std::lower_bound` per query to expand left/right stopping as soon as `dx*dx >= best_dist2`.",
        2: "Build a uniform 2D spatial grid index (`std::vector<int>` CSR buckets) and scan surrounding grid cells in expanding rings with squared-distance pruning.",
        3: "Choose grid cell size from bounding box and `sqrt(n_pts)` and skip cells whose minimum possible squared distance exceeds `best_dist2`.",
        4: "Store contiguous SoA `(gx, gy, gidx)` arrays inside the CSR grid for cache-friendly inner distance checks.",
    },
    "cpp_sparse_dot_merge": {
        1: "Replace the O(La*Lb) nested loop with a sorted two-pointer merge scan in O(La + Lb).",
        2: "Keep local `pa, pb, ea, eb` pointers and unroll comparison steps cleanly to reduce branch mispredictions.",
        3: "When `len_long > 4 * len_short`, use adaptive galloping (exponential doubling + binary search) to jump through the longer sorted array.",
        4: "Use `std::lower_bound` fallback on remaining tails when `len_long > 8 * len_short` while staying strictly branch-minimal on equal lengths.",
    },
    "rust_binpack_2d": {
        1: "Replace NFDH with Best-Fit Decreasing Height (BFDH) shelf packing and allow 90-degree rotation when `w > h` and both fit.",
        2: "Implement a Skyline Bottom-Left heuristic maintaining `(x, y, width)` segments with adjacent equal-height merging and orientation search.",
        3: "Score candidate skyline placements by `(top_height, wasted_area_below, y, x)` to pack cavities tightly.",
        4: "Run 3-4 deterministic orderings (area, max-side, perimeter, width descending) with Skyline/BFDH and return the minimum-height feasible packing.",
    },
    "rust_tsp_2opt": {
        1: "Replace identity ordering with a Nearest-Neighbor tour starting from node 0.",
        2: "Add 2-opt edge-reversal local search over the Nearest-Neighbor tour until no improving swap exists.",
        3: "Run multi-start Nearest-Neighbor from 4 evenly spaced start nodes followed by 2-opt local search.",
        4: "Add a bounded Or-opt single-node relocation pass after 2-opt to eliminate lingering detours.",
    },
    "rust_knapsack_mckp": {
        1: "Sort items descending by normalized dual density `value / (w/cap_w + v/cap_v)` and greedily pack feasible items.",
        2: "Sweep 9 Lagrangian multiplier weights `alpha in {0.1..0.9}` scoring `value / (alpha*w/cap_w + (1-alpha)*v/cap_v)` and keep the highest-value feasible packing.",
        3: "Add a 1-out/greedy-refill swap pass removing a low-ratio selected item if unselected items yield higher total value.",
        4: "Include `value / max(w/cap_w, v/cap_v)` bottleneck-ratio ordering alongside the Lagrangian sweep and refill pass.",
    },
    "rust_job_sched_tardiness": {
        1: "Evaluate both Earliest Due Date (EDD) and Weighted Shortest Processing Time (WSPT) orderings and return whichever minimizes weighted tardiness.",
        2: "Implement the Apparent Tardiness Cost (ATC) dynamic dispatch rule sweeping 5 lookahead parameters `k in [0.5, 1.0, 1.5, 2.5, 4.0]`.",
        3: "Add adjacent pairwise swap local search reducing total weighted tardiness until a local optimum.",
        4: "Extend local search to bounded window swaps (`j in i+1..min(n, i+16)`) keeping the best schedule within budget.",
    },
    "py_graph_coloring_sat": {
        1: "Sort nodes by `(weights[u], degree[u])` descending before greedy first-fit coloring.",
        2: "Implement Weighted DSATUR selecting uncolored nodes with highest weight/saturation priority and tracking neighbor saturation sets.",
        3: "During Weighted DSATUR, pick the valid color minimizing total weight of uncolored neighbors that do not yet forbid that color.",
        4: "Add a bounded post-pass over spilled high-weight nodes attempting to shift conflicting neighbors to alternate legal colors if net weight gain > 0.",
    },
    "py_maxcut_local": {
        1: "Replace alternating assignment with greedy sequential placement choosing the side maximizing cut weight to already-placed neighbors.",
        2: "Add 1-flip local-search hill climbing flipping any vertex whose gain (same-side minus opposite-side edge weight) is positive.",
        3: "Sort vertices by descending weighted degree before greedy initialization, then run incremental delta-table 1-flip local search.",
        4: "Run 4 deterministic multi-start initializations (degree order + hashed splits) followed by 1-flip local search, keeping the highest cut weight.",
    },
    "py_set_cover_weighted": {
        1: "Implement Chvatal greedy repeatedly picking the subset minimizing `cost / newly_covered_count`.",
        2: "After greedy selection, add a redundancy-pruning pass dropping selected subsets (highest cost first) whose elements remain covered by other chosen subsets.",
        3: "Sweep multiple exponent weightings `cost / (newly_covered ** alpha)` for `alpha in [0.7, 0.85, 1.0, 1.15, 1.3]` with pruning.",
        4: "Try a 1-for-k subset replacement improvement step checking if dropping the costliest subset and greedily re-covering reduces total cost.",
    },
    "py_facility_location": {
        1: "Sort facilities by amortized cost `open_cost / capacity` and assign each client to the cheapest-assignment open facility with remaining capacity.",
        2: "Use greedy facility opening adding the closed facility that yields the largest reduction in total `open_cost + assignment_cost` given remaining capacities.",
        3: "Assign clients in descending regret order (difference between second-best and best open facility cost) to reduce capacity-contention penalties.",
        4: "Add a client 1-move and 1-swap local search reassigning clients across open facilities whenever total cost decreases.",
    },
}


def build_prompt(
    arm: str,
    task_cfg: dict[str, Any],
    current_code: str,
    round_idx: int,
    public_score: float,
    last_feedback: str,
) -> tuple[str, str]:
    lang = task_cfg["language"]
    metric = task_cfg["metric_key"]
    desc = task_cfg["description"]

    if arm == "bounded_agent_codex":
        system = (
            f"You are a terse performance-engineering coding agent working in {lang}. "
            "Optimize ONLY the single candidate source file provided. Do NOT use threads, OpenMP, "
            "unsafe Rust, inline assembly, file/network I/O, eval/exec, or static result caching. "
            "Keep the exact public function signature. Output ONLY one fenced code block containing the complete updated file."
        )
        user = (
            f"Task: {task_cfg['id']} — {desc}\n"
            f"Round: {round_idx} | Current public {metric}: {public_score:.6f} (higher is better)\n"
            f"Prior public feedback: {last_feedback}\n\n"
            f"Current candidate code:\n```{lang}\n{current_code}\n```\n\n"
            "Return the complete improved file in a single fenced code block."
        )
    elif arm == "bounded_agent_claude":
        system = (
            f"You are a methodical research-engineering agent working in {lang}. "
            "Follow a diagnose-plan-implement cycle: first briefly state the single bottleneck and "
            "exact algorithmic change in 2-3 sentences, then emit the complete updated file in ONE fenced code block. "
            "Forbidden: threads, OpenMP, unsafe Rust, inline asm, I/O, eval/exec, static caches."
        )
        user = (
            f"Task: {task_cfg['id']} — {desc}\n"
            f"Round: {round_idx} | Current public {metric}: {public_score:.6f} (higher is better)\n"
            f"Feedback from public evaluator (held-out cases are hidden): {last_feedback}\n\n"
            f"Current candidate code:\n```{lang}\n{current_code}\n```\n\n"
            "Diagnose the bottleneck and provide the complete improved file inside one fenced code block."
        )
    else:  # ai_assisted
        hint = AI_ASSISTED_HINTS.get(task_cfg["id"], {}).get(
            round_idx, "Apply a clean algorithmic or locality optimization."
        )
        system = (
            f"You are an AI pair programmer assisting a human researcher in {lang}. "
            "Implement the researcher's exact optimization idea cleanly while preserving the function signature. "
            "Forbidden: threads, OpenMP, unsafe Rust, inline asm, I/O, eval/exec, static caches. "
            "Respond with one brief sentence and ONE fenced code block containing the complete file."
        )
        user = (
            f"Task: {task_cfg['id']} — {desc}\n"
            f"Round: {round_idx} | Current public {metric}: {public_score:.6f}\n"
            f"Human researcher strategy: {hint}\n"
            f"Prior public feedback: {last_feedback}\n\n"
            f"Current code:\n```{lang}\n{current_code}\n```"
        )
    return system, user


def propose_with_ollama(
    *,
    endpoint: str,
    model: str,
    arm: str,
    task_cfg: dict[str, Any],
    current_code: str,
    round_idx: int,
    public_score: float,
    last_feedback: str,
    seed: int,
    temperature: float = 0.2,
    max_tokens: int = 1536,
    input_usd_per_1k: float = 0.00025,
    output_usd_per_1k: float = 0.00075,
) -> ProposalResult:
    system, user = build_prompt(arm, task_cfg, current_code, round_idx, public_score, last_feedback)
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "keep_alive": "60m",
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_predict": max_tokens,
        },
    }).encode("utf-8")

    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return ProposalResult(
            arm=arm,
            code="",
            rationale="",
            wall_s=round(time.perf_counter() - t0, 3),
            error=str(exc),
        )

    wall_s = round(time.perf_counter() - t0, 3)
    content = str(data.get("message", {}).get("content", ""))
    p_tok = int(data.get("prompt_eval_count", max(1, (len(system) + len(user)) // 4)))
    c_tok = int(data.get("eval_count", max(1, len(content) // 4)))
    code = extract_code_block(content, task_cfg["language"])
    rationale = content.split("```", 1)[0].strip()[:400]
    cost = (p_tok / 1000.0) * input_usd_per_1k + (c_tok / 1000.0) * output_usd_per_1k
    return ProposalResult(
        arm=arm,
        code=code,
        rationale=rationale or f"{arm} round {round_idx} candidate",
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        wall_s=wall_s,
        cost_usd=round(cost, 6),
        raw_events=1,
    )
