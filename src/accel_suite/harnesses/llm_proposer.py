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
        2: "Process 2 rows per outer loop iteration or add guarded `__builtin_prefetch` on `col_idx`/`x` ahead of the inner loop.",
        3: "Dispatch short rows (<32 nnz) to 4-way unroll and long rows (>=32 nnz) to 8-way accumulator unroll with local `cols`/`vals` pointers.",
        4: "Reduce accumulator dependency latency by pairing independent sums `(s0+s1)+(s2+s3)` and keep prefetch bounds strictly `< end`.",
    },
    "rust_binpack_2d": {
        1: "Replace NFDH with Best-Fit Decreasing Height (BFDH) shelf packing and allow 90-degree rotation when `w > h` and both fit.",
        2: "Implement a Skyline Bottom-Left heuristic maintaining `(x, y, width)` segments with adjacent equal-height merging and orientation search.",
        3: "Score candidate skyline placements by `(top_height, wasted_area_below, y, x)` to pack cavities tightly.",
        4: "Run 3-4 deterministic orderings (area, max-side, perimeter, width descending) with Skyline waste minimization and return the minimum-height feasible packing.",
    },
    "py_graph_coloring_sat": {
        1: "Sort nodes by `(weights[u], degree[u])` descending before greedy first-fit coloring.",
        2: "Implement Weighted DSATUR selecting uncolored nodes with highest weight/saturation priority and tracking neighbor saturation sets.",
        3: "During Weighted DSATUR, pick the valid color minimizing total weight of uncolored neighbors that do not yet forbid that color.",
        4: "Add a bounded post-pass over spilled high-weight nodes attempting to shift conflicting neighbors to alternate legal colors if net weight gain > 0.",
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
            f"Prior feedback: {last_feedback}\n\n"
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
        hint = AI_ASSISTED_HINTS.get(task_cfg["id"], {}).get(round_idx, "Apply a clean algorithmic or locality optimization.")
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
            f"Prior feedback: {last_feedback}\n\n"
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
    max_tokens: int = 2048,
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
        "keep_alive": "30m",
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
