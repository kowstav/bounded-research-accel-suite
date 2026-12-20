"""Immutable evaluator for weighted Max-Cut graph partitioning."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _rand_float(state: int, lo: float, hi: float) -> tuple[int, float]:
    state, r = _splitmix64(state)
    return state, lo + (hi - lo) * ((r >> 11) * (1.0 / 9007199254740992.0))


def _gen_graph(name: str, n: int, prob: float, seed: int, clustered: bool = False) -> dict:
    rng = seed
    edges = []
    for u in range(n):
        for v in range(u + 1, n):
            p_eff = prob
            if clustered:
                p_eff = prob * 2.2 if (u % 4 == v % 4) else prob * 0.5
            rng, p = _rand_float(rng, 0.0, 1.0)
            if p < p_eff:
                rng, w = _rand_float(rng, 1.0, 20.0)
                edges.append((u, v, round(w, 3)))
    return {"name": name, "n": n, "edges": edges}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["public", "heldout"], default="public")
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("maxcut_cand", args.candidate)
    if spec is None or spec.loader is None:
        print(json.dumps({"suite": args.suite, "valid": False, "error": "load failed"}))
        sys.exit(2)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    solve_fn = mod.solve_maxcut

    if args.suite == "heldout":
        instances = [
            _gen_graph("h_r200", 200, 0.08, 0x7101),
            _gen_graph("h_r260", 260, 0.06, 0x7202),
            _gen_graph("h_cl220", 220, 0.07, 0x7303, clustered=True),
            _gen_graph("h_cl300", 300, 0.05, 0x7404, clustered=True),
            _gen_graph("h_r320", 320, 0.05, 0x7505),
            _gen_graph("h_cl260", 260, 0.06, 0x7606, clustered=True),
        ]
    else:
        instances = [
            _gen_graph("p_r160", 160, 0.09, 0x8101),
            _gen_graph("p_r220", 220, 0.06, 0x8202),
            _gen_graph("p_cl180", 180, 0.07, 0x8303, clustered=True),
            _gen_graph("p_cl240", 240, 0.05, 0x8404, clustered=True),
            _gen_graph("p_r280", 280, 0.05, 0x8505),
            _gen_graph("p_cl200", 200, 0.06, 0x8606, clustered=True),
        ]

    all_valid = True
    sum_ratio = 0.0
    total_ms = 0.0
    per_inst = []

    for inst in instances:
        t0 = time.perf_counter()
        part = solve_fn(inst["n"], list(inst["edges"]))
        ms = (time.perf_counter() - t0) * 1000.0
        total_ms += ms
        if ms > 400.0 or not isinstance(part, list) or len(part) != inst["n"]:
            all_valid = False
            per_inst.append({"name": inst["name"], "cut_ratio": 0.0, "ms": round(ms, 3), "valid": False})
            continue
        if any(p not in (0, 1) or isinstance(p, bool) for p in part):
            all_valid = False
            per_inst.append({"name": inst["name"], "cut_ratio": 0.0, "ms": round(ms, 3), "valid": False})
            continue
        tot_w = sum(w for _, _, w in inst["edges"])
        cut_w = sum(w for u, v, w in inst["edges"] if part[u] != part[v])
        ratio = cut_w / tot_w if tot_w > 0 else 0.0
        sum_ratio += ratio
        per_inst.append({"name": inst["name"], "cut_ratio": round(ratio, 6), "ms": round(ms, 3), "valid": True})

    print(json.dumps({
        "suite": args.suite,
        "valid": all_valid,
        "mean_cut_ratio": round(sum_ratio / len(instances), 6),
        "total_ms": round(total_ms, 3),
        "per_instance": per_inst,
    }))
    if not all_valid:
        sys.exit(2)


if __name__ == "__main__":
    main()
