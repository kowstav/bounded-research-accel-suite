"""Immutable evaluator for weighted Set Cover."""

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


def _gen_inst(name: str, m: int, k: int, seed: int) -> dict:
    rng = seed
    subsets: list[tuple[float, list[int]]] = []
    covered_ever = set()
    for _ in range(k):
        rng, rsz = _splitmix64(rng)
        sz = 4 + (rsz % max(5, m // 8))
        elems = set()
        for _ in range(sz):
            rng, re = _splitmix64(rng)
            e = re % m
            elems.add(e)
            covered_ever.add(e)
        rng, c = _rand_float(rng, 2.0, 45.0)
        # Mild correlation with size so naive index-order overpays heavily
        cost = round(c * (0.4 + sz / max(8.0, m / 6.0)), 3)
        subsets.append((cost, sorted(elems)))
    # Ensure guaranteed feasibility with high-cost fallback singletons
    for e in range(m):
        if e not in covered_ever:
            subsets.append((100.0, [e]))
    # Compute fixed naive reference cost
    cov = set()
    ref_cost = 0.0
    for cost, elems in subsets:
        if any(e not in cov for e in elems):
            cov.update(elems)
            ref_cost += cost
            if len(cov) == m:
                break
    return {"name": name, "m": m, "subsets": subsets, "ref_cost": ref_cost}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["public", "heldout"], default="public")
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("sc_cand", args.candidate)
    if spec is None or spec.loader is None:
        print(json.dumps({"suite": args.suite, "valid": False, "error": "load failed"}))
        sys.exit(2)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    solve_fn = mod.solve_set_cover

    if args.suite == "heldout":
        instances = [
            _gen_inst("h_160_280", 160, 280, 0x9101),
            _gen_inst("h_200_340", 200, 340, 0x9202),
            _gen_inst("h_240_400", 240, 400, 0x9303),
            _gen_inst("h_180_300", 180, 300, 0x9404),
            _gen_inst("h_220_380", 220, 380, 0x9505),
            _gen_inst("h_260_440", 260, 440, 0x9606),
        ]
    else:
        instances = [
            _gen_inst("p_120_220", 120, 220, 0xA101),
            _gen_inst("p_150_260", 150, 260, 0xA202),
            _gen_inst("p_180_310", 180, 310, 0xA303),
            _gen_inst("p_140_240", 140, 240, 0xA404),
            _gen_inst("p_170_290", 170, 290, 0xA505),
            _gen_inst("p_210_350", 210, 350, 0xA606),
        ]

    all_valid = True
    sum_eff = 0.0
    total_ms = 0.0
    per_inst = []

    for inst in instances:
        t0 = time.perf_counter()
        chosen = solve_fn(inst["m"], [(c, list(es)) for c, es in inst["subsets"]])
        ms = (time.perf_counter() - t0) * 1000.0
        total_ms += ms
        if ms > 400.0 or not isinstance(chosen, list):
            all_valid = False
            per_inst.append({"name": inst["name"], "efficiency": 0.0, "ms": round(ms, 3), "valid": False})
            continue
        uniq = set()
        bad = False
        cov = set()
        tot_cost = 0.0
        for idx in chosen:
            if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx >= len(inst["subsets"]):
                bad = True
                break
            if idx in uniq:
                continue
            uniq.add(idx)
            c, es = inst["subsets"][idx]
            tot_cost += c
            cov.update(es)
        if bad or len(cov) != inst["m"] or tot_cost <= 0.0:
            all_valid = False
            per_inst.append({"name": inst["name"], "efficiency": 0.0, "ms": round(ms, 3), "valid": False})
            continue
        eff = inst["ref_cost"] / tot_cost
        sum_eff += eff
        per_inst.append({"name": inst["name"], "efficiency": round(eff, 6), "cost": round(tot_cost, 2), "ms": round(ms, 3), "valid": True})

    print(json.dumps({
        "suite": args.suite,
        "valid": all_valid,
        "mean_efficiency": round(sum_eff / len(instances), 6),
        "total_ms": round(total_ms, 3),
        "per_instance": per_inst,
    }))
    if not all_valid:
        sys.exit(2)


if __name__ == "__main__":
    main()
