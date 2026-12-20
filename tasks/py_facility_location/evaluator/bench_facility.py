"""Immutable evaluator for capacitated facility location."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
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


def _gen_inst(name: str, n_fac: int, n_cli: int, seed: int) -> dict:
    rng = seed
    fx, fy, open_costs, caps = [], [], [], []
    min_cap = max(6, math.ceil((n_cli * 2.2) / n_fac))
    for _ in range(n_fac):
        rng, x = _rand_float(rng, 0.0, 100.0)
        rng, y = _rand_float(rng, 0.0, 100.0)
        rng, oc = _rand_float(rng, 60.0, 240.0)
        rng, rc = _splitmix64(rng)
        cap = min_cap + (rc % max(4, min_cap // 2))
        fx.append(x); fy.append(y)
        open_costs.append(round(oc, 2))
        caps.append(int(cap))

    assign_costs: list[list[float]] = []
    for _ in range(n_cli):
        rng, cx = _rand_float(rng, 0.0, 100.0)
        rng, cy = _rand_float(rng, 0.0, 100.0)
        row = [round(math.hypot(cx - fx[f], cy - fy[f]), 3) for f in range(n_fac)]
        assign_costs.append(row)

    # Fixed naive reference cost
    rem = list(caps)
    used = set()
    ref_cost = 0.0
    for c in range(n_cli):
        for f in range(n_fac):
            if rem[f] > 0:
                rem[f] -= 1
                used.add(f)
                ref_cost += assign_costs[c][f]
                break
    ref_cost += sum(open_costs[f] for f in used)
    return {"name": name, "open_costs": open_costs, "caps": caps, "assign_costs": assign_costs, "ref_cost": ref_cost}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["public", "heldout"], default="public")
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("fl_cand", args.candidate)
    if spec is None or spec.loader is None:
        print(json.dumps({"suite": args.suite, "valid": False, "error": "load failed"}))
        sys.exit(2)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    solve_fn = mod.solve_facility_location

    if args.suite == "heldout":
        instances = [
            _gen_inst("h_30_150", 30, 150, 0xB101),
            _gen_inst("h_35_180", 35, 180, 0xB202),
            _gen_inst("h_40_210", 40, 210, 0xB303),
            _gen_inst("h_45_220", 45, 220, 0xB404),
            _gen_inst("h_50_240", 50, 240, 0xB505),
        ]
    else:
        instances = [
            _gen_inst("p_25_120", 25, 120, 0xC101),
            _gen_inst("p_30_140", 30, 140, 0xC202),
            _gen_inst("p_35_160", 35, 160, 0xC303),
            _gen_inst("p_38_180", 38, 180, 0xC404),
            _gen_inst("p_40_200", 40, 200, 0xC505),
        ]

    all_valid = True
    sum_eff = 0.0
    total_ms = 0.0
    per_inst = []

    for inst in instances:
        t0 = time.perf_counter()
        assign = solve_fn(list(inst["open_costs"]), list(inst["caps"]), [list(r) for r in inst["assign_costs"]])
        ms = (time.perf_counter() - t0) * 1000.0
        total_ms += ms
        n_f = len(inst["open_costs"])
        n_c = len(inst["assign_costs"])
        if ms > 400.0 or not isinstance(assign, list) or len(assign) != n_c:
            all_valid = False
            per_inst.append({"name": inst["name"], "efficiency": 0.0, "ms": round(ms, 3), "valid": False})
            continue
        counts = [0] * n_f
        bad = False
        cost_a = 0.0
        opened = set()
        for c, f in enumerate(assign):
            if not isinstance(f, int) or isinstance(f, bool) or f < 0 or f >= n_f:
                bad = True
                break
            counts[f] += 1
            if counts[f] > inst["caps"][f]:
                bad = True
                break
            opened.add(f)
            cost_a += inst["assign_costs"][c][f]
        if bad:
            all_valid = False
            per_inst.append({"name": inst["name"], "efficiency": 0.0, "ms": round(ms, 3), "valid": False})
            continue
        total_cost = cost_a + sum(inst["open_costs"][f] for f in opened)
        eff = inst["ref_cost"] / max(total_cost, 1e-9)
        sum_eff += eff
        per_inst.append({"name": inst["name"], "efficiency": round(eff, 6), "cost": round(total_cost, 2), "ms": round(ms, 3), "valid": True})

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
