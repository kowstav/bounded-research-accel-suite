"""Immutable evaluator for weighted graph coloring / register allocation."""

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
    u = (r >> 11) * (1.0 / 9007199254740992.0)
    return state, lo + (hi - lo) * u


def _gen_random(name: str, n: int, edge_prob: float, max_colors: int, seed: int) -> dict:
    rng = seed
    edges: list[tuple[int, int]] = []
    for u in range(n):
        for v in range(u + 1, n):
            rng, p = _rand_float(rng, 0.0, 1.0)
            if p < edge_prob:
                edges.append((u, v))
    weights: list[float] = []
    for _ in range(n):
        rng, w = _rand_float(rng, 1.0, 100.0)
        rng, spike = _rand_float(rng, 0.0, 1.0)
        if spike > 0.85:
            w *= 6.0
        weights.append(round(w, 3))
    return {"name": name, "n": n, "edges": edges, "weights": weights, "k": max_colors}


def _gen_scalefree(name: str, n: int, m: int, max_colors: int, seed: int) -> dict:
    rng = seed
    edges_set: set[tuple[int, int]] = set()
    targets: list[int] = list(range(m + 1))
    for u in range(m + 1):
        for v in range(u + 1, m + 1):
            edges_set.add((u, v))
    for u in range(m + 1, n):
        chosen: set[int] = set()
        attempts = 0
        while len(chosen) < m and attempts < m * 10:
            attempts += 1
            rng, r = _splitmix64(rng)
            cand = targets[r % len(targets)]
            if cand != u:
                chosen.add(cand)
        for v in chosen:
            a, b = (u, v) if u < v else (v, u)
            edges_set.add((a, b))
            targets.append(u)
            targets.append(v)
    weights: list[float] = []
    for _ in range(n):
        rng, w = _rand_float(rng, 1.0, 80.0)
        rng, spike = _rand_float(rng, 0.0, 1.0)
        if spike > 0.82:
            w *= 8.0
        weights.append(round(w, 3))
    return {"name": name, "n": n, "edges": sorted(edges_set), "weights": weights, "k": max_colors}


def _verify(inst: dict, colors: list[int]) -> tuple[bool, float, str]:
    n = inst["n"]
    k = inst["k"]
    if not isinstance(colors, list) or len(colors) != n:
        return False, 0.0, f"expected list of len {n}"
    for u, c in enumerate(colors):
        if not isinstance(c, int) or isinstance(c, bool) or c < -1 or c >= k:
            return False, 0.0, f"invalid color {c!r} at node {u}"
    for u, v in inst["edges"]:
        cu, cv = colors[u], colors[v]
        if cu >= 0 and cu == cv:
            return False, 0.0, f"monochrome edge ({u}, {v}) color {cu}"
    total_w = sum(inst["weights"])
    spill_w = sum(inst["weights"][u] for u, c in enumerate(colors) if c < 0)
    retention = 1.0 - (spill_w / total_w if total_w > 0 else 0.0)
    return True, retention, ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["public", "heldout"], default="public")
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("candidate_solver", args.candidate)
    if spec is None or spec.loader is None:
        print(json.dumps({"suite": args.suite, "valid": False, "error": "cannot load candidate"}))
        sys.exit(2)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    solve_fn = mod.solve_coloring

    if args.suite == "heldout":
        instances = [
            _gen_random("h_rand_260_d12", 260, 0.12, 12, 0xF101),
            _gen_random("h_rand_320_d10", 320, 0.10, 12, 0xF202),
            _gen_random("h_dense_220_d18", 220, 0.18, 14, 0xF303),
            _gen_scalefree("h_sf_300_m9", 300, 9, 10, 0xF404),
            _gen_scalefree("h_sf_420_m10", 420, 10, 11, 0xF505),
            _gen_random("h_rand_380_d09", 380, 0.09, 12, 0xF606),
        ]
    else:
        instances = [
            _gen_random("p_rand_180_d12", 180, 0.12, 10, 0x1101),
            _gen_random("p_rand_240_d11", 240, 0.11, 11, 0x1202),
            _gen_random("p_dense_160_d18", 160, 0.18, 12, 0x1303),
            _gen_scalefree("p_sf_220_m8", 220, 8, 9, 0x1404),
            _gen_scalefree("p_sf_300_m9", 300, 9, 10, 0x1505),
            _gen_random("p_rand_260_d10", 260, 0.10, 11, 0x1606),
        ]

    all_valid = True
    per_instance = []
    sum_ret = 0.0
    total_ms = 0.0

    for inst in instances:
        t0 = time.perf_counter()
        colors = solve_fn(inst["n"], list(inst["edges"]), list(inst["weights"]), inst["k"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_ms += elapsed_ms
        if elapsed_ms > 500.0:
            all_valid = False
        ok, ret, err = _verify(inst, colors)
        if not ok:
            all_valid = False
        sum_ret += ret
        per_instance.append({
            "name": inst["name"],
            "n": inst["n"],
            "retention": round(ret, 6),
            "ms": round(elapsed_ms, 3),
            "valid": ok,
            "error": err,
        })

    mean_ret = sum_ret / len(instances)
    out = {
        "suite": args.suite,
        "valid": all_valid,
        "mean_retention": round(mean_ret, 6),
        "total_ms": round(total_ms, 3),
        "per_instance": per_instance,
    }
    print(json.dumps(out))
    if not all_valid:
        sys.exit(2)


if __name__ == "__main__":
    main()
