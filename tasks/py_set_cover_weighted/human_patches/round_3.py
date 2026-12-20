"""Human Round 3: Multi-exponent Chvatal sweep (cost / newly_covered ** alpha) + redundancy pruning."""


def _greedy_alpha(
    num_elements: int,
    sets: list[set[int]],
    costs: list[float],
    alpha: float,
) -> tuple[float, list[int]]:
    uncovered = set(range(num_elements))
    chosen: list[int] = []
    used = [False] * len(sets)
    while uncovered:
        best_i = -1
        best_ratio = 1e300
        for i, s in enumerate(sets):
            if used[i]:
                continue
            gain = len(s & uncovered)
            if gain > 0:
                r = costs[i] / (gain ** alpha)
                if r < best_ratio:
                    best_ratio = r
                    best_i = i
        if best_i < 0:
            break
        used[best_i] = True
        chosen.append(best_i)
        uncovered -= sets[best_i]

    cov_count = [0] * num_elements
    for i in chosen:
        for e in sets[i]:
            cov_count[e] += 1
    chosen.sort(key=lambda i: costs[i], reverse=True)
    kept: list[int] = []
    tot_cost = 0.0
    for i in chosen:
        if all(cov_count[e] >= 2 for e in sets[i]):
            for e in sets[i]:
                cov_count[e] -= 1
        else:
            kept.append(i)
            tot_cost += costs[i]
    return tot_cost, kept


def solve_set_cover(num_elements: int, subsets: list[tuple[float, list[int]]]) -> list[int]:
    sets = [set(es) for _, es in subsets]
    costs = [c for c, _ in subsets]
    best_cost = 1e300
    best_sol: list[int] = []
    for alpha in (0.7, 0.85, 1.0, 1.15, 1.3):
        cost, sol = _greedy_alpha(num_elements, sets, costs, alpha)
        if cost < best_cost:
            best_cost = cost
            best_sol = sol
    return best_sol
