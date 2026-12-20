"""Human Round 1: Chvatal greedy (minimize cost / newly covered elements)."""


def solve_set_cover(num_elements: int, subsets: list[tuple[float, list[int]]]) -> list[int]:
    sets = [set(es) for _, es in subsets]
    costs = [c for c, _ in subsets]
    uncovered = set(range(num_elements))
    chosen: list[int] = []
    used = [False] * len(subsets)

    while uncovered:
        best_i = -1
        best_ratio = 1e300
        for i, s in enumerate(sets):
            if used[i]:
                continue
            gain = len(s & uncovered)
            if gain > 0:
                r = costs[i] / gain
                if r < best_ratio:
                    best_ratio = r
                    best_i = i
        if best_i < 0:
            break
        used[best_i] = True
        chosen.append(best_i)
        uncovered -= sets[best_i]
    return chosen
