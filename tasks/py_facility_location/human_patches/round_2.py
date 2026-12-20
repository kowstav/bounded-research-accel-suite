"""Human Round 2: Greedy facility opening minimizing total open + assign cost with regret assignment."""


def _assign_clients(
    opened: list[int],
    capacities: list[int],
    assign_costs: list[list[float]],
) -> tuple[float, list[int]] | None:
    n_c = len(assign_costs)
    total_cap = sum(capacities[f] for f in opened)
    if total_cap < n_c:
        return None
    rem = {f: capacities[f] for f in opened}
    # Regret order: clients whose best-vs-second-best gap is largest go first
    regrets = []
    for c in range(n_c):
        row = assign_costs[c]
        if len(opened) >= 2:
            s = sorted(row[f] for f in opened)
            regrets.append((s[1] - s[0], -s[0], c))
        else:
            regrets.append((0.0, -row[opened[0]], c))
    regrets.sort(reverse=True)
    assignment = [-1] * n_c
    cost = 0.0
    for _, _, c in regrets:
        row = assign_costs[c]
        best_f = min((f for f in opened if rem[f] > 0), key=lambda f: row[f])
        assignment[c] = best_f
        rem[best_f] -= 1
        cost += row[best_f]
    return cost, assignment


def solve_facility_location(
    open_costs: list[float],
    capacities: list[int],
    assign_costs: list[list[float]],
) -> list[int]:
    n_f = len(open_costs)
    n_c = len(assign_costs)
    opened: list[int] = []
    closed = set(range(n_f))

    # Open minimum number of low-amortized-cost facilities to guarantee feasibility
    cap_order = sorted(range(n_f), key=lambda f: (open_costs[f] / max(1, capacities[f])))
    cur_cap = 0
    for f in cap_order:
        opened.append(f)
        closed.remove(f)
        cur_cap += capacities[f]
        if cur_cap >= n_c:
            break

    res = _assign_clients(opened, capacities, assign_costs)
    assert res is not None
    best_total = res[0] + sum(open_costs[f] for f in opened)
    best_assign = res[1]

    # Greedily add facilities that reduce total cost
    while closed:
        best_add = -1
        best_cand_cost = best_total
        best_cand_assign = best_assign
        for f in sorted(closed):
            cand = opened + [f]
            r = _assign_clients(cand, capacities, assign_costs)
            if r is None:
                continue
            tot = r[0] + sum(open_costs[x] for x in cand)
            if tot < best_cand_cost - 1e-6:
                best_cand_cost = tot
                best_cand_assign = r[1]
                best_add = f
        if best_add < 0:
            break
        opened.append(best_add)
        closed.remove(best_add)
        best_total = best_cand_cost
        best_assign = best_cand_assign
    return best_assign
