"""Human Round 3: Greedy facility opening + closing/swap + client 1-move local search."""


def _assign_clients(
    opened: list[int],
    capacities: list[int],
    assign_costs: list[list[float]],
) -> tuple[float, list[int]] | None:
    n_c = len(assign_costs)
    if sum(capacities[f] for f in opened) < n_c:
        return None
    rem = {f: capacities[f] for f in opened}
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


def _improve_clients(
    assign: list[int],
    opened: list[int],
    capacities: list[int],
    assign_costs: list[list[float]],
) -> None:
    counts = {f: 0 for f in opened}
    for f in assign:
        counts[f] += 1
    n_c = len(assign)
    for _ in range(3):
        moved = False
        for c in range(n_c):
            cur = assign[c]
            row = assign_costs[c]
            cur_cost = row[cur]
            best_f = cur
            best_c = cur_cost
            for f in opened:
                if f != cur and counts[f] < capacities[f] and row[f] < best_c - 1e-9:
                    best_c = row[f]
                    best_f = f
            if best_f != cur:
                counts[cur] -= 1
                counts[best_f] += 1
                assign[c] = best_f
                moved = True
        if not moved:
            break


def solve_facility_location(
    open_costs: list[float],
    capacities: list[int],
    assign_costs: list[list[float]],
) -> list[int]:
    n_f = len(open_costs)
    n_c = len(assign_costs)
    # Seed with cheapest mean-cost facilities until feasible
    avg_d = [sum(assign_costs[c][f] for c in range(n_c)) / max(1, n_c) for f in range(n_f)]
    order = sorted(range(n_f), key=lambda f: open_costs[f] / max(1, capacities[f]) + avg_d[f])
    opened: list[int] = []
    cur_cap = 0
    for f in order:
        opened.append(f)
        cur_cap += capacities[f]
        if cur_cap >= n_c:
            break
    closed = set(range(n_f)) - set(opened)

    r0 = _assign_clients(opened, capacities, assign_costs)
    assert r0 is not None
    best_total = r0[0] + sum(open_costs[f] for f in opened)
    best_assign = r0[1]

    # Greedy open
    while closed:
        best_add = -1
        for f in sorted(closed):
            cand = opened + [f]
            r = _assign_clients(cand, capacities, assign_costs)
            if r is None:
                continue
            tot = r[0] + sum(open_costs[x] for x in cand)
            if tot < best_total - 1e-6:
                best_total = tot
                best_assign = r[1]
                best_add = f
        if best_add < 0:
            break
        opened.append(best_add)
        closed.remove(best_add)

    # Greedy close redundant facilities
    for _ in range(len(opened)):
        best_rem = -1
        for f in list(opened):
            cand = [x for x in opened if x != f]
            if not cand:
                continue
            r = _assign_clients(cand, capacities, assign_costs)
            if r is None:
                continue
            tot = r[0] + sum(open_costs[x] for x in cand)
            if tot < best_total - 1e-6:
                best_total = tot
                best_assign = r[1]
                best_rem = f
        if best_rem < 0:
            break
        opened.remove(best_rem)

    _improve_clients(best_assign, opened, capacities, assign_costs)
    return best_assign
