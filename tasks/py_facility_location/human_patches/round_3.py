"""Human Round 3: Fast pre-sorted greedy facility opening + closing + client 1-move local search."""


def _assign_clients(
    opened_set: set[int],
    capacities: list[int],
    assign_costs: list[list[float]],
    client_pref: list[list[int]],
) -> tuple[float, list[int]] | None:
    n_c = len(assign_costs)
    if sum(capacities[f] for f in opened_set) < n_c:
        return None
    rem = {f: capacities[f] for f in opened_set}
    # Compute client regret directly from pre-sorted preference lists (no repeated sorting)
    regrets = []
    for c in range(n_c):
        row = assign_costs[c]
        first = -1
        second = -1
        for f in client_pref[c]:
            if f in opened_set:
                if first < 0:
                    first = f
                else:
                    second = f
                    break
        if second >= 0:
            regrets.append((row[second] - row[first], -row[first], c))
        else:
            regrets.append((0.0, -row[first], c))
    regrets.sort(reverse=True)
    assignment = [-1] * n_c
    cost = 0.0
    for _, _, c in regrets:
        row = assign_costs[c]
        for f in client_pref[c]:
            if f in opened_set and rem[f] > 0:
                assignment[c] = f
                rem[f] -= 1
                cost += row[f]
                break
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
    for _ in range(3):
        moved = False
        for c, cur in enumerate(assign):
            row = assign_costs[c]
            best_f = cur
            best_c = row[cur]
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
    client_pref = [sorted(range(n_f), key=lambda f: assign_costs[c][f]) for c in range(n_c)]
    avg_d = [sum(assign_costs[c][f] for c in range(n_c)) / max(1, n_c) for f in range(n_f)]
    order = sorted(range(n_f), key=lambda f: open_costs[f] / max(1, capacities[f]) + avg_d[f])

    opened: list[int] = []
    cur_cap = 0
    for f in order:
        opened.append(f)
        cur_cap += capacities[f]
        if cur_cap >= n_c:
            break
    opened_set = set(opened)
    closed = set(range(n_f)) - opened_set

    r0 = _assign_clients(opened_set, capacities, assign_costs, client_pref)
    assert r0 is not None
    open_sum = sum(open_costs[f] for f in opened)
    best_total = r0[0] + open_sum
    best_assign = r0[1]

    while closed:
        best_add = -1
        for f in sorted(closed):
            opened_set.add(f)
            r = _assign_clients(opened_set, capacities, assign_costs, client_pref)
            opened_set.remove(f)
            if r is None:
                continue
            tot = r[0] + open_sum + open_costs[f]
            if tot < best_total - 1e-6:
                best_total = tot
                best_assign = r[1]
                best_add = f
        if best_add < 0:
            break
        opened.append(best_add)
        opened_set.add(best_add)
        open_sum += open_costs[best_add]
        closed.remove(best_add)

    for _ in range(len(opened)):
        best_rem = -1
        for f in list(opened):
            if len(opened_set) <= 1:
                continue
            opened_set.remove(f)
            r = _assign_clients(opened_set, capacities, assign_costs, client_pref)
            opened_set.add(f)
            if r is None:
                continue
            tot = r[0] + open_sum - open_costs[f]
            if tot < best_total - 1e-6:
                best_total = tot
                best_assign = r[1]
                best_rem = f
        if best_rem < 0:
            break
        opened.remove(best_rem)
        opened_set.remove(best_rem)
        open_sum -= open_costs[best_rem]

    _improve_clients(best_assign, opened, capacities, assign_costs)
    return best_assign
