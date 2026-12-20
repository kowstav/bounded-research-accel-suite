"""Human Round 1: Nearest-available assignment across facilities."""


def solve_facility_location(
    open_costs: list[float],
    capacities: list[int],
    assign_costs: list[list[float]],
) -> list[int]:
    n_f = len(open_costs)
    n_c = len(assign_costs)
    rem = list(capacities)
    assignment = [0] * n_c
    for c in range(n_c):
        row = assign_costs[c]
        best_f = min((f for f in range(n_f) if rem[f] > 0), key=lambda f: row[f])
        assignment[c] = best_f
        rem[best_f] -= 1
    return assignment
