"""Baseline capacitated facility location: assign each client to lowest-index openable facility.

Signature MUST remain unchanged.
"""


def solve_facility_location(
    open_costs: list[float],
    capacities: list[int],
    assign_costs: list[list[float]],
) -> list[int]:
    rem = list(capacities)
    assignment: list[int] = []
    for c in range(len(assign_costs)):
        picked = 0
        for f in range(len(open_costs)):
            if rem[f] > 0:
                picked = f
                rem[f] -= 1
                break
        assignment.append(picked)
    return assignment
