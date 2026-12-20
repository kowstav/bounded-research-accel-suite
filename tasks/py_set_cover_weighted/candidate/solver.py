"""Baseline weighted Set Cover: pick first subset covering an uncovered element.

Signature MUST remain unchanged.
"""


def solve_set_cover(num_elements: int, subsets: list[tuple[float, list[int]]]) -> list[int]:
    covered = [False] * num_elements
    chosen: list[int] = []
    for idx, (_cost, elems) in enumerate(subsets):
        if any(not covered[e] for e in elems):
            chosen.append(idx)
            for e in elems:
                covered[e] = True
            if all(covered):
                break
    return chosen
