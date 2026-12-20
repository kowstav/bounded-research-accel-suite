"""Baseline weighted Max-Cut returning alternating partition [0, 1, 0, 1, ...].

Signature MUST remain unchanged.
"""


def solve_maxcut(num_nodes: int, edges: list[tuple[int, int, float]]) -> list[int]:
    return [i % 2 for i in range(num_nodes)]
