"""Baseline naive index-order greedy weighted graph coloring (register allocation).

Returns a list of length `num_nodes` where entry `u` is in `0..max_colors-1`
or `-1` if spilled. No two adjacent nodes may share a non-negative color.
Signature MUST remain unchanged.
"""


def solve_coloring(
    num_nodes: int,
    edges: list[tuple[int, int]],
    weights: list[float],
    max_colors: int,
) -> list[int]:
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for u, v in edges:
        if u != v:
            adj[u].append(v)
            adj[v].append(u)

    colors = [-1] * num_nodes
    for u in range(num_nodes):
        used = {colors[v] for v in adj[u] if colors[v] >= 0}
        for c in range(max_colors):
            if c not in used:
                colors[u] = c
                break
    return colors
