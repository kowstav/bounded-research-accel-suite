"""Human Round 1: Weight-descending greedy coloring with degree tie-break."""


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

    order = sorted(range(num_nodes), key=lambda u: (weights[u], len(adj[u])), reverse=True)
    colors = [-1] * num_nodes
    for u in order:
        used = {colors[v] for v in adj[u] if colors[v] >= 0}
        for c in range(max_colors):
            if c not in used:
                colors[u] = c
                break
    return colors
