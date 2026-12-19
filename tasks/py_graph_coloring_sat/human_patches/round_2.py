"""Human Round 2: Weighted DSATUR (prioritize highest weight, then saturation degree)."""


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
    sat: list[set[int]] = [set() for _ in range(num_nodes)]
    uncolored = set(range(num_nodes))

    while uncolored:
        # Pick node with highest weight-to-degree pressure and saturation
        u = max(
            uncolored,
            key=lambda x: (
                1 if len(sat[x]) >= max_colors else 0,
                weights[x],
                len(sat[x]),
                len(adj[x]),
            ),
        )
        uncolored.remove(u)
        used = sat[u]
        if len(used) < max_colors:
            chosen = -1
            # Prefer least-used color among neighbors' neighbors? Simple first-fit.
            for c in range(max_colors):
                if c not in used:
                    chosen = c
                    break
            if chosen >= 0:
                colors[u] = chosen
                for v in adj[u]:
                    if colors[v] == -1:
                        sat[v].add(chosen)
    return colors
