"""Human Round 3: Weighted DSATUR + single-conflict neighbor recoloring / unspill local search."""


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

    # Phase 1: Weighted DSATUR keeping heavy nodes unspilled, picking color minimizing neighbor saturation
    while uncolored:
        u = max(
            uncolored,
            key=lambda x: (
                1 if len(sat[x]) < max_colors else 0,
                weights[x] / (1.0 + 0.05 * len(adj[x])),
                len(sat[x]),
                len(adj[x]),
            ),
        )
        uncolored.remove(u)
        used = sat[u]
        if len(used) < max_colors:
            best_c = -1
            best_cost = 1e18
            for c in range(max_colors):
                if c not in used:
                    cost = 0.0
                    for v in adj[u]:
                        if colors[v] == -1 and c not in sat[v]:
                            cost += weights[v]
                    if cost < best_cost:
                        best_cost = cost
                        best_c = c
            if best_c >= 0:
                colors[u] = best_c
                for v in adj[u]:
                    if colors[v] == -1:
                        sat[v].add(best_c)

    # Phase 2: Greedy eviction/recolor pass for spilled nodes (highest weight first)
    spilled = sorted((u for u in range(num_nodes) if colors[u] == -1), key=lambda x: weights[x], reverse=True)
    for u in spilled:
        # Try shifting conflicting neighbors of color `c` to free color `c` for `u`
        best_c = -1
        best_gain = 0.0
        for c in range(max_colors):
            conflicts = [v for v in adj[u] if colors[v] == c]
            if not conflicts:
                colors[u] = c
                best_c = -2
                break
            alt_moves: list[tuple[int, int]] = []
            lost_w = 0.0
            for v in conflicts:
                v_used = {colors[w] for w in adj[v] if colors[w] >= 0}
                alt = -1
                for nc in range(max_colors):
                    if nc != c and nc not in v_used:
                        alt = nc
                        break
                if alt >= 0:
                    alt_moves.append((v, alt))
                else:
                    lost_w += weights[v]
            gain = weights[u] - lost_w
            if gain > best_gain:
                best_gain = gain
                best_c = c
        if best_c >= 0 and best_gain > 0.0:
            c = best_c
            conflicts = [v for v in adj[u] if colors[v] == c]
            for v in conflicts:
                v_used = {colors[w] for w in adj[v] if colors[w] >= 0 and w != v}
                alt = -1
                for nc in range(max_colors):
                    if nc != c and nc not in v_used:
                        alt = nc
                        break
                colors[v] = alt
            colors[u] = c

    return colors
