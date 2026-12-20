"""Human Round 2: Degree-ordered greedy + 1-flip local-search hill climbing."""


def solve_maxcut(num_nodes: int, edges: list[tuple[int, int, float]]) -> list[int]:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
    wdeg = [0.0] * num_nodes
    for u, v, w in edges:
        if u != v:
            adj[u].append((v, w))
            adj[v].append((u, w))
            wdeg[u] += w
            wdeg[v] += w

    order = sorted(range(num_nodes), key=lambda u: wdeg[u], reverse=True)
    part = [-1] * num_nodes
    for u in order:
        w0 = 0.0
        w1 = 0.0
        for v, w in adj[u]:
            pv = part[v]
            if pv == 0:
                w0 += w
            elif pv == 1:
                w1 += w
        part[u] = 1 if w0 >= w1 else 0

    # Incremental 1-flip gain = weight to same side - weight to opposite side
    gain = [0.0] * num_nodes
    for u in range(num_nodes):
        pu = part[u]
        g = 0.0
        for v, w in adj[u]:
            g += w if part[v] == pu else -w
        gain[u] = g

    for _ in range(num_nodes * 4):
        best_u = -1
        best_g = 1e-9
        for u in range(num_nodes):
            if gain[u] > best_g:
                best_g = gain[u]
                best_u = u
        if best_u < 0:
            break
        old_p = part[best_u]
        part[best_u] = 1 - old_p
        gain[best_u] = -gain[best_u]
        for v, w in adj[best_u]:
            if part[v] == old_p:
                gain[v] -= 2.0 * w
            else:
                gain[v] += 2.0 * w
    return part
