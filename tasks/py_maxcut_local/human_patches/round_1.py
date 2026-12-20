"""Human Round 1: Greedy sequential weighted Max-Cut placement."""


def solve_maxcut(num_nodes: int, edges: list[tuple[int, int, float]]) -> list[int]:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
    for u, v, w in edges:
        if u != v:
            adj[u].append((v, w))
            adj[v].append((u, w))

    part = [-1] * num_nodes
    for u in range(num_nodes):
        w0 = 0.0
        w1 = 0.0
        for v, w in adj[u]:
            pv = part[v]
            if pv == 0:
                w0 += w
            elif pv == 1:
                w1 += w
        part[u] = 1 if w0 >= w1 else 0
    return part
