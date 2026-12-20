"""Human Round 3: Multi-start (4 deterministic initializations) greedy + incremental 1-flip local search."""


def _local_search(
    num_nodes: int,
    adj: list[list[tuple[int, float]]],
    part: list[int],
) -> tuple[float, list[int]]:
    gain = [0.0] * num_nodes
    cut = 0.0
    for u in range(num_nodes):
        pu = part[u]
        g = 0.0
        for v, w in adj[u]:
            if part[v] == pu:
                g += w
            else:
                g -= w
                cut += w
        gain[u] = g
    cut *= 0.5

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
        cut += best_g
        gain[best_u] = -gain[best_u]
        for v, w in adj[best_u]:
            if part[v] == old_p:
                gain[v] -= 2.0 * w
            else:
                gain[v] += 2.0 * w
    return cut, part


def solve_maxcut(num_nodes: int, edges: list[tuple[int, int, float]]) -> list[int]:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(num_nodes)]
    wdeg = [0.0] * num_nodes
    for u, v, w in edges:
        if u != v:
            adj[u].append((v, w))
            adj[v].append((u, w))
            wdeg[u] += w
            wdeg[v] += w

    starts: list[list[int]] = []
    # Start 0: degree-ordered greedy
    order = sorted(range(num_nodes), key=lambda u: wdeg[u], reverse=True)
    p0 = [-1] * num_nodes
    for u in order:
        w0 = sum(w for v, w in adj[u] if p0[v] == 0)
        w1 = sum(w for v, w in adj[u] if p0[v] == 1)
        p0[u] = 1 if w0 >= w1 else 0
    starts.append(p0)

    # Starts 1..3: deterministic hashed partitions refined by local search
    for mult, shift in ((2654435761, 0), (2246822519, 13), (3266489917, 29)):
        starts.append([((u * mult + shift) >> 17) & 1 for u in range(num_nodes)])

    best_cut = -1.0
    best_part = starts[0]
    for st in starts:
        cut, refined = _local_search(num_nodes, adj, st)
        if cut > best_cut:
            best_cut = cut
            best_part = refined
    return best_part
