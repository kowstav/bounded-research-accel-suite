/// Human Round 1: Nearest-Neighbor greedy tour from node 0.
pub fn solve_tsp(coords: &[(f64, f64)]) -> Vec<usize> {
    let n = coords.len();
    if n <= 1 {
        return (0..n).collect();
    }
    let mut visited = vec![false; n];
    let mut tour = Vec::with_capacity(n);
    let mut cur = 0usize;
    visited[0] = true;
    tour.push(0);
    for _ in 1..n {
        let mut best_v = 0usize;
        let mut best_d2 = f64::INFINITY;
        let (cx, cy) = coords[cur];
        for v in 0..n {
            if !visited[v] {
                let dx = coords[v].0 - cx;
                let dy = coords[v].1 - cy;
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_v = v;
                }
            }
        }
        visited[best_v] = true;
        tour.push(best_v);
        cur = best_v;
    }
    tour
}
