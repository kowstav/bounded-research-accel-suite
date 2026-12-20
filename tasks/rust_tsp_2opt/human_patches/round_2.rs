/// Human Round 2: Nearest-Neighbor + 2-opt local search.
fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

fn nn_tour(coords: &[(f64, f64)], start: usize) -> Vec<usize> {
    let n = coords.len();
    let mut visited = vec![false; n];
    let mut tour = Vec::with_capacity(n);
    let mut cur = start;
    visited[cur] = true;
    tour.push(cur);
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

fn two_opt(coords: &[(f64, f64)], tour: &mut [usize]) {
    let n = tour.len();
    let mut improved = true;
    while improved {
        improved = false;
        for i in 0..n - 1 {
            let a = coords[tour[i]];
            let b = coords[tour[i + 1]];
            let ab = dist(a, b);
            for j in i + 2..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                let c = coords[tour[j]];
                let d = coords[tour[(j + 1) % n]];
                let delta = (dist(a, c) + dist(b, d)) - (ab + dist(c, d));
                if delta < -1e-9 {
                    tour[i + 1..=j].reverse();
                    improved = true;
                    break;
                }
            }
        }
    }
}

pub fn solve_tsp(coords: &[(f64, f64)]) -> Vec<usize> {
    if coords.len() <= 3 {
        return (0..coords.len()).collect();
    }
    let mut tour = nn_tour(coords, 0);
    two_opt(coords, &mut tour);
    tour
}
