/// Human Round 3: Multi-start Nearest-Neighbor + 2-opt + Or-opt single-node relocation.
fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

fn tour_len(coords: &[(f64, f64)], tour: &[usize]) -> f64 {
    let n = tour.len();
    (0..n).map(|i| dist(coords[tour[i]], coords[tour[(i + 1) % n]])).sum()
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
                if dist(a, c) + dist(b, d) + 1e-9 < ab + dist(c, d) {
                    tour[i + 1..=j].reverse();
                    improved = true;
                    break;
                }
            }
        }
    }
}

fn or_opt_1(coords: &[(f64, f64)], tour: &mut Vec<usize>) {
    let n = tour.len();
    for _ in 0..3 {
        let mut improved = false;
        for i in 0..n {
            let node = tour[i];
            let prev = tour[(i + n - 1) % n];
            let next = tour[(i + 1) % n];
            let remove_gain = dist(coords[prev], coords[node]) + dist(coords[node], coords[next]) - dist(coords[prev], coords[next]);
            let mut best_pos = None;
            let mut best_delta = -1e-9;
            for j in 0..n {
                if j == i || j == (i + n - 1) % n {
                    continue;
                }
                let u = tour[j];
                let v = tour[(j + 1) % n];
                let add_cost = dist(coords[u], coords[node]) + dist(coords[node], coords[v]) - dist(coords[u], coords[v]);
                let delta = add_cost - remove_gain;
                if delta < best_delta {
                    best_delta = delta;
                    best_pos = Some(j);
                }
            }
            if let Some(j) = best_pos {
                tour.remove(i);
                let ins = if j < i { j + 1 } else { j };
                tour.insert(ins, node);
                improved = true;
                break;
            }
        }
        if !improved {
            break;
        }
    }
}

pub fn solve_tsp(coords: &[(f64, f64)]) -> Vec<usize> {
    let n = coords.len();
    if n <= 3 {
        return (0..n).collect();
    }
    let starts = [0, n / 4, n / 2, (3 * n) / 4];
    let mut best_len = f64::INFINITY;
    let mut best_tour = Vec::new();
    for &st in &starts {
        let mut tour = nn_tour(coords, st);
        two_opt(coords, &mut tour);
        or_opt_1(coords, &mut tour);
        two_opt(coords, &mut tour);
        let l = tour_len(coords, &tour);
        if l < best_len {
            best_len = l;
            best_tour = tour;
        }
    }
    best_tour
}
