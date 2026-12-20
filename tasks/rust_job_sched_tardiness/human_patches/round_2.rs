/// Human Round 2: Apparent Tardiness Cost (ATC) dynamic dispatch sweeping 5 lookahead k values.
fn total_wtard(jobs: &[(u64, u64, u64)], order: &[usize]) -> u128 {
    let mut t = 0u64;
    let mut wt = 0u128;
    for &j in order {
        let (p, d, w) = jobs[j];
        t += p;
        wt += (t.saturating_sub(d) as u128) * (w as u128);
    }
    wt
}

fn atc_schedule(jobs: &[(u64, u64, u64)], k: f64) -> Vec<usize> {
    let n = jobs.len();
    let mean_p = (jobs.iter().map(|j| j.0 as f64).sum::<f64>() / n.max(1) as f64).max(1.0);
    let denom = (k * mean_p).max(1e-9);
    let mut rem: Vec<usize> = (0..n).collect();
    let mut order = Vec::with_capacity(n);
    let mut t = 0.0_f64;

    while !rem.is_empty() {
        let mut best_pos = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (pos, &idx) in rem.iter().enumerate() {
            let (p, d, w) = jobs[idx];
            let pf = (p as f64).max(1.0);
            let slack = (d as f64 - pf - t).max(0.0);
            let score = (w as f64 / pf) * (-slack / denom).exp();
            if score > best_score {
                best_score = score;
                best_pos = pos;
            }
        }
        let chosen = rem.swap_remove(best_pos);
        t += jobs[chosen].0 as f64;
        order.push(chosen);
    }
    order
}

pub fn schedule_jobs(jobs: &[(u64, u64, u64)]) -> Vec<usize> {
    let mut best_order = (0..jobs.len()).collect::<Vec<_>>();
    let mut best_cost = total_wtard(jobs, &best_order);
    for &k in &[0.5, 1.0, 1.5, 2.5, 4.0] {
        let cand = atc_schedule(jobs, k);
        let c = total_wtard(jobs, &cand);
        if c < best_cost {
            best_cost = c;
            best_order = cand;
        }
    }
    best_order
}
