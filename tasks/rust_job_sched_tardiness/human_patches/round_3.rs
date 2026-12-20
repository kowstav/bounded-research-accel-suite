/// Human Round 3: Multi-k ATC + adjacent & bounded-window pairwise swap local search.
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
    let n = jobs.len();
    let mut best_order: Vec<usize> = (0..n).collect();
    let mut best_cost = total_wtard(jobs, &best_order);
    for &k in &[0.3, 0.7, 1.2, 2.0, 3.5] {
        let cand = atc_schedule(jobs, k);
        let c = total_wtard(jobs, &cand);
        if c < best_cost {
            best_cost = c;
            best_order = cand;
        }
    }

    // Windowed pairwise swap local search with prefix-time incremental evaluation
    for _ in 0..8 {
        let mut improved = false;
        let mut prefix_t = vec![0u64; n + 1];
        for i in 0..n {
            prefix_t[i + 1] = prefix_t[i] + jobs[best_order[i]].0;
        }
        for i in 0..n {
            let win_end = (i + 16).min(n);
            for j in i + 1..win_end {
                let mut old_sub = 0u128;
                let mut t = prefix_t[i];
                for &idx in &best_order[i..=j] {
                    let (p, d, w) = jobs[idx];
                    t += p;
                    old_sub += (t.saturating_sub(d) as u128) * (w as u128);
                }
                best_order.swap(i, j);
                let mut new_sub = 0u128;
                let mut t2 = prefix_t[i];
                for &idx in &best_order[i..=j] {
                    let (p, d, w) = jobs[idx];
                    t2 += p;
                    new_sub += (t2.saturating_sub(d) as u128) * (w as u128);
                }
                if new_sub < old_sub {
                    best_cost -= old_sub - new_sub;
                    for m in i..=j {
                        prefix_t[m + 1] = prefix_t[m] + jobs[best_order[m]].0;
                    }
                    improved = true;
                } else {
                    best_order.swap(i, j);
                }
            }
        }
        if !improved {
            break;
        }
    }
    let _ = best_cost;
    best_order
}
