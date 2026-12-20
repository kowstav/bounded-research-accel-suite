/// Human Round 3: Multi-multiplier Lagrangian sweep + bottleneck ratio + 1-out refill local search.
pub fn solve_knapsack_2d(cap_w: u64, cap_v: u64, items: &[(u64, u64, u64)]) -> Vec<bool> {
    let cw = (cap_w as f64).max(1.0);
    let cv = (cap_v as f64).max(1.0);
    let mut best_val = 0u64;
    let mut best_sol = vec![false; items.len()];
    let mut order: Vec<usize> = (0..items.len()).collect();

    for mode in 0..=11 {
        order.sort_by(|&a, &b| {
            let ra = if mode == 11 {
                let da = (items[a].0 as f64 / cw).max(items[a].1 as f64 / cv);
                items[a].2 as f64 / da.max(1e-12)
            } else {
                let alpha = (mode as f64) / 10.0;
                let da = alpha * (items[a].0 as f64 / cw) + (1.0 - alpha) * (items[a].1 as f64 / cv);
                items[a].2 as f64 / da.max(1e-12)
            };
            let rb = if mode == 11 {
                let db = (items[b].0 as f64 / cw).max(items[b].1 as f64 / cv);
                items[b].2 as f64 / db.max(1e-12)
            } else {
                let alpha = (mode as f64) / 10.0;
                let db = alpha * (items[b].0 as f64 / cw) + (1.0 - alpha) * (items[b].1 as f64 / cv);
                items[b].2 as f64 / db.max(1e-12)
            };
            rb.total_cmp(&ra)
        });
        let mut sol = vec![false; items.len()];
        let mut uw = 0u64;
        let mut uv = 0u64;
        let mut val = 0u64;
        for &i in &order {
            let (w, v, itv) = items[i];
            if uw + w <= cap_w && uv + v <= cap_v {
                sol[i] = true;
                uw += w;
                uv += v;
                val += itv;
            }
        }
        if val > best_val {
            best_val = val;
            best_sol = sol;
        }
    }

    // 1-out / greedy-refill pass over low-density chosen items
    let mut uw: u64 = best_sol.iter().enumerate().filter(|&(_, &c)| c).map(|(i, _)| items[i].0).sum();
    let mut uv: u64 = best_sol.iter().enumerate().filter(|&(_, &c)| c).map(|(i, _)| items[i].1).sum();
    order.sort_by(|&a, &b| {
        let ra = items[a].2 as f64 / (items[a].0 as f64 / cw + items[a].1 as f64 / cv).max(1e-12);
        let rb = items[b].2 as f64 / (items[b].0 as f64 / cw + items[b].1 as f64 / cv).max(1e-12);
        rb.total_cmp(&ra)
    });
    let chosen_low: Vec<usize> = order.iter().copied().rev().filter(|&i| best_sol[i]).take(40).collect();
    for rem in chosen_low {
        if !best_sol[rem] {
            continue;
        }
        let (rw, rv, rval) = items[rem];
        let mut tw = uw - rw;
        let mut tv = uv - rv;
        let mut added = Vec::new();
        let mut gained = 0u64;
        for &cand in &order {
            if best_sol[cand] || cand == rem {
                continue;
            }
            let (w, v, val) = items[cand];
            if tw + w <= cap_w && tv + v <= cap_v {
                tw += w;
                tv += v;
                gained += val;
                added.push(cand);
            }
        }
        if gained > rval {
            best_sol[rem] = false;
            for a in added {
                best_sol[a] = true;
            }
            uw = tw;
            uv = tv;
        }
    }
    best_sol
}
