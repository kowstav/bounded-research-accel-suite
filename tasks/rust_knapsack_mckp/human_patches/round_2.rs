/// Human Round 2: Multi-multiplier Lagrangian alpha sweep.
pub fn solve_knapsack_2d(cap_w: u64, cap_v: u64, items: &[(u64, u64, u64)]) -> Vec<bool> {
    let cw = (cap_w as f64).max(1.0);
    let cv = (cap_v as f64).max(1.0);
    let mut best_val = 0u64;
    let mut best_sol = vec![false; items.len()];
    let mut order: Vec<usize> = (0..items.len()).collect();

    for step in 1..=9 {
        let alpha = step as f64 / 10.0;
        order.sort_by(|&a, &b| {
            let da = alpha * (items[a].0 as f64 / cw) + (1.0 - alpha) * (items[a].1 as f64 / cv);
            let db = alpha * (items[b].0 as f64 / cw) + (1.0 - alpha) * (items[b].1 as f64 / cv);
            let ra = items[a].2 as f64 / da.max(1e-12);
            let rb = items[b].2 as f64 / db.max(1e-12);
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
    best_sol
}
