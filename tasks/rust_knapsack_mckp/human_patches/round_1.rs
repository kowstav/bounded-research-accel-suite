/// Human Round 1: Normalized dual-density greedy packing.
pub fn solve_knapsack_2d(cap_w: u64, cap_v: u64, items: &[(u64, u64, u64)]) -> Vec<bool> {
    let cw = (cap_w as f64).max(1.0);
    let cv = (cap_v as f64).max(1.0);
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| {
        let ra = items[a].2 as f64 / (items[a].0 as f64 / cw + items[a].1 as f64 / cv).max(1e-12);
        let rb = items[b].2 as f64 / (items[b].0 as f64 / cw + items[b].1 as f64 / cv).max(1e-12);
        rb.total_cmp(&ra)
    });
    let mut chosen = vec![false; items.len()];
    let mut uw = 0u64;
    let mut uv = 0u64;
    for i in order {
        let (w, v, _) = items[i];
        if uw + w <= cap_w && uv + v <= cap_v {
            chosen[i] = true;
            uw += w;
            uv += v;
        }
    }
    chosen
}
