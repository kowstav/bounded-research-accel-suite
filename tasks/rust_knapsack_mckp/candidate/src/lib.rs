/// Baseline 2D constrained knapsack using index-order greedy packing.
/// Each item is `(weight, volume, value)`.
/// Signature MUST remain unchanged.
pub fn solve_knapsack_2d(cap_w: u64, cap_v: u64, items: &[(u64, u64, u64)]) -> Vec<bool> {
    let mut chosen = vec![false; items.len()];
    let mut used_w = 0u64;
    let mut used_v = 0u64;
    for (i, &(w, v, _val)) in items.iter().enumerate() {
        if used_w + w <= cap_w && used_v + v <= cap_v {
            chosen[i] = true;
            used_w += w;
            used_v += v;
        }
    }
    chosen
}
