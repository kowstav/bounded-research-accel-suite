/// Baseline Euclidean TSP returning identity tour `(0..n)`.
/// Signature MUST remain unchanged.
pub fn solve_tsp(coords: &[(f64, f64)]) -> Vec<usize> {
    (0..coords.len()).collect()
}
