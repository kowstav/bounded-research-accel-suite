/// Baseline single-machine weighted tardiness scheduler returning input order.
/// Each job is `(proc_time, due_date, weight)`.
/// Signature MUST remain unchanged.
pub fn schedule_jobs(jobs: &[(u64, u64, u64)]) -> Vec<usize> {
    (0..jobs.len()).collect()
}
