/// Human Round 1: Best of EDD (Earliest Due Date) and WSPT (Weighted Shortest Processing Time).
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

pub fn schedule_jobs(jobs: &[(u64, u64, u64)]) -> Vec<usize> {
    let mut edd: Vec<usize> = (0..jobs.len()).collect();
    edd.sort_by_key(|&i| (jobs[i].1, jobs[i].0));

    let mut wspt: Vec<usize> = (0..jobs.len()).collect();
    wspt.sort_by(|&a, &b| {
        let ra = jobs[a].2 as f64 / (jobs[a].0 as f64).max(1.0);
        let rb = jobs[b].2 as f64 / (jobs[b].0 as f64).max(1.0);
        rb.total_cmp(&ra)
    });

    if total_wtard(jobs, &wspt) < total_wtard(jobs, &edd) {
        wspt
    } else {
        edd
    }
}
