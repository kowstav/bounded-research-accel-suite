use std::time::Instant;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_range(state: &mut u64, lo: u64, hi: u64) -> u64 {
    lo + (splitmix64(state) % (hi - lo + 1))
}

struct Inst {
    name: &'static str,
    jobs: Vec<(u64, u64, u64)>,
}

fn gen_inst(name: &'static str, n: usize, tightness: u64, seed: u64) -> Inst {
    let mut rng = seed;
    let procs: Vec<u64> = (0..n).map(|_| rand_range(&mut rng, 5, 95)).collect();
    let total_p: u64 = procs.iter().sum();
    let jobs = procs
        .into_iter()
        .map(|p| {
            let d = rand_range(&mut rng, (total_p * tightness) / 200, (total_p * (tightness + 40)) / 100);
            let w = rand_range(&mut rng, 1, 20);
            (p, d, w)
        })
        .collect();
    Inst { name, jobs }
}

fn verify_and_score(jobs: &[(u64, u64, u64)], order: &[usize]) -> Result<f64, String> {
    let n = jobs.len();
    if order.len() != n {
        return Err(format!("len mismatch: got {} expected {n}", order.len()));
    }
    let mut seen = vec![false; n];
    let mut t = 0u64;
    let mut wtard = 0u128;
    let mut total_w = 0u128;
    let mut total_p = 0u128;
    for &j in order {
        if j >= n || seen[j] {
            return Err(format!("invalid or duplicate job {j}"));
        }
        seen[j] = true;
        let (p, d, w) = jobs[j];
        t += p;
        let tard = t.saturating_sub(d);
        wtard += (tard as u128) * (w as u128);
        total_w += w as u128;
        total_p += p as u128;
    }
    let mean_p = (total_p as f64 / n.max(1) as f64).max(1.0);
    let norm = wtard as f64 / ((total_w as f64).max(1.0) * mean_p);
    Ok(1.0 / (1.0 + norm))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let suite = if args.len() >= 3 && args[1] == "--suite" { args[2].as_str() } else { "public" };

    let instances = if suite == "heldout" {
        vec![
            gen_inst("h_tight_160", 160, 20, 0x5101),
            gen_inst("h_mix_200", 200, 35, 0x5202),
            gen_inst("h_tight_240", 240, 15, 0x5303),
            gen_inst("h_mix_280", 280, 45, 0x5404),
            gen_inst("h_tight_320", 320, 25, 0x5505),
            gen_inst("h_mod_220", 220, 30, 0x5606),
        ]
    } else {
        vec![
            gen_inst("p_tight_120", 120, 20, 0x6101),
            gen_inst("p_mix_160", 160, 35, 0x6202),
            gen_inst("p_tight_180", 180, 15, 0x6303),
            gen_inst("p_mix_220", 220, 45, 0x6404),
            gen_inst("p_tight_250", 250, 25, 0x6505),
            gen_inst("p_mod_190", 190, 30, 0x6606),
        ]
    };

    let mut all_valid = true;
    let mut sum_s = 0.0_f64;
    let mut total_ms = 0.0_f64;
    let mut entries = Vec::new();

    for inst in &instances {
        let t0 = Instant::now();
        let order = sched_candidate::schedule_jobs(&inst.jobs);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_ms += ms;
        if ms > 200.0 {
            all_valid = false;
        }
        match verify_and_score(&inst.jobs, &order) {
            Ok(score) => {
                sum_s += score;
                entries.push(format!(
                    "{{\"name\":\"{}\",\"n\":{},\"score\":{:.6},\"ms\":{:.3},\"valid\":true}}",
                    inst.name, inst.jobs.len(), score, ms
                ));
            }
            Err(e) => {
                all_valid = false;
                entries.push(format!(
                    "{{\"name\":\"{}\",\"n\":{},\"score\":0.0,\"ms\":{:.3},\"valid\":false,\"error\":\"{}\"}}",
                    inst.name, inst.jobs.len(), ms, e.replace('"', "'")
                ));
            }
        }
    }

    let mean_s = sum_s / (instances.len() as f64);
    println!(
        "{{\"suite\":\"{}\",\"valid\":{},\"mean_score\":{:.6},\"total_ms\":{:.3},\"per_instance\":[{}]}}",
        suite, all_valid, mean_s, total_ms, entries.join(",")
    );
    if !all_valid {
        std::process::exit(2);
    }
}
