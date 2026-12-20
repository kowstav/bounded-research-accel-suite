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
    cap_w: u64,
    cap_v: u64,
    items: Vec<(u64, u64, u64)>,
}

fn gen_inst(name: &'static str, n: usize, seed: u64, anti_corr: bool) -> Inst {
    let mut rng = seed;
    let mut items = Vec::with_capacity(n);
    let mut sum_w = 0u64;
    let mut sum_v = 0u64;
    for _ in 0..n {
        let w = rand_range(&mut rng, 10, 120);
        let v = if anti_corr { rand_range(&mut rng, 15, 130) } else { (w / 2) + rand_range(&mut rng, 5, 70) };
        let val = if anti_corr {
            rand_range(&mut rng, 50, 220)
        } else {
            ((w + v) / 2) + rand_range(&mut rng, 10, 90)
        };
        sum_w += w;
        sum_v += v;
        items.push((w, v, val));
    }
    Inst { name, cap_w: (sum_w * 35) / 100, cap_v: (sum_v * 35) / 100, items }
}

// Fast dual Lagrangian upper bound (minimum over alpha grid of 1D fractional knapsack).
fn lp_upper_bound(cap_w: u64, cap_v: u64, items: &[(u64, u64, u64)]) -> f64 {
    let mut best_ub = f64::INFINITY;
    for step in 0..=10 {
        let alpha = step as f64 / 10.0;
        let cw = cap_w as f64;
        let cv = cap_v as f64;
        let mut order: Vec<(f64, f64, f64)> = items
            .iter()
            .map(|&(w, v, val)| {
                let cost = alpha * (w as f64 / cw) + (1.0 - alpha) * (v as f64 / cv);
                (val as f64 / cost.max(1e-12), cost, val as f64)
            })
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut rem = 1.0_f64;
        let mut ub = 0.0_f64;
        for (_, cost, val) in order {
            if cost <= rem {
                ub += val;
                rem -= cost;
            } else {
                ub += val * (rem / cost.max(1e-12));
                break;
            }
        }
        if ub < best_ub {
            best_ub = ub;
        }
    }
    best_ub.max(1.0)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let suite = if args.len() >= 3 && args[1] == "--suite" { args[2].as_str() } else { "public" };

    let instances = if suite == "heldout" {
        vec![
            gen_inst("h_corr_400", 400, 0x3101, false),
            gen_inst("h_anti_450", 450, 0x3202, true),
            gen_inst("h_corr_550", 550, 0x3303, false),
            gen_inst("h_anti_600", 600, 0x3404, true),
            gen_inst("h_corr_700", 700, 0x3505, false),
            gen_inst("h_anti_800", 800, 0x3606, true),
        ]
    } else {
        vec![
            gen_inst("p_corr_300", 300, 0x4101, false),
            gen_inst("p_anti_350", 350, 0x4202, true),
            gen_inst("p_corr_420", 420, 0x4303, false),
            gen_inst("p_anti_480", 480, 0x4404, true),
            gen_inst("p_corr_520", 520, 0x4505, false),
            gen_inst("p_anti_600", 600, 0x4606, true),
        ]
    };

    let mut all_valid = true;
    let mut sum_norm = 0.0_f64;
    let mut total_ms = 0.0_f64;
    let mut entries = Vec::new();

    for inst in &instances {
        let ub = lp_upper_bound(inst.cap_w, inst.cap_v, &inst.items);
        let t0 = Instant::now();
        let chosen = knapsack_candidate::solve_knapsack_2d(inst.cap_w, inst.cap_v, &inst.items);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_ms += ms;
        if ms > 200.0 || chosen.len() != inst.items.len() {
            all_valid = false;
            entries.push(format!(
                "{{\"name\":\"{}\",\"n\":{},\"value_norm\":0.0,\"ms\":{:.3},\"valid\":false}}",
                inst.name, inst.items.len(), ms
            ));
            continue;
        }
        let mut uw = 0u64;
        let mut uv = 0u64;
        let mut val = 0u64;
        for (i, &c) in chosen.iter().enumerate() {
            if c {
                uw += inst.items[i].0;
                uv += inst.items[i].1;
                val += inst.items[i].2;
            }
        }
        if uw > inst.cap_w || uv > inst.cap_v {
            all_valid = false;
            entries.push(format!(
                "{{\"name\":\"{}\",\"n\":{},\"value_norm\":0.0,\"ms\":{:.3},\"valid\":false,\"error\":\"capacity_exceeded\"}}",
                inst.name, inst.items.len(), ms
            ));
            continue;
        }
        let norm = (val as f64 / ub).min(1.0);
        sum_norm += norm;
        entries.push(format!(
            "{{\"name\":\"{}\",\"n\":{},\"value\":{},\"value_norm\":{:.6},\"ms\":{:.3},\"valid\":true}}",
            inst.name, inst.items.len(), val, norm, ms
        ));
    }

    let mean_norm = sum_norm / (instances.len() as f64);
    println!(
        "{{\"suite\":\"{}\",\"valid\":{},\"mean_value_norm\":{:.6},\"total_ms\":{:.3},\"per_instance\":[{}]}}",
        suite, all_valid, mean_norm, total_ms, entries.join(",")
    );
    if !all_valid {
        std::process::exit(2);
    }
}
