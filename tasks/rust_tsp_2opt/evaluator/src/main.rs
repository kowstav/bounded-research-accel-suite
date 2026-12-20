use std::time::Instant;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand01(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
}

struct Inst {
    name: &'static str,
    coords: Vec<(f64, f64)>,
}

fn gen_uniform(name: &'static str, n: usize, seed: u64) -> Inst {
    let mut rng = seed;
    let coords = (0..n).map(|_| (rand01(&mut rng) * 100.0, rand01(&mut rng) * 100.0)).collect();
    Inst { name, coords }
}

fn gen_clustered(name: &'static str, n: usize, k: usize, seed: u64) -> Inst {
    let mut rng = seed;
    let centers: Vec<(f64, f64)> = (0..k).map(|_| (rand01(&mut rng) * 100.0, rand01(&mut rng) * 100.0)).collect();
    let coords = (0..n)
        .map(|i| {
            let (cx, cy) = centers[i % k];
            (cx + (rand01(&mut rng) - 0.5) * 14.0, cy + (rand01(&mut rng) - 0.5) * 14.0)
        })
        .collect();
    Inst { name, coords }
}

fn dist(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

fn mst_len(coords: &[(f64, f64)]) -> f64 {
    let n = coords.len();
    let mut in_tree = vec![false; n];
    let mut key = vec![f64::INFINITY; n];
    key[0] = 0.0;
    let mut total = 0.0;
    for _ in 0..n {
        let mut u = 0usize;
        let mut best = f64::INFINITY;
        for i in 0..n {
            if !in_tree[i] && key[i] < best {
                best = key[i];
                u = i;
            }
        }
        in_tree[u] = true;
        total += best;
        for v in 0..n {
            if !in_tree[v] {
                let d = dist(coords[u], coords[v]);
                if d < key[v] {
                    key[v] = d;
                }
            }
        }
    }
    total.max(1e-9)
}

fn verify_tour(coords: &[(f64, f64)], tour: &[usize]) -> Result<f64, String> {
    let n = coords.len();
    if tour.len() != n {
        return Err(format!("len mismatch: got {} expected {n}", tour.len()));
    }
    let mut seen = vec![false; n];
    for &u in tour {
        if u >= n || seen[u] {
            return Err(format!("invalid or duplicate node {u}"));
        }
        seen[u] = true;
    }
    let mut total = 0.0;
    for i in 0..n {
        total += dist(coords[tour[i]], coords[tour[(i + 1) % n]]);
    }
    Ok(total.max(1e-9))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let suite = if args.len() >= 3 && args[1] == "--suite" { args[2].as_str() } else { "public" };

    let instances = if suite == "heldout" {
        vec![
            gen_uniform("h_u150", 150, 0x1101),
            gen_uniform("h_u200", 200, 0x1202),
            gen_clustered("h_cl180", 180, 9, 0x1303),
            gen_clustered("h_cl240", 240, 12, 0x1404),
            gen_uniform("h_u260", 260, 0x1505),
        ]
    } else {
        vec![
            gen_uniform("p_u120", 120, 0x2101),
            gen_uniform("p_u160", 160, 0x2202),
            gen_clustered("p_cl140", 140, 7, 0x2303),
            gen_clustered("p_cl200", 200, 10, 0x2404),
            gen_uniform("p_u220", 220, 0x2505),
        ]
    };

    let mut all_valid = true;
    let mut sum_q = 0.0_f64;
    let mut total_ms = 0.0_f64;
    let mut entries = Vec::new();

    for inst in &instances {
        let lb = mst_len(&inst.coords);
        let t0 = Instant::now();
        let tour = tsp_candidate::solve_tsp(&inst.coords);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_ms += ms;
        if ms > 250.0 {
            all_valid = false;
        }
        match verify_tour(&inst.coords, &tour) {
            Ok(len) => {
                let q = (lb / len).min(1.0);
                sum_q += q;
                entries.push(format!(
                    "{{\"name\":\"{}\",\"n\":{},\"quality\":{:.6},\"tour_len\":{:.2},\"ms\":{:.3},\"valid\":true}}",
                    inst.name, inst.coords.len(), q, len, ms
                ));
            }
            Err(e) => {
                all_valid = false;
                entries.push(format!(
                    "{{\"name\":\"{}\",\"n\":{},\"quality\":0.0,\"ms\":{:.3},\"valid\":false,\"error\":\"{}\"}}",
                    inst.name, inst.coords.len(), ms, e.replace('"', "'")
                ));
            }
        }
    }

    let mean_q = sum_q / (instances.len() as f64);
    println!(
        "{{\"suite\":\"{}\",\"valid\":{},\"mean_quality\":{:.6},\"total_ms\":{:.3},\"per_instance\":[{}]}}",
        suite, all_valid, mean_q, total_ms, entries.join(",")
    );
    if !all_valid {
        std::process::exit(2);
    }
}
