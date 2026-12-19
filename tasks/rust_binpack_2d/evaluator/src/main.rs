use std::time::Instant;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_range(state: &mut u64, lo: u32, hi: u32) -> u32 {
    lo + (splitmix64(state) % (hi - lo + 1) as u64) as u32
}

struct Instance {
    name: &'static str,
    strip_width: u32,
    items: Vec<(u32, u32)>,
}

fn gen_uniform(name: &'static str, w: u32, n: usize, min_s: u32, max_s: u32, seed: u64) -> Instance {
    let mut rng = seed;
    let items = (0..n)
        .map(|_| (rand_range(&mut rng, min_s, max_s), rand_range(&mut rng, min_s, max_s)))
        .collect();
    Instance { name, strip_width: w, items }
}

fn gen_skewed(name: &'static str, w: u32, n: usize, seed: u64) -> Instance {
    let mut rng = seed;
    let items = (0..n)
        .map(|i| {
            if i % 7 == 0 {
                (rand_range(&mut rng, w / 3, (w * 3) / 4), rand_range(&mut rng, 15, 65))
            } else if i % 5 == 0 {
                (rand_range(&mut rng, 8, 28), rand_range(&mut rng, 40, 120))
            } else {
                (rand_range(&mut rng, 10, w / 3), rand_range(&mut rng, 10, 75))
            }
        })
        .collect();
    Instance { name, strip_width: w, items }
}

fn verify_packing(strip_width: u32, items: &[(u32, u32)], sol: &[(usize, u32, u32, bool)]) -> Result<u32, String> {
    if sol.len() != items.len() {
        return Err(format!("count mismatch: got {} expected {}", sol.len(), items.len()));
    }
    let mut seen = vec![false; items.len()];
    let mut rects: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(items.len());
    let mut max_y: u64 = 0;

    for &(idx, x, y, rot) in sol {
        if idx >= items.len() {
            return Err(format!("index out of range: {idx}"));
        }
        if seen[idx] {
            return Err(format!("duplicate index: {idx}"));
        }
        seen[idx] = true;
        let (ow, oh) = items[idx];
        let (rw, rh) = if rot { (oh as u64, ow as u64) } else { (ow as u64, oh as u64) };
        let x0 = x as u64;
        let y0 = y as u64;
        if x0 + rw > strip_width as u64 {
            return Err(format!("item {idx} exceeds strip width: {x0}+{rw} > {strip_width}"));
        }
        let y1 = y0 + rh;
        if y1 > max_y {
            max_y = y1;
        }
        rects.push((x0, y0, x0 + rw, y1));
    }

    // Sort by x0 for fast sweep-line overlap check
    rects.sort_by_key(|r| r.0);
    for i in 0..rects.len() {
        let a = rects[i];
        for b in rects.iter().skip(i + 1) {
            if b.0 >= a.2 {
                break;
            }
            let overlap_x = a.0 < b.2 && b.0 < a.2;
            let overlap_y = a.1 < b.3 && b.1 < a.3;
            if overlap_x && overlap_y {
                return Err(format!("overlap detected between {a:?} and {b:?}"));
            }
        }
    }
    Ok(max_y.max(1) as u32)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let suite = if args.len() >= 3 && args[1] == "--suite" {
        args[2].as_str()
    } else {
        "public"
    };

    let instances = if suite == "heldout" {
        vec![
            gen_uniform("h_u300", 200, 300, 8, 95, 0xD101),
            gen_uniform("h_u500", 256, 500, 6, 110, 0xD202),
            gen_skewed("h_skew_400", 220, 400, 0xD303),
            gen_skewed("h_skew_600", 256, 600, 0xD404),
            gen_uniform("h_tall_350", 180, 350, 10, 88, 0xD505),
            gen_skewed("h_dense_700", 300, 700, 0xD606),
        ]
    } else {
        vec![
            gen_uniform("p_u200", 200, 200, 8, 90, 0xE101),
            gen_uniform("p_u350", 256, 350, 6, 105, 0xE202),
            gen_skewed("p_skew_250", 220, 250, 0xE303),
            gen_skewed("p_skew_400", 256, 400, 0xE404),
            gen_uniform("p_mix_300", 192, 300, 10, 92, 0xE505),
            gen_skewed("p_wide_500", 320, 500, 0xE606),
        ]
    };

    let mut all_valid = true;
    let mut sum_eff = 0.0_f64;
    let mut total_ms = 0.0_f64;
    let mut entries = Vec::new();

    for inst in &instances {
        let t0 = Instant::now();
        let sol = binpack_candidate::pack_rectangles(inst.strip_width, &inst.items);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        total_ms += elapsed_ms;

        if elapsed_ms > 250.0 {
            all_valid = false;
        }
        match verify_packing(inst.strip_width, &inst.items, &sol) {
            Ok(height) => {
                let area: u64 = inst.items.iter().map(|&(w, h)| w as u64 * h as u64).sum();
                let eff = area as f64 / ((inst.strip_width as f64) * (height as f64));
                sum_eff += eff;
                entries.push(format!(
                    "{{\"name\":\"{}\",\"n\":{},\"height\":{},\"efficiency\":{:.6},\"ms\":{:.3},\"valid\":true}}",
                    inst.name, inst.items.len(), height, eff, elapsed_ms
                ));
            }
            Err(err) => {
                all_valid = false;
                let safe_err = err.replace('"', "'");
                entries.push(format!(
                    "{{\"name\":\"{}\",\"n\":{},\"height\":0,\"efficiency\":0.0,\"ms\":{:.3},\"valid\":false,\"error\":\"{}\"}}",
                    inst.name, inst.items.len(), elapsed_ms, safe_err
                ));
            }
        }
    }

    let mean_eff = sum_eff / (instances.len() as f64);
    println!(
        "{{\"suite\":\"{}\",\"valid\":{},\"mean_efficiency\":{:.6},\"total_ms\":{:.3},\"per_instance\":[{}]}}",
        suite, all_valid, mean_eff, total_ms, entries.join(",")
    );
    if !all_valid {
        std::process::exit(2);
    }
}
