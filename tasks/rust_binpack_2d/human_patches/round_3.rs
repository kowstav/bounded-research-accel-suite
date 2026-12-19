/// Human Round 3: Multi-strategy Skyline (area, max-side, perimeter, width sortings) keeping minimum height.
fn skyline_pack_waste(
    strip_width: u32,
    items: &[(u32, u32)],
    order: &[usize],
) -> (u32, Vec<(usize, u32, u32, bool)>) {
    let mut sky: Vec<(u32, u32, u32)> = vec![(0, 0, strip_width)];
    let mut placements = Vec::with_capacity(items.len());
    let mut max_h: u32 = 0;

    for &idx in order {
        let (ow, oh) = items[idx];
        let orientations = if ow == oh {
            [(ow, oh, false), (ow, oh, false)]
        } else {
            [(ow, oh, false), (oh, ow, true)]
        };
        let n_ori = if ow == oh { 1 } else { 2 };

        let mut best: Option<(usize, u32, u32, u32, u32, u64, bool)> = None;
        for &(rw, rh, rot) in orientations.iter().take(n_ori) {
            if rw > strip_width {
                continue;
            }
            for i in 0..sky.len() {
                let x = sky[i].0;
                if x + rw > strip_width {
                    continue;
                }
                let mut rem = rw;
                let mut j = i;
                let mut y = 0u32;
                let mut ok = true;
                while rem > 0 {
                    if j >= sky.len() {
                        ok = false;
                        break;
                    }
                    if sky[j].1 > y {
                        y = sky[j].1;
                    }
                    if sky[j].2 >= rem {
                        rem = 0;
                    } else {
                        rem -= sky[j].2;
                        j += 1;
                    }
                }
                if !ok {
                    continue;
                }
                // Compute wasted area beneath this placement
                let mut waste = 0u64;
                let mut r2 = rw;
                let mut j2 = i;
                while r2 > 0 && j2 < sky.len() {
                    let take = r2.min(sky[j2].2);
                    waste += (y - sky[j2].1) as u64 * take as u64;
                    r2 -= take;
                    j2 += 1;
                }
                let key = (y + rh, waste, y, x);
                if best.is_none_or(|b| key < (b.2 + b.4, b.5, b.2, b.1)) {
                    best = Some((i, x, y, rw, rh, waste, rot));
                }
            }
        }

        let (seg_i, bx, by, bw, bh, _w, brot) = best.expect("item fits in strip");
        placements.push((idx, bx, by, brot));
        let new_y = by + bh;
        if new_y > max_h {
            max_h = new_y;
        }

        let mut new_sky = Vec::with_capacity(sky.len() + 2);
        new_sky.extend_from_slice(&sky[..seg_i]);
        new_sky.push((bx, new_y, bw));
        let mut rem = bw;
        let mut j = seg_i;
        while rem > 0 && j < sky.len() {
            let (sx, sy, sw) = sky[j];
            if sw > rem {
                new_sky.push((sx + rem, sy, sw - rem));
                rem = 0;
            } else {
                rem -= sw;
            }
            j += 1;
        }
        if j < sky.len() {
            new_sky.extend_from_slice(&sky[j..]);
        }

        sky.clear();
        for seg in new_sky {
            if let Some(last) = sky.last_mut() {
                if last.1 == seg.1 && last.0 + last.2 == seg.0 {
                    last.2 += seg.2;
                    continue;
                }
            }
            sky.push(seg);
        }
    }
    (max_h, placements)
}

pub fn pack_rectangles(strip_width: u32, items: &[(u32, u32)]) -> Vec<(usize, u32, u32, bool)> {
    let base: Vec<usize> = (0..items.len()).collect();
    let mut orders: Vec<Vec<usize>> = Vec::with_capacity(4);

    let mut by_area = base.clone();
    by_area.sort_by(|&a, &b| (items[b].0 as u64 * items[b].1 as u64).cmp(&(items[a].0 as u64 * items[a].1 as u64)));
    orders.push(by_area);

    let mut by_max = base.clone();
    by_max.sort_by(|&a, &b| items[b].0.max(items[b].1).cmp(&items[a].0.max(items[a].1)));
    orders.push(by_max);

    let mut by_perim = base.clone();
    by_perim.sort_by(|&a, &b| (items[b].0 + items[b].1).cmp(&(items[a].0 + items[a].1)));
    orders.push(by_perim);

    let mut by_min = base;
    by_min.sort_by(|&a, &b| items[b].0.min(items[b].1).cmp(&items[a].0.min(items[a].1)));
    orders.push(by_min);

    let mut best_h = u32::MAX;
    let mut best_sol = Vec::new();
    for ord in &orders {
        let (h, sol) = skyline_pack_waste(strip_width, items, ord);
        if h < best_h {
            best_h = h;
            best_sol = sol;
        }
    }
    best_sol
}
