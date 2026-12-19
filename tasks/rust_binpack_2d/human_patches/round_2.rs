/// Human Round 2: Skyline Bottom-Left heuristic with orientation choice and segment merging.
fn skyline_pack(
    strip_width: u32,
    items: &[(u32, u32)],
    order: &[usize],
) -> (u32, Vec<(usize, u32, u32, bool)>) {
    // Skyline segments: (x, y, width)
    let mut sky: Vec<(u32, u32, u32)> = vec![(0, 0, strip_width)];
    let mut placements = Vec::with_capacity(items.len());
    let mut max_h: u32 = 0;

    for &idx in order {
        let (ow, oh) = items[idx];
        let orientations = if ow == oh {
            vec![(ow, oh, false)]
        } else {
            vec![(ow, oh, false), (oh, ow, true)]
        };

        let mut best: Option<(usize, u32, u32, u32, u32, bool)> = None; // (seg_idx, x, y, w, h, rot)
        for (rw, rh, rot) in orientations {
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
                let cand_top = y + rh;
                if best.is_none_or(|b| (cand_top, y, x) < (b.2 + b.4, b.2, b.1)) {
                    best = Some((i, x, y, rw, rh, rot));
                }
            }
        }

        let (seg_i, bx, by, bw, bh, brot) = best.expect("item fits in strip");
        placements.push((idx, bx, by, brot));
        let new_y = by + bh;
        if new_y > max_h {
            max_h = new_y;
        }

        // Replace covered skyline span with (bx, new_y, bw)
        let mut new_sky = Vec::with_capacity(sky.len() + 2);
        new_sky.extend_from_slice(&sky[..seg_i]);
        let mut rem = bw;
        let mut j = seg_i;
        new_sky.push((bx, new_y, bw));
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

        // Merge adjacent segments with equal height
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
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| {
        let area_b = items[b].0 as u64 * items[b].1 as u64;
        let area_a = items[a].0 as u64 * items[a].1 as u64;
        area_b.cmp(&area_a).then(items[b].1.max(items[b].0).cmp(&items[a].1.max(items[a].0)))
    });
    skyline_pack(strip_width, items, &order).1
}
