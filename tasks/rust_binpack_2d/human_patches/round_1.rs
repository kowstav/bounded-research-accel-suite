/// Human Round 1: Best-Fit Decreasing Height (BFDH) with orientation selection.
pub fn pack_rectangles(strip_width: u32, items: &[(u32, u32)]) -> Vec<(usize, u32, u32, bool)> {
    let mut order: Vec<(usize, u32, u32, bool)> = items
        .iter()
        .enumerate()
        .map(|(i, &(w, h))| {
            // Rotate so height >= width when both fit
            if w > h && w <= strip_width && h <= strip_width {
                (i, h, w, true)
            } else if w <= strip_width {
                (i, w, h, false)
            } else {
                (i, h, w, true)
            }
        })
        .collect();
    order.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)));

    // Each shelf: (y, height, used_width)
    let mut shelves: Vec<(u32, u32, u32)> = Vec::new();
    let mut placements = Vec::with_capacity(items.len());

    for (idx, w, h, rot) in order {
        let mut best: Option<(usize, u32, bool)> = None;
        for (si, &(_sy, sh, used)) in shelves.iter().enumerate() {
            if w <= strip_width - used && h <= sh {
                let rem = strip_width - used - w;
                if best.is_none_or(|b| rem < b.1) {
                    best = Some((si, rem, rot));
                }
            } else if h <= strip_width - used && w <= sh && h <= strip_width {
                let rem = strip_width - used - h;
                if best.is_none_or(|b| rem < b.1) {
                    best = Some((si, rem, !rot));
                }
            }
        }
        if let Some((si, _rem, chosen_rot)) = best {
            let (sy, _sh, used) = shelves[si];
            let (ow, _oh) = items[idx];
            let placed_w = if chosen_rot { items[idx].1 } else { ow };
            placements.push((idx, used, sy, chosen_rot));
            shelves[si].2 += placed_w;
        } else {
            let sy = shelves.last().map(|s| s.0 + s.1).unwrap_or(0);
            placements.push((idx, 0, sy, rot));
            shelves.push((sy, h, w));
        }
    }
    placements
}
