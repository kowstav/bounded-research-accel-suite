/// Baseline 2D strip packing using Next-Fit Decreasing Height (NFDH).
/// Returns `(item_index, x, y, rotated)` for every rectangle in `items`.
/// Signature MUST remain unchanged.
pub fn pack_rectangles(strip_width: u32, items: &[(u32, u32)]) -> Vec<(usize, u32, u32, bool)> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| items[b].1.cmp(&items[a].1).then(items[b].0.cmp(&items[a].0)));

    let mut placements = Vec::with_capacity(items.len());
    let mut cur_x: u32 = 0;
    let mut cur_y: u32 = 0;
    let mut shelf_h: u32 = 0;

    for idx in order {
        let (w, h) = items[idx];
        if cur_x + w > strip_width {
            cur_y += shelf_h;
            cur_x = 0;
            shelf_h = 0;
        }
        placements.push((idx, cur_x, cur_y, false));
        cur_x += w;
        if h > shelf_h {
            shelf_h = h;
        }
    }
    placements
}
