//! Hilbert curve spatial sorting and deterministic BRIO ordering for 2D points.

use super::predicates::orient2d;

/// Compute a 64-bit 2D Hilbert curve index for quantized `(x, y)` in `[0, 2^32)^2`.
#[inline]
pub fn hilbert_index_32(mut x: u32, mut y: u32) -> u64 {
    let mut d: u64 = 0;
    let mut k = 32usize;
    while k > 0 {
        k -= 1;
        let rx = (x >> k) & 1;
        let ry = (y >> k) & 1;
        let quad = ((3 * rx) ^ ry) as u64;
        d |= quad << (2 * k);
        if ry == 0 {
            if rx == 1 {
                x = !x;
                y = !y;
            }
            core::mem::swap(&mut x, &mut y);
        }
    }
    d
}

/// Quantize `f64` coordinate `v` in `[min_v, min_v + span]` to `u32`.
#[inline]
pub fn quantize_coord(v: f64, min_v: f64, inv_span: f64) -> u32 {
    if inv_span == 0.0 {
        return 0;
    }
    let normalized = ((v - min_v) * inv_span).clamp(0.0, 1.0);
    let scaled = normalized * (u32::MAX as f64);
    scaled as u32
}

/// Deterministic 64-bit integer mix (SplitMix64) for BRIO round assignment.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deduplicated spatial ordering and initial non-collinear seed triangle.
pub struct SpatialSchedule {
    /// Original point indices `[a, b, c]` forming a strictly CCW (`orient2d > 0`) triangle.
    pub seed: [usize; 3],
    /// Remaining unique point indices ordered in BRIO + Hilbert snake order.
    pub order: Vec<usize>,
}

/// Sort `n` points along the 2D Hilbert curve, deduplicate exact co-located XY
/// pairs deterministically, find an initial CCW triangle, and produce a
/// BRIO + Hilbert insertion schedule for the remaining points.
///
/// Returns `None` if fewer than 3 unique points exist or all points are collinear.
pub fn build_spatial_schedule(
    pts: &[f64],
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
) -> Option<SpatialSchedule> {
    let n = pts.len() / 2;
    if n < 3 {
        return None;
    }

    let dx = max_x - min_x;
    let dy = max_y - min_y;
    let inv_dx = if dx > 0.0 { 1.0 / dx } else { 0.0 };
    let inv_dy = if dy > 0.0 { 1.0 / dy } else { 0.0 };

    // Sort by (hilbert_key, x_bits, y_bits, orig_idx) so exact duplicates are adjacent.
    let mut keys: Vec<(u64, u64, u64, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let x = pts[i * 2];
        let y = pts[i * 2 + 1];
        let qx = quantize_coord(x, min_x, inv_dx);
        let qy = quantize_coord(y, min_y, inv_dy);
        let h = hilbert_index_32(qx, qy);
        keys.push((h, x.to_bits(), y.to_bits(), i));
    }
    keys.sort_unstable();

    // Deduplicate exact co-located points, keeping the smallest original index.
    let mut unique_hilbert: Vec<usize> = Vec::with_capacity(n);
    let mut prev_bits = (u64::MAX, u64::MAX);
    for &(_, xb, yb, idx) in &keys {
        if (xb, yb) != prev_bits {
            unique_hilbert.push(idx);
            prev_bits = (xb, yb);
        }
    }

    let m = unique_hilbert.len();
    if m < 3 {
        return None;
    }

    // Find initial non-collinear triple (seed[0], seed[1], seed[2]).
    let i0 = unique_hilbert[0];
    let i1 = unique_hilbert[1];
    let p0 = [pts[i0 * 2], pts[i0 * 2 + 1]];
    let p1 = [pts[i1 * 2], pts[i1 * 2 + 1]];

    let mut third_pos: Option<usize> = None;
    let mut third_orient = 0.0;
    for (pos, &idx) in unique_hilbert.iter().enumerate().skip(2) {
        let p2 = [pts[idx * 2], pts[idx * 2 + 1]];
        let o = orient2d(p0, p1, p2);
        if o != 0.0 {
            third_pos = Some(pos);
            third_orient = o;
            break;
        }
    }

    let k_pos = third_pos?;
    let i2 = unique_hilbert[k_pos];
    let seed = if third_orient > 0.0 {
        [i0, i1, i2]
    } else {
        [i0, i2, i1]
    };

    // Partition remaining m - 3 points into deterministic BRIO rounds,
    // preserving Hilbert order (snake-alternated across rounds) inside each round.
    let rem_count = m - 3;
    let max_level = if m <= 128 {
        0usize
    } else {
        ((m as f64 / 64.0).log2().ceil() as usize).clamp(1, 16)
    };

    let mut round_counts = vec![0usize; max_level + 1];
    for (pos, _) in unique_hilbert.iter().enumerate() {
        if pos == 0 || pos == 1 || pos == k_pos {
            continue;
        }
        let level = if max_level == 0 {
            0
        } else {
            (splitmix64(pos as u64).trailing_zeros() as usize).min(max_level)
        };
        round_counts[level] += 1;
    }

    // Build prefix offsets from highest level (coarsest sample, inserted first) down to 0.
    let mut offsets = vec![0usize; max_level + 1];
    let mut acc = 0usize;
    for lvl in (0..=max_level).rev() {
        offsets[lvl] = acc;
        acc += round_counts[lvl];
    }

    let mut order = vec![0usize; rem_count];
    let mut write_pos = offsets.clone();
    for (pos, &orig_idx) in unique_hilbert.iter().enumerate() {
        if pos == 0 || pos == 1 || pos == k_pos {
            continue;
        }
        let level = if max_level == 0 {
            0
        } else {
            (splitmix64(pos as u64).trailing_zeros() as usize).min(max_level)
        };
        let slot = write_pos[level];
        order[slot] = orig_idx;
        write_pos[level] = slot + 1;
    }

    // Snake-reverse odd rounds so end of round r is adjacent to start of round r-1.
    for (step_idx, lvl) in (0..=max_level).rev().enumerate() {
        if step_idx % 2 == 1 {
            let start = offsets[lvl];
            let end = start + round_counts[lvl];
            order[start..end].reverse();
        }
    }

    Some(SpatialSchedule { seed, order })
}

/// Compute Hilbert permutation of query points `[m, 2]` (ignoring non-finite coordinates
/// by placing them at the end).
pub fn hilbert_sort_queries(query: &[f64]) -> Vec<usize> {
    let m = query.len() / 2;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for i in 0..m {
        let x = query[i * 2];
        let y = query[i * 2 + 1];
        if x.is_finite() && y.is_finite() {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
    }

    let dx = max_x - min_x;
    let dy = max_y - min_y;
    let inv_dx = if dx > 0.0 && dx.is_finite() {
        1.0 / dx
    } else {
        0.0
    };
    let inv_dy = if dy > 0.0 && dy.is_finite() {
        1.0 / dy
    } else {
        0.0
    };

    let mut keys: Vec<(u64, usize)> = Vec::with_capacity(m);
    for i in 0..m {
        let x = query[i * 2];
        let y = query[i * 2 + 1];
        let key = if x.is_finite() && y.is_finite() {
            let qx = quantize_coord(x, min_x, inv_dx);
            let qy = quantize_coord(y, min_y, inv_dy);
            hilbert_index_32(qx, qy)
        } else {
            u64::MAX
        };
        keys.push((key, i));
    }
    keys.sort_unstable();
    keys.into_iter().map(|(_, idx)| idx).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hilbert_4x4_adjacency() {
        // Check that all consecutive steps on a 4x4 grid (top 2 bits of u32) have Manhattan distance 1.
        let mut pts: Vec<(u64, i32, i32)> = Vec::with_capacity(16);
        for x in 0..4u32 {
            for y in 0..4u32 {
                let h = hilbert_index_32(x << 30, y << 30);
                pts.push((h, x as i32, y as i32));
            }
        }
        pts.sort_unstable();
        for w in pts.windows(2) {
            let dist = (w[0].1 - w[1].1).abs() + (w[0].2 - w[1].2).abs();
            assert_eq!(dist, 1, "expected Manhattan distance 1 between {w:?}");
        }
    }

    #[test]
    fn test_spatial_schedule_dedup_and_collinear() {
        // Collinear points return None
        let collinear = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0];
        assert!(build_spatial_schedule(&collinear, 0.0, 3.0, 0.0, 3.0).is_none());

        // Duplicates reduce unique count cleanly
        let dups = [
            0.0, 0.0, 1.0, 0.0, 0.0, 0.0, // dup of 0
            0.5, 1.0, 1.0, 0.0, // dup of 1
        ];
        let sched = build_spatial_schedule(&dups, 0.0, 1.0, 0.0, 1.0);
        assert!(sched.is_some());
        if let Some(s) = sched {
            assert_eq!(s.order.len(), 0);
        }
    }
}
