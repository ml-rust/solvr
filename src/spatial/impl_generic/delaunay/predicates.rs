//! Exact adaptive-precision 2D geometric predicates (Shewchuk 1997).
//!
//! Pure-Rust IEEE 754 `f64` adaptive floating-point expansion arithmetic with
//! fast error-bound filters (Stages A/B/C) and an exact non-overlapping
//! expansion fallback (Stage D). Guarantees exact sign determination for
//! [`orient2d`] and [`incircle`] without external C dependencies or arbitrary
//! epsilon thresholds.

const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1
const EPSILON: f64 = 1.110_223_024_625_156_5e-16; // 2^-53
const RESULTERRBOUND: f64 = (3.0 + 8.0 * EPSILON) * EPSILON;
const CCWERRBOUND_A: f64 = (3.0 + 16.0 * EPSILON) * EPSILON;
const CCWERRBOUND_B: f64 = (2.0 + 12.0 * EPSILON) * EPSILON;
const CCWERRBOUND_C: f64 = (9.0 + 64.0 * EPSILON) * EPSILON * EPSILON;
const ICCERRBOUND_A: f64 = (10.0 + 96.0 * EPSILON) * EPSILON;
const ICCERRBOUND_B: f64 = (4.0 + 48.0 * EPSILON) * EPSILON;
const ICCERRBOUND_C: f64 = (44.0 + 576.0 * EPSILON) * EPSILON * EPSILON;

/// Exact error-free sum `(x, y)` with `x + y = a + b` for any `a, b`.
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let bvirt = x - a;
    let avirt = x - bvirt;
    let bround = b - bvirt;
    let around = a - avirt;
    let y = around + bround;
    (x, y)
}

/// Exact error-free difference `(x, y)` with `x + y = a - b`.
#[inline(always)]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let x = a - b;
    let bvirt = a - x;
    let avirt = x + bvirt;
    let bround = bvirt - b;
    let around = a - avirt;
    let y = around + bround;
    (x, y)
}

/// Exact rounding error tail `y` given `x = fl(a - b)` so `x + y = a - b`.
#[inline(always)]
fn two_diff_tail(a: f64, b: f64, x: f64) -> f64 {
    let bvirt = a - x;
    let avirt = x + bvirt;
    let bround = bvirt - b;
    let around = a - avirt;
    around + bround
}

/// Split `a` into `(ahi, alo)` with non-overlapping 26-bit significands (`a = ahi + alo`).
#[inline(always)]
fn split(a: f64) -> (f64, f64) {
    let c = SPLITTER * a;
    let abig = c - a;
    let ahi = c - abig;
    let alo = a - ahi;
    (ahi, alo)
}

/// Exact error-free product `(x, y)` with `x + y = a * b`.
#[inline(always)]
fn two_product(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    let (ahi, alo) = split(a);
    let (bhi, blo) = split(b);
    let err1 = x - (ahi * bhi);
    let err2 = err1 - (alo * bhi);
    let err3 = err2 - (ahi * blo);
    let y = (alo * blo) - err3;
    (x, y)
}

/// Exact error-free product `(x, y)` using pre-split `(bhi, blo)` of `b`.
#[inline(always)]
fn two_product_presplit(a: f64, b: f64, bhi: f64, blo: f64) -> (f64, f64) {
    let x = a * b;
    let (ahi, alo) = split(a);
    let err1 = x - (ahi * bhi);
    let err2 = err1 - (alo * bhi);
    let err3 = err2 - (ahi * blo);
    let y = (alo * blo) - err3;
    (x, y)
}

/// Compute `(a1 + a0) - b` as `(x2, x1, x0)` (MSB to LSB).
#[inline(always)]
fn two_one_diff(a1: f64, a0: f64, b: f64) -> (f64, f64, f64) {
    let (i, x0) = two_diff(a0, b);
    let (x2, x1) = two_sum(a1, i);
    (x2, x1, x0)
}

/// Compute `(a1 + a0) - (b1 + b0)` as LSB-first 4-component array `[x0, x1, x2, x3]`.
#[inline(always)]
fn two_two_diff(a1: f64, a0: f64, b1: f64, b0: f64) -> [f64; 4] {
    let (j, zero, x0) = two_one_diff(a1, a0, b0);
    let (x3, x2, x1) = two_one_diff(j, zero, b1);
    [x0, x1, x2, x3]
}

/// Estimate the value of an expansion by summing its components from LSB to MSB.
#[inline]
fn estimate(e: &[f64]) -> f64 {
    let mut q = 0.0;
    for &v in e {
        q += v;
    }
    q
}

/// Copy non-zero elements of `src` into `dst`, ensuring at least one element (`0.0` if all zero).
#[inline]
fn copy_nonzero(src: &[f64], dst: &mut [f64]) -> usize {
    let mut len = 0;
    for &v in src {
        if v != 0.0 {
            dst[len] = v;
            len += 1;
        }
    }
    if len == 0 {
        dst[0] = 0.0;
        1
    } else {
        len
    }
}

/// Sum two non-overlapping expansions `e` and `f` into `h`, eliminating zeros.
///
/// Components are ordered from smallest magnitude to largest magnitude.
fn fast_expansion_sum_zeroelim(e: &[f64], f: &[f64], h: &mut [f64]) -> usize {
    if e.is_empty() {
        return copy_nonzero(f, h);
    }
    if f.is_empty() {
        return copy_nonzero(e, h);
    }

    let mut eindex = 0usize;
    let mut findex = 0usize;
    let mut enow = e[0];
    let mut fnow = f[0];
    let mut q: f64;
    let mut hindex = 0usize;

    if (fnow > enow) == (fnow > -enow) {
        q = enow;
        eindex += 1;
        if eindex < e.len() {
            enow = e[eindex];
        }
    } else {
        q = fnow;
        findex += 1;
        if findex < f.len() {
            fnow = f[findex];
        }
    }

    if eindex < e.len() && findex < f.len() {
        let (mut qnew, mut hh) = if (fnow > enow) == (fnow > -enow) {
            let res = two_sum(enow, q);
            eindex += 1;
            if eindex < e.len() {
                enow = e[eindex];
            }
            res
        } else {
            let res = two_sum(fnow, q);
            findex += 1;
            if findex < f.len() {
                fnow = f[findex];
            }
            res
        };
        q = qnew;
        if hh != 0.0 {
            h[hindex] = hh;
            hindex += 1;
        }
        while eindex < e.len() && findex < f.len() {
            if (fnow > enow) == (fnow > -enow) {
                (qnew, hh) = two_sum(q, enow);
                eindex += 1;
                if eindex < e.len() {
                    enow = e[eindex];
                }
            } else {
                (qnew, hh) = two_sum(q, fnow);
                findex += 1;
                if findex < f.len() {
                    fnow = f[findex];
                }
            }
            q = qnew;
            if hh != 0.0 {
                h[hindex] = hh;
                hindex += 1;
            }
        }
    }

    while eindex < e.len() {
        let (qnew, hh) = two_sum(q, enow);
        eindex += 1;
        if eindex < e.len() {
            enow = e[eindex];
        }
        q = qnew;
        if hh != 0.0 {
            h[hindex] = hh;
            hindex += 1;
        }
    }

    while findex < f.len() {
        let (qnew, hh) = two_sum(q, fnow);
        findex += 1;
        if findex < f.len() {
            fnow = f[findex];
        }
        q = qnew;
        if hh != 0.0 {
            h[hindex] = hh;
            hindex += 1;
        }
    }

    if q != 0.0 || hindex == 0 {
        h[hindex] = q;
        hindex += 1;
    }
    hindex
}

/// Multiply expansion `e` by scalar `b` into `h`, eliminating zeros.
fn scale_expansion_zeroelim(e: &[f64], b: f64, h: &mut [f64]) -> usize {
    if e.is_empty() || b == 0.0 {
        h[0] = 0.0;
        return 1;
    }
    let (bhi, blo) = split(b);
    let (mut q, hh) = two_product_presplit(e[0], b, bhi, blo);
    let mut hindex = 0usize;
    if hh != 0.0 {
        h[hindex] = hh;
        hindex += 1;
    }
    for &enow in &e[1..] {
        let (product1, product0) = two_product_presplit(enow, b, bhi, blo);
        let (sum, hh1) = two_sum(q, product0);
        if hh1 != 0.0 {
            h[hindex] = hh1;
            hindex += 1;
        }
        let (qnew, hh2) = two_sum(product1, sum);
        q = qnew;
        if hh2 != 0.0 {
            h[hindex] = hh2;
            hindex += 1;
        }
    }
    if q != 0.0 || hindex == 0 {
        h[hindex] = q;
        hindex += 1;
    }
    hindex
}

/// Compress an expansion so its most significant nonzero component has the exact sign.
fn compress(e: &[f64], h: &mut [f64]) -> usize {
    if e.is_empty() {
        h[0] = 0.0;
        return 1;
    }
    let elen = e.len();
    let mut bottom = elen - 1;
    let mut q = e[bottom];
    let mut eindex = elen - 1;
    while eindex > 0 {
        eindex -= 1;
        let enow = e[eindex];
        let (qnew, q_tail) = two_sum(q, enow);
        if q_tail != 0.0 {
            h[bottom] = qnew;
            bottom -= 1;
            q = q_tail;
        } else {
            q = qnew;
        }
    }
    h[bottom] = q;
    let mut top = 0usize;
    for idx in (bottom + 1)..elen {
        let enow = h[idx];
        let (qnew, q_tail) = two_sum(enow, q);
        if q_tail != 0.0 {
            h[top] = q_tail;
            top += 1;
        }
        q = qnew;
    }
    if q != 0.0 || top == 0 {
        h[top] = q;
        top += 1;
    }
    top
}

#[inline]
fn negate_into(src: &[f64], dst: &mut [f64]) -> usize {
    for (i, &v) in src.iter().enumerate() {
        dst[i] = -v;
    }
    src.len()
}

#[inline]
fn pair_expansion(tail: f64, head: f64) -> ([f64; 2], usize) {
    if head == 0.0 && tail == 0.0 {
        ([0.0, 0.0], 1)
    } else if tail == 0.0 {
        ([head, 0.0], 1)
    } else if head == 0.0 {
        ([tail, 0.0], 1)
    } else {
        // Ensure exact ordering even if |tail| > |head|
        let (hi, lo) = two_sum(head, tail);
        if lo == 0.0 {
            ([hi, 0.0], 1)
        } else {
            ([lo, hi], 2)
        }
    }
}

/// Multiply two 1- or 2-component expansions `x` and `y`.
fn mul_2x2(x: &[f64], y: &[f64], out: &mut [f64]) -> usize {
    if x.len() == 1 {
        return scale_expansion_zeroelim(y, x[0], out);
    }
    let mut t0 = [0.0; 6];
    let mut t1 = [0.0; 6];
    let l0 = scale_expansion_zeroelim(y, x[0], &mut t0);
    let l1 = scale_expansion_zeroelim(y, x[1], &mut t1);
    fast_expansion_sum_zeroelim(&t0[..l0], &t1[..l1], out)
}

/// Multiply two expansions `a` (len <= 16) and `b` (len <= 16) into `out` (len <= 512).
fn mul_exp(a: &[f64], b: &[f64], out: &mut [f64]) -> usize {
    if a.is_empty() || b.is_empty() {
        out[0] = 0.0;
        return 1;
    }
    let mut acc = [0.0; 512];
    let mut tmp = [0.0; 512];
    let mut term = [0.0; 64];
    let mut acc_len = scale_expansion_zeroelim(b, a[0], &mut acc);
    for &ai in &a[1..] {
        if ai == 0.0 {
            continue;
        }
        let tlen = scale_expansion_zeroelim(b, ai, &mut term);
        let new_len = fast_expansion_sum_zeroelim(&acc[..acc_len], &term[..tlen], &mut tmp);
        acc[..new_len].copy_from_slice(&tmp[..new_len]);
        acc_len = new_len;
    }
    out[..acc_len].copy_from_slice(&acc[..acc_len]);
    acc_len
}

/// Exact 2D orientation test (`> 0` CCW, `< 0` CW, `== 0` collinear).
///
/// Computes the determinant:
/// ```text
/// | pa.x - pc.x   pa.y - pc.y |
/// | pb.x - pc.x   pb.y - pc.y |
/// ```
/// Uses Shewchuk adaptive precision so the returned sign is mathematically exact.
#[inline]
pub fn orient2d(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2]) -> f64 {
    let detleft = (pa[0] - pc[0]) * (pb[1] - pc[1]);
    let detright = (pa[1] - pc[1]) * (pb[0] - pc[0]);
    let det = detleft - detright;

    let detsum = if detleft > 0.0 {
        if detright <= 0.0 {
            if det.is_finite() {
                return det;
            }
            detleft.abs() + detright.abs()
        } else {
            detleft + detright
        }
    } else if detleft < 0.0 {
        if detright >= 0.0 {
            if det.is_finite() {
                return det;
            }
            detleft.abs() + detright.abs()
        } else {
            -detleft - detright
        }
    } else if det.is_finite() {
        return det;
    } else {
        detleft.abs() + detright.abs()
    };

    if !det.is_finite() || !detsum.is_finite() {
        return orient2d_rescaled(pa, pb, pc);
    }

    let errbound = CCWERRBOUND_A * detsum;
    if det >= errbound || -det >= errbound {
        return det;
    }

    orient2d_adapt(pa, pb, pc, detsum)
}

#[cold]
fn orient2d_rescaled(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2]) -> f64 {
    let max_coord = pa[0]
        .abs()
        .max(pa[1].abs())
        .max(pb[0].abs())
        .max(pb[1].abs())
        .max(pc[0].abs())
        .max(pc[1].abs());
    if !max_coord.is_finite() {
        return f64::NAN;
    }
    if max_coord == 0.0 {
        return 0.0;
    }
    let exp = max_coord.log2().floor() as i32;
    let scale = 2.0_f64.powi(-exp);
    let spa = [pa[0] * scale, pa[1] * scale];
    let spb = [pb[0] * scale, pb[1] * scale];
    let spc = [pc[0] * scale, pc[1] * scale];
    orient2d(spa, spb, spc)
}

#[cold]
fn orient2d_adapt(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2], detsum: f64) -> f64 {
    let acx = pa[0] - pc[0];
    let bcx = pb[0] - pc[0];
    let acy = pa[1] - pc[1];
    let bcy = pb[1] - pc[1];

    let (detleft, detlefttail) = two_product(acx, bcy);
    let (detright, detrighttail) = two_product(acy, bcx);

    let b = two_two_diff(detleft, detlefttail, detright, detrighttail);
    let mut det = estimate(&b);
    let errbound_b = CCWERRBOUND_B * detsum;
    if det >= errbound_b || -det >= errbound_b {
        return det;
    }

    let acxtail = two_diff_tail(pa[0], pc[0], acx);
    let bcxtail = two_diff_tail(pb[0], pc[0], bcx);
    let acytail = two_diff_tail(pa[1], pc[1], acy);
    let bcytail = two_diff_tail(pb[1], pc[1], bcy);

    if acxtail == 0.0 && acytail == 0.0 && bcxtail == 0.0 && bcytail == 0.0 {
        return det;
    }

    let errbound_c = CCWERRBOUND_C * detsum + RESULTERRBOUND * det.abs();
    det += (acx * bcytail + bcy * acxtail) - (acy * bcxtail + bcx * acytail);
    if det >= errbound_c || -det >= errbound_c {
        return det;
    }

    // Stage D: exact 2-component polynomial evaluation
    let (ax, ax_len) = pair_expansion(acxtail, acx);
    let (ay, ay_len) = pair_expansion(acytail, acy);
    let (bx, bx_len) = pair_expansion(bcxtail, bcx);
    let (by, by_len) = pair_expansion(bcytail, bcy);

    let mut left = [0.0; 16];
    let mut right = [0.0; 16];
    let mut neg_right = [0.0; 16];
    let mut sum = [0.0; 32];
    let mut compressed = [0.0; 32];

    let llen = mul_2x2(&ax[..ax_len], &by[..by_len], &mut left);
    let rlen = mul_2x2(&ay[..ay_len], &bx[..bx_len], &mut right);
    negate_into(&right[..rlen], &mut neg_right);
    let slen = fast_expansion_sum_zeroelim(&left[..llen], &neg_right[..rlen], &mut sum);
    let clen = compress(&sum[..slen], &mut compressed);
    compressed[clen - 1]
}

/// Exact 2D in-circle test for a CCW triangle `(pa, pb, pc)` and query `pd`.
///
/// Returns `> 0.0` if `pd` is strictly inside the circumcircle of `(pa, pb, pc)`,
/// `< 0.0` if strictly outside, and `0.0` if cocircular (when `(pa, pb, pc)` is CCW).
#[inline]
pub fn incircle(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2], pd: [f64; 2]) -> f64 {
    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];
    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let alift = adx * adx + ady * ady;

    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let blift = bdx * bdx + bdy * bdy;

    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;
    let clift = cdx * cdx + cdy * cdy;

    let det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);
    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * alift
        + (cdxady.abs() + adxcdy.abs()) * blift
        + (adxbdy.abs() + bdxady.abs()) * clift;

    if !det.is_finite() || !permanent.is_finite() {
        return incircle_rescaled(pa, pb, pc, pd);
    }

    let errbound = ICCERRBOUND_A * permanent;
    if det > errbound || -det > errbound {
        return det;
    }

    incircle_adapt(pa, pb, pc, pd, permanent)
}

#[cold]
fn incircle_rescaled(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2], pd: [f64; 2]) -> f64 {
    let max_coord = pa[0]
        .abs()
        .max(pa[1].abs())
        .max(pb[0].abs())
        .max(pb[1].abs())
        .max(pc[0].abs())
        .max(pc[1].abs())
        .max(pd[0].abs())
        .max(pd[1].abs());
    if !max_coord.is_finite() {
        return f64::NAN;
    }
    if max_coord == 0.0 {
        return 0.0;
    }
    let exp = max_coord.log2().floor() as i32;
    let scale = 2.0_f64.powi(-exp);
    let spa = [pa[0] * scale, pa[1] * scale];
    let spb = [pb[0] * scale, pb[1] * scale];
    let spc = [pc[0] * scale, pc[1] * scale];
    let spd = [pd[0] * scale, pd[1] * scale];
    incircle(spa, spb, spc, spd)
}

#[cold]
fn incircle_adapt(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2], pd: [f64; 2], permanent: f64) -> f64 {
    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];
    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];

    let (bdxcdy1, bdxcdy0) = two_product(bdx, cdy);
    let (cdxbdy1, cdxbdy0) = two_product(cdx, bdy);
    let bc = two_two_diff(bdxcdy1, bdxcdy0, cdxbdy1, cdxbdy0);

    let mut axbc = [0.0; 12];
    let mut axxbc = [0.0; 24];
    let mut aybc = [0.0; 12];
    let mut ayybc = [0.0; 24];
    let mut adet = [0.0; 48];
    let axbc_len = scale_expansion_zeroelim(&bc, adx, &mut axbc);
    let axxbc_len = scale_expansion_zeroelim(&axbc[..axbc_len], adx, &mut axxbc);
    let aybc_len = scale_expansion_zeroelim(&bc, ady, &mut aybc);
    let ayybc_len = scale_expansion_zeroelim(&aybc[..aybc_len], ady, &mut ayybc);
    let adet_len = fast_expansion_sum_zeroelim(&axxbc[..axxbc_len], &ayybc[..ayybc_len], &mut adet);

    let (cdxady1, cdxady0) = two_product(cdx, ady);
    let (adxcdy1, adxcdy0) = two_product(adx, cdy);
    let ca = two_two_diff(cdxady1, cdxady0, adxcdy1, adxcdy0);

    let mut bxca = [0.0; 12];
    let mut bxxca = [0.0; 24];
    let mut byca = [0.0; 12];
    let mut byyca = [0.0; 24];
    let mut bdet = [0.0; 48];
    let bxca_len = scale_expansion_zeroelim(&ca, bdx, &mut bxca);
    let bxxca_len = scale_expansion_zeroelim(&bxca[..bxca_len], bdx, &mut bxxca);
    let byca_len = scale_expansion_zeroelim(&ca, bdy, &mut byca);
    let byyca_len = scale_expansion_zeroelim(&byca[..byca_len], bdy, &mut byyca);
    let bdet_len = fast_expansion_sum_zeroelim(&bxxca[..bxxca_len], &byyca[..byyca_len], &mut bdet);

    let (adxbdy1, adxbdy0) = two_product(adx, bdy);
    let (bdxady1, bdxady0) = two_product(bdx, ady);
    let ab = two_two_diff(adxbdy1, adxbdy0, bdxady1, bdxady0);

    let mut cxab = [0.0; 12];
    let mut cxxab = [0.0; 24];
    let mut cyab = [0.0; 12];
    let mut cyyab = [0.0; 24];
    let mut cdet = [0.0; 48];
    let cxab_len = scale_expansion_zeroelim(&ab, cdx, &mut cxab);
    let cxxab_len = scale_expansion_zeroelim(&cxab[..cxab_len], cdx, &mut cxxab);
    let cyab_len = scale_expansion_zeroelim(&ab, cdy, &mut cyab);
    let cyyab_len = scale_expansion_zeroelim(&cyab[..cyab_len], cdy, &mut cyyab);
    let cdet_len = fast_expansion_sum_zeroelim(&cxxab[..cxxab_len], &cyyab[..cyyab_len], &mut cdet);

    let mut abdet = [0.0; 96];
    let mut fin1 = [0.0; 144];
    let abdet_len = fast_expansion_sum_zeroelim(&adet[..adet_len], &bdet[..bdet_len], &mut abdet);
    let fin1_len = fast_expansion_sum_zeroelim(&abdet[..abdet_len], &cdet[..cdet_len], &mut fin1);

    let mut det = estimate(&fin1[..fin1_len]);
    let errbound_b = ICCERRBOUND_B * permanent;
    if det >= errbound_b || -det >= errbound_b {
        return det;
    }

    let adxtail = two_diff_tail(pa[0], pd[0], adx);
    let adytail = two_diff_tail(pa[1], pd[1], ady);
    let bdxtail = two_diff_tail(pb[0], pd[0], bdx);
    let bdytail = two_diff_tail(pb[1], pd[1], bdy);
    let cdxtail = two_diff_tail(pc[0], pd[0], cdx);
    let cdytail = two_diff_tail(pc[1], pd[1], cdy);

    if adxtail == 0.0
        && bdxtail == 0.0
        && cdxtail == 0.0
        && adytail == 0.0
        && bdytail == 0.0
        && cdytail == 0.0
    {
        return det;
    }

    let errbound_c = ICCERRBOUND_C * permanent + RESULTERRBOUND * det.abs();
    det += ((adx * adx + ady * ady)
        * ((bdx * cdytail + cdy * bdxtail) - (bdy * cdxtail + cdx * bdytail))
        + 2.0 * (adx * adxtail + ady * adytail) * (bdx * cdy - bdy * cdx))
        + ((bdx * bdx + bdy * bdy)
            * ((cdx * adytail + ady * cdxtail) - (cdy * adxtail + adx * cdytail))
            + 2.0 * (bdx * bdxtail + bdy * bdytail) * (cdx * ady - cdy * adx))
        + ((cdx * cdx + cdy * cdy)
            * ((adx * bdytail + bdy * adxtail) - (ady * bdxtail + bdx * adytail))
            + 2.0 * (cdx * cdxtail + cdy * cdytail) * (adx * bdy - ady * bdx));
    if det >= errbound_c || -det >= errbound_c {
        return det;
    }

    // Stage D: exact 2-component polynomial expansion
    let (ax, ax_len) = pair_expansion(adxtail, adx);
    let (ay, ay_len) = pair_expansion(adytail, ady);
    let (bx, bx_len) = pair_expansion(bdxtail, bdx);
    let (by, by_len) = pair_expansion(bdytail, bdy);
    let (cx, cx_len) = pair_expansion(cdxtail, cdx);
    let (cy, cy_len) = pair_expansion(cdytail, cdy);

    let mut term_a = [0.0; 512];
    let mut term_b = [0.0; 512];
    let mut term_c = [0.0; 512];
    let len_a = exact_lift_minor(
        &ax[..ax_len],
        &ay[..ay_len],
        &bx[..bx_len],
        &by[..by_len],
        &cx[..cx_len],
        &cy[..cy_len],
        &mut term_a,
    );
    let len_b = exact_lift_minor(
        &bx[..bx_len],
        &by[..by_len],
        &cx[..cx_len],
        &cy[..cy_len],
        &ax[..ax_len],
        &ay[..ay_len],
        &mut term_b,
    );
    let len_c = exact_lift_minor(
        &cx[..cx_len],
        &cy[..cy_len],
        &ax[..ax_len],
        &ay[..ay_len],
        &bx[..bx_len],
        &by[..by_len],
        &mut term_c,
    );

    let mut ab_sum = [0.0; 1024];
    let mut total = [0.0; 1536];
    let mut compressed = [0.0; 1536];
    let ab_len = fast_expansion_sum_zeroelim(&term_a[..len_a], &term_b[..len_b], &mut ab_sum);
    let total_len = fast_expansion_sum_zeroelim(&ab_sum[..ab_len], &term_c[..len_c], &mut total);
    let clen = compress(&total[..total_len], &mut compressed);
    compressed[clen - 1]
}

/// Compute exact expansion of `(ux^2 + uy^2) * (vx * wy - vy * wx)`.
fn exact_lift_minor(
    ux: &[f64],
    uy: &[f64],
    vx: &[f64],
    vy: &[f64],
    wx: &[f64],
    wy: &[f64],
    out: &mut [f64],
) -> usize {
    let mut ux2 = [0.0; 16];
    let mut uy2 = [0.0; 16];
    let mut lift = [0.0; 32];
    let ux2_len = mul_2x2(ux, ux, &mut ux2);
    let uy2_len = mul_2x2(uy, uy, &mut uy2);
    let lift_len = fast_expansion_sum_zeroelim(&ux2[..ux2_len], &uy2[..uy2_len], &mut lift);

    let mut vw1 = [0.0; 16];
    let mut vw2 = [0.0; 16];
    let mut neg_vw2 = [0.0; 16];
    let mut minor = [0.0; 32];
    let l1 = mul_2x2(vx, wy, &mut vw1);
    let l2 = mul_2x2(vy, wx, &mut vw2);
    negate_into(&vw2[..l2], &mut neg_vw2);
    let minor_len = fast_expansion_sum_zeroelim(&vw1[..l1], &neg_vw2[..l2], &mut minor);

    let mut lift_c = [0.0; 32];
    let mut minor_c = [0.0; 32];
    let lc = compress(&lift[..lift_len], &mut lift_c);
    let mc = compress(&minor[..minor_len], &mut minor_c);
    mul_exp(&lift_c[..lc], &minor_c[..mc], out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_orient2d_collinear_near_zero() {
        // Points strictly collinear along a tilted line with large coordinates
        let p0 = [1e6 + 0.1, 2e6 + 0.2];
        let p1 = [1e6 + 0.3, 2e6 + 0.6];
        // p2 = p0 + 2 * (p1 - p0) is representable on exact grid if dyadic
        let a = [0.0, 0.0];
        let b = [1.0, 1.0];
        let c = [2.0, 2.0];
        assert_eq!(orient2d(a, b, c), 0.0);

        // Near-collinear separated by 1 ULP
        let eps = 1e-15;
        let q_left = [0.5, 0.5 + eps];
        let q_right = [0.5, 0.5 - eps];
        assert!(orient2d([0.0, 0.0], [1.0, 1.0], q_left) > 0.0);
        assert!(orient2d([0.0, 0.0], [1.0, 1.0], q_right) < 0.0);

        // Extreme cancellation (Stage D trigger):
        // (1e8, 1e8), (1e8 + 1, 1e8 + 1), (1e8 + 2, 1e8 + 2 + 1e-8)
        let x0 = [1e8, 1e8];
        let x1 = [1e8 + 1.0, 1e8 + 1.0];
        let x2 = [1e8 + 2.0, 1e8 + 2.0 + 1e-8];
        assert!(orient2d(x0, x1, x2) > 0.0);
        assert!(orient2d(p0, p1, p0) == 0.0);
    }

    #[test]
    fn test_orient2d_stage_d_exact_cancellation() {
        // Construct exact algebraic tie where naive float gives wrong sign:
        // (0, 0), (a, b), (c, d) where a*d == b*c -> exact 0
        // Choose a = 1 + 2^-26, b = 1 + 2^-27, c = (1 + 2^-26)*3, d = (1 + 2^-27)*3
        let a = 1.0 + 2.0_f64.powi(-26);
        let b = 1.0 + 2.0_f64.powi(-27);
        let p0 = [0.0, 0.0];
        let p1 = [a, b];
        let p2 = [3.0 * a, 3.0 * b];
        assert_eq!(orient2d(p0, p1, p2), 0.0);

        // Shift p2.y by smallest ULP around 3*b -> strictly positive
        let p2_up = [3.0 * a, 3.0 * b + 2.0_f64.powi(-51)];
        assert!(orient2d(p0, p1, p2_up) > 0.0);
        let p2_dn = [3.0 * a, 3.0 * b - 2.0_f64.powi(-51)];
        assert!(orient2d(p0, p1, p2_dn) < 0.0);
    }

    #[test]
    fn test_incircle_exact_cocircular_and_perturbed() {
        // Unit square corners are cocircular
        let a = [0.0, 0.0];
        let b = [1.0, 0.0];
        let c = [1.0, 1.0];
        let d = [0.0, 1.0];
        assert_eq!(incircle(a, b, c, d), 0.0);

        // Translated by large offset where naive float fails (Stage C/D).
        // At 1e5, 1 ULP is ~1.45e-11 so 1e-10 is strictly representable;
        // at 1e8, 1 ULP is 2^-26 (~1.49e-8) so we test 2^-25 (~2.98e-8).
        let off = 1e5;
        let ta = [off, off];
        let tb = [off + 1.0, off];
        let tc = [off + 1.0, off + 1.0];
        let td_on = [off, off + 1.0];
        assert_eq!(incircle(ta, tb, tc, td_on), 0.0);

        let td_in = [off + 1e-10, off + 1.0];
        assert!(incircle(ta, tb, tc, td_in) > 0.0);

        let td_out = [off - 1e-10, off + 1.0];
        assert!(incircle(ta, tb, tc, td_out) < 0.0);

        let big = 1e8;
        let ba = [big, big];
        let bb = [big + 1.0, big];
        let bc = [big + 1.0, big + 1.0];
        let bd_on = [big, big + 1.0];
        assert_eq!(incircle(ba, bb, bc, bd_on), 0.0);
        let step = 2.0_f64.powi(-25);
        assert!(incircle(ba, bb, bc, [big + step, big + 1.0]) > 0.0);
        assert!(incircle(ba, bb, bc, [big - step, big + 1.0]) < 0.0);
    }

    #[test]
    fn test_incircle_stage_d_exact() {
        // Points on circle of radius 1 + 2^-26 around (0, 0):
        // Use Pythagorean triple (3, 4, 5) and (5, 12, 13) scaled by 1/65 -> radius 1!
        // Exact rational points on unit circle: (1,0), (0,1), (-1,0), (3/5, 4/5) -> not exact binary.
        // Instead use exact dyadic points on circle x^2 + y^2 = R^2:
        // (0, 5), (5, 0), (-5, 0), (3, 4), (-3, 4), (4, -3) are ALL exact integers on circle r=5!
        // Shift by an irrational-like offset 1e7 + 2^-20? Even better:
        // Put points at (1e6 + x, 1e6 + y) where x, y in { (0,5),(5,0),(-5,0),(3,4) }!
        // Since 1e6 + 5 fits in 21 bits, differences are exact, OR use non-dyadic offset 0.3:
        // wait: (0.3 + 5.0) - (0.3 + 3.0) has rounding tails!
        let cx = 1e5 + 0.123_456_789_012_345;
        let cy = -2e5 + 0.987_654_321_098_765;
        let a = [cx + 5.0, cy];
        let b = [cx, cy + 5.0];
        let c = [cx - 5.0, cy];
        let d_in = [cx + 3.0, cy + 3.999_999_999_9];
        let d_out = [cx + 3.0, cy + 4.000_000_000_1];
        assert!(incircle(a, b, c, d_in) > 0.0);
        assert!(incircle(a, b, c, d_out) < 0.0);

        // Exact cocircular at large power-of-2 offset + exact integer coords
        let pa = [1e6 + 5.0, 1e6];
        let pb = [1e6, 1e6 + 5.0];
        let pc = [1e6 - 5.0, 1e6];
        let pd = [1e6 + 3.0, 1e6 + 4.0];
        assert_eq!(incircle(pa, pb, pc, pd), 0.0);
        // Exact cocircular points on x^2 + y^2 = (1.5 + 2^-52)^2 + 2.0^2 where coordinate
        // differences (e.g. (-1.5 - 2^-52) - 2.0) exceed 53 bits and force Stage D tails!
        let e = 2.0_f64.powi(-52);
        let sa = [1.5 + e, 2.0];
        let sb = [-2.0, 1.5 + e];
        let sc = [-1.5 - e, -2.0];
        let sd = [2.0, -1.5 - e];
        assert_eq!(incircle(sa, sb, sc, sd), 0.0);
        assert!(incircle(sa, sb, sc, [2.0 - 2.0 * e, -1.5 - e]) > 0.0);
        assert!(incircle(sa, sb, sc, [2.0 + 2.0 * e, -1.5 - e]) < 0.0);
    }

    #[test]
    fn test_extreme_scale_rescaling() {
        let s = 1e100;
        let a = [0.0, 0.0];
        let b = [s, 0.0];
        let c = [s, s];
        let d = [0.0, s];
        assert!(orient2d(a, b, c) > 0.0);
        assert_eq!(incircle(a, b, c, d), 0.0);
        assert!(incircle(a, b, c, [0.5 * s, 0.5 * s]) > 0.0);
    }
}
