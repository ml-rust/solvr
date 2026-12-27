//! The elliptic (Cauer) analog lowpass prototype.
//!
//! Follows Orfanidis, "Lecture Notes on Elliptic Filter Design" (2006). The
//! order, passband ripple and stopband attenuation fix the selectivity through
//! the degree equation. Zeros and poles then follow from the Jacobi elliptic
//! functions.

use std::f64::consts::{FRAC_PI_2, PI};

/// Zeros, poles and gain of an analog filter, as `(real, imaginary)` pairs.
pub(super) struct Zpk {
    pub zeros: Vec<(f64, f64)>,
    pub poles: Vec<(f64, f64)>,
    pub gain: f64,
}

/// The arithmetic-geometric mean.
fn agm(mut a: f64, mut b: f64) -> f64 {
    // Converges quadratically: 40 steps are far more than any input needs.
    for _ in 0..40 {
        if (a - b).abs() <= 1e-16 * a {
            break;
        }
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    a
}

/// The complete elliptic integral K, from its complementary modulus.
fn complete(kc: f64) -> f64 {
    FRAC_PI_2 / agm(1.0, kc)
}

/// Carlson's symmetric integral R_F.
fn carlson_rf(mut x: f64, mut y: f64, mut z: f64) -> f64 {
    loop {
        let mean = (x + y + z) / 3.0;
        let (dx, dy, dz) = (1.0 - x / mean, 1.0 - y / mean, 1.0 - z / mean);
        // The series error is of order six in the deviations.
        if dx.abs().max(dy.abs()).max(dz.abs()) < 1e-3 {
            let e2 = dx * dy - dz * dz;
            let e3 = dx * dy * dz;
            let series = 1.0 - e2 / 10.0 + e3 / 14.0 + e2 * e2 / 24.0 - 3.0 * e2 * e3 / 44.0;
            return series / mean.sqrt();
        }
        let (sx, sy, sz) = (x.sqrt(), y.sqrt(), z.sqrt());
        let lambda = sx * sy + sy * sz + sz * sx;
        (x, y, z) = (
            0.25 * (x + lambda),
            0.25 * (y + lambda),
            0.25 * (z + lambda),
        );
    }
}

/// The Jacobi functions (sn, cn, dn) at `u`, for modulus `k` and
/// complementary modulus `kc`, by descending Landen steps.
fn jacobi(u: f64, k: f64, kc: f64) -> (f64, f64, f64) {
    let mut a = vec![1.0];
    let mut c = vec![k];
    let mut b = kc;
    while c[c.len() - 1].abs() > 1e-17 * a[a.len() - 1] && a.len() < 40 {
        let last = a[a.len() - 1];
        a.push(0.5 * (last + b));
        c.push(0.5 * (last - b));
        b = (last * b).sqrt();
    }
    let n = a.len() - 1;
    let mut phi = (1u64 << n) as f64 * a[n] * u;
    for i in (1..=n).rev() {
        phi = 0.5 * (phi + (c[i] * phi.sin() / a[i]).asin());
    }
    let (sn, cn) = phi.sin_cos();
    // No cancellation, unlike 1 - k^2 sn^2.
    let dn = (kc * kc + k * k * cn * cn).sqrt();
    (sn, cn, dn)
}

/// The modulus k and its complement for which an `order` filter has the
/// discrimination `k1`: the degree equation, solved through the nome.
fn selectivity(order: usize, k1: f64) -> (f64, f64) {
    let k1c = (1.0 - k1 * k1).sqrt();
    let q = (-PI * agm(1.0, k1c) / agm(1.0, k1) / order as f64).exp();
    let (mut even, mut odd, mut alternating) = (1.0, 1.0, 1.0);
    for m in 1..200 {
        let square = 2.0 * q.powi(m * m);
        even += square;
        alternating += if m % 2 == 0 { square } else { -square };
        odd += q.powi(m * (m + 1));
        if square < 1e-18 {
            break;
        }
    }
    let ratio: f64 = odd / even;
    let complement: f64 = alternating / even;
    (4.0 * q.sqrt() * ratio * ratio, complement * complement)
}

/// The prototype of an `order` filter with `rp` dB of passband ripple up to
/// 1 rad/s and `rs` dB of stopband attenuation, `0 < rp < rs`.
pub(super) fn prototype(order: usize, rp: f64, rs: f64) -> Zpk {
    // expm1 keeps a ripple of a few micro-decibels exact.
    let ripple = |db: f64| (db * std::f64::consts::LN_10 / 10.0).exp_m1().sqrt();
    let eps = ripple(rp);
    if order == 1 {
        return Zpk {
            zeros: vec![],
            poles: vec![(-1.0 / eps, 0.0)],
            gain: 1.0 / eps,
        };
    }
    let k1 = eps / ripple(rs);
    let (k, kc) = selectivity(order, k1);
    let quarter = complete(kc);

    // v0 solves sc(v0 N K1 / K, k1') = 1 / eps.
    let (sin, cos) = (1.0 / eps).atan().sin_cos();
    let arc = sin * carlson_rf(cos * cos, cos * cos + k1 * k1 * sin * sin, 1.0);
    let k1c = (1.0 - k1 * k1).sqrt();
    let v0 = quarter * arc / (order as f64 * complete(k1c));
    let (sv, cv, dv) = jacobi(v0, kc, k);

    let mut zeros = Vec::with_capacity(order);
    let mut poles = Vec::with_capacity(order);
    let mut gain = 1.0;
    for j in (1 - order % 2..order).step_by(2) {
        let (s, c, d) = jacobi(j as f64 * quarter / order as f64, k, kc);
        let scale = 1.0 / (1.0 - (d * sv) * (d * sv));
        let pole = (-c * d * sv * cv * scale, s * dv * scale);
        if j == 0 {
            poles.push((pole.0, 0.0));
            gain *= -pole.0;
            continue;
        }
        let zero = 1.0 / (k * s);
        zeros.extend([(0.0, zero), (0.0, -zero)]);
        poles.extend([pole, (pole.0, -pole.1)]);
        gain *= (pole.0 * pole.0 + pole.1 * pole.1) / (zero * zero);
    }
    if order.is_multiple_of(2) {
        // An even order starts at the bottom of its ripple.
        gain /= (1.0 + eps * eps).sqrt();
    }
    Zpk { zeros, poles, gain }
}
