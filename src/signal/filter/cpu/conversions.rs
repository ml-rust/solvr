//! CPU implementation of filter conversions.
//!
//! Some conversions (sos2tf, zpk2sos, sos2zpk) are CPU-only because they involve
//! inherently sequential algorithms (pole/zero pairing, quadratic root finding)
//! with tiny data sizes (n_sections typically 1-10, each 6 floats) where GPU
//! transfer overhead far exceeds the computation time.

use crate::DType;
use crate::common::{host_f64, in_dtype, tensor_of};
use crate::signal::filter::impl_generic::{tf2zpk_impl, zpk2tf_impl};
use crate::signal::filter::traits::conversions::{FilterConversions, SosPairing};
use crate::signal::filter::types::{SosFilter, TransferFunction, ZpkFilter};
use numr::error::{Error, Result};
use numr::runtime::cpu::{CpuClient, CpuRuntime};
use numr::tensor::Tensor;

/// Complex number represented as (real, imaginary) tuple.
type Complex = (f64, f64);

/// Pair of complex numbers (for pole/zero pairing in biquad sections).
type ComplexPair = (Complex, Complex);

impl FilterConversions<CpuRuntime> for CpuClient {
    fn tf2zpk(&self, tf: &TransferFunction<CpuRuntime>) -> Result<ZpkFilter<CpuRuntime>> {
        zpk_in(&tf2zpk_impl(self, &tf_in(tf, DType::F64)?)?, tf.b.dtype())
    }

    fn zpk2tf(&self, zpk: &ZpkFilter<CpuRuntime>) -> Result<TransferFunction<CpuRuntime>> {
        let wide = zpk_in(zpk, DType::F64)?;
        tf_in(&zpk2tf_impl(self, &wide)?, zpk.poles_real.dtype())
    }

    fn tf2sos(
        &self,
        tf: &TransferFunction<CpuRuntime>,
        pairing: Option<SosPairing>,
    ) -> Result<SosFilter<CpuRuntime>> {
        let zpk = tf2zpk_impl(self, &tf_in(tf, DType::F64)?)?;
        let sos = self.zpk2sos(&zpk, pairing)?;
        Ok(SosFilter::new(in_dtype(&sos.sections, tf.b.dtype())?))
    }

    fn sos2tf(&self, sos: &SosFilter<CpuRuntime>) -> Result<TransferFunction<CpuRuntime>> {
        sos2tf_cpu(self, sos)
    }

    fn zpk2sos(
        &self,
        zpk: &ZpkFilter<CpuRuntime>,
        pairing: Option<SosPairing>,
    ) -> Result<SosFilter<CpuRuntime>> {
        zpk2sos_cpu(zpk, pairing)
    }

    fn sos2zpk(&self, sos: &SosFilter<CpuRuntime>) -> Result<ZpkFilter<CpuRuntime>> {
        sos2zpk_cpu(sos)
    }
}

/// `tf` in `dtype`. The conversions work in 64 bits, whatever they take and return.
fn tf_in(tf: &TransferFunction<CpuRuntime>, dtype: DType) -> Result<TransferFunction<CpuRuntime>> {
    Ok(TransferFunction::new(
        in_dtype(&tf.b, dtype)?,
        in_dtype(&tf.a, dtype)?,
    ))
}

fn zpk_in(zpk: &ZpkFilter<CpuRuntime>, dtype: DType) -> Result<ZpkFilter<CpuRuntime>> {
    Ok(ZpkFilter::new(
        in_dtype(&zpk.zeros_real, dtype)?,
        in_dtype(&zpk.zeros_imag, dtype)?,
        in_dtype(&zpk.poles_real, dtype)?,
        in_dtype(&zpk.poles_imag, dtype)?,
        zpk.gain,
    ))
}

// ============================================================================
// CPU-only SOS conversion implementations
// ============================================================================

/// Convert second-order sections to transfer function (CPU-only).
///
/// This involves iterative polynomial multiplication which is inherently sequential
/// and operates on tiny data (n_sections * 6 coefficients).
fn sos2tf_cpu(
    client: &CpuClient,
    sos: &SosFilter<CpuRuntime>,
) -> Result<TransferFunction<CpuRuntime>> {
    use numr::algorithm::polynomial::PolynomialAlgorithms;

    let n_sections = sos.num_sections();
    let device = sos.sections.device();
    let dtype = sos.sections.dtype();

    if n_sections == 0 {
        return Ok(TransferFunction::new(
            tensor_of(&[1.0], &[1], dtype, device)?,
            tensor_of(&[1.0], &[1], dtype, device)?,
        ));
    }

    // Get all section data at once (API boundary)
    let sections_data: Vec<f64> = host_f64(&sos.sections)?;

    // Start with first section [b0, b1, b2, a0, a1, a2]
    let mut b = Tensor::from_slice(&sections_data[0..3], &[3], device)?;
    let mut a = Tensor::from_slice(&sections_data[3..6], &[3], device)?;

    // Multiply by remaining sections
    for i in 1..n_sections {
        let offset = i * 6;
        let bi = Tensor::from_slice(&sections_data[offset..offset + 3], &[3], device)?;
        let ai = Tensor::from_slice(&sections_data[offset + 3..offset + 6], &[3], device)?;

        // Flip to ascending order for polymul, then flip back
        let b_asc = b.flip(0)?.contiguous()?;
        let bi_asc = bi.flip(0)?.contiguous()?;
        let b_new_asc = client.polymul(&b_asc, &bi_asc)?;
        b = b_new_asc.flip(0)?.contiguous()?;

        let a_asc = a.flip(0)?.contiguous()?;
        let ai_asc = ai.flip(0)?.contiguous()?;
        let a_new_asc = client.polymul(&a_asc, &ai_asc)?;
        a = a_new_asc.flip(0)?.contiguous()?;
    }

    tf_in(&TransferFunction::new(b, a), dtype)
}

/// Convert zeros, poles, gain to second-order sections (CPU-only).
///
/// This is the core conversion that pairs poles/zeros into biquad sections.
/// The pairing algorithm is inherently sequential.
fn zpk2sos_cpu(
    zpk: &ZpkFilter<CpuRuntime>,
    pairing: Option<SosPairing>,
) -> Result<SosFilter<CpuRuntime>> {
    let device = zpk.zeros_real.device();
    let dtype = zpk.poles_real.dtype();

    let n = zpk.num_poles().max(zpk.num_zeros());
    if n == 0 {
        // Just a gain
        let sections = tensor_of(&[zpk.gain, 0.0, 0.0, 1.0, 0.0, 0.0], &[1, 6], dtype, device)?;
        return Ok(SosFilter::new(sections));
    }

    // Get poles and zeros as vectors (API boundary - small data)
    let mut zeros = Roots::split(&host_f64(&zpk.zeros_real)?, &host_f64(&zpk.zeros_imag)?)?;
    let mut poles = Roots::split(&host_f64(&zpk.poles_real)?, &host_f64(&zpk.poles_imag)?)?;
    zeros.pad_with_origin(n);
    poles.pad_with_origin(n);

    let mut pairs: Vec<(ComplexPair, ComplexPair)> = Vec::with_capacity(n.div_ceil(2));
    let mut odd = None;
    if n % 2 == 1 {
        if pairing == Some(SosPairing::KeepOdd) {
            // An odd count leaves a real pole and a real zero: the section of
            // order one.
            if let Some(p) = poles.take_real(nearest_circle)
                && let Some(z) = zeros.take_real(|z| (z - p).abs())
            {
                odd = Some((((z, 0.0), ORIGIN), ((p, 0.0), ORIGIN)));
            }
        } else {
            zeros.real.push(0.0);
            poles.real.push(0.0);
        }
    }
    // The pole nearest the unit circle rings loudest: it gets first choice of
    // zero, the one nearest to it, and the last place in the cascade.
    while let Some(pole) = poles.take_pair_by(|p| nearest_circle(p.0.hypot(p.1))) {
        let near = pole.0;
        let zero = zeros
            .take_pair_by(|z| (z.0 - near.0).hypot(z.1.abs() - near.1.abs()))
            .unwrap_or((ORIGIN, ORIGIN));
        pairs.push((zero, pole));
    }
    pairs.extend(odd);
    pairs.reverse();

    // Build sections
    let mut sections_data = Vec::with_capacity(pairs.len() * 6);
    for (i, &((z1, z2), (p1, p2))) in pairs.iter().enumerate() {
        let (b0, b1, b2, a0, a1, a2) = biquad_coeffs(z1, z2, p1, p2);

        // Distribute gain (put it all in first section)
        let scale = if i == 0 { zpk.gain } else { 1.0 };

        sections_data.extend_from_slice(&[b0 * scale, b1 * scale, b2 * scale, a0, a1, a2]);
    }

    let sections = tensor_of(&sections_data, &[pairs.len(), 6], dtype, device)?;
    Ok(SosFilter::new(sections))
}

/// Convert second-order sections to zeros, poles, gain (CPU-only).
///
/// This involves quadratic root finding for each section.
fn sos2zpk_cpu(sos: &SosFilter<CpuRuntime>) -> Result<ZpkFilter<CpuRuntime>> {
    let n_sections = sos.num_sections();
    let device = sos.sections.device();
    let dtype = sos.sections.dtype();

    if n_sections == 0 {
        return Ok(ZpkFilter::new(
            Tensor::zeros(&[0], dtype, device)?,
            Tensor::zeros(&[0], dtype, device)?,
            Tensor::zeros(&[0], dtype, device)?,
            Tensor::zeros(&[0], dtype, device)?,
            1.0,
        ));
    }

    // Get all section data at once (API boundary)
    let sections_data: Vec<f64> = host_f64(&sos.sections)?;

    let mut zeros = Vec::new();
    let mut poles = Vec::new();
    let mut gain = 1.0;

    for section in sections_data.as_chunks::<6>().0 {
        let (b, a) = section.split_at(3);
        if a[0] == 0.0 {
            return Err(Error::InvalidArgument {
                arg: "sos",
                reason: "Leading denominator coefficient cannot be zero".to_string(),
            });
        }
        // In powers of z the section is (b0 z^2 + b1 z + b2) / (a0 z^2 + a1 z + a2).
        let (lead, roots) = quadratic_roots(b[0], b[1], b[2]);
        gain *= lead / a[0];
        zeros.extend(roots);
        poles.extend(quadratic_roots(a[0], a[1], a[2]).1);
    }

    // A section of order below two holds a zero and a pole at the origin,
    // which cancel.
    while let Some(z) = zeros.iter().position(|&z| z == ORIGIN)
        && let Some(p) = poles.iter().position(|&p| p == ORIGIN)
    {
        zeros.remove(z);
        poles.remove(p);
    }

    let part = |roots: &[Complex], pick: fn(&Complex) -> f64| {
        let values: Vec<f64> = roots.iter().map(pick).collect();
        tensor_of(&values, &[values.len()], dtype, device)
    };
    Ok(ZpkFilter::new(
        part(&zeros, |z| z.0)?,
        part(&zeros, |z| z.1)?,
        part(&poles, |p| p.0)?,
        part(&poles, |p| p.1)?,
        gain,
    ))
}

// ============================================================================
// Helper functions
// ============================================================================

const ORIGIN: Complex = (0.0, 0.0);

/// The leading nonzero coefficient of `a z^2 + b z + c`, 0 with none, and its
/// roots.
fn quadratic_roots(a: f64, b: f64, c: f64) -> (f64, Vec<Complex>) {
    if a == 0.0 {
        return if b == 0.0 {
            (c, vec![])
        } else {
            (b, vec![(-c / b + 0.0, 0.0)])
        };
    }
    let half = -0.5 * b / a;
    let product = c / a;
    let disc = half * half - product;
    let roots = if disc < 0.0 {
        let im = (-disc).sqrt();
        vec![(half, im), (half, -im)]
    } else {
        // The larger root first: the other follows without cancellation.
        let large = half + disc.sqrt().copysign(half);
        let small = if large == 0.0 { 0.0 } else { product / large };
        vec![(large + 0.0, 0.0), (small + 0.0, 0.0)]
    };
    (a, roots)
}

/// How far a pole's magnitude is from the unit circle.
fn nearest_circle(magnitude: f64) -> f64 {
    (1.0 - magnitude.abs()).abs()
}

/// The roots of a real polynomial: conjugate pairs, held by the root above the
/// real axis, and real roots.
struct Roots {
    complex: Vec<Complex>,
    real: Vec<f64>,
}

impl Roots {
    fn split(re: &[f64], im: &[f64]) -> Result<Self> {
        let mut above = Vec::new();
        let mut below = Vec::new();
        let mut real = Vec::new();
        for (&re, &im) in re.iter().zip(im) {
            let size = re.hypot(im).max(1.0);
            if im.abs() <= 1e-10 * size {
                real.push(re);
            } else if im > 0.0 {
                above.push((re, im));
            } else {
                below.push((re, -im));
            }
        }
        // Each root above the axis takes the nearest mirror image below it.
        for &(re, im) in &above {
            let gap = |q: &Complex| (q.0 - re).hypot(q.1 - im);
            let mate = below
                .iter()
                .enumerate()
                .min_by(|a, b| gap(a.1).total_cmp(&gap(b.1)))
                .map(|(i, q)| (i, gap(q)));
            match mate {
                Some((i, gap)) if gap <= 1e-6 * re.hypot(im).max(1.0) => {
                    below.swap_remove(i);
                }
                _ => return Err(unpaired(re, im)),
            }
        }
        if let Some(&(re, im)) = below.first() {
            return Err(unpaired(re, -im));
        }
        Ok(Self {
            complex: above,
            real,
        })
    }

    /// Adds roots at the origin up to `n` roots.
    fn pad_with_origin(&mut self, n: usize) {
        let count = 2 * self.complex.len() + self.real.len();
        self.real.extend(std::iter::repeat_n(0.0, n - count));
    }

    /// Removes the real root of the least `cost`.
    fn take_real(&mut self, cost: impl Fn(f64) -> f64) -> Option<f64> {
        let (i, _) = self
            .real
            .iter()
            .enumerate()
            .min_by(|a, b| cost(*a.1).total_cmp(&cost(*b.1)))?;
        Some(self.real.swap_remove(i))
    }

    /// Removes the root of the least `cost` and its partner: its conjugate,
    /// or the real root of the next least cost.
    fn take_pair_by(&mut self, cost: impl Fn(Complex) -> f64) -> Option<ComplexPair> {
        let on_axis = |r: f64| cost((r, 0.0));
        let best_real = self.real.iter().map(|&r| on_axis(r)).min_by(f64::total_cmp);
        let best_complex = self
            .complex
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, cost(p)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        match (best_complex, best_real) {
            (Some((i, c)), real) if real.is_none_or(|r| c <= r) => {
                let (re, im) = self.complex.swap_remove(i);
                Some(((re, im), (re, -im)))
            }
            _ => {
                let first = self.take_real(on_axis)?;
                let second = self.take_real(on_axis).unwrap_or(0.0);
                Some(((first, 0.0), (second, 0.0)))
            }
        }
    }
}

fn unpaired(re: f64, im: f64) -> Error {
    Error::InvalidArgument {
        arg: "zpk",
        reason: format!("The complex root {re} + {im}i has no conjugate"),
    }
}

/// Compute biquad coefficients from a zero pair and pole pair.
fn biquad_coeffs(
    z1: (f64, f64),
    z2: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
) -> (f64, f64, f64, f64, f64, f64) {
    let (z1_re, z1_im) = z1;
    let (z2_re, z2_im) = z2;

    let b0 = 1.0;
    let b1 = -(z1_re + z2_re);
    let b2 = z1_re * z2_re - z1_im * z2_im;

    let (p1_re, p1_im) = p1;
    let (p2_re, p2_im) = p2;

    let a0 = 1.0;
    let a1 = -(p1_re + p2_re);
    let a2 = p1_re * p2_re - p1_im * p2_im;

    (b0, b1, b2, a0, a1, a2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::CpuDevice;

    fn setup() -> (CpuClient, CpuDevice) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (client, device)
    }

    #[test]
    fn test_tf2zpk_simple() {
        let (client, device) = setup();

        // Simple lowpass: H(z) = 1 / (1 - 0.5z^-1)
        // Pole at z = 0.5
        use numr::tensor::Tensor;

        let b = Tensor::<CpuRuntime>::from_slice(&[1.0f64], &[1], &device).unwrap();
        let a = Tensor::<CpuRuntime>::from_slice(&[1.0f64, -0.5], &[2], &device).unwrap();
        let tf = TransferFunction::new(b, a);

        let zpk = client.tf2zpk(&tf).unwrap();

        assert_eq!(zpk.num_zeros(), 0);
        assert_eq!(zpk.num_poles(), 1);

        let poles_re: Vec<f64> = zpk.poles_real.to_vec();
        assert!((poles_re[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_zpk2tf_roundtrip() {
        let (client, device) = setup();
        use numr::tensor::Tensor;

        // Create a simple filter
        let b = Tensor::<CpuRuntime>::from_slice(&[1.0f64, -1.0], &[2], &device).unwrap();
        let a = Tensor::<CpuRuntime>::from_slice(&[1.0f64, -0.9], &[2], &device).unwrap();
        let tf_orig = TransferFunction::new(b, a);

        // Convert to ZPK and back
        let zpk = client.tf2zpk(&tf_orig).unwrap();
        let tf_back = client.zpk2tf(&zpk).unwrap();

        let b_orig: Vec<f64> = tf_orig.b.to_vec();
        let b_back: Vec<f64> = tf_back.b.to_vec();

        // Normalize for comparison
        let scale = b_orig[0] / b_back[0];
        for i in 0..b_orig.len() {
            assert!((b_orig[i] - b_back[i] * scale).abs() < 1e-6);
        }
    }

    #[test]
    fn test_tf2sos() {
        let (client, device) = setup();
        use numr::tensor::Tensor;

        // 4th order filter (2 biquad sections)
        let b =
            Tensor::<CpuRuntime>::from_slice(&[0.1, 0.4, 0.6, 0.4, 0.1], &[5], &device).unwrap();
        let a = Tensor::<CpuRuntime>::from_slice(&[1.0, -0.8, 0.64, -0.256, 0.0625], &[5], &device)
            .unwrap();
        let tf = TransferFunction::new(b, a);

        let sos = client.tf2sos(&tf, None).unwrap();

        // Should have 2 sections for 4th order
        assert_eq!(sos.num_sections(), 2);
        assert_eq!(sos.sections.shape(), &[2, 6]);
    }
}
