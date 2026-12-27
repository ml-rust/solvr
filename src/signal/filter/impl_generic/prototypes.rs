//! Analog prototype generation and IIR filter design.
//!
//! Generates analog lowpass prototype filters (cutoff = 1 rad/s) for:
//! - Butterworth (maximally flat magnitude)
//! - Chebyshev Type I (equiripple passband)
//! - Chebyshev Type II (equiripple stopband)
//! - Elliptic/Cauer (equiripple both bands)
//! - Bessel-Thomson (maximally flat group delay)

// Allow manual div_ceil and is_multiple_of for clarity in filter order calculations
#![allow(clippy::manual_div_ceil, clippy::manual_is_multiple_of)]
// Allow many arguments for filter design functions that match scipy's signature
#![allow(clippy::too_many_arguments)]
use crate::DType;

use super::bessel;
use super::bilinear::{bilinear_zpk_impl, prewarp};
use super::conversions::zpk2tf_impl;
use super::elliptic;
use super::freq_transform::{lp2bp_zpk_impl, lp2bs_zpk_impl, lp2hp_zpk_impl, lp2lp_zpk_impl};
use crate::signal::filter::traits::conversions::{FilterConversions, SosPairing};
use crate::signal::filter::traits::iir_design::{BesselNorm, IirDesignResult};
use crate::signal::filter::types::{AnalogPrototype, FilterOutput, FilterType};
use numr::algorithm::polynomial::PolynomialAlgorithms;
use numr::error::{Error, Result};
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use std::f64::consts::PI;

// ============================================================================
// Butterworth
// ============================================================================

/// Generate Butterworth analog prototype poles.
///
/// Poles are evenly distributed on the left half of the unit circle.
pub fn buttap_impl<R, C>(
    _client: &C,
    order: usize,
    device: &R::Device,
) -> Result<AnalogPrototype<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    if order == 0 {
        return Err(Error::InvalidArgument {
            arg: "order",
            reason: "Filter order must be > 0".to_string(),
        });
    }

    let n = order;

    // Butterworth poles: s_k = exp(j * π * (2k + n + 1) / (2n))
    // for k = 0, 1, ..., n-1
    // Only poles in left half-plane (Re(s) < 0)
    let mut poles_re = Vec::with_capacity(n);
    let mut poles_im = Vec::with_capacity(n);

    for k in 0..n {
        let angle = PI * (2 * k + n + 1) as f64 / (2 * n) as f64;
        poles_re.push(angle.cos());
        poles_im.push(angle.sin());
    }

    Ok(AnalogPrototype::new(
        Tensor::zeros(&[0], numr::dtype::DType::F64, device)?,
        Tensor::zeros(&[0], numr::dtype::DType::F64, device)?,
        Tensor::from_slice(&poles_re, &[n], device)?,
        Tensor::from_slice(&poles_im, &[n], device)?,
        1.0,
    ))
}

/// Design Butterworth digital filter.
pub fn butter_impl<R, C>(
    client: &C,
    order: usize,
    wn: &[f64],
    filter_type: FilterType,
    output: FilterOutput,
    device: &R::Device,
) -> Result<IirDesignResult<R>>
where
    R: Runtime<DType = DType>,
    C: FilterConversions<R>
        + PolynomialAlgorithms<R>
        + ScalarOps<R>
        + TensorOps<R>
        + RuntimeClient<R>,
{
    // Validate inputs
    validate_wn(wn, filter_type)?;

    // Generate analog prototype
    let proto = buttap_impl(client, order, device)?;

    // Design filter
    design_iir_filter(client, proto, wn, filter_type, output, device)
}

// ============================================================================
// Chebyshev Type I
// ============================================================================

/// Generate Chebyshev Type I analog prototype.
///
/// Has equiripple passband and monotonic stopband.
pub fn cheb1ap_impl<R, C>(
    _client: &C,
    order: usize,
    rp: f64,
    device: &R::Device,
) -> Result<AnalogPrototype<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    if order == 0 {
        return Err(Error::InvalidArgument {
            arg: "order",
            reason: "Filter order must be > 0".to_string(),
        });
    }

    if rp <= 0.0 {
        return Err(Error::InvalidArgument {
            arg: "rp",
            reason: "Passband ripple must be > 0 dB".to_string(),
        });
    }

    let n = order;

    // ε = sqrt(10^(rp/10) - 1)
    let eps = (10.0_f64.powf(rp / 10.0) - 1.0).sqrt();

    // sinh^(-1)(1/ε) / n
    let mu = (1.0 / eps).asinh() / n as f64;

    let mut poles_re = Vec::with_capacity(n);
    let mut poles_im = Vec::with_capacity(n);

    for k in 0..n {
        // θ_k = π(2k + 1) / (2n)
        let theta = PI * (2 * k + 1) as f64 / (2 * n) as f64;

        // s_k = -sinh(μ)·sin(θ_k) + j·cosh(μ)·cos(θ_k)
        poles_re.push(-mu.sinh() * theta.sin());
        poles_im.push(mu.cosh() * theta.cos());
    }

    let mut gain = 1.0;
    for i in 0..n {
        gain *= (poles_re[i] * poles_re[i] + poles_im[i] * poles_im[i]).sqrt();
    }
    if n % 2 == 0 {
        // An even order starts at the bottom of its ripple, an odd one at the top.
        gain /= (1.0 + eps * eps).sqrt();
    }

    Ok(AnalogPrototype::new(
        Tensor::zeros(&[0], numr::dtype::DType::F64, device)?,
        Tensor::zeros(&[0], numr::dtype::DType::F64, device)?,
        Tensor::from_slice(&poles_re, &[n], device)?,
        Tensor::from_slice(&poles_im, &[n], device)?,
        gain,
    ))
}

/// Design Chebyshev Type I digital filter.
pub fn cheby1_impl<R, C>(
    client: &C,
    order: usize,
    rp: f64,
    wn: &[f64],
    filter_type: FilterType,
    output: FilterOutput,
    device: &R::Device,
) -> Result<IirDesignResult<R>>
where
    R: Runtime<DType = DType>,
    C: FilterConversions<R>
        + PolynomialAlgorithms<R>
        + ScalarOps<R>
        + TensorOps<R>
        + RuntimeClient<R>,
{
    validate_wn(wn, filter_type)?;

    let proto = cheb1ap_impl(client, order, rp, device)?;
    design_iir_filter(client, proto, wn, filter_type, output, device)
}

// ============================================================================
// Chebyshev Type II
// ============================================================================

/// Generate Chebyshev Type II analog prototype.
///
/// Has monotonic passband and equiripple stopband.
pub fn cheb2ap_impl<R, C>(
    _client: &C,
    order: usize,
    rs: f64,
    device: &R::Device,
) -> Result<AnalogPrototype<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    if order == 0 {
        return Err(Error::InvalidArgument {
            arg: "order",
            reason: "Filter order must be > 0".to_string(),
        });
    }

    if rs <= 0.0 {
        return Err(Error::InvalidArgument {
            arg: "rs",
            reason: "Stopband attenuation must be > 0 dB".to_string(),
        });
    }

    let n = order;

    // δ = 1 / sqrt(10^(rs/10) - 1)
    let de = 1.0 / (10.0_f64.powf(rs / 10.0) - 1.0).sqrt();

    let mu = (1.0 / de).asinh() / n as f64;

    let mut poles_re = Vec::with_capacity(n);
    let mut poles_im = Vec::with_capacity(n);
    let mut zeros_re = Vec::new();
    let mut zeros_im = Vec::new();

    for k in 0..n {
        let theta = PI * (2 * k + 1) as f64 / (2 * n) as f64;

        // Poles
        let p_re = -mu.sinh() * theta.sin();
        let p_im = mu.cosh() * theta.cos();

        // Invert: s' = 1/s
        let mag_sq = p_re * p_re + p_im * p_im;
        poles_re.push(p_re / mag_sq);
        poles_im.push(-p_im / mag_sq);

        // Zeros at j / cos(θ) for k = 0, 1, ..., floor((n-1)/2)
        if theta.cos().abs() > 1e-10 && k < (n + 1) / 2 {
            let z_im = 1.0 / theta.cos();
            zeros_re.push(0.0);
            zeros_im.push(z_im);
            // Add conjugate
            zeros_re.push(0.0);
            zeros_im.push(-z_im);
        }
    }

    // Compute gain
    let mut num_prod = 1.0;
    for i in 0..zeros_re.len() {
        num_prod *= (zeros_re[i] * zeros_re[i] + zeros_im[i] * zeros_im[i]).sqrt();
    }

    let mut den_prod = 1.0;
    for i in 0..n {
        den_prod *= (poles_re[i] * poles_re[i] + poles_im[i] * poles_im[i]).sqrt();
    }

    // Unity gain at DC.
    let gain = den_prod / num_prod;

    Ok(AnalogPrototype::new(
        Tensor::from_slice(&zeros_re, &[zeros_re.len()], device)?,
        Tensor::from_slice(&zeros_im, &[zeros_im.len()], device)?,
        Tensor::from_slice(&poles_re, &[n], device)?,
        Tensor::from_slice(&poles_im, &[n], device)?,
        gain,
    ))
}

/// Design Chebyshev Type II digital filter.
pub fn cheby2_impl<R, C>(
    client: &C,
    order: usize,
    rs: f64,
    wn: &[f64],
    filter_type: FilterType,
    output: FilterOutput,
    device: &R::Device,
) -> Result<IirDesignResult<R>>
where
    R: Runtime<DType = DType>,
    C: FilterConversions<R>
        + PolynomialAlgorithms<R>
        + ScalarOps<R>
        + TensorOps<R>
        + RuntimeClient<R>,
{
    validate_wn(wn, filter_type)?;

    let proto = cheb2ap_impl(client, order, rs, device)?;
    design_iir_filter(client, proto, wn, filter_type, output, device)
}

// ============================================================================
// Elliptic (Cauer)
// ============================================================================

/// Generate elliptic analog prototype.
///
/// Has equiripple in both passband and stopband.
/// Achieves the sharpest transition for a given order.
pub fn ellipap_impl<R, C>(
    _client: &C,
    order: usize,
    rp: f64,
    rs: f64,
    device: &R::Device,
) -> Result<AnalogPrototype<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    if order == 0 {
        return Err(Error::InvalidArgument {
            arg: "order",
            reason: "Filter order must be > 0".to_string(),
        });
    }

    if rp <= 0.0 || rs <= 0.0 {
        return Err(Error::InvalidArgument {
            arg: "rp/rs",
            reason: "Ripple values must be > 0 dB".to_string(),
        });
    }

    if order > 1 && rs <= rp {
        return Err(Error::InvalidArgument {
            arg: "rs",
            reason: format!(
                "Stopband attenuation ({rs} dB) must be greater than the passband ripple ({rp} dB)"
            ),
        });
    }

    let elliptic::Zpk { zeros, poles, gain } = elliptic::prototype(order, rp, rs);
    prototype_from_points(&zeros, &poles, gain, device)
}

/// Stores `(real, imaginary)` zeros and poles as a prototype.
fn prototype_from_points<R>(
    zeros: &[(f64, f64)],
    poles: &[(f64, f64)],
    gain: f64,
    device: &R::Device,
) -> Result<AnalogPrototype<R>>
where
    R: Runtime<DType = DType>,
{
    let part = |points: &[(f64, f64)], pick: fn(&(f64, f64)) -> f64| {
        let values: Vec<f64> = points.iter().map(pick).collect();
        Tensor::from_slice(&values, &[values.len()], device)
    };
    Ok(AnalogPrototype::new(
        part(zeros, |z| z.0)?,
        part(zeros, |z| z.1)?,
        part(poles, |p| p.0)?,
        part(poles, |p| p.1)?,
        gain,
    ))
}

/// Design elliptic digital filter.
pub fn ellip_impl<R, C>(
    client: &C,
    order: usize,
    rp: f64,
    rs: f64,
    wn: &[f64],
    filter_type: FilterType,
    output: FilterOutput,
    device: &R::Device,
) -> Result<IirDesignResult<R>>
where
    R: Runtime<DType = DType>,
    C: FilterConversions<R>
        + PolynomialAlgorithms<R>
        + ScalarOps<R>
        + TensorOps<R>
        + RuntimeClient<R>,
{
    validate_wn(wn, filter_type)?;

    let proto = ellipap_impl(client, order, rp, rs, device)?;
    design_iir_filter(client, proto, wn, filter_type, output, device)
}

// ============================================================================
// Bessel-Thomson
// ============================================================================

/// Generate Bessel analog prototype.
///
/// Has maximally flat group delay (linear phase).
pub fn besselap_impl<R, C>(
    _client: &C,
    order: usize,
    norm: BesselNorm,
    device: &R::Device,
) -> Result<AnalogPrototype<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    if order == 0 {
        return Err(Error::InvalidArgument {
            arg: "order",
            reason: "Filter order must be > 0".to_string(),
        });
    }

    if order > bessel::MAX_ORDER {
        return Err(Error::InvalidArgument {
            arg: "order",
            reason: format!("Bessel filter order must be at most {}", bessel::MAX_ORDER),
        });
    }

    let poles = bessel::poles(order, norm);
    let gain = poles.iter().map(|p| p.0.hypot(p.1)).product();
    prototype_from_points(&[], &poles, gain, device)
}

// ============================================================================
// Common IIR design routine
// ============================================================================

/// Common IIR filter design routine.
///
/// Takes an analog prototype and applies:
/// 1. Frequency pre-warping
/// 2. Frequency transformation (LP→HP, BP, BS)
/// 3. Bilinear transform
/// 4. Output format conversion
pub fn design_iir_filter<R, C>(
    client: &C,
    proto: AnalogPrototype<R>,
    wn: &[f64],
    filter_type: FilterType,
    output: FilterOutput,
    _device: &R::Device,
) -> Result<IirDesignResult<R>>
where
    R: Runtime<DType = DType>,
    C: FilterConversions<R>
        + PolynomialAlgorithms<R>
        + ScalarOps<R>
        + TensorOps<R>
        + RuntimeClient<R>,
{
    // Sample rate for bilinear transform (normalized to Nyquist = 1)
    let fs = 2.0;

    // Pre-warp critical frequencies
    let warped: Vec<f64> = wn.iter().map(|&w| prewarp(w, fs)).collect();

    // Apply frequency transformation
    let transformed = match filter_type {
        FilterType::Lowpass => {
            let wo = warped[0];
            lp2lp_zpk_impl(client, &proto, wo)?
        }
        FilterType::Highpass => {
            let wo = warped[0];
            lp2hp_zpk_impl(client, &proto, wo)?
        }
        FilterType::Bandpass => {
            let wo = (warped[0] * warped[1]).sqrt();
            let bw = warped[1] - warped[0];
            lp2bp_zpk_impl(client, &proto, wo, bw)?
        }
        FilterType::Bandstop => {
            let wo = (warped[0] * warped[1]).sqrt();
            let bw = warped[1] - warped[0];
            lp2bs_zpk_impl(client, &proto, wo, bw)?
        }
    };

    // Apply bilinear transform
    let digital = bilinear_zpk_impl(client, &transformed, fs)?;

    // Convert to requested output format
    match output {
        FilterOutput::Zpk => Ok(IirDesignResult::Zpk(digital)),
        FilterOutput::Ba => {
            let tf = zpk2tf_impl(client, &digital)?;
            Ok(IirDesignResult::Ba(tf))
        }
        FilterOutput::Sos => {
            // Straight from the poles: a transfer function's coefficients
            // lose the poles of a high order.
            let sos = client.zpk2sos(&digital, Some(SosPairing::Nearest))?;
            Ok(IirDesignResult::Sos(sos))
        }
    }
}

// ============================================================================
// Helper functions
// ============================================================================

fn validate_wn(wn: &[f64], filter_type: FilterType) -> Result<()> {
    match filter_type {
        FilterType::Lowpass | FilterType::Highpass => {
            if wn.len() != 1 {
                return Err(Error::InvalidArgument {
                    arg: "wn",
                    reason: format!(
                        "{:?} requires single cutoff frequency, got {}",
                        filter_type,
                        wn.len()
                    ),
                });
            }
        }
        FilterType::Bandpass | FilterType::Bandstop => {
            if wn.len() != 2 {
                return Err(Error::InvalidArgument {
                    arg: "wn",
                    reason: format!(
                        "{:?} requires two cutoff frequencies, got {}",
                        filter_type,
                        wn.len()
                    ),
                });
            }
            if wn[0] >= wn[1] {
                return Err(Error::InvalidArgument {
                    arg: "wn",
                    reason: "Low cutoff must be less than high cutoff".to_string(),
                });
            }
        }
    }

    for &w in wn {
        if w <= 0.0 || w >= 1.0 {
            return Err(Error::InvalidArgument {
                arg: "wn",
                reason: "Cutoff frequencies must be in (0, 1)".to_string(),
            });
        }
    }

    Ok(())
}
