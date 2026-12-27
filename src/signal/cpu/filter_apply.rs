//! CPU-only implementations of IIR filter application algorithms.
//!
//! # Why CPU-Only?
//!
//! IIR (Infinite Impulse Response) filters are **inherently sequential** due to
//! their recurrence relation:
//!
//! ```text
//! y[n] = b[0]*x[n] + b[1]*x[n-1] + ... - a[1]*y[n-1] - a[2]*y[n-2] - ...
//! ```
//!
//! Each output y[n] depends on the previous output y[n-1]. This data dependency
//! makes parallelization impossible - GPU acceleration provides ZERO benefit.
//!
//! Therefore, these implementations are **explicitly CPU-only**:
//! - No GPU↔CPU transfers (data stays on CPU)
//! - No generic `R: Runtime<DType = DType>` abstraction
//! - Direct `CpuRuntime` types throughout
//!
//! For GPU users who need IIR filtering, transfer data to CPU explicitly,
//! call these functions, then transfer back if needed.

use crate::common::{host_f64, len_1d, tensor_of};
use crate::signal::filter::types::SosFilter;
use crate::signal::traits::filter_apply::{
    FilterApplicationAlgorithms, LfilterResult, PadType, SosfiltResult,
};
use numr::error::{Error, Result};
use numr::runtime::cpu::{CpuClient, CpuRuntime};
use numr::tensor::Tensor;

// ============================================================================
// Trait Implementation
// ============================================================================

impl FilterApplicationAlgorithms<CpuRuntime> for CpuClient {
    fn lfilter(
        &self,
        b: &Tensor<CpuRuntime>,
        a: &Tensor<CpuRuntime>,
        x: &Tensor<CpuRuntime>,
        zi: Option<&Tensor<CpuRuntime>>,
    ) -> Result<LfilterResult<CpuRuntime>> {
        lfilter_impl(b, a, x, zi)
    }

    fn filtfilt(
        &self,
        b: &Tensor<CpuRuntime>,
        a: &Tensor<CpuRuntime>,
        x: &Tensor<CpuRuntime>,
        padtype: Option<PadType>,
        padlen: Option<usize>,
    ) -> Result<Tensor<CpuRuntime>> {
        filtfilt_impl(b, a, x, padtype, padlen)
    }

    fn sosfilt(
        &self,
        sos: &SosFilter<CpuRuntime>,
        x: &Tensor<CpuRuntime>,
        zi: Option<&Tensor<CpuRuntime>>,
    ) -> Result<SosfiltResult<CpuRuntime>> {
        sosfilt_impl(sos, x, zi)
    }

    fn sosfiltfilt(
        &self,
        sos: &SosFilter<CpuRuntime>,
        x: &Tensor<CpuRuntime>,
        padtype: Option<PadType>,
        padlen: Option<usize>,
    ) -> Result<Tensor<CpuRuntime>> {
        sosfiltfilt_impl(sos, x, padtype, padlen)
    }
}

// ============================================================================
// Implementation Functions (CPU-only, not generic)
// ============================================================================

/// `b` and `a` divided by `a[0]` and padded with zeros to one length.
fn normalized(b: &Tensor<CpuRuntime>, a: &Tensor<CpuRuntime>) -> Result<(Vec<f64>, Vec<f64>)> {
    let len = len_1d(b, "b")?.max(len_1d(a, "a")?);
    let mut b: Vec<f64> = host_f64(b)?;
    let mut a: Vec<f64> = host_f64(a)?;
    let a0 = a[0];
    if a0.abs() < 1e-30 {
        return Err(Error::InvalidArgument {
            arg: "a",
            reason: "Leading denominator coefficient cannot be zero".to_string(),
        });
    }
    for coefficients in [&mut b, &mut a] {
        coefficients.iter_mut().for_each(|c| *c /= a0);
        coefficients.resize(len, 0.0);
    }
    Ok((b, a))
}

/// Direct Form II Transposed over `x` in place, from and to the state `z`.
fn run(b: &[f64], a: &[f64], x: &mut [f64], z: &mut [f64]) {
    let last = z.len();
    for v in x {
        let xn = *v;
        let yn = b[0] * xn + z.first().copied().unwrap_or(0.0);
        *v = yn;
        for i in 0..last {
            let next = if i + 1 < last { z[i + 1] } else { 0.0 };
            z[i] = b[i + 1] * xn - a[i + 1] * yn + next;
        }
    }
}

/// The state in which a filter has settled on an input of ones, and its output
/// there. A filter that never settles, with a pole at 1, starts from rest.
fn settled(b: &[f64], a: &[f64]) -> (Vec<f64>, f64) {
    let denominator: f64 = a.iter().sum();
    let gain = b.iter().sum::<f64>() / denominator;
    let size: f64 = a.iter().map(|c| c.abs()).sum();
    if denominator.abs() <= 1e-14 * size {
        return (vec![0.0; b.len() - 1], 0.0);
    }
    let mut z = vec![0.0; b.len() - 1];
    let mut sum = 0.0;
    for i in (0..z.len()).rev() {
        sum += b[i + 1] - a[i + 1] * gain;
        z[i] = sum;
    }
    (z, gain)
}

/// Filters `x` forward and backward, with its ends extended by `padlen`
/// samples. `filter` runs from a state settled on the first sample.
fn forward_backward(
    x: &Tensor<CpuRuntime>,
    padtype: PadType,
    padlen: usize,
    filter: impl Fn(&mut [f64]),
) -> Result<Tensor<CpuRuntime>> {
    let n = len_1d(x, "x")?;
    let x_data: Vec<f64> = host_f64(x)?;
    let padlen = if padtype == PadType::None { 0 } else { padlen };
    if n <= padlen {
        return Err(Error::InvalidArgument {
            arg: "x",
            reason: format!("Input must be longer than padlen ({})", padlen),
        });
    }

    // The value `i` samples beyond the end `edge`, given the one `i` before it.
    let beyond = |edge: f64, inner: f64| match padtype {
        PadType::Odd => 2.0 * edge - inner,
        PadType::Even => inner,
        PadType::Constant | PadType::None => edge,
    };
    let last = n - 1;
    let mut y: Vec<f64> = (1..=padlen)
        .rev()
        .map(|i| beyond(x_data[0], x_data[i]))
        .chain(x_data.iter().copied())
        .chain((1..=padlen).map(|i| beyond(x_data[last], x_data[last - i])))
        .collect();

    filter(&mut y);
    y.reverse();
    filter(&mut y);
    y.reverse();

    tensor_of(&y[padlen..padlen + n], &[n], x.dtype(), x.device())
}

/// Apply IIR/FIR filter using Direct Form II transposed.
fn lfilter_impl(
    b: &Tensor<CpuRuntime>,
    a: &Tensor<CpuRuntime>,
    x: &Tensor<CpuRuntime>,
    zi: Option<&Tensor<CpuRuntime>>,
) -> Result<LfilterResult<CpuRuntime>> {
    let (b, a) = normalized(b, a)?;
    let state_len = b.len() - 1;
    let mut z = match zi {
        Some(zi) => host_f64(zi)?,
        None => vec![0.0; state_len],
    };
    if z.len() != state_len {
        return Err(Error::InvalidArgument {
            arg: "zi",
            reason: format!("Initial state must have length {}", state_len),
        });
    }

    check_1d(x)?;
    let mut y: Vec<f64> = host_f64(x)?;
    run(&b, &a, &mut y, &mut z);

    let device = x.device();
    Ok(LfilterResult {
        y: tensor_of(&y, &[y.len()], x.dtype(), device)?,
        zf: tensor_of(&z, &[state_len], x.dtype(), device)?,
    })
}

/// Refuses a signal of more dimensions, whose rows would run into each other.
fn check_1d(x: &Tensor<CpuRuntime>) -> Result<()> {
    if x.ndim() != 1 {
        return Err(Error::InvalidArgument {
            arg: "x",
            reason: format!("Input must be 1D, got shape {:?}", x.shape()),
        });
    }
    Ok(())
}

/// Zero-phase digital filtering (forward-backward).
fn filtfilt_impl(
    b: &Tensor<CpuRuntime>,
    a: &Tensor<CpuRuntime>,
    x: &Tensor<CpuRuntime>,
    padtype: Option<PadType>,
    padlen: Option<usize>,
) -> Result<Tensor<CpuRuntime>> {
    let (b, a) = normalized(b, a)?;
    let padlen = padlen.unwrap_or(3 * b.len());
    let (zi, _) = settled(&b, &a);
    forward_backward(x, padtype.unwrap_or_default(), padlen, |y| {
        let first = y[0];
        let mut z: Vec<f64> = zi.iter().map(|v| v * first).collect();
        run(&b, &a, y, &mut z);
    })
}

/// The sections' numerators and denominators, each divided by its `a0`.
fn normalized_sections(sos: &SosFilter<CpuRuntime>) -> Result<Vec<([f64; 3], [f64; 3])>> {
    let data: Vec<f64> = host_f64(&sos.sections)?;
    let (sections, _) = data.as_chunks::<6>();
    sections
        .iter()
        .map(|&[b0, b1, b2, a0, a1, a2]| {
            if a0.abs() < 1e-30 {
                return Err(Error::InvalidArgument {
                    arg: "sos",
                    reason: "A section's a0 cannot be zero".to_string(),
                });
            }
            Ok(([b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0]))
        })
        .collect()
}

/// Apply filter in second-order sections form.
fn sosfilt_impl(
    sos: &SosFilter<CpuRuntime>,
    x: &Tensor<CpuRuntime>,
    zi: Option<&Tensor<CpuRuntime>>,
) -> Result<SosfiltResult<CpuRuntime>> {
    check_1d(x)?;
    let sections = normalized_sections(sos)?;
    let device = x.device();

    if sections.is_empty() {
        return Ok(SosfiltResult {
            y: x.clone(),
            zf: Tensor::zeros(&[0, 2], x.dtype(), device)?,
        });
    }

    let mut z: Vec<f64> = match zi {
        Some(zi) => host_f64(zi)?,
        None => vec![0.0; 2 * sections.len()],
    };
    if z.len() != 2 * sections.len() {
        return Err(Error::InvalidArgument {
            arg: "zi",
            reason: format!("Initial state must have shape [{}, 2]", sections.len()),
        });
    }

    let mut y: Vec<f64> = host_f64(x)?;
    for ((b, a), z) in sections.iter().zip(z.chunks_mut(2)) {
        run(b, a, &mut y, z);
    }

    Ok(SosfiltResult {
        y: tensor_of(&y, &[y.len()], x.dtype(), device)?,
        zf: tensor_of(&z, &[sections.len(), 2], x.dtype(), device)?,
    })
}

/// Zero-phase filtering using SOS.
fn sosfiltfilt_impl(
    sos: &SosFilter<CpuRuntime>,
    x: &Tensor<CpuRuntime>,
    padtype: Option<PadType>,
    padlen: Option<usize>,
) -> Result<Tensor<CpuRuntime>> {
    let sections = normalized_sections(sos)?;
    let padlen = padlen.unwrap_or(3 * sos.order());
    let settled: Vec<_> = sections.iter().map(|(b, a)| settled(b, a)).collect();
    forward_backward(x, padtype.unwrap_or_default(), padlen, |y| {
        // What a section has settled on is the input of the next.
        let mut level = y[0];
        for ((b, a), (zi, gain)) in sections.iter().zip(&settled) {
            let mut z = [zi[0] * level, zi[1] * level];
            run(b, a, y, &mut z);
            level *= gain;
        }
    })
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal::filter::{FilterOutput, FilterType, IirDesignAlgorithms};
    use numr::runtime::cpu::CpuDevice;

    fn setup() -> (CpuClient, CpuDevice) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (client, device)
    }

    #[test]
    fn test_lfilter_fir() {
        let (client, device) = setup();

        // Simple moving average (FIR)
        let b =
            Tensor::<CpuRuntime>::from_slice(&[0.25f64, 0.25, 0.25, 0.25], &[4], &device).unwrap();
        let a = Tensor::<CpuRuntime>::from_slice(&[1.0f64], &[1], &device).unwrap();

        let x = Tensor::<CpuRuntime>::from_slice(
            &[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[8],
            &device,
        )
        .unwrap();

        let result = client.lfilter(&b, &a, &x, None).unwrap();
        let y: Vec<f64> = result.y.to_vec();

        // Expected: moving average with initial transient
        assert_eq!(y.len(), 8);
        // After transient, should be average of 4 samples
        assert!((y[3] - 2.5).abs() < 1e-10); // (1+2+3+4)/4
        assert!((y[7] - 6.5).abs() < 1e-10); // (5+6+7+8)/4
    }

    #[test]
    fn test_lfilter_iir() {
        let (client, device) = setup();

        // Simple first-order IIR: y[n] = x[n] + 0.5*y[n-1]
        let b = Tensor::<CpuRuntime>::from_slice(&[1.0f64], &[1], &device).unwrap();
        let a = Tensor::<CpuRuntime>::from_slice(&[1.0f64, -0.5], &[2], &device).unwrap();

        let x =
            Tensor::<CpuRuntime>::from_slice(&[1.0f64, 0.0, 0.0, 0.0, 0.0], &[5], &device).unwrap();

        let result = client.lfilter(&b, &a, &x, None).unwrap();
        let y: Vec<f64> = result.y.to_vec();

        // Impulse response: 1, 0.5, 0.25, 0.125, 0.0625
        assert!((y[0] - 1.0).abs() < 1e-10);
        assert!((y[1] - 0.5).abs() < 1e-10);
        assert!((y[2] - 0.25).abs() < 1e-10);
    }

    #[test]
    fn test_filtfilt() {
        let (client, device) = setup();

        // Design a lowpass filter
        let result = client
            .butter(2, &[0.1], FilterType::Lowpass, FilterOutput::Ba, &device)
            .unwrap();
        let tf = result.as_ba().unwrap();

        // Create a noisy signal
        let mut signal = Vec::with_capacity(100);
        for i in 0..100 {
            signal.push((i as f64 * 0.1).sin() + 0.1 * ((i as f64 * 2.5).sin()));
        }
        let x = Tensor::<CpuRuntime>::from_slice(&signal, &[100], &device).unwrap();

        let y = client.filtfilt(&tf.b, &tf.a, &x, None, None).unwrap();

        assert_eq!(y.shape(), &[100]);
    }

    #[test]
    fn test_sosfilt() {
        let (client, device) = setup();

        // Design a filter in SOS form
        let result = client
            .butter(4, &[0.2], FilterType::Lowpass, FilterOutput::Sos, &device)
            .unwrap();
        let sos = result.as_sos().unwrap();

        let x = Tensor::<CpuRuntime>::from_slice(
            &[1.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &[8],
            &device,
        )
        .unwrap();

        let result = client.sosfilt(sos, &x, None).unwrap();

        assert_eq!(result.y.shape(), &[8]);
        assert_eq!(result.zf.shape(), &[2, 2]); // 2 sections, 2 states each
    }
}
