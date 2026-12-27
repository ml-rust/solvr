//! CPU implementation of FIR filter design.
//!
//! FIR filter design is CPU-only because:
//! 1. These are design-time operations (run once), not runtime (per-sample)
//! 2. FIR tap counts are typically 31-255 (tiny data)
//! 3. Algorithms involve sequential operations (sinc computation, interpolation)
//! 4. GPU transfer overhead far exceeds computation time

use crate::common::{host_f64, host_vec, tensor_of};
use crate::signal::filter::traits::fir_design::{FirDesignAlgorithms, FirWindow};
use crate::signal::filter::types::FilterType;
use crate::window::generate_kaiser_f64;
use numr::algorithm::fft::{FftAlgorithms, FftNormalization};
use numr::dtype::Complex128;
use numr::error::{Error, Result};
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use std::f64::consts::PI;

impl FirDesignAlgorithms<CpuRuntime> for CpuClient {
    fn firwin(
        &self,
        numtaps: usize,
        cutoff: &[f64],
        filter_type: FilterType,
        window: FirWindow,
        scale: bool,
        device: &CpuDevice,
    ) -> Result<Tensor<CpuRuntime>> {
        firwin_cpu(numtaps, cutoff, filter_type, window, scale, device)
    }

    fn firwin2(
        &self,
        numtaps: usize,
        freq: &[f64],
        gain: &[f64],
        antisymmetric: bool,
        window: FirWindow,
        device: &CpuDevice,
    ) -> Result<Tensor<CpuRuntime>> {
        firwin2_cpu(self, numtaps, freq, gain, antisymmetric, window, device)
    }

    fn minimum_phase(&self, h: &Tensor<CpuRuntime>) -> Result<Tensor<CpuRuntime>> {
        minimum_phase_cpu(self, h)
    }
}

// ============================================================================
// CPU-only FIR design implementations
// ============================================================================

/// Design FIR filter using windowed sinc method (CPU-only).
fn firwin_cpu(
    numtaps: usize,
    cutoff: &[f64],
    filter_type: FilterType,
    window: FirWindow,
    scale: bool,
    device: &CpuDevice,
) -> Result<Tensor<CpuRuntime>> {
    if numtaps == 0 {
        return Err(Error::InvalidArgument {
            arg: "numtaps",
            reason: "Number of taps must be > 0".to_string(),
        });
    }

    validate_fir_cutoff(cutoff, filter_type)?;

    // The bands to pass, 1 being Nyquist.
    let bands: Vec<(f64, f64)> = match filter_type {
        FilterType::Lowpass => vec![(0.0, cutoff[0])],
        FilterType::Highpass => vec![(cutoff[0], 1.0)],
        FilterType::Bandpass => vec![(cutoff[0], cutoff[1])],
        FilterType::Bandstop => vec![(0.0, cutoff[0]), (cutoff[1], 1.0)],
    };
    if numtaps.is_multiple_of(2) && bands.iter().any(|b| b.1 == 1.0) {
        return Err(Error::InvalidArgument {
            arg: "numtaps",
            reason: format!(
                "{filter_type:?} needs an odd number of taps, got {numtaps}: an even length has a zero at Nyquist"
            ),
        });
    }

    // sin(pi f m) / (pi m): an ideal lowpass filter up to `f`.
    let ideal = |f: f64, m: f64| {
        if m == 0.0 {
            f
        } else {
            (PI * f * m).sin() / (PI * m)
        }
    };
    let alpha = (numtaps - 1) as f64 / 2.0;
    let win = window_values(numtaps, &window)?;
    let mut h: Vec<f64> = (0..numtaps)
        .zip(&win)
        .map(|(i, w)| {
            let m = i as f64 - alpha;
            w * bands
                .iter()
                .map(|b| ideal(b.1, m) - ideal(b.0, m))
                .sum::<f64>()
        })
        .collect();

    // Scale for unity gain at the middle of the passband, or at its end when
    // it reaches DC or Nyquist.
    if scale {
        let at = match bands[0] {
            (0.0, _) => 0.0,
            (_, 1.0) => 1.0,
            (low, high) => 0.5 * (low + high),
        };
        let gain: f64 = (0..numtaps)
            .zip(&h)
            .map(|(i, v)| v * (PI * at * (i as f64 - alpha)).cos())
            .sum();
        if gain.abs() > 1e-10 {
            h.iter_mut().for_each(|v| *v /= gain);
        }
    }

    Tensor::from_slice(&h, &[numtaps], device)
}

/// Design FIR filter using frequency sampling method (CPU-only).
fn firwin2_cpu(
    client: &CpuClient,
    numtaps: usize,
    freq: &[f64],
    gain: &[f64],
    antisymmetric: bool,
    window: FirWindow,
    device: &CpuDevice,
) -> Result<Tensor<CpuRuntime>> {
    if numtaps == 0 {
        return Err(Error::InvalidArgument {
            arg: "numtaps",
            reason: "Number of taps must be > 0".to_string(),
        });
    }

    if freq.len() != gain.len() {
        return Err(Error::InvalidArgument {
            arg: "freq/gain",
            reason: "freq and gain must have same length".to_string(),
        });
    }

    if freq.is_empty() {
        return Err(Error::InvalidArgument {
            arg: "freq",
            reason: "freq must not be empty".to_string(),
        });
    }

    // Validate freq is monotonically increasing and in [0, 1]
    for i in 0..freq.len() {
        if freq[i] < 0.0 || freq[i] > 1.0 {
            return Err(Error::InvalidArgument {
                arg: "freq",
                reason: "freq values must be in [0, 1]".to_string(),
            });
        }
        if i > 0 && freq[i] <= freq[i - 1] {
            return Err(Error::InvalidArgument {
                arg: "freq",
                reason: "freq must be monotonically increasing".to_string(),
            });
        }
    }

    // The gain at `f`, 1 being Nyquist: linear between the points given.
    let gain_at = |f: f64| {
        let next = freq.partition_point(|&x| x < f);
        if next == 0 {
            gain[0]
        } else if next == freq.len() {
            gain[next - 1]
        } else {
            let t = (f - freq[next - 1]) / (freq[next] - freq[next - 1]);
            gain[next - 1] * (1.0 - t) + gain[next] * t
        }
    };
    // The symmetry forces a zero at DC, at Nyquist or at both.
    let even = numtaps.is_multiple_of(2);
    if antisymmetric && gain_at(0.0) != 0.0 {
        return Err(Error::InvalidArgument {
            arg: "gain",
            reason: "An antisymmetric filter needs a gain of 0 at frequency 0".to_string(),
        });
    }
    if antisymmetric != even && gain_at(1.0) != 0.0 {
        return Err(Error::InvalidArgument {
            arg: "gain",
            reason: format!(
                "A{} filter of {numtaps} taps needs a gain of 0 at Nyquist",
                if antisymmetric {
                    "n antisymmetric"
                } else {
                    " symmetric"
                }
            ),
        });
    }

    // Sampled at least twice as finely as the taps resolve.
    let nfreqs = numtaps.next_power_of_two() + 1;
    let alpha = (numtaps - 1) as f64 / 2.0;
    let response: Vec<Complex128> = (0..nfreqs)
        .map(|i| {
            let f = i as f64 / (nfreqs - 1) as f64;
            // The linear phase of a delay of `alpha` samples.
            let (sin, cos) = (-PI * f * alpha).sin_cos();
            let g = gain_at(f);
            if antisymmetric {
                Complex128::new(-g * sin, g * cos)
            } else {
                Complex128::new(g * cos, g * sin)
            }
        })
        .collect();
    let response = Tensor::from_slice(&response, &[nfreqs], device)?;
    let taps = client.irfft(
        &response,
        Some(2 * (nfreqs - 1)),
        FftNormalization::Backward,
    )?;
    let win = window_values(numtaps, &window)?;
    let h: Vec<f64> = host_vec::<f64, _>(&taps)?
        .iter()
        .zip(&win)
        .map(|(v, w)| v * w)
        .collect();
    Tensor::from_slice(&h, &[numtaps], device)
}

/// Convert linear-phase FIR to minimum-phase (CPU-only).
///
/// The homomorphic method: the magnitude's cepstrum, folded onto its causal
/// half, belongs to the minimum-phase filter of that magnitude.
fn minimum_phase_cpu(client: &CpuClient, h: &Tensor<CpuRuntime>) -> Result<Tensor<CpuRuntime>> {
    if h.ndim() != 1 || h.numel() == 0 {
        return Err(Error::InvalidArgument {
            arg: "h",
            reason: "Filter must be 1-D and not empty".to_string(),
        });
    }
    let device = h.device();
    let taps = host_f64(h)?;
    let n = taps.len();
    if taps.iter().all(|&v| v == 0.0) || taps.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument {
            arg: "h",
            reason: "Filter must hold finite taps, not all zero".to_string(),
        });
    }

    // Long enough that the cepstrum's tail wraps around by under 1%.
    let size = (200 * n).next_power_of_two();
    let mut padded = taps;
    padded.resize(size, 0.0);
    let forward = |x: &[f64]| -> Result<Vec<Complex128>> {
        let x = Tensor::from_slice(x, &[size], device)?;
        host_vec(&client.rfft(&x, FftNormalization::Backward)?)
    };
    let inverse = |x: &[Complex128]| -> Result<Vec<f64>> {
        let x = Tensor::from_slice(x, &[x.len()], device)?;
        host_vec(&client.irfft(&x, Some(size), FftNormalization::Backward)?)
    };

    let magnitude: Vec<f64> = forward(&padded)?.iter().map(|v| v.re.hypot(v.im)).collect();
    // A zero on the unit circle has no logarithm.
    let floor = 1e-7
        * magnitude
            .iter()
            .copied()
            .filter(|&m| m > 0.0)
            .fold(f64::INFINITY, f64::min);
    // Half the logarithm: the square root of the magnitude.
    let log: Vec<Complex128> = magnitude
        .iter()
        .map(|m| Complex128::new(0.5 * (m + floor).ln(), 0.0))
        .collect();
    let mut cepstrum = inverse(&log)?;
    cepstrum[1..size / 2].iter_mut().for_each(|v| *v *= 2.0);
    cepstrum[size / 2 + 1..].fill(0.0);
    let response: Vec<Complex128> = forward(&cepstrum)?
        .iter()
        .map(|v| {
            let (sin, cos) = v.im.sin_cos();
            Complex128::new(v.re.exp() * cos, v.re.exp() * sin)
        })
        .collect();
    let mut short = inverse(&response)?;
    short.truncate(n.div_ceil(2));
    tensor_of(&short, &[short.len()], h.dtype(), device)
}

// ============================================================================
// Helper functions
// ============================================================================

fn validate_fir_cutoff(cutoff: &[f64], filter_type: FilterType) -> Result<()> {
    match filter_type {
        FilterType::Lowpass | FilterType::Highpass => {
            if cutoff.len() != 1 {
                return Err(Error::InvalidArgument {
                    arg: "cutoff",
                    reason: format!("{:?} requires single cutoff frequency", filter_type),
                });
            }
        }
        FilterType::Bandpass | FilterType::Bandstop => {
            if cutoff.len() != 2 {
                return Err(Error::InvalidArgument {
                    arg: "cutoff",
                    reason: format!("{:?} requires two cutoff frequencies", filter_type),
                });
            }
            if cutoff[0] >= cutoff[1] {
                return Err(Error::InvalidArgument {
                    arg: "cutoff",
                    reason: "Low cutoff must be less than high cutoff".to_string(),
                });
            }
        }
    }

    for &c in cutoff {
        if c <= 0.0 || c >= 1.0 {
            return Err(Error::InvalidArgument {
                arg: "cutoff",
                reason: "Cutoff frequencies must be in (0, 1)".to_string(),
            });
        }
    }

    Ok(())
}

/// The symmetric window of `size` taps. The windows of
/// [`WindowFunctions`](crate::window::WindowFunctions) are periodic, for
/// spectra: over a filter's taps they would break its linear phase.
fn window_values(size: usize, window: &FirWindow) -> Result<Vec<f64>> {
    let cosines = |a0: f64, a1: f64, a2: f64| -> Vec<f64> {
        if size == 1 {
            return vec![1.0];
        }
        (0..size)
            .map(|i| {
                // Counted from the nearer end, so both halves match exactly.
                let x = 2.0 * PI * i.min(size - 1 - i) as f64 / (size - 1) as f64;
                a0 - a1 * x.cos() + a2 * (2.0 * x).cos()
            })
            .collect()
    };
    Ok(match window {
        FirWindow::Rectangular => vec![1.0; size],
        FirWindow::Hann => cosines(0.5, 0.5, 0.0),
        FirWindow::Hamming => cosines(0.54, 0.46, 0.0),
        FirWindow::Blackman => cosines(0.42, 0.5, 0.08),
        FirWindow::Kaiser(beta) => generate_kaiser_f64(size, *beta),
        FirWindow::Custom(coeffs) => {
            if coeffs.len() != size {
                return Err(Error::InvalidArgument {
                    arg: "window",
                    reason: format!(
                        "Custom window size {} doesn't match numtaps {}",
                        coeffs.len(),
                        size
                    ),
                });
            }
            coeffs.clone()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (CpuClient, CpuDevice) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (client, device)
    }

    #[test]
    fn test_firwin_lowpass() {
        let (client, device) = setup();

        let h = client
            .firwin(
                51,
                &[0.2],
                FilterType::Lowpass,
                FirWindow::Hamming,
                true,
                &device,
            )
            .unwrap();

        assert_eq!(h.shape(), &[51]);

        // Verify basic filter properties
        let h_data: Vec<f64> = h.to_vec();

        // Center value should be positive and largest
        let center = 25;
        assert!(h_data[center] > 0.0, "Center tap should be positive");

        // Taps should decay away from center
        assert!(h_data[center] > h_data[center - 1].abs());
        assert!(h_data[center] > h_data[center + 1].abs());

        // Sum of coefficients should be approximately 1 (DC gain)
        let sum: f64 = h_data.iter().sum();
        assert!((sum - 1.0).abs() < 0.1, "DC gain should be ~1, got {}", sum);
    }

    #[test]
    fn test_firwin_highpass() {
        let (client, device) = setup();

        let h = client
            .firwin(
                51,
                &[0.3],
                FilterType::Highpass,
                FirWindow::Hann,
                true,
                &device,
            )
            .unwrap();

        assert_eq!(h.shape(), &[51]);
    }

    #[test]
    fn test_firwin_bandpass() {
        let (client, device) = setup();

        let h = client
            .firwin(
                101,
                &[0.2, 0.4],
                FilterType::Bandpass,
                FirWindow::Blackman,
                true,
                &device,
            )
            .unwrap();

        assert_eq!(h.shape(), &[101]);
    }

    #[test]
    fn test_firwin_kaiser() {
        let (client, device) = setup();

        let h = client
            .firwin(
                65,
                &[0.25],
                FilterType::Lowpass,
                FirWindow::Kaiser(5.0),
                true,
                &device,
            )
            .unwrap();

        assert_eq!(h.shape(), &[65]);
    }

    #[test]
    fn test_firwin2() {
        let (client, device) = setup();

        // Design a filter with specific frequency response
        let freq = vec![0.0, 0.2, 0.3, 1.0];
        let gain = vec![1.0, 1.0, 0.0, 0.0];

        let h = client
            .firwin2(51, &freq, &gain, false, FirWindow::Hamming, &device)
            .unwrap();

        assert_eq!(h.shape(), &[51]);
    }
}
