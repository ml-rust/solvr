//! CPU implementation of signal analysis algorithms.
//!
//! Some algorithms (hilbert, resample) are GPU-accelerable and delegate to impl_generic.
//! Others (decimate, find_peaks, savgol) are CPU-only due to their sequential access patterns.

use crate::common::{host_f64, len_1d, tensor_of};
use crate::signal::filter::{FilterOutput, FilterType, IirDesignAlgorithms};
use crate::signal::impl_generic::{
    apply_fir_lowpass, compute_prominences, compute_savgol_coeffs, compute_widths,
    filter_by_distance, hilbert_impl, resample_impl,
};
use crate::signal::traits::FilterApplicationAlgorithms;
use crate::signal::traits::analysis::{
    DecimateFilterImpl, DecimateParams, HilbertResult, PeakParams, PeakResult,
    SignalAnalysisAlgorithms,
};
use numr::error::{Error, Result};
use numr::runtime::cpu::{CpuClient, CpuRuntime};
use numr::tensor::Tensor;

impl SignalAnalysisAlgorithms<CpuRuntime> for CpuClient {
    fn hilbert(&self, x: &Tensor<CpuRuntime>) -> Result<HilbertResult<CpuRuntime>> {
        hilbert_impl(self, x)
    }

    fn resample(
        &self,
        x: &Tensor<CpuRuntime>,
        num: usize,
        den: usize,
    ) -> Result<Tensor<CpuRuntime>> {
        resample_impl(self, x, num, den)
    }

    fn decimate(
        &self,
        x: &Tensor<CpuRuntime>,
        q: usize,
        params: DecimateParams,
    ) -> Result<Tensor<CpuRuntime>> {
        decimate_cpu(self, x, q, params)
    }

    fn find_peaks(
        &self,
        x: &Tensor<CpuRuntime>,
        params: PeakParams,
    ) -> Result<PeakResult<CpuRuntime>> {
        find_peaks_cpu(x, params)
    }

    fn savgol_filter(
        &self,
        x: &Tensor<CpuRuntime>,
        window_length: usize,
        polyorder: usize,
        deriv: usize,
    ) -> Result<Tensor<CpuRuntime>> {
        savgol_filter_cpu(x, window_length, polyorder, deriv)
    }
}

/// Decimate a signal (CPU implementation).
///
/// This is CPU-only because it uses IIR/FIR filtering which is inherently sequential.
fn decimate_cpu(
    client: &CpuClient,
    x: &Tensor<CpuRuntime>,
    q: usize,
    params: DecimateParams,
) -> Result<Tensor<CpuRuntime>> {
    let n = len_1d(x, "x")?;
    let device = x.device();

    if q == 0 {
        return Err(Error::InvalidArgument {
            arg: "q",
            reason: "Decimation factor must be positive".to_string(),
        });
    }

    if q == 1 {
        return Ok(x.clone());
    }

    let filtered: Vec<f64> = match params.ftype {
        DecimateFilterImpl::Iir => {
            // Chebyshev type I with a ripple of 0.05 dB up to 0.8 of the new
            // Nyquist frequency, which leaves the rest for its roll-off.
            let design = client.cheby1(
                params.n,
                0.05,
                &[0.8 / q as f64],
                FilterType::Lowpass,
                FilterOutput::Sos,
                device,
            )?;
            let sos = design.as_sos().ok_or_else(|| {
                Error::Internal("cheby1 did not return the second-order sections asked".to_string())
            })?;
            if params.zero_phase {
                let padlen = (3 * (params.n + 1)).min(n - 1);
                host_f64(&client.sosfiltfilt(sos, x, None, Some(padlen))?)?
            } else {
                host_f64(&client.sosfilt(sos, x, None)?.y)?
            }
        }
        DecimateFilterImpl::Fir => {
            // Linear phase, half way down at the new Nyquist frequency.
            let too_long = || Error::InvalidArgument {
                arg: "params",
                reason: format!(
                    "a filter of order {} for a factor of {q} is too long",
                    params.n
                ),
            };
            let half = params.n.checked_mul(q).ok_or_else(too_long)?;
            let taps = half.checked_mul(2).ok_or_else(too_long)? + 1;
            let x_data: Vec<f64> = host_f64(x)?;
            let mut y = apply_fir_lowpass(&x_data, 0.5 / q as f64, taps);
            if !params.zero_phase {
                // As a causal filter gives it: later by half its length.
                y.splice(0..0, std::iter::repeat_n(0.0, half.min(n)));
                y.truncate(n);
            }
            y
        }
    };

    // Downsample by taking every q-th sample
    let output_len = n.div_ceil(q);
    let mut result = Vec::with_capacity(output_len);

    for i in 0..output_len {
        let idx = i * q;
        if idx < filtered.len() {
            result.push(filtered[idx]);
        }
    }

    tensor_of(&result, &[result.len()], x.dtype(), device)
}

/// Find peaks in a signal (CPU implementation).
///
/// This is CPU-only because it requires element-wise comparisons and
/// sequential filtering operations.
fn find_peaks_cpu(x: &Tensor<CpuRuntime>, params: PeakParams) -> Result<PeakResult<CpuRuntime>> {
    // CPU-specific: extract data for processing
    let x_data: Vec<f64> = host_f64(x)?;
    let n = x_data.len();
    let device = x.device();

    if n < 3 {
        // Need at least 3 points to find a peak
        return Ok(PeakResult {
            indices: vec![],
            heights: tensor_of(&[], &[0], x.dtype(), device)?,
            prominences: None,
        });
    }

    // Find all local maxima, a flat top counting as one peak at its middle
    let mut peaks: Vec<usize> = Vec::new();
    let mut i = 1;
    while i < n - 1 {
        if x_data[i] > x_data[i - 1] {
            let end = (i + 1..n).find(|&k| x_data[k] != x_data[i]).unwrap_or(n);
            if end < n && x_data[end] < x_data[i] {
                peaks.push((i + end - 1) / 2);
            }
            i = end;
        } else {
            i += 1;
        }
    }

    // Filter by height
    if let Some(min_height) = params.height {
        peaks.retain(|&i| x_data[i] >= min_height);
    }

    // Filter by threshold (difference from neighbors)
    if let Some(threshold) = params.threshold {
        peaks.retain(|&i| {
            let left_diff = x_data[i] - x_data[i - 1];
            let right_diff = x_data[i] - x_data[i + 1];
            left_diff >= threshold && right_diff >= threshold
        });
    }

    // Filter by distance (keep highest peak when peaks are too close)
    if let Some(min_distance) = params.distance
        && min_distance > 0
    {
        peaks = filter_by_distance(&peaks, &x_data, min_distance);
    }

    // Filter by prominence, then by width, which is measured from it
    let prominences = if params.prominence.is_some() || params.width.is_some() {
        let min_prominence = params.prominence.unwrap_or(f64::NEG_INFINITY);
        let min_width = params.width.unwrap_or(f64::NEG_INFINITY);
        let proms = compute_prominences(&peaks, &x_data);
        let widths = compute_widths(&peaks, &proms, &x_data);
        let (kept, proms): (Vec<usize>, Vec<f64>) = peaks
            .iter()
            .zip(proms)
            .zip(widths)
            .filter(|((_, p), w)| *p >= min_prominence && *w >= min_width)
            .map(|((&i, p), _)| (i, p))
            .unzip();
        peaks = kept;
        Some(tensor_of(&proms, &[proms.len()], x.dtype(), device)?)
    } else {
        None
    };

    // Extract heights
    let heights: Vec<f64> = peaks.iter().map(|&i| x_data[i]).collect();

    Ok(PeakResult {
        indices: peaks,
        heights: tensor_of(&heights, &[heights.len()], x.dtype(), device)?,
        prominences,
    })
}

/// Apply Savitzky-Golay filter (CPU implementation).
///
/// This is CPU-only because it requires convolution with computed coefficients
/// and mirror boundary handling.
fn savgol_filter_cpu(
    x: &Tensor<CpuRuntime>,
    window_length: usize,
    polyorder: usize,
    deriv: usize,
) -> Result<Tensor<CpuRuntime>> {
    // CPU-specific: extract data for processing
    let x_data: Vec<f64> = host_f64(x)?;
    let n = x_data.len();
    let device = x.device();

    if window_length.is_multiple_of(2) {
        return Err(Error::InvalidArgument {
            arg: "window_length",
            reason: "window_length must be odd".to_string(),
        });
    }

    if window_length <= polyorder.saturating_add(1) {
        return Err(Error::InvalidArgument {
            arg: "window_length",
            reason: "window_length must be greater than polyorder + 1".to_string(),
        });
    }

    if deriv > polyorder {
        return Err(Error::InvalidArgument {
            arg: "deriv",
            reason: "deriv must be <= polyorder".to_string(),
        });
    }

    if window_length > n {
        return Err(Error::InvalidArgument {
            arg: "window_length",
            reason: format!("window_length ({window_length}) exceeds the {n} samples of x"),
        });
    }

    let half_window = window_length / 2;

    // Compute Savitzky-Golay coefficients
    let coeffs = compute_savgol_coeffs(window_length, polyorder, deriv);

    // Apply filter
    let mut result = Vec::with_capacity(n);

    for i in 0..n {
        let mut sum = 0.0;

        for (j, &coeff) in coeffs.iter().enumerate() {
            let k = i as isize + j as isize - half_window as isize;
            // Mirror boundary conditions
            let idx = if k < 0 {
                (-k) as usize
            } else if k >= n as isize {
                2 * n - 2 - k as usize
            } else {
                k as usize
            };

            if idx < n {
                sum += coeff * x_data[idx];
            }
        }

        result.push(sum);
    }

    tensor_of(&result, &[n], x.dtype(), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::CpuDevice;
    use std::f64::consts::PI;

    fn setup() -> (CpuClient, CpuDevice) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (client, device)
    }

    #[test]
    fn test_hilbert_sine() {
        let (client, device) = setup();

        let n = 256;
        let freq = 5.0;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * freq * i as f64 / n as f64).sin())
            .collect();

        let x = Tensor::from_slice(&signal, &[n], &device).unwrap();
        let result = client.hilbert(&x).unwrap();

        let env = result.envelope().unwrap();
        let env_data: Vec<f64> = env.to_vec();

        // Ignore edge effects (first and last 10%)
        let start = n / 10;
        let end = n - n / 10;
        for &e in &env_data[start..end] {
            assert!((e - 1.0).abs() < 0.15, "Envelope should be ~1.0, got {}", e);
        }
    }

    #[test]
    fn test_hilbert_envelope() {
        let (client, device) = setup();

        let n = 512;
        let carrier_freq = 50.0;
        let mod_freq = 5.0;

        let signal: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / n as f64;
                (1.0 + 0.5 * (2.0 * PI * mod_freq * t).sin()) * (2.0 * PI * carrier_freq * t).sin()
            })
            .collect();

        let x = Tensor::from_slice(&signal, &[n], &device).unwrap();
        let result = client.hilbert(&x).unwrap();
        let env = result.envelope().unwrap();
        let env_data: Vec<f64> = env.to_vec();

        let env_mean: f64 = env_data.iter().sum::<f64>() / n as f64;
        assert!((env_mean - 1.0).abs() < 0.2, "Mean envelope should be ~1.0");
    }

    #[test]
    fn test_resample_upsample() {
        let (client, device) = setup();

        let signal = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let n = signal.len();
        let x = Tensor::from_slice(&signal, &[n], &device).unwrap();

        let result = client.resample(&x, 2, 1).unwrap();
        let result_data: Vec<f64> = result.to_vec();

        assert_eq!(result_data.len(), n * 2);
    }

    #[test]
    fn test_resample_downsample() {
        let (client, device) = setup();

        let n = 100;
        let signal: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin()).collect();
        let x = Tensor::from_slice(&signal, &[n], &device).unwrap();

        let result = client.resample(&x, 1, 2).unwrap();
        let result_data: Vec<f64> = result.to_vec();

        assert_eq!(result_data.len(), n.div_ceil(2));
    }

    #[test]
    fn test_decimate() {
        let (client, device) = setup();

        let n = 256;
        let signal: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 2.0 * i as f64 / n as f64).sin())
            .collect();
        let x = Tensor::from_slice(&signal, &[n], &device).unwrap();

        let params = DecimateParams::default();
        let result = client.decimate(&x, 4, params).unwrap();
        let result_data: Vec<f64> = result.to_vec();

        assert_eq!(result_data.len(), n.div_ceil(4));

        let max_val = result_data.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        assert!(max_val > 0.1, "Decimated signal should preserve content");
    }

    #[test]
    fn test_find_peaks_simple() {
        let (client, device) = setup();

        let signal = vec![0.0, 1.0, 0.0, 2.0, 0.0, 1.5, 0.0];
        let x = Tensor::from_slice(&signal, &[signal.len()], &device).unwrap();

        let params = PeakParams::new();
        let result = client.find_peaks(&x, params).unwrap();

        assert_eq!(result.indices, vec![1, 3, 5]);

        let heights: Vec<f64> = result.heights.to_vec();
        assert!((heights[0] - 1.0).abs() < 1e-10);
        assert!((heights[1] - 2.0).abs() < 1e-10);
        assert!((heights[2] - 1.5).abs() < 1e-10);
    }

    #[test]
    fn test_find_peaks_with_height() {
        let (client, device) = setup();

        let signal = vec![0.0, 1.0, 0.0, 2.0, 0.0, 0.5, 0.0];
        let x = Tensor::from_slice(&signal, &[signal.len()], &device).unwrap();

        let params = PeakParams::new().with_height(1.0);
        let result = client.find_peaks(&x, params).unwrap();

        assert_eq!(result.indices, vec![1, 3]);
    }

    #[test]
    fn test_find_peaks_with_distance() {
        let (client, device) = setup();

        let signal = vec![0.0, 1.0, 0.5, 1.2, 0.0, 0.0, 2.0, 0.0];
        let x = Tensor::from_slice(&signal, &[signal.len()], &device).unwrap();

        let params = PeakParams::new().with_distance(3);
        let result = client.find_peaks(&x, params).unwrap();

        assert!(result.indices.len() <= 3);
        assert!(result.indices.contains(&6));
    }

    #[test]
    fn test_savgol_smoothing() {
        let (client, device) = setup();

        let n = 101;
        let signal: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / (n - 1) as f64;
                t * t + 0.1 * ((i * 7) as f64).sin()
            })
            .collect();

        let x = Tensor::from_slice(&signal, &[n], &device).unwrap();

        let result = client.savgol_filter(&x, 11, 2, 0).unwrap();
        let result_data: Vec<f64> = result.to_vec();

        assert_eq!(result_data.len(), n);

        for (i, &val) in result_data.iter().enumerate().take(80).skip(20) {
            let t = i as f64 / (n - 1) as f64;
            let expected = t * t;
            assert!(
                (val - expected).abs() < 0.15,
                "Smoothed value at {} should be close to {} (got {})",
                i,
                expected,
                val
            );
        }
    }

    #[test]
    fn test_savgol_derivative() {
        let (client, device) = setup();

        let n = 101;
        let signal: Vec<f64> = (0..n)
            .map(|i| {
                let t = (i as f64 - 50.0) / 50.0;
                t * t
            })
            .collect();

        let x = Tensor::from_slice(&signal, &[n], &device).unwrap();

        let result = client.savgol_filter(&x, 11, 3, 1).unwrap();
        let result_data: Vec<f64> = result.to_vec();

        let scale = 50.0;
        for (i, &val) in result_data.iter().enumerate().take(80).skip(20) {
            let t = (i as f64 - 50.0) / 50.0;
            let expected_deriv = 2.0 * t / scale;
            assert!(
                (val - expected_deriv).abs() < 0.1,
                "Derivative at {} should be ~{} (got {})",
                i,
                expected_deriv,
                val
            );
        }
    }

    #[test]
    fn test_find_peaks_with_prominence() {
        let (client, device) = setup();

        let signal = vec![0.0, 1.0, 0.8, 2.0, 0.5, 0.6, 0.0];
        let x = Tensor::from_slice(&signal, &[signal.len()], &device).unwrap();

        let params = PeakParams::new().with_prominence(0.5);
        let result = client.find_peaks(&x, params).unwrap();

        assert!(
            result.indices.contains(&3),
            "Should find the prominent peak"
        );

        assert!(result.prominences.is_some());
    }
}
