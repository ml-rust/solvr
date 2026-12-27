//! Simple periodogram computation.
//!
//! Uses numr tensor ops - backend-optimized (SIMD on CPU, kernels on GPU).
use crate::DType;

use crate::signal::impl_generic::helpers::{DetrendMode, detrend_tensor_impl, power_spectrum_impl};
use crate::signal::impl_generic::spectral::helpers::{
    generate_window, onesided_factors, two_sided_source_bins,
};
use crate::signal::traits::spectral::{Detrend, PeriodogramParams, PeriodogramResult, PsdScaling};
use numr::algorithm::fft::{FftAlgorithms, FftNormalization};
use numr::error::{Error, Result};
use numr::ops::{ComplexOps, ReduceOps, ScalarOps, ShapeOps, TensorOps, UtilityOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Compute periodogram using numr FFT operations.
///
/// Uses tensor operations throughout - no CPU transfers.
pub fn periodogram_impl<R, C>(
    client: &C,
    x: &Tensor<R>,
    params: PeriodogramParams<R>,
) -> Result<PeriodogramResult<R>>
where
    R: Runtime<DType = DType>,
    C: FftAlgorithms<R>
        + ComplexOps<R>
        + ScalarOps<R>
        + TensorOps<R>
        + ReduceOps<R>
        + ShapeOps<R>
        + UtilityOps<R>
        + RuntimeClient<R>,
{
    let n = x.shape()[0];

    if n == 0 {
        return Err(Error::InvalidArgument {
            arg: "x",
            reason: "Input signal cannot be empty".to_string(),
        });
    }

    // Determine nfft (power of 2 for FFT)
    let nfft_requested = params.nfft.unwrap_or(n).max(n);
    let nfft = nfft_requested.next_power_of_two();

    // Generate window tensor
    let window = generate_window(&params.window, n, &params.device)?;

    // Compute window sum of squares for normalization
    let win_sq = client.mul(&window, &window)?;
    let win_sum_sq_tensor = client.sum(&win_sq, &[0], false)?;
    let win_sum_sq: f64 = win_sum_sq_tensor.item()?;

    // Apply detrending
    let detrend_mode = match params.detrend {
        Detrend::None => DetrendMode::None,
        Detrend::Constant => DetrendMode::Constant,
        Detrend::Linear => DetrendMode::Linear,
    };
    let x_detrended = detrend_tensor_impl(client, x, detrend_mode)?;

    // Apply window
    let x_windowed = client.mul(&x_detrended, &window)?;

    // Pad to nfft if necessary
    let x_padded = if nfft > n {
        let pad_amount = nfft - n;
        client.pad(&x_windowed, &[0, pad_amount], 0.0)?
    } else {
        x_windowed
    };

    // Compute FFT via numr
    let fft_result = client.rfft(&x_padded, FftNormalization::None)?;

    // Compute power spectrum: |FFT|²
    let power = power_spectrum_impl(client, &fft_result)?;

    // Apply scaling
    let scale = match params.scaling {
        PsdScaling::Density => 1.0 / (params.fs * win_sum_sq),
        PsdScaling::Spectrum => {
            // A sine's peak reads its power, whatever the window.
            let win_sum: f64 = client.sum(&window, &[0], false)?.item()?;
            1.0 / (win_sum * win_sum)
        }
    };

    let psd_scaled = client.mul_scalar(&power, scale)?;

    // One-sided: fold the negative frequencies onto the positive bins.
    // Two-sided: mirror the half spectrum into all `nfft` bins, in
    // `fftfreq` order. A real signal's spectrum is symmetric.
    let (psd_final, freqs) = if params.onesided {
        let factors = onesided_factors(nfft);
        let factors = Tensor::from_slice(&factors, &[factors.len()], &params.device)?;
        let psd_final = client.mul(&psd_scaled, &factors)?;
        let freqs = client.rfftfreq(nfft, 1.0 / params.fs, psd_final.dtype(), &params.device)?;
        (psd_final, freqs)
    } else {
        let bins = two_sided_source_bins(nfft);
        let bins = Tensor::from_slice(&bins, &[nfft], &params.device)?;
        let psd_final = client.index_select(&psd_scaled, 0, &bins)?;
        let freqs = client.fftfreq(nfft, 1.0 / params.fs, psd_final.dtype(), &params.device)?;
        (psd_final, freqs)
    };

    Ok(PeriodogramResult {
        freqs,
        psd: psd_final,
    })
}
