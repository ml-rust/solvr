//! Cross spectral density estimation using Welch's method.
//!
//! Uses numr tensor ops - backend-optimized (SIMD on CPU, kernels on GPU).
use crate::DType;
use crate::common::len_1d;

use crate::signal::impl_generic::helpers::{
    DetrendMode, detrend_tensor_impl, extract_segments_impl,
};
use crate::signal::impl_generic::spectral::helpers::{
    generate_window, onesided_factors, two_sided_imag_signs, two_sided_source_bins,
};
use crate::signal::traits::spectral::{CsdResult, Detrend, PsdScaling, WelchParams};
use numr::algorithm::fft::{FftAlgorithms, FftNormalization};
use numr::error::{Error, Result};
use numr::ops::{ComplexOps, ReduceOps, ScalarOps, ShapeOps, TensorOps, UtilityOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Compute cross spectral density using Welch's method.
///
/// Uses batched FFT operations - backend-optimized via numr.
pub fn csd_impl<R, C>(
    client: &C,
    x: &Tensor<R>,
    y: &Tensor<R>,
    params: WelchParams<R>,
) -> Result<CsdResult<R>>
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
    let nx = len_1d(x, "x")?;
    let ny = len_1d(y, "y")?;

    if nx != ny {
        return Err(Error::InvalidArgument {
            arg: "y",
            reason: "x and y must have the same length".to_string(),
        });
    }

    let n = nx;

    if n == 0 {
        return Err(Error::InvalidArgument {
            arg: "x",
            reason: "Input signals cannot be empty".to_string(),
        });
    }

    // Determine segment parameters
    let nperseg = params.nperseg.unwrap_or(256.min(n));
    let noverlap = params.noverlap.unwrap_or(nperseg / 2);
    let nfft = params.nfft.unwrap_or(nperseg).max(nperseg);

    if nperseg > n {
        return Err(Error::InvalidArgument {
            arg: "nperseg",
            reason: format!(
                "nperseg ({}) cannot be greater than signal length ({})",
                nperseg, n
            ),
        });
    }

    // FFT requires power of 2
    let nfft = nfft
        .checked_next_power_of_two()
        .ok_or_else(|| Error::InvalidArgument {
            arg: "nfft",
            reason: format!("an nfft of {nfft} is too large"),
        })?;

    if noverlap >= nperseg {
        return Err(Error::InvalidArgument {
            arg: "noverlap",
            reason: "noverlap must be less than nperseg".to_string(),
        });
    }

    // Generate window tensor
    let window = generate_window(&params.window, nperseg, &params.device)?;

    // Compute window sum of squares for normalization
    let win_sq = client.mul(&window, &window)?;
    let win_sum_sq_tensor = client.sum(&win_sq, &[0], false)?;
    let win_sum_sq: f64 = win_sum_sq_tensor.item()?;

    // Extract overlapping segments as 2D tensors [num_segments, nperseg]
    let x_segments = extract_segments_impl(client, x, nperseg, noverlap)?;
    let y_segments = extract_segments_impl(client, y, nperseg, noverlap)?;
    let num_segments = x_segments.shape()[0];

    // Apply detrending to each segment
    let detrend_mode = match params.detrend {
        Detrend::None => DetrendMode::None,
        Detrend::Constant => DetrendMode::Constant,
        Detrend::Linear => DetrendMode::Linear,
    };
    let x_detrended = detrend_tensor_impl(client, &x_segments, detrend_mode)?;
    let y_detrended = detrend_tensor_impl(client, &y_segments, detrend_mode)?;

    // Apply window to each segment (broadcast window across segments)
    let window_broadcast = window.reshape(&[1, nperseg])?;
    let x_windowed = client.mul(&x_detrended, &window_broadcast)?;
    let y_windowed = client.mul(&y_detrended, &window_broadcast)?;

    // Pad to nfft if necessary
    let x_padded = if nfft > nperseg {
        let pad_amount = nfft - nperseg;
        client.pad(&x_windowed, &[0, pad_amount], 0.0)?
    } else {
        x_windowed
    };

    let y_padded = if nfft > nperseg {
        let pad_amount = nfft - nperseg;
        client.pad(&y_windowed, &[0, pad_amount], 0.0)?
    } else {
        y_windowed
    };

    // Compute batch FFT via numr
    let x_fft = client.rfft(&x_padded, FftNormalization::None)?;
    let y_fft = client.rfft(&y_padded, FftNormalization::None)?;

    // Cross spectrum: conj(X) * Y
    let x_conj = client.conj(&x_fft)?;
    let pxy_complex = client.mul(&x_conj, &y_fft)?;

    // Average across segments (dim 0)
    let pxy_sum = client.sum(&pxy_complex, &[0], false)?;
    let pxy_avg = client.div_scalar(&pxy_sum, num_segments as f64)?;

    // Apply scaling
    let scale = match params.scaling {
        PsdScaling::Density => 1.0 / (params.fs * win_sum_sq),
        PsdScaling::Spectrum => {
            // A sine's peak reads its power, whatever the window.
            let win_sum: f64 = client.sum(&window, &[0], false)?.item()?;
            1.0 / (win_sum * win_sum)
        }
    };

    let pxy_scaled = client.mul_scalar(&pxy_avg, scale)?;

    // Extract real and imaginary parts first (to avoid Complex * F64 tensor issues)
    let pxy_real_base = client.real(&pxy_scaled)?;
    let pxy_imag_base = client.imag(&pxy_scaled)?;

    // One-sided: fold the negative frequencies onto the positive bins.
    // Two-sided: mirror the half spectrum into all `nfft` bins, in
    // `fftfreq` order. For real signals a mirrored bin is the conjugate.
    let (pxy_real, pxy_imag, freqs) = if params.onesided {
        let factors = onesided_factors(nfft);
        let factors = Tensor::from_slice(&factors, &[factors.len()], &params.device)?;
        let pxy_real = client.mul(&pxy_real_base, &factors)?;
        let pxy_imag = client.mul(&pxy_imag_base, &factors)?;
        let freqs = client.rfftfreq(nfft, 1.0 / params.fs, pxy_real.dtype(), &params.device)?;
        (pxy_real, pxy_imag, freqs)
    } else {
        let bins = two_sided_source_bins(nfft);
        let bins = Tensor::from_slice(&bins, &[nfft], &params.device)?;
        let signs = two_sided_imag_signs(nfft);
        let signs = Tensor::from_slice(&signs, &[nfft], &params.device)?;
        let pxy_real = client.index_select(&pxy_real_base, 0, &bins)?;
        let pxy_imag = client.mul(&client.index_select(&pxy_imag_base, 0, &bins)?, &signs)?;
        let freqs = client.fftfreq(nfft, 1.0 / params.fs, pxy_real.dtype(), &params.device)?;
        (pxy_real, pxy_imag, freqs)
    };

    Ok(CsdResult {
        freqs,
        pxy_real,
        pxy_imag,
    })
}
