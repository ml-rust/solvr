//! Cross spectral density estimation using Welch's method.
//!
//! Uses numr tensor ops - backend-optimized (SIMD on CPU, kernels on GPU).
use crate::DType;
use crate::common::{len_1d, tensor_of};

use crate::signal::impl_generic::helpers::{
    DetrendMode, detrend_tensor_impl, extract_segments_impl,
};
use crate::signal::impl_generic::spectral::helpers::{
    cross_power, generate_window, onesided_factors, scale_power, two_sided_imag_signs,
    two_sided_source_bins,
};
use crate::signal::traits::spectral::{CsdResult, Detrend, WelchParams};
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
    let window = generate_window(&params.window, nperseg, x.dtype(), &params.device)?;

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

    // Cross spectrum conj(X) * Y, averaged across the segments and scaled.
    let average = |part: &Tensor<R>| {
        let mean = client.div_scalar(&client.sum(part, &[0], false)?, num_segments as f64)?;
        scale_power(client, &mean, &window, params.fs, params.scaling)
    };
    let [re, im] = cross_power(client, &x_fft, &y_fft)?;
    let (pxy_real_base, pxy_imag_base) = (average(&re)?, average(&im)?);

    // One-sided: fold the negative frequencies onto the positive bins.
    // Two-sided: mirror the half spectrum into all `nfft` bins, in
    // `fftfreq` order. For real signals a mirrored bin is the conjugate.
    let (pxy_real, pxy_imag, freqs) = if params.onesided {
        let factors = onesided_factors(nfft);
        let factors = tensor_of(
            &factors,
            &[factors.len()],
            pxy_real_base.dtype(),
            &params.device,
        )?;
        let pxy_real = client.mul(&pxy_real_base, &factors)?;
        let pxy_imag = client.mul(&pxy_imag_base, &factors)?;
        let freqs = client.rfftfreq(nfft, 1.0 / params.fs, pxy_real.dtype(), &params.device)?;
        (pxy_real, pxy_imag, freqs)
    } else {
        let bins = two_sided_source_bins(nfft);
        let bins = Tensor::from_slice(&bins, &[nfft], &params.device)?;
        let signs = two_sided_imag_signs(nfft);
        let signs = tensor_of(&signs, &[nfft], pxy_imag_base.dtype(), &params.device)?;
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
