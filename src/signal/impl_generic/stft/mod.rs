//! Generic STFT/ISTFT implementations.
//!
//! Short-Time Fourier Transform and inverse for spectral analysis.
//! All computation stays on device - no GPU->CPU->GPU roundtrips.

use crate::DType;

mod istft;

pub use istft::istft_impl;

use super::helpers::complex_magnitude_pow_impl;
use super::padding::pad_1d_reflect_impl;
use crate::signal::{stft_num_frames, validate_signal_dtype, validate_stft_params};
use crate::window::WindowFunctions;
use numr::algorithm::fft::{FftAlgorithms, FftNormalization};
use numr::error::{Error, Result};
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Generic implementation of STFT.
///
/// All computation stays on the device.
pub fn stft_impl<R, C>(
    client: &C,
    signal: &Tensor<R>,
    n_fft: usize,
    hop_length: Option<usize>,
    window: Option<&Tensor<R>>,
    center: bool,
    normalized: bool,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: FftAlgorithms<R> + WindowFunctions<R> + TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let dtype = signal.dtype();
    validate_signal_dtype(dtype, "stft")?;

    let hop = hop_length.unwrap_or(n_fft / 4);
    validate_stft_params(n_fft, hop, "stft")?;

    let signal_contig = signal.contiguous()?;
    let ndim = signal_contig.ndim();

    if ndim == 0 {
        return Err(Error::InvalidArgument {
            arg: "signal",
            reason: "stft requires at least 1D signal".to_string(),
        });
    }

    let signal_len = signal_contig.shape()[ndim - 1];

    // Get or create window
    let default_window;
    let win = if let Some(w) = window {
        if w.shape() != [n_fft] {
            return Err(Error::InvalidArgument {
                arg: "window",
                reason: format!("window must have shape [{n_fft}], got {:?}", w.shape()),
            });
        }
        if w.dtype() != dtype {
            return Err(Error::InvalidArgument {
                arg: "window",
                reason: format!(
                    "window dtype {:?} must match signal dtype {dtype:?}",
                    w.dtype()
                ),
            });
        }
        w
    } else {
        default_window = client.hann_window(n_fft, dtype, client.device())?;
        &default_window
    };

    // Calculate number of frames
    let n_frames = stft_num_frames(signal_len, n_fft, hop, center);

    if n_frames == 0 {
        return Err(Error::InvalidArgument {
            arg: "signal",
            reason: format!("signal too short for STFT: length={signal_len}, n_fft={n_fft}"),
        });
    }

    // Pad signal if centering
    let padded_signal = if center {
        let pad_left = n_fft / 2;
        let pad_right = n_fft / 2;
        pad_1d_reflect_impl(client, &signal_contig, pad_left, pad_right)?
    } else {
        signal_contig.clone()
    };

    let norm = if normalized {
        FftNormalization::Ortho
    } else {
        FftNormalization::None
    };
    let batch = &signal_contig.shape()[..ndim - 1];
    let rows: usize = batch.iter().product();
    let padded_signal = padded_signal.reshape(&[rows, padded_signal.shape()[ndim - 1]])?;

    // The frames are transformed together, in chunks that bound the memory in use.
    let chunk = frames_per_chunk(rows, n_fft);
    let mut spectra: Vec<Tensor<R>> = Vec::with_capacity(n_frames.div_ceil(chunk));
    for first in (0..n_frames).step_by(chunk) {
        let count = chunk.min(n_frames - first);
        let frames = split_frames(client, &padded_signal, first * hop, count, n_fft, hop)?;
        spectra.push(client.rfft(&client.mul(&frames, win)?, norm)?);
    }
    let spectra: Vec<&Tensor<R>> = spectra.iter().collect();
    client
        .cat(&spectra, 1)?
        .reshape(&[batch, &[n_frames, n_fft / 2 + 1]].concat())
}

/// How many frames to transform at once, for `rows` signals.
fn frames_per_chunk(rows: usize, n_fft: usize) -> usize {
    const SAMPLES: usize = 1 << 20;
    (SAMPLES / rows.saturating_mul(n_fft).max(1)).max(1)
}

/// Every how many frames one starts at or after the end of another.
fn frames_apart(count: usize, n_fft: usize, hop: usize) -> usize {
    n_fft.div_ceil(hop).min(count)
}

/// Cuts `count` frames of `n_fft` samples, `hop` apart from `start` on, out of
/// each row of `signal`: `[rows, samples]` becomes `[rows, count, n_fft]`.
///
/// Frames that do not overlap are cut by one reshape, so there are at most
/// `n_fft / hop` copies, rounded up, whatever the number of frames.
fn split_frames<R, C>(
    client: &C,
    signal: &Tensor<R>,
    start: usize,
    count: usize,
    n_fft: usize,
    hop: usize,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R>,
{
    let rows = signal.shape()[0];
    let apart = frames_apart(count, n_fft, hop);
    let per_group = count.div_ceil(apart);
    // A group is a run of frames next to each other, each with the samples up to the next.
    let width = (apart * hop).max(n_fft);
    let needed = (apart - 1) * hop + per_group * width;
    let available = needed.min(signal.shape()[1] - start);
    let signal = signal.narrow(1, start, available)?.contiguous()?;
    let signal = if available < needed {
        client.pad(&signal, &[0, needed - available], 0.0)?
    } else {
        signal
    };
    let groups: Vec<Tensor<R>> = (0..apart)
        .map(|group| {
            signal
                .narrow(1, group * hop, per_group * width)?
                .contiguous()?
                .reshape(&[rows, per_group, 1, width])?
                .narrow(3, 0, n_fft)
        })
        .collect::<Result<_>>()?;
    let groups: Vec<&Tensor<R>> = groups.iter().collect();
    client
        .cat(&groups, 2)?
        .reshape(&[rows, per_group * apart, n_fft])?
        .narrow(1, 0, count)?
        .contiguous()
}

/// Generic implementation of spectrogram.
pub fn spectrogram_impl<R, C>(
    client: &C,
    signal: &Tensor<R>,
    n_fft: usize,
    hop_length: Option<usize>,
    window: Option<&Tensor<R>>,
    power: f64,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: FftAlgorithms<R> + WindowFunctions<R> + TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let stft_result = stft_impl(client, signal, n_fft, hop_length, window, true, false)?;
    let dtype = signal.dtype();
    complex_magnitude_pow_impl(client, &stft_result, power, dtype)
}
