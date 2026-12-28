//! Generic ISTFT (Inverse Short-Time Fourier Transform) implementation.
//!
//! This implementation keeps all data on device using tensor operations.
//! No GPU->CPU->GPU roundtrips in the algorithm loop.

use crate::signal::validate_stft_params;

use super::{frames_apart, frames_per_chunk};
use crate::window::WindowFunctions;
use numr::algorithm::fft::{FftAlgorithms, FftNormalization};
use numr::dtype::DType;
use numr::error::{Error, Result};
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Generic implementation of ISTFT.
///
/// All computation stays on the device.
pub fn istft_impl<R, C>(
    client: &C,
    stft_matrix: &Tensor<R>,
    hop_length: Option<usize>,
    window: Option<&Tensor<R>>,
    center: bool,
    length: Option<usize>,
    normalized: bool,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: FftAlgorithms<R> + WindowFunctions<R> + TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let dtype = stft_matrix.dtype();

    if !dtype.is_complex() {
        return Err(Error::UnsupportedDType { dtype, op: "istft" });
    }

    let real_dtype = match dtype {
        DType::Complex64 => DType::F32,
        DType::Complex128 => DType::F64,
        _ => unreachable!(),
    };

    let stft_contig = stft_matrix.contiguous()?;
    let ndim = stft_contig.ndim();

    if ndim < 2 {
        return Err(Error::InvalidArgument {
            arg: "stft_matrix",
            reason: "istft requires at least 2D input [n_frames, freq_bins]".to_string(),
        });
    }

    let n_frames = stft_contig.shape()[ndim - 2];
    let freq_bins = stft_contig.shape()[ndim - 1];
    let n_fft = freq_bins.saturating_sub(1) * 2;

    let hop = hop_length.unwrap_or(n_fft / 4);
    validate_stft_params(n_fft, hop, "istft")?;

    // Get or create window
    let default_window;
    let win = if let Some(w) = window {
        if w.shape() != [n_fft] {
            return Err(Error::InvalidArgument {
                arg: "window",
                reason: format!("window must have shape [{n_fft}], got {:?}", w.shape()),
            });
        }
        if w.dtype() != real_dtype {
            return Err(Error::InvalidArgument {
                arg: "window",
                reason: format!(
                    "window dtype {:?} must match signal dtype {real_dtype:?}",
                    w.dtype()
                ),
            });
        }
        w
    } else {
        default_window = client.hann_window(n_fft, real_dtype, client.device())?;
        &default_window
    };

    if n_frames == 0 {
        return Err(Error::InvalidArgument {
            arg: "stft_matrix",
            reason: "istft requires at least one frame".to_string(),
        });
    }

    let norm = if normalized {
        FftNormalization::Ortho
    } else {
        FftNormalization::Backward
    };
    let batch = &stft_contig.shape()[..ndim - 2];
    let rows: usize = batch.iter().product();
    let spectra = stft_contig.reshape(&[rows, n_frames, freq_bins])?;

    let full_len = n_fft + (n_frames - 1) * hop;
    let pad_left = if center { n_fft / 2 } else { 0 };
    let final_len = length.unwrap_or_else(|| full_len.saturating_sub(2 * pad_left));
    if final_len == 0 {
        return Err(Error::InvalidArgument {
            arg: "length",
            reason: format!(
                "istft output length is 0 (n_frames={n_frames}, n_fft={n_fft}, center={center}); provide more frames or explicit length"
            ),
        });
    }

    // The frames are transformed together, in chunks that bound the memory in use.
    let chunk = frames_per_chunk(rows, n_fft);
    let mut frames: Vec<Tensor<R>> = Vec::with_capacity(n_frames.div_ceil(chunk));
    for first in (0..n_frames).step_by(chunk) {
        let spectra = spectra
            .narrow(1, first, chunk.min(n_frames - first))?
            .contiguous()?;
        frames.push(client.mul(&client.irfft(&spectra, Some(n_fft), norm)?, win)?);
    }
    let frames: Vec<&Tensor<R>> = frames.iter().collect();
    let output = overlap_add(client, &client.cat(&frames, 1)?, hop)?;

    // Every sample is divided by the sum of the squared windows over it.
    let window_sq = client.mul(win, win)?.reshape(&[1, 1, n_fft])?;
    let window_sq = window_sq
        .broadcast_to(&[1, n_frames, n_fft])?
        .contiguous()?;
    let window_sum = overlap_add(client, &window_sq, hop)?;
    let eps = Tensor::<R>::full_scalar(&[1, full_len], real_dtype, 1e-8, client.device())?;
    let output = client.div(&output, &client.maximum(&window_sum, &eps)?)?;

    // Leave out the padding, and end at the length asked for.
    let available = final_len.min(full_len - pad_left);
    let mut output = output.narrow(1, pad_left, available)?.contiguous()?;
    if available < final_len {
        output = client.pad(&output, &[0, final_len - available], 0.0)?;
    }
    output.reshape(&[batch, &[final_len]].concat())
}

/// Adds up frames that start `hop` samples apart: `[rows, count, n_fft]` becomes
/// `[rows, n_fft + (count - 1) * hop]`.
///
/// Frames that do not overlap are laid next to each other by one reshape, so
/// there are at most `n_fft / hop` additions, rounded up, whatever the number of
/// frames.
fn overlap_add<R, C>(client: &C, frames: &Tensor<R>, hop: usize) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R>,
{
    let [rows, count, n_fft] = [0, 1, 2].map(|dim| frames.shape()[dim]);
    let apart = frames_apart(count, n_fft, hop);
    let per_group = count.div_ceil(apart);
    // Each frame with the zeros up to the next of its group.
    let width = (apart * hop).max(n_fft);
    let missing = per_group * apart - count;
    let frames = client.pad(frames, &[0, width - n_fft, 0, missing], 0.0)?;
    let frames = frames.reshape(&[rows, per_group, apart, width])?;

    let mut sum: Option<Tensor<R>> = None;
    for group in 0..apart {
        let run = frames
            .narrow(2, group, 1)?
            .contiguous()?
            .reshape(&[rows, per_group * width])?;
        let run = client.pad(&run, &[group * hop, (apart - 1 - group) * hop], 0.0)?;
        sum = Some(match sum {
            Some(sum) => client.add(&sum, &run)?,
            None => run,
        });
    }
    let sum = sum.ok_or_else(|| Error::Internal("no frames to add".to_string()))?;
    sum.narrow(1, 0, n_fft + (count - 1) * hop)?.contiguous()
}
