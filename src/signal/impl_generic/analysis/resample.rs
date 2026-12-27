//! Signal resampling using FFT-based method.
//!
//! Uses numr tensor ops - backend-optimized (SIMD on CPU, kernels on GPU).
use crate::DType;
use crate::common::len_1d;

use numr::algorithm::fft::{FftAlgorithms, FftDirection, FftNormalization};
use numr::error::{Error, Result};
use numr::ops::{ComplexOps, ScalarOps, ShapeOps, TensorOps, UtilityOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Resample a signal using FFT-based method.
///
/// Uses numr FFT operations (backend-optimized).
///
/// # Algorithm
///
/// 1. Lengthen the signal to a multiple of `den`, along a line back to its first
///    sample, so that the new length is whole and the spacing exact
/// 2. Compute its FFT
/// 3. Cut the spectrum down to the new length, or widen it with zeros
/// 4. Compute the inverse FFT
pub fn resample_impl<R, C>(client: &C, x: &Tensor<R>, num: usize, den: usize) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: FftAlgorithms<R>
        + ComplexOps<R>
        + ScalarOps<R>
        + TensorOps<R>
        + ShapeOps<R>
        + UtilityOps<R>
        + RuntimeClient<R>,
{
    let n = len_1d(x, "x")?;
    let device = x.device();

    if num == 0 || den == 0 {
        return Err(Error::InvalidArgument {
            arg: "num/den",
            reason: "Resampling factors must be positive".to_string(),
        });
    }

    // Simple case: no resampling
    if num == den {
        return Ok(x.clone());
    }

    let too_long = || Error::InvalidArgument {
        arg: "num/den",
        reason: format!("resampling {n} samples by {num}/{den} is too long"),
    };
    let output_len = n.checked_mul(num).ok_or_else(too_long)?.div_ceil(den);
    let common = gcd(num, den);
    let (num, den) = (num / common, den / common);
    let periods = n.div_ceil(den);
    let fits = |len: &usize| *len <= isize::MAX as usize / 16;
    let from = periods.checked_mul(den).filter(fits).ok_or_else(too_long)?;
    let to = periods.checked_mul(num).filter(fits).ok_or_else(too_long)?;

    let x = if from > n {
        let missing = from - n;
        let step = 1.0 / (missing + 1) as f64;
        let back = client.arange(1.0, (missing + 1) as f64, 1.0, x.dtype())?;
        let back = client.mul_scalar(&back, step)?;
        let first = x.narrow(0, 0, 1)?.contiguous()?;
        let last = x.narrow(0, n - 1, 1)?.contiguous()?;
        let climb = client.mul(&back, &client.sub(&first, &last)?)?;
        client.cat(&[x, &client.add(&climb, &last)?], 0)?
    } else {
        x.clone()
    };

    let zeros = Tensor::zeros(&[from], x.dtype(), device)?;
    let spectrum = client.fft(
        &client.make_complex(&x, &zeros)?,
        FftDirection::Forward,
        FftNormalization::None,
    )?;

    // Bins 0..=half stand for the positive frequencies both lengths can hold and
    // the last `(shorter - 1) / 2` for the negative ones.
    let shorter = from.min(to);
    let half = shorter / 2;
    let negative = (shorter - 1) / 2;
    let mut parts = vec![spectrum.narrow(0, 0, half + 1)?];
    if to < from && shorter.is_multiple_of(2) {
        // Both frequencies that meet at the new Nyquist fall into its one bin.
        let below = spectrum.narrow(0, 0, half)?;
        let nyquist = client.add(
            &spectrum.narrow(0, half, 1)?.contiguous()?,
            &spectrum.narrow(0, from - half, 1)?.contiguous()?,
        )?;
        parts = vec![below, nyquist];
    }
    let gap = to - half - 1 - negative;
    if gap > 0 {
        let zeros = Tensor::zeros(&[gap], x.dtype(), device)?;
        parts.push(client.make_complex(&zeros, &zeros)?);
    }
    if negative > 0 {
        parts.push(spectrum.narrow(0, from - negative, negative)?);
    }
    let parts: Vec<&Tensor<R>> = parts.iter().collect();
    let resampled = client.fft(
        &client.cat(&parts, 0)?,
        FftDirection::Inverse,
        FftNormalization::Backward,
    )?;

    // The inverse divides by the new length, the forward sum has the old one.
    let resampled = client.mul_scalar(&client.real(&resampled)?, to as f64 / from as f64)?;
    resampled.narrow(0, 0, output_len)?.contiguous()
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}
