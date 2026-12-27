//! Generic implementations of wavelet transform algorithms.
use crate::DType;
use crate::common::{host_f64, tensor_of};

use super::traits::{CwtResult, Dwt2dResult, DwtResult, ExtensionMode, WavedecResult};
use super::types::Wavelet;
use numr::error::{Error, Result};
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Compute single-level discrete wavelet transform.
pub fn dwt_impl<R, C>(
    _client: &C,
    x: &Tensor<R>,
    wavelet: &Wavelet,
    mode: ExtensionMode,
) -> Result<DwtResult<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + TensorOps<R> + RuntimeClient<R>,
{
    let x_data: Vec<f64> = host_f64(x)?;
    let n = x_data.len();
    let device = x.device();

    if n == 0 {
        return Err(Error::InvalidArgument {
            arg: "x",
            reason: "Input signal cannot be empty".to_string(),
        });
    }

    check_filters(wavelet)?;
    let (approx, detail) = analyze(&x_data, wavelet, mode);

    Ok(DwtResult {
        approx: tensor_of(&approx, &[approx.len()], x.dtype(), device)?,
        detail: tensor_of(&detail, &[detail.len()], x.dtype(), device)?,
    })
}

/// Compute inverse discrete wavelet transform.
pub fn idwt_impl<R, C>(
    _client: &C,
    coeffs: &DwtResult<R>,
    wavelet: &Wavelet,
    // The coefficients hold the signal whatever its extension was.
    _mode: ExtensionMode,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + TensorOps<R> + RuntimeClient<R>,
{
    let approx: Vec<f64> = host_f64(&coeffs.approx)?;
    let detail: Vec<f64> = host_f64(&coeffs.detail)?;
    let device = coeffs.approx.device();

    check_filters(wavelet)?;
    let result = synthesize(&approx, &detail, wavelet)?;

    tensor_of(&result, &[result.len()], coeffs.approx.dtype(), device)
}

/// Multi-level wavelet decomposition.
pub fn wavedec_impl<R, C>(
    client: &C,
    x: &Tensor<R>,
    wavelet: &Wavelet,
    mode: ExtensionMode,
    level: usize,
) -> Result<WavedecResult<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + TensorOps<R> + RuntimeClient<R>,
{
    if level == 0 {
        return Err(Error::InvalidArgument {
            arg: "level",
            reason: "Level must be at least 1".to_string(),
        });
    }

    let mut details = Vec::with_capacity(level);
    let mut current = x.clone();

    for _ in 0..level {
        let dwt_result = dwt_impl(client, &current, wavelet, mode)?;
        details.push(dwt_result.detail);
        current = dwt_result.approx;
    }

    Ok(WavedecResult {
        approx: current,
        details,
    })
}

/// Multi-level wavelet reconstruction.
pub fn waverec_impl<R, C>(
    client: &C,
    coeffs: &WavedecResult<R>,
    wavelet: &Wavelet,
    mode: ExtensionMode,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + TensorOps<R> + RuntimeClient<R>,
{
    let mut current = coeffs.approx.clone();

    // Reconstruct from coarsest to finest
    for detail in coeffs.details.iter().rev() {
        // An odd length came back with one sample more.
        let extra = usize::from(current.numel() == detail.numel() + 1);
        let dwt_coeffs = DwtResult {
            approx: current.narrow(0, 0, current.numel() - extra)?,
            detail: detail.clone(),
        };
        current = idwt_impl(client, &dwt_coeffs, wavelet, mode)?;
    }

    Ok(current)
}

/// 2D discrete wavelet transform.
pub fn dwt2_impl<R, C>(
    _client: &C,
    x: &Tensor<R>,
    wavelet: &Wavelet,
    mode: ExtensionMode,
) -> Result<Dwt2dResult<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + TensorOps<R> + RuntimeClient<R>,
{
    let shape = x.shape();
    if shape.len() != 2 {
        return Err(Error::InvalidArgument {
            arg: "x",
            reason: "Input must be 2D".to_string(),
        });
    }

    let rows = shape[0];
    let cols = shape[1];
    let x_data: Vec<f64> = host_f64(x)?;
    let device = x.device();

    if rows == 0 || cols == 0 {
        return Err(Error::InvalidArgument {
            arg: "x",
            reason: "Input image cannot be empty".to_string(),
        });
    }

    check_filters(wavelet)?;

    // Rows first, then the columns of both halves.
    let (row_lo, row_hi, new_cols) = analyze_rows(&x_data, cols, wavelet, mode);
    let columns = |half: &[f64]| {
        let (lo, hi, new_rows) =
            analyze_rows(&transpose(half, rows, new_cols), rows, wavelet, mode);
        let back = |x: &[f64]| transpose(x, new_cols, new_rows);
        (back(&lo), back(&hi), new_rows)
    };
    let (ll, lh, new_rows) = columns(&row_lo);
    let (hl, hh, _) = columns(&row_hi);

    let band = |band: &[f64]| tensor_of(band, &[new_rows, new_cols], x.dtype(), device);
    Ok(Dwt2dResult {
        ll: band(&ll)?,
        lh: band(&lh)?,
        hl: band(&hl)?,
        hh: band(&hh)?,
    })
}

/// Inverse 2D discrete wavelet transform.
pub fn idwt2_impl<R, C>(
    _client: &C,
    coeffs: &Dwt2dResult<R>,
    wavelet: &Wavelet,
    _mode: ExtensionMode,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + TensorOps<R> + RuntimeClient<R>,
{
    let shape = coeffs.ll.shape();
    if shape.len() != 2
        || [&coeffs.lh, &coeffs.hl, &coeffs.hh]
            .iter()
            .any(|band| band.shape() != shape)
    {
        return Err(Error::InvalidArgument {
            arg: "coeffs",
            reason: "The four subbands must be 2D and share one shape".to_string(),
        });
    }
    let rows = shape[0];
    let cols = shape[1];
    let device = coeffs.ll.device();

    check_filters(wavelet)?;

    let ll: Vec<f64> = host_f64(&coeffs.ll)?;
    let lh: Vec<f64> = host_f64(&coeffs.lh)?;
    let hl: Vec<f64> = host_f64(&coeffs.hl)?;
    let hh: Vec<f64> = host_f64(&coeffs.hh)?;

    // Columns first, then rows: the forward transform undone in reverse.
    let columns = |lo: &[f64], hi: &[f64]| -> Result<(Vec<f64>, usize)> {
        let lo = transpose(lo, rows, cols);
        let hi = transpose(hi, rows, cols);
        let (x, new_rows) = synthesize_rows(&lo, &hi, rows, wavelet)?;
        Ok((transpose(&x, cols, new_rows), new_rows))
    };
    let (lo, new_rows) = columns(&ll, &lh)?;
    let (hi, _) = columns(&hl, &hh)?;
    let (result, new_cols) = synthesize_rows(&lo, &hi, cols, wavelet)?;

    tensor_of(&result, &[new_rows, new_cols], coeffs.ll.dtype(), device)
}

/// Compute continuous wavelet transform.
pub fn cwt_impl<R, C>(
    _client: &C,
    x: &Tensor<R>,
    scales: &Tensor<R>,
    wavelet: &Wavelet,
) -> Result<CwtResult<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + TensorOps<R> + RuntimeClient<R>,
{
    let x_data: Vec<f64> = host_f64(x)?;
    let scales_data: Vec<f64> = host_f64(scales)?;
    let n = x_data.len();
    let num_scales = scales_data.len();
    let device = x.device();

    if n == 0 {
        return Err(Error::InvalidArgument {
            arg: "x",
            reason: "Input signal cannot be empty".to_string(),
        });
    }

    if !wavelet.is_cwt_wavelet() {
        return Err(Error::InvalidArgument {
            arg: "wavelet",
            reason: "Must use CWT wavelet (Morlet or MexicanHat)".to_string(),
        });
    }

    let mut coeffs_real = Vec::with_capacity(num_scales * n);
    let mut coeffs_imag = Vec::with_capacity(num_scales * n);

    if let Some(bad) = scales_data.iter().find(|s| !(**s > 0.0 && s.is_finite())) {
        return Err(Error::InvalidArgument {
            arg: "scales",
            reason: format!("Scales must be positive and finite, got {bad}"),
        });
    }

    for &scale in &scales_data {
        // Both wavelets are below 1e-20 ten scales out.
        let half_width = (scale * 10.0).ceil() as usize;
        let t: Vec<f64> = (0..=2 * half_width)
            .map(|i| i as f64 - half_width as f64)
            .collect();
        let (psi_re, psi_im) =
            wavelet
                .evaluate_complex(&t, scale)
                .ok_or_else(|| Error::InvalidArgument {
                    arg: "wavelet",
                    reason: "Must use CWT wavelet (Morlet or MexicanHat)".to_string(),
                })?;

        // Correlate x with the wavelet's conjugate centered on each sample.
        for i in 0..n {
            let mut re = 0.0;
            let mut im = 0.0;
            let from = i.saturating_sub(half_width);
            let to = n.min(i + half_width + 1);
            for (k, v) in x_data[from..to].iter().enumerate() {
                let j = from + k + half_width - i;
                re += v * psi_re[j];
                im -= v * psi_im[j];
            }
            coeffs_real.push(re);
            coeffs_imag.push(im);
        }
    }

    Ok(CwtResult {
        coeffs_real: tensor_of(&coeffs_real, &[num_scales, n], x.dtype(), device)?,
        coeffs_imag: tensor_of(&coeffs_imag, &[num_scales, n], x.dtype(), device)?,
        scales: scales.clone(),
    })
}

// ============================================================================
// Helper functions
// ============================================================================

/// Refuses a wavelet without filters: one for the continuous transform, or an
/// order with no coefficients here.
fn check_filters(wavelet: &Wavelet) -> Result<()> {
    if wavelet.dec_lo.is_empty() {
        return Err(Error::InvalidArgument {
            arg: "wavelet",
            reason: format!(
                "{:?} has no filter coefficients. Use Haar, Daubechies 1 to 4, Symlet 2 to 4 or Coiflet 1 to 2",
                wavelet.family
            ),
        });
    }
    Ok(())
}

/// The sample at `i`, which may lie outside `x`, under an extension mode.
fn extended(x: &[f64], i: isize, mode: ExtensionMode) -> f64 {
    let n = x.len() as isize;
    if (0..n).contains(&i) {
        return x[i as usize];
    }
    let last = x.len() - 1;
    match mode {
        ExtensionMode::Zero => 0.0,
        ExtensionMode::Constant => x[if i < 0 { 0 } else { last }],
        ExtensionMode::Symmetric => {
            // The edge sample is repeated: c b a | a b c | c b a.
            let k = i.rem_euclid(2 * n);
            x[k.min(2 * n - 1 - k) as usize]
        }
        ExtensionMode::Periodic => x[i.rem_euclid(n) as usize],
        ExtensionMode::Smooth => {
            // The line through the two samples at the edge.
            let (edge, inner, steps) = if i < 0 {
                (x[0], x[1.min(last)], -i)
            } else {
                (x[last], x[last.saturating_sub(1)], i - n + 1)
            };
            edge + (edge - inner) * steps as f64
        }
    }
}

/// One level of analysis: `x` convolved with both filters, every other sample
/// kept from the second on, `(n + filter - 1) / 2` in all.
fn analyze(x: &[f64], wavelet: &Wavelet, mode: ExtensionMode) -> (Vec<f64>, Vec<f64>) {
    let taps = wavelet.filter_length();
    (0..(x.len() + taps - 1) / 2)
        .map(|k| {
            let at = 2 * k as isize + 1;
            wavelet.dec_lo.iter().zip(&wavelet.dec_hi).enumerate().fold(
                (0.0, 0.0),
                |sum, (j, (lo, hi))| {
                    let v = extended(x, at - j as isize, mode);
                    (sum.0 + lo * v, sum.1 + hi * v)
                },
            )
        })
        .unzip()
}

/// Undoes [`analyze`]: `2 * coefficients - filter + 2` samples.
fn synthesize(approx: &[f64], detail: &[f64], wavelet: &Wavelet) -> Result<Vec<f64>> {
    if approx.len() != detail.len() {
        return Err(Error::InvalidArgument {
            arg: "coeffs",
            reason: format!(
                "{} approximation and {} detail coefficients must be as many",
                approx.len(),
                detail.len()
            ),
        });
    }
    let taps = wavelet.filter_length();
    let mut full = vec![0.0; 2 * approx.len() + taps - 1];
    for (k, (a, d)) in approx.iter().zip(detail).enumerate() {
        for (j, (lo, hi)) in wavelet.rec_lo.iter().zip(&wavelet.rec_hi).enumerate() {
            full[2 * k + j] += a * lo + d * hi;
        }
    }
    // The first and last `filter - 2` samples hold only part of their sum.
    let len = (2 * approx.len() + 2).saturating_sub(taps);
    Ok(full.into_iter().skip(taps - 2).take(len).collect())
}

/// [`analyze`] on each row of `cols` samples, with the new row length.
fn analyze_rows(
    x: &[f64],
    cols: usize,
    wavelet: &Wavelet,
    mode: ExtensionMode,
) -> (Vec<f64>, Vec<f64>, usize) {
    let (mut lo, mut hi) = (Vec::new(), Vec::new());
    for row in x.chunks_exact(cols) {
        let (a, d) = analyze(row, wavelet, mode);
        lo.extend(a);
        hi.extend(d);
    }
    (lo, hi, (cols + wavelet.filter_length() - 1) / 2)
}

/// [`synthesize`] on each pair of rows of `cols` coefficients, with the new
/// row length.
fn synthesize_rows(
    lo: &[f64],
    hi: &[f64],
    cols: usize,
    wavelet: &Wavelet,
) -> Result<(Vec<f64>, usize)> {
    let mut x = Vec::new();
    for (a, d) in lo.chunks_exact(cols).zip(hi.chunks_exact(cols)) {
        x.extend(synthesize(a, d, wavelet)?);
    }
    Ok((x, (2 * cols + 2).saturating_sub(wavelet.filter_length())))
}

/// Transpose a flattened matrix.
fn transpose(data: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut result = vec![0.0; data.len()];
    for r in 0..rows {
        for c in 0..cols {
            result[c * rows + r] = data[r * cols + c];
        }
    }
    result
}
