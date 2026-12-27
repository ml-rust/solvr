//! Lomb-Scargle periodogram for unevenly sampled data.
//!
//! Uses tensor operations for efficient computation.
//!
//! Note: Lomb-Scargle is inherently O(N*M) where N is signal length and M is
//! number of frequencies. GPU can help parallelize across frequencies, but
//! the algorithm structure limits potential speedup compared to FFT-based methods.
use crate::DType;
use crate::common::{host_f64, len_1d, scalar_f64, tensor_of};

use numr::error::{Error, Result};
use numr::ops::{ReduceOps, ScalarOps, TensorOps, UtilityOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use std::f64::consts::PI;

/// Compute Lomb-Scargle periodogram for unevenly sampled data.
///
/// Uses tensor operations for the core computation. For each frequency,
/// we compute the power using vectorized trig operations.
pub fn lombscargle_impl<R, C>(
    client: &C,
    t: &Tensor<R>,
    x: &Tensor<R>,
    freqs: &Tensor<R>,
    normalize: bool,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + TensorOps<R> + ReduceOps<R> + UtilityOps<R> + RuntimeClient<R>,
{
    let n_samples = len_1d(t, "t")?;
    let n_freqs = len_1d(freqs, "freqs")?;
    let device = t.device();
    let dtype = t.dtype();

    if n_samples != len_1d(x, "x")? {
        return Err(Error::InvalidArgument {
            arg: "x",
            reason: "t and x must have the same length".to_string(),
        });
    }

    if n_samples == 0 {
        return Err(Error::InvalidArgument {
            arg: "x",
            reason: "Input signal cannot be empty".to_string(),
        });
    }

    if n_freqs == 0 {
        return Tensor::zeros(&[0], dtype, device);
    }

    // Compute mean and center the data
    let x_mean = client.mean(x, &[0], false)?;
    let x_centered = client.sub(x, &x_mean)?;

    // Compute variance for normalization
    // ddof=0 for population variance
    let x_var_tensor = client.var(&x_centered, &[0], false, 0)?;
    let x_var: f64 = scalar_f64(&x_var_tensor)?;

    // Get frequency values for iteration
    // Note: Lomb-Scargle requires per-frequency tau computation which involves
    // atan2 - this is not easily vectorizable across frequencies without
    // outer product operations. We iterate over frequencies but use tensor
    // ops within each frequency computation.
    let freqs_data: Vec<f64> = host_f64(freqs)?;
    let mut power_vec = Vec::with_capacity(n_freqs);
    let least_squares = n_samples as f64 * if dtype == DType::F64 { 1e-20 } else { 1e-9 };

    for &freq in &freqs_data {
        let omega = 2.0 * PI * freq;

        // Compute 2*omega*t as a tensor
        let omega_t = client.mul_scalar(t, omega)?;
        let two_omega_t = client.mul_scalar(&omega_t, 2.0)?;

        // Compute sin(2*omega*t) and cos(2*omega*t)
        let sin_2wt = client.sin(&two_omega_t)?;
        let cos_2wt = client.cos(&two_omega_t)?;

        // Sum to compute tau
        let sin_sum = client.sum(&sin_2wt, &[0], false)?;
        let cos_sum = client.sum(&cos_2wt, &[0], false)?;
        let sin_val: f64 = scalar_f64(&sin_sum)?;
        let cos_val: f64 = scalar_f64(&cos_sum)?;

        // Compute omega*(t - tau) = omega*t - omega*tau
        let omega_tau = sin_val.atan2(cos_val) / 2.0;
        let arg = client.add_scalar(&omega_t, -omega_tau)?;

        // Compute cos(arg) and sin(arg)
        let cos_arg = client.cos(&arg)?;
        let sin_arg = client.sin(&arg)?;

        // Compute sums: x*cos, x*sin, cos², sin²
        let x_cos = client.mul(&x_centered, &cos_arg)?;
        let x_sin = client.mul(&x_centered, &sin_arg)?;
        let cos_sq = client.mul(&cos_arg, &cos_arg)?;
        let sin_sq = client.mul(&sin_arg, &sin_arg)?;

        let cos_sum_tensor = client.sum(&x_cos, &[0], false)?;
        let sin_sum_tensor = client.sum(&x_sin, &[0], false)?;
        let cos2_sum_tensor = client.sum(&cos_sq, &[0], false)?;
        let sin2_sum_tensor = client.sum(&sin_sq, &[0], false)?;

        let cos_sum_val: f64 = scalar_f64(&cos_sum_tensor)?;
        let sin_sum_val: f64 = scalar_f64(&sin_sum_tensor)?;
        let cos2_val: f64 = scalar_f64(&cos2_sum_tensor)?;
        let sin2_val: f64 = scalar_f64(&sin2_sum_tensor)?;

        // At frequency 0, or half the rate of evenly spaced samples, one of the
        // two waves is zero at every sample and its share is rounding error.
        let share = |sum: f64, squares: f64| {
            if squares > least_squares {
                sum * sum / squares
            } else {
                0.0
            }
        };
        let p = 0.5 * (share(cos_sum_val, cos2_val) + share(sin_sum_val, sin2_val));

        // Normalize if requested
        let p = if normalize && x_var > 1e-30 {
            p / x_var
        } else {
            p
        };

        power_vec.push(p);
    }

    tensor_of(&power_vec, &[n_freqs], dtype, device)
}
