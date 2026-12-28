//! Utility functions for optimization algorithms using tensors.

use crate::common::host_vec;
use numr::dtype::DType;
use numr::error::{Error, Result};
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Extract a single scalar value from a 1-element tensor as `f64`.
fn scalar_to_f64<R: Runtime<DType = DType>>(t: &Tensor<R>, op: &'static str) -> Result<f64> {
    if t.numel() != 1 {
        return Err(Error::InvalidArgument {
            arg: "x",
            reason: format!(
                "{op}: reduced shape={:?}. Supply an input whose sum along axis zero is scalar",
                t.shape()
            ),
        });
    }
    match t.dtype() {
        DType::F32 => Ok(f64::from(t.item::<f32>()?)),
        DType::F64 => t.item::<f64>(),
        dtype => Err(Error::UnsupportedDType { dtype, op }),
    }
}

/// Compute sum of squared elements: sum(x_i^2).
/// Internal helper to avoid duplication between tensor_norm and compute_cost.
fn sum_squared<R, C>(client: &C, x: &Tensor<R>) -> Result<f64>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    let x_sq = client.mul(x, x)?;
    let sum = client.sum(&x_sq, &[0], false)?;
    scalar_to_f64(&sum, "sum_squared")
}

/// Compute the L2 norm of a 1D tensor: ||x|| = sqrt(sum(x_i^2)).
pub fn tensor_norm<R, C>(client: &C, x: &Tensor<R>) -> Result<f64>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    sum_squared(client, x).map(|sq| sq.sqrt())
}

/// Compute dot product of two 1D tensors.
pub fn tensor_dot<R, C>(client: &C, a: &Tensor<R>, b: &Tensor<R>) -> Result<f64>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    let prod = client.mul(a, b)?;
    let sum = client.sum(&prod, &[0], false)?;
    scalar_to_f64(&sum, "tensor_dot")
}

/// Return `true` when every element in `x` is finite (neither NaN nor Inf).
///
/// Casts the backend-native mask (`U8` on CPU/CUDA, `U32` on WebGPU) to `F32`
/// and reduces with `min` so the check stays on device across all backends,
/// including WebGPU where `F64` reductions are unsupported.
pub(crate) fn all_finite<R, C>(client: &C, x: &Tensor<R>) -> Result<bool>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    if x.numel() == 0 {
        return Ok(true);
    }
    let mask = client.cast(&client.isfinite(x)?, DType::F32)?;
    let dims: Vec<usize> = (0..mask.ndim()).collect();
    Ok(client.min(&mask, &dims, false)?.item::<f32>()? != 0.0)
}

/// Compute forward finite difference gradient using tensor operations.
///
/// For each dimension i, computes (f(x + eps*e_i) - f(x)) / eps
/// where e_i is the i-th unit vector.
///
/// All operations stay on device - no to_vec()/from_slice().
pub fn finite_difference_gradient<R, C, F>(
    client: &C,
    f: &F,
    x: &Tensor<R>,
    fx: f64,
    eps: f64,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    let n = x.shape().first().copied().unwrap_or(0);
    if n == 0 {
        return client.fill(&[0], 0.0, DType::F64);
    }

    // Create identity matrix scaled by eps - each row is eps * e_i
    let identity = client.eye(n, None, DType::F64)?;
    let eps_identity = client.mul_scalar(&identity, eps)?;

    // Compute gradient components
    let mut grad_components: Vec<Tensor<R>> = Vec::with_capacity(n);

    for i in 0..n {
        // Extract row i as delta vector using narrow
        let delta = eps_identity.narrow(0, i, 1)?.contiguous()?.reshape(&[n])?;

        // x_plus = x + delta (tensor addition on device)
        let x_plus = client.add(x, &delta)?;
        let fx_plus = f(&x_plus)?;

        // Create gradient component as 1-element tensor
        let grad_i = (fx_plus - fx) / eps;
        let grad_i_tensor = client.fill(&[1], grad_i, DType::F64)?;
        grad_components.push(grad_i_tensor);
    }

    // Concatenate all gradient components into final gradient vector
    let refs: Vec<&Tensor<R>> = grad_components.iter().collect();
    client.cat(&refs, 0)
}

/// Add two tensors element-wise.
pub fn tensor_add<R, C>(client: &C, a: &Tensor<R>, b: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    client.add(a, b)
}

/// Subtract two tensors element-wise.
pub fn tensor_sub<R, C>(client: &C, a: &Tensor<R>, b: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    client.sub(a, b)
}

/// Scale tensor by a scalar.
pub fn tensor_scale<R, C>(client: &C, x: &Tensor<R>, s: f64) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + RuntimeClient<R>,
{
    client.mul_scalar(x, s)
}

/// Threshold for detecting singular/near-zero values.
pub const SINGULAR_THRESHOLD: f64 = 1e-12;

/// Compute the squared L2 norm (cost) of a 1D tensor: ||x||^2 = sum(x_i^2).
pub fn compute_cost<R, C>(client: &C, x: &Tensor<R>) -> Result<f64>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    sum_squared(client, x)
}

/// Compute Jacobian matrix using forward finite differences for vector-valued function.
///
/// For a function f: R^n -> R^m, computes the m x n Jacobian matrix
/// where J`[i,j]` = ∂f_i/∂x_j ≈ (f_i(x + eps*e_j) - f_i(x)) / eps.
///
/// All operations stay on device - data is only extracted for the final scalar gradient values.
pub fn finite_difference_jacobian<R, C, F>(
    client: &C,
    f: &F,
    x: &Tensor<R>,
    fx: &Tensor<R>,
    m: usize,
    n: usize,
    eps: f64,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<Tensor<R>>,
{
    if n == 0 {
        return client.fill(&[m, 0], 0.0, DType::F64);
    }
    // Create identity matrix [n, n] scaled by eps
    let identity = client.eye(n, None, DType::F64)?;
    let eps_identity = client.mul_scalar(&identity, eps)?;

    // Compute each column of the Jacobian
    let mut jac_columns: Vec<Tensor<R>> = Vec::with_capacity(n);

    for j in 0..n {
        // Extract row j as delta vector
        let delta = eps_identity.narrow(0, j, 1)?.contiguous()?.reshape(&[n])?;

        // x_plus = x + delta
        let x_plus = client.add(x, &delta)?;

        // f(x_plus)
        let fx_plus = f(&x_plus)?;

        // jac_col = (fx_plus - fx) / eps, shape [m]
        let diff = client.sub(&fx_plus, fx)?;
        let jac_col = client.mul_scalar(&diff, 1.0 / eps)?;

        // Reshape to [m, 1] for concatenation
        let jac_col_2d = jac_col.unsqueeze(1)?;
        jac_columns.push(jac_col_2d);
    }

    // Concatenate columns: [m, 1] * n -> [m, n]
    let refs: Vec<&Tensor<R>> = jac_columns.iter().collect();
    client.cat(&refs, 1)
}

/// Select a signed finite-difference step along one coordinate that stays within `[lower_i, upper_i]`.
fn bounded_step(xi: f64, eps: f64, lower_i: Option<f64>, upper_i: Option<f64>) -> f64 {
    let can_forward = match upper_i {
        None => true,
        Some(u) => xi + eps <= u,
    };
    if can_forward {
        return eps;
    }

    let can_backward = match lower_i {
        None => true,
        Some(l) => xi - eps >= l,
    };
    if can_backward {
        return -eps;
    }

    match (lower_i, upper_i) {
        (Some(l), Some(u)) => {
            if u - l <= 0.0 {
                return 0.0;
            }
            let room_up = (u - xi).max(0.0);
            let room_down = (xi - l).max(0.0);
            if room_up >= room_down {
                room_up
            } else {
                -room_down
            }
        }
        (None, Some(u)) => (u - xi).max(0.0),
        (Some(l), None) => -(xi - l).max(0.0),
        (None, None) => eps,
    }
}

/// Clamp a scalar coordinate to optional lower and upper bounds.
fn clamp_to_bounds(val: f64, lower_i: Option<f64>, upper_i: Option<f64>) -> f64 {
    let v = match lower_i {
        Some(l) if val < l => l,
        _ => val,
    };
    match upper_i {
        Some(u) if v > u => u,
        _ => v,
    }
}

/// Compute `(x_next, actual_h)` for a single bounded finite-difference coordinate.
/// Returns `None` when the variable is fixed (`upper <= lower`) or has zero usable step.
fn bounded_probe_step(
    xi: f64,
    eps: f64,
    lower_i: Option<f64>,
    upper_i: Option<f64>,
) -> Option<(f64, f64)> {
    let h = bounded_step(xi, eps, lower_i, upper_i);
    if h == 0.0 {
        return None;
    }
    let x_next = clamp_to_bounds(xi + h, lower_i, upper_i);
    let actual_h = x_next - xi;
    if actual_h == 0.0 {
        None
    } else {
        Some((x_next, actual_h))
    }
}

/// Compute bounded finite difference gradient, keeping all probes within `[lower, upper]`.
///
/// For each coordinate `i`, uses a forward step `+eps` when `x[i] + eps <= upper[i]`,
/// a backward step `-eps` when `x[i] - eps >= lower[i]`, or the largest available
/// step inside `[lower[i], upper[i]]`. When `upper[i] <= lower[i]`, the partial
/// derivative is `0.0`.
pub fn finite_difference_gradient_bounded<R, C, F>(
    _client: &C,
    f: &F,
    x: &Tensor<R>,
    fx: f64,
    eps: f64,
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    let n = x.shape().first().copied().unwrap_or(0);
    let x_vals: Vec<f64> = host_vec(x)?;
    let mut grad_vals = vec![0.0; n];
    let mut x_probe = x_vals.clone();

    for i in 0..n {
        let li = lower.and_then(|b| b.get(i).copied());
        let ui = upper.and_then(|b| b.get(i).copied());
        let Some((x_next, actual_h)) = bounded_probe_step(x_vals[i], eps, li, ui) else {
            continue;
        };

        x_probe[i] = x_next;
        let x_plus = Tensor::<R>::from_slice(&x_probe, &[n], x.device())?;
        x_probe[i] = x_vals[i];
        let fx_plus = f(&x_plus)?;
        grad_vals[i] = (fx_plus - fx) / actual_h;
    }

    Tensor::<R>::from_slice(&grad_vals, &[n], x.device())
}

/// Compute bounded finite difference Jacobian, keeping all probes within `[lower, upper]`.
///
/// For a function `f: R^n -> R^m`, computes the `m x n` Jacobian matrix using
/// forward, backward, or clamped steps so no probe leaves `[lower, upper]`.
#[allow(clippy::too_many_arguments)]
pub fn finite_difference_jacobian_bounded<R, C, F>(
    client: &C,
    f: &F,
    x: &Tensor<R>,
    fx: &Tensor<R>,
    m: usize,
    n: usize,
    eps: f64,
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<Tensor<R>>,
{
    if n == 0 {
        return client.fill(&[m, 0], 0.0, DType::F64);
    }

    let x_vals: Vec<f64> = host_vec(x)?;
    let mut x_probe = x_vals.clone();
    let mut jac_columns: Vec<Tensor<R>> = Vec::with_capacity(n);

    for j in 0..n {
        let lj = lower.and_then(|b| b.get(j).copied());
        let uj = upper.and_then(|b| b.get(j).copied());
        let Some((x_next, actual_h)) = bounded_probe_step(x_vals[j], eps, lj, uj) else {
            jac_columns.push(client.fill(&[m, 1], 0.0, DType::F64)?);
            continue;
        };

        x_probe[j] = x_next;
        let x_plus = Tensor::<R>::from_slice(&x_probe, &[n], x.device())?;
        x_probe[j] = x_vals[j];
        let fx_plus = f(&x_plus)?;

        let diff = client.sub(&fx_plus, fx)?;
        let jac_col = client.mul_scalar(&diff, 1.0 / actual_h)?;
        let jac_col_2d = jac_col.unsqueeze(1)?;
        jac_columns.push(jac_col_2d);
    }

    let refs: Vec<&Tensor<R>> = jac_columns.iter().collect();
    client.cat(&refs, 1)
}
