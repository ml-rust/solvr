//! Shared helper functions for multivariate minimization.
use crate::DType;

use numr::error::Result;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::error::{OptimizeError, OptimizeResult};

use super::utils::{tensor_dot, tensor_norm};

// Re-export TensorMinimizeResult from traits for backwards compatibility
pub use crate::optimize::minimize::traits::TensorMinimizeResult;

/// A point on a line, its value, and the evaluations spent finding it.
pub struct LineStep<R: Runtime<DType = DType>> {
    /// The point, or `None` if none better was found.
    pub found: Option<(Tensor<R>, f64)>,
    /// Number of function evaluations.
    pub nfev: usize,
}

/// `x + alpha * p`.
fn along<R, C>(client: &C, x: &Tensor<R>, p: &Tensor<R>, alpha: f64) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R>,
{
    client.add(x, &client.mul_scalar(p, alpha)?)
}

/// Line search along `p` for the strong Wolfe conditions.
///
/// The step lowers the function in proportion to its length, and leaves at most
/// `curvature` of the slope. The second condition is what keeps a quasi-Newton
/// approximation positive definite and conjugate directions downhill. `eps` is
/// the finite-difference step used for the slope.
#[allow(clippy::too_many_arguments)]
pub fn wolfe_line_search<R, C, F>(
    client: &C,
    f: &F,
    x: &Tensor<R>,
    p: &Tensor<R>,
    fx: f64,
    grad: &Tensor<R>,
    curvature: f64,
    eps: f64,
) -> Result<LineStep<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    let slope = tensor_dot(client, grad, p)?;
    let length = tensor_norm(client, p)?;
    // Not downhill, or not a number.
    if !(slope < 0.0 && length.is_finite()) {
        return Ok(LineStep {
            found: None,
            nfev: 0,
        });
    }
    let probe = eps / length;

    // `low` satisfies the decrease condition and still slopes down; `high` is
    // past a minimum. The slope there is known only if it was measured.
    let (mut low, mut low_slope) = (0.0, slope);
    let mut high: Option<(f64, Option<f64>)> = None;
    let mut best: Option<(Tensor<R>, f64)> = None;
    let mut alpha = 1.0;
    let mut nfev = 0;

    for _ in 0..60 {
        let at = along(client, x, p, alpha)?;
        let value = f(&at)?;
        nfev += 1;
        if value <= fx + 1e-4 * alpha * slope && value < fx {
            let ahead = f(&along(client, x, p, alpha + probe)?)?;
            nfev += 1;
            let here = (ahead - value) / probe;
            if best.as_ref().is_none_or(|b| value <= b.1) {
                best = Some((at, value));
            }
            if here.abs() <= curvature * slope.abs() {
                return Ok(LineStep { found: best, nfev });
            }
            if here < 0.0 {
                (low, low_slope) = (alpha, here);
            } else {
                high = Some((alpha, Some(here)));
            }
        } else {
            high = Some((alpha, None));
        }
        alpha = match high {
            None => 2.0 * alpha,
            Some((high, slope_there)) => {
                // Where a line between the two slopes crosses zero.
                let part = slope_there.map_or(0.5, |s| low_slope / (low_slope - s));
                let next = low + (high - low) * part.clamp(0.1, 0.9);
                if next <= low || next >= high {
                    break;
                }
                next
            }
        };
    }
    Ok(LineStep { found: best, nfev })
}

/// Step along `p`, or straight downhill if `p` leads nowhere.
///
/// The flag tells whether `p` was given up, so that the caller forgets what
/// produced it.
#[allow(clippy::too_many_arguments)]
pub fn step_downhill<R, C, F>(
    client: &C,
    f: &F,
    x: &Tensor<R>,
    p: &Tensor<R>,
    fx: f64,
    grad: &Tensor<R>,
    curvature: f64,
    eps: f64,
) -> OptimizeResult<(LineStep<R>, bool)>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    let search = |p: &Tensor<R>| {
        wolfe_line_search(client, f, x, p, fx, grad, curvature, eps).map_err(|e| {
            OptimizeError::NumericalError {
                message: format!("line search: {e}"),
            }
        })
    };
    let step = search(p)?;
    if step.found.is_some() {
        return Ok((step, false));
    }
    let downhill = client
        .mul_scalar(grad, -1.0)
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("line search: {e}"),
        })?;
    let mut again = search(&downhill)?;
    again.nfev += step.nfev;
    Ok((again, true))
}

/// Whether a gradient that no step can improve on is as small as finite
/// differences can tell.
pub fn is_flat(grad_norm: f64, fx: f64) -> bool {
    grad_norm <= 1e-5 * (1.0 + fx.abs())
}

/// The minimum along a line through `x`, on either side of it, by Brent's method.
///
/// Returns the step, never to a higher value than `fx`.
pub fn line_minimum<R, C, F>(
    client: &C,
    f: &F,
    x: &Tensor<R>,
    direction: &Tensor<R>,
    fx: f64,
) -> OptimizeResult<(Tensor<R>, f64, usize)>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    let mut nfev = 0;
    let mut value = |alpha: f64| -> OptimizeResult<f64> {
        nfev += 1;
        let value = along(client, x, direction, alpha).and_then(|at| f(&at));
        let value = value.map_err(|e| OptimizeError::NumericalError {
            message: format!("line minimum: {e}"),
        })?;
        Ok(if value.is_nan() { f64::INFINITY } else { value })
    };

    // Walk downhill in growing steps until the value rises again.
    const GOLD: f64 = std::f64::consts::GOLDEN_RATIO;
    let (mut a, mut b, mut fb) = (0.0, 1.0, value(1.0)?);
    if fb > fx {
        (a, b, fb) = (1.0, 0.0, fx);
    }
    let mut c = b + GOLD * (b - a);
    let mut fc = value(c)?;
    for _ in 0..100 {
        if fc >= fb {
            break;
        }
        (a, b, fb) = (b, c, fc);
        c = b + GOLD * (b - a);
        fc = value(c)?;
    }

    // Brent: parabolas through the three lowest points, golden sections when
    // they do not close in.
    let (mut left, mut right) = (a.min(c), a.max(c));
    let (mut best, mut second, mut third) = ((b, fb), (b, fb), (b, fb));
    let (mut step, mut before) = (0.0f64, 0.0f64);
    for _ in 0..100 {
        let middle = (left + right) / 2.0;
        let tolerance = 1e-8 * best.0.abs() + 1e-11;
        if (best.0 - middle).abs() <= 2.0 * tolerance - (right - left) / 2.0 {
            break;
        }
        let mut golden = true;
        if before.abs() > tolerance {
            let r = (best.0 - second.0) * (best.1 - third.1);
            let q = (best.0 - third.0) * (best.1 - second.1);
            let p = (best.0 - third.0) * q - (best.0 - second.0) * r;
            let q = 2.0 * (q - r);
            let parabola = -p / q;
            let last = before;
            before = step;
            let to = best.0 + parabola;
            if parabola.is_finite()
                && parabola.abs() < (last / 2.0).abs()
                && left < to
                && to < right
            {
                step = parabola;
                if to - left < 2.0 * tolerance || right - to < 2.0 * tolerance {
                    step = tolerance.copysign(middle - best.0);
                }
                golden = false;
            }
        }
        if golden {
            before = if best.0 >= middle {
                left - best.0
            } else {
                right - best.0
            };
            step = (2.0 - GOLD) * before;
        }
        let at = best.0
            + if step.abs() >= tolerance {
                step
            } else {
                tolerance.copysign(step)
            };
        let new = (at, value(at)?);
        if new.1 <= best.1 {
            if at >= best.0 {
                left = best.0;
            } else {
                right = best.0;
            }
            (third, second, best) = (second, best, new);
        } else {
            if at < best.0 {
                left = at;
            } else {
                right = at;
            }
            if new.1 <= second.1 || second.0 == best.0 {
                (third, second) = (second, new);
            } else if new.1 <= third.1 || third.0 == best.0 || third.0 == second.0 {
                third = new;
            }
        }
    }

    if best.1 >= fx || best.0 == 0.0 {
        return Ok((x.clone(), fx, nfev));
    }
    let at = along(client, x, direction, best.0).map_err(|e| OptimizeError::NumericalError {
        message: format!("line minimum: {e}"),
    })?;
    Ok((at, best.1, nfev))
}

/// Compare two f64 values, treating NaN as greater than all other values.
/// This ensures NaN values sort to the end.
pub fn compare_f64_nan_safe(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| {
        // If comparison fails (one or both is NaN):
        // - NaN should sort to the end (be "greater")
        match (a.is_nan(), b.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => std::cmp::Ordering::Equal, // unreachable
        }
    })
}

// ============================================================================
// Hessian-Vector Product (HVP) Utilities
// ============================================================================
//
// Hessian-Vector Product (HVP) utilities for second-order optimization.
//
// This section provides functions for computing Hessian-vector products without
// forming the full Hessian matrix. For a scalar function f: ℝⁿ → ℝ, the HVP
// computes H(x) @ v where H is the n×n Hessian matrix.
//
// # Memory Efficiency
//
// Computing the full Hessian requires O(n²) memory, which is prohibitive for
// large-scale optimization. HVP requires only O(n) memory per product.
//
// # Two Approaches
//
// 1. **Reverse-over-reverse (double backward)**: Uses `backward_with_graph` + `backward`
//    - More memory efficient for scalar loss functions
//    - Standard approach for neural network training
//
// 2. **Forward-over-reverse**: Uses `jvp` through the gradient computation
//    - Available via `numr::autograd::hvp`
//    - May be more efficient when gradient function is already available

use numr::autograd::{Var, VarGradStore, backward, backward_with_graph, var_mul, var_sum};

/// Compute Hessian-vector product using reverse-over-reverse (double backward).
///
/// For a scalar function f: ℝⁿ → ℝ represented by the loss `Var`, computes H @ v
/// where H is the Hessian matrix ∂²f/∂x².
///
/// # Algorithm
///
/// 1. Compute gradient ∇f(x) using `backward_with_graph` (preserves computation graph)
/// 2. Compute scalar product g = ∇f(x) · v
/// 3. Compute gradient of g w.r.t. x using `backward` → gives H @ v
///
/// # Arguments
///
/// * `client` - Runtime client for tensor operations
/// * `loss` - The scalar loss Var (output of differentiable computation)
/// * `x` - The input Var to differentiate with respect to
/// * `v` - The vector to multiply with the Hessian
///
/// # Returns
///
/// The Hessian-vector product H(x) @ v as a Tensor.
///
/// # Example
///
/// ```ignore
/// use numr::autograd::Var;
/// use numr::runtime::cpu::{CpuClient, CpuDevice};
/// use numr::tensor::Tensor;
///
/// let device = CpuDevice::new();
/// let client = CpuClient::new(device.clone());
/// let tensor = Tensor::from_slice(&[1.0], &[1], &device)?;
/// // f(x) = x², H = 2, so H @ v = 2v
/// let x = Var::new(tensor, true);
/// let loss = /* compute loss */;
/// let v = Tensor::from_slice(&[1.0], &[1], &device)?;
/// let hvp = solvr::optimize::minimize::impl_generic::helpers::hvp_reverse_over_reverse(&client, &loss, &x, &v)?;
/// ```
pub fn hvp_reverse_over_reverse<R, C>(
    client: &C,
    loss: &Var<R>,
    x: &Var<R>,
    v: &Tensor<R>,
) -> OptimizeResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    R::Client: TensorOps<R> + ScalarOps<R>,
{
    // Step 1: First backward pass - get gradient as Var (preserves graph)
    let grads: VarGradStore<R> =
        backward_with_graph(loss, client).map_err(|e| OptimizeError::NumericalError {
            message: format!("hvp: backward_with_graph failed - {}", e),
        })?;

    // Get gradient as Var (NOT Tensor!) - this retains the computation graph
    let grad_x: &Var<R> = grads
        .get_var(x.id())
        .ok_or_else(|| OptimizeError::NumericalError {
            message: "hvp: no gradient for x (is x a leaf with requires_grad=true?)".to_string(),
        })?;

    // Step 2: Compute dot product ∇f · v
    // v is a constant (no gradient needed)
    let v_var = Var::new(v.clone(), false);

    // Element-wise multiplication: grad_x * v
    let grad_v: Var<R> =
        var_mul(grad_x, &v_var, client).map_err(|e| OptimizeError::NumericalError {
            message: format!("hvp: var_mul failed - {}", e),
        })?;

    // Sum to scalar: sum(grad_x * v) = ∇f · v
    let grad_v_dot: Var<R> =
        var_sum(&grad_v, &[0], false, client).map_err(|e| OptimizeError::NumericalError {
            message: format!("hvp: var_sum failed - {}", e),
        })?;

    // Step 3: Second backward pass - differentiate (∇f · v) w.r.t. x
    // This gives ∂/∂x(∇f · v) = H @ v
    let hvp_grads = backward(&grad_v_dot, client).map_err(|e| OptimizeError::NumericalError {
        message: format!("hvp: second backward failed - {}", e),
    })?;

    hvp_grads
        .get(x.id())
        .cloned()
        .ok_or_else(|| OptimizeError::NumericalError {
            message: "hvp: no HVP gradient for x".to_string(),
        })
}

/// Compute Hessian-vector product for a function given as a closure.
///
/// This is a convenience wrapper that creates the Var, evaluates the function,
/// and computes the HVP in one call.
///
/// # Arguments
///
/// * `client` - Runtime client
/// * `f` - Function that takes a Var and returns a scalar Var (the loss)
/// * `x` - Point at which to evaluate (as Tensor)
/// * `v` - Direction vector for HVP
///
/// # Returns
///
/// Tuple of (f(x), H(x) @ v) - both the function value and HVP.
///
/// # Scalar Extraction Note
///
/// This function uses `tensor.item()` to extract the scalar loss value. This is
/// necessary because scalar loss values must be available as f64 for control flow
/// (convergence checks, line search). For single-element tensors, this transfer
/// is minimal (~8 bytes) and unavoidable in second-order optimization algorithms.
pub fn hvp_from_fn<R, C, F>(
    client: &C,
    f: F,
    x: &Tensor<R>,
    v: &Tensor<R>,
) -> OptimizeResult<(f64, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    R::Client: TensorOps<R> + ScalarOps<R>,
    F: Fn(&Var<R>, &C) -> Result<Var<R>>,
{
    // Create input Var with gradient tracking
    let x_var = Var::new(x.clone(), true);

    // Evaluate function
    let loss = f(&x_var, client).map_err(|e| OptimizeError::NumericalError {
        message: format!("hvp_from_fn: function evaluation failed - {}", e),
    })?;

    // Extract scalar value (single-element tensor → f64)
    // NOTE: This is an unavoidable device→CPU transfer for the final loss value.
    // The transfer is minimal (8 bytes) and only happens once per HVP computation.
    let loss_value: f64 =
        loss.tensor()
            .item::<f64>()
            .map_err(|e| OptimizeError::NumericalError {
                message: format!("hvp_from_fn: scalar extraction - {}", e),
            })?;

    // Compute HVP
    let hvp = hvp_reverse_over_reverse(client, &loss, &x_var, v)?;

    Ok((loss_value, hvp))
}

/// Compute gradient using autograd (reverse-mode).
///
/// For a scalar function f: ℝⁿ → ℝ, computes ∇f(x).
///
/// # Arguments
///
/// * `client` - Runtime client
/// * `f` - Function that takes a Var and returns a scalar Var
/// * `x` - Point at which to evaluate
///
/// # Returns
///
/// Tuple of (f(x), ∇f(x)) - both the function value and gradient.
///
/// # Scalar Extraction Note
///
/// This function uses `tensor.item()` to extract the scalar loss value. See `hvp_from_fn`
/// documentation for rationale.
pub fn gradient_from_fn<R, C, F>(
    client: &C,
    f: F,
    x: &Tensor<R>,
) -> OptimizeResult<(f64, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    R::Client: TensorOps<R> + ScalarOps<R>,
    F: Fn(&Var<R>, &C) -> Result<Var<R>>,
{
    // Create input Var with gradient tracking
    let x_var = Var::new(x.clone(), true);

    // Evaluate function
    let loss = f(&x_var, client).map_err(|e| OptimizeError::NumericalError {
        message: format!("gradient_from_fn: function evaluation failed - {}", e),
    })?;

    // Extract scalar value (single-element tensor → f64)
    // NOTE: Minimal transfer (8 bytes), unavoidable for returning f64 to caller.
    let loss_value: f64 =
        loss.tensor()
            .item::<f64>()
            .map_err(|e| OptimizeError::NumericalError {
                message: format!("gradient_from_fn: scalar extraction - {}", e),
            })?;

    // Compute gradient
    let grads = backward(&loss, client).map_err(|e| OptimizeError::NumericalError {
        message: format!("gradient_from_fn: backward failed - {}", e),
    })?;

    let grad = grads
        .get(x_var.id())
        .cloned()
        .ok_or_else(|| OptimizeError::NumericalError {
            message: "gradient_from_fn: no gradient for x".to_string(),
        })?;

    Ok((loss_value, grad))
}

#[cfg(test)]
mod hvp_tests {
    use super::*;
    use numr::autograd::var_sum;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    fn setup() -> (CpuDevice, CpuClient) {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        (device, client)
    }

    #[test]
    fn test_hvp_quadratic() {
        let (device, client) = setup();

        // f(x) = sum(x²) = x₁² + x₂² + x₃²
        // ∇f = [2x₁, 2x₂, 2x₃]
        // H = diag([2, 2, 2])
        // H @ v = [2v₁, 2v₂, 2v₃]
        let x = Tensor::<CpuRuntime>::from_slice(&[1.0f64, 2.0, 3.0], &[3], &device).unwrap();
        let v = Tensor::<CpuRuntime>::from_slice(&[1.0f64, 1.0, 1.0], &[3], &device).unwrap();

        let (fx, hvp) = hvp_from_fn(
            &client,
            |x_var, c| {
                let x_sq = var_mul(x_var, x_var, c)?;
                var_sum(&x_sq, &[0], false, c) // Sum over dim 0 to get scalar
            },
            &x,
            &v,
        )
        .unwrap();

        // f(x) = 1 + 4 + 9 = 14
        assert!((fx - 14.0).abs() < 1e-10);

        // H @ v = [2, 2, 2]
        let hvp_vals: Vec<f64> = hvp.to_vec();
        assert!((hvp_vals[0] - 2.0).abs() < 1e-10);
        assert!((hvp_vals[1] - 2.0).abs() < 1e-10);
        assert!((hvp_vals[2] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_hvp_with_direction() {
        let (device, client) = setup();

        // f(x) = sum(x²)
        // H @ v where v = [1, 0, 0] should give [2, 0, 0]
        let x = Tensor::<CpuRuntime>::from_slice(&[1.0f64, 2.0, 3.0], &[3], &device).unwrap();
        let v = Tensor::<CpuRuntime>::from_slice(&[1.0f64, 0.0, 0.0], &[3], &device).unwrap();

        let (_, hvp) = hvp_from_fn(
            &client,
            |x_var, c| {
                let x_sq = var_mul(x_var, x_var, c)?;
                var_sum(&x_sq, &[0], false, c) // Sum over dim 0 to get scalar
            },
            &x,
            &v,
        )
        .unwrap();

        let hvp_vals: Vec<f64> = hvp.to_vec();
        assert!((hvp_vals[0] - 2.0).abs() < 1e-10);
        assert!((hvp_vals[1] - 0.0).abs() < 1e-10);
        assert!((hvp_vals[2] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_gradient_from_fn() {
        let (device, client) = setup();

        // f(x) = sum(x²)
        // ∇f = 2x
        let x = Tensor::<CpuRuntime>::from_slice(&[1.0f64, 2.0, 3.0], &[3], &device).unwrap();

        let (fx, grad) = gradient_from_fn(
            &client,
            |x_var, c| {
                let x_sq = var_mul(x_var, x_var, c)?;
                var_sum(&x_sq, &[0], false, c) // Sum over dim 0 to get scalar
            },
            &x,
        )
        .unwrap();

        assert!((fx - 14.0).abs() < 1e-10);

        let grad_vals: Vec<f64> = grad.to_vec();
        assert!((grad_vals[0] - 2.0).abs() < 1e-10);
        assert!((grad_vals[1] - 4.0).abs() < 1e-10);
        assert!((grad_vals[2] - 6.0).abs() < 1e-10);
    }
}
