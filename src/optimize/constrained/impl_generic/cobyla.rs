//! COBYLA (Constrained Optimization BY Linear Approximation) implementation.
//!
//! Derivative-free trust-region method using linear interpolation models.
//! Reference: scipy.optimize.cobyla, M.J.D. Powell (1994)

use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::error::Result;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::constrained::traits::types::{
    Bounds, ConstrainedOptions, ConstrainedResult, Constraint, ConstraintType,
};
use crate::optimize::error::{OptimizeError, OptimizeResult};

/// Simplex state for COBYLA (`n + 1` vertices with objective and constraint values).
struct Simplex<R: Runtime<DType = DType>> {
    points: Vec<Tensor<R>>,
    fvals: Vec<f64>,
    cvals: Vec<Vec<f64>>,
}

/// COBYLA implementation generic over Runtime.
///
/// Uses a simplex of n+1 points to build linear models of the objective
/// and constraints, then solves a trust-region subproblem at each step.
pub fn cobyla_impl<R, C, F>(
    client: &C,
    f: F,
    x0: &Tensor<R>,
    constraints: &[Constraint<'_, R>],
    bounds: &Bounds<R>,
    options: &ConstrainedOptions,
) -> OptimizeResult<ConstrainedResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    let n = x0.shape().first().copied().unwrap_or(0);
    if n == 0 {
        return Err(OptimizeError::InvalidInput {
            context: "cobyla: empty initial guess".to_string(),
        });
    }

    // Initial trust region radius
    let mut rho = 0.5;
    let rho_end = options.tol;
    let mut nfev = 0usize;

    let lower_vec: Option<Vec<f64>> = bounds.lower.as_ref().map(|t| t.to_vec());
    let upper_vec: Option<Vec<f64>> = bounds.upper.as_ref().map(|t| t.to_vec());

    let mut simplex = Simplex {
        points: Vec::with_capacity(n + 1),
        fvals: Vec::with_capacity(n + 1),
        cvals: Vec::with_capacity(n + 1),
    };
    build_simplex(
        client,
        &f,
        constraints,
        bounds,
        lower_vec.as_deref(),
        upper_vec.as_deref(),
        x0,
        rho,
        n,
        true,
        &mut simplex,
        &mut nfev,
    )?;

    let mut best_x = simplex.points[0].clone();
    let mut best_fx = simplex.fvals[0];
    let mut best_violation = max_violation_from_vec(&simplex.cvals[0]);

    for iter in 0..options.max_iter {
        // Find the best feasible point (or least infeasible)
        update_best(&simplex, &mut best_x, &mut best_fx, &mut best_violation);

        // Check convergence
        if rho < rho_end && best_violation < options.constraint_tol {
            return Ok(ConstrainedResult {
                x: best_x,
                fun: best_fx,
                iterations: iter + 1,
                nfev,
                converged: true,
                constraint_violation: best_violation,
                message: "Optimization converged".to_string(),
            });
        }

        // Build linear objective model from simplex: f(x) ≈ f(x0) + g'*(x - x0)
        let f_grad = build_objective_gradient(&simplex, n);

        // Find trial point by maximizing improvement within trust region
        let trial = find_trial_point(client, &simplex.points[0], &f_grad, rho, n)?;

        let trial = apply_bounds_cobyla(client, &trial, bounds)?;

        // Evaluate trial point; non-finite or Err is treated as rejected (shrink rho)
        nfev += 1;
        let trial_eval = match f(&trial) {
            Ok(ft) if ft.is_finite() => {
                nfev += constraints.len();
                match evaluate_all_constraints(
                    &trial,
                    constraints,
                    lower_vec.as_deref(),
                    upper_vec.as_deref(),
                ) {
                    Ok(ct) if ct.iter().all(|v| v.is_finite()) => Some((ft, ct)),
                    _ => None,
                }
            }
            _ => None,
        };

        let accepted_trial = if let Some((f_trial, c_trial)) = trial_eval {
            let trial_violation = max_violation_from_vec(&c_trial);
            let current_violation = max_violation_from_vec(&simplex.cvals[0]);

            let accept = if trial_violation < options.constraint_tol
                && current_violation < options.constraint_tol
            {
                // Both feasible: accept if objective improves
                f_trial < simplex.fvals[0]
            } else if trial_violation < current_violation {
                // Trial is more feasible
                true
            } else {
                trial_violation <= current_violation && f_trial < simplex.fvals[0]
            };

            if accept {
                Some((f_trial, c_trial))
            } else {
                None
            }
        } else {
            None
        };

        if let Some((f_trial, c_trial)) = accepted_trial {
            // Replace worst point in simplex
            let worst_idx = find_worst_simplex_point(&simplex);
            simplex.points[worst_idx] = trial;
            simplex.fvals[worst_idx] = f_trial;
            simplex.cvals[worst_idx] = c_trial;

            // Move the new point to index 0 (center of simplex)
            simplex.points.swap(0, worst_idx);
            simplex.fvals.swap(0, worst_idx);
            simplex.cvals.swap(0, worst_idx);
        } else {
            // Reduce trust region
            rho *= 0.5;

            // Rebuild simplex around best point
            if rho >= rho_end {
                build_simplex(
                    client,
                    &f,
                    constraints,
                    bounds,
                    lower_vec.as_deref(),
                    upper_vec.as_deref(),
                    &best_x,
                    rho,
                    n,
                    false,
                    &mut simplex,
                    &mut nfev,
                )?;
            }
        }
    }

    Ok(ConstrainedResult {
        x: best_x,
        fun: best_fx,
        iterations: options.max_iter,
        nfev,
        converged: false,
        constraint_violation: best_violation,
        message: "Maximum iterations reached".to_string(),
    })
}

/// Evaluate all constraints (user + bound) and return as Vec<f64>.
/// Convention: constraint >= 0 means feasible.
/// Note: This function extracts constraint values at the API boundary where users work with Vec<f64>.
fn evaluate_all_constraints<R: Runtime<DType = DType>>(
    x: &Tensor<R>,
    constraints: &[Constraint<'_, R>],
    lower: Option<&[f64]>,
    upper: Option<&[f64]>,
) -> OptimizeResult<Vec<f64>> {
    let mut all_vals = Vec::new();

    for constraint in constraints {
        let c_val = (constraint.fun)(x).map_err(|e| OptimizeError::NumericalError {
            message: format!("cobyla: constraint eval - {}", e),
        })?;
        let vals: Vec<f64> = c_val.to_vec();
        match constraint.kind {
            ConstraintType::Inequality => {
                // c(x) >= 0
                all_vals.extend_from_slice(&vals);
            }
            ConstraintType::Equality => {
                // |c(x)| <= tol => represent as c(x) >= 0 AND -c(x) >= 0
                for v in &vals {
                    all_vals.push(*v);
                    all_vals.push(-*v);
                }
            }
        }
    }

    // Bound constraints
    if lower.is_some() || upper.is_some() {
        let x_vals: Vec<f64> = x.to_vec();
        if let Some(l_vals) = lower {
            for (xi, li) in x_vals.iter().zip(l_vals.iter()) {
                all_vals.push(xi - li);
            }
        }
        if let Some(u_vals) = upper {
            for (xi, ui) in x_vals.iter().zip(u_vals.iter()) {
                all_vals.push(ui - xi);
            }
        }
    }

    Ok(all_vals)
}

fn max_violation_from_vec(c_vals: &[f64]) -> f64 {
    c_vals.iter().map(|&v| (-v).max(0.0)).fold(0.0f64, f64::max)
}

fn update_best<R: Runtime<DType = DType>>(
    simplex: &Simplex<R>,
    best_x: &mut Tensor<R>,
    best_fx: &mut f64,
    best_violation: &mut f64,
) {
    for i in 0..simplex.points.len() {
        let viol = max_violation_from_vec(&simplex.cvals[i]);
        let is_better = if viol < 1e-10 && *best_violation < 1e-10 {
            simplex.fvals[i] < *best_fx
        } else {
            viol < *best_violation
        };
        if is_better {
            *best_x = simplex.points[i].clone();
            *best_fx = simplex.fvals[i];
            *best_violation = viol;
        }
    }
}

/// Estimate objective linear gradient from simplex vertices.
/// Note: Extracts point coordinates at the algorithm boundary where the linear model
/// is built using scalar math.
fn build_objective_gradient<R: Runtime<DType = DType>>(simplex: &Simplex<R>, n: usize) -> Vec<f64> {
    let x0_vals: Vec<f64> = simplex.points[0].to_vec();
    let f0 = simplex.fvals[0];

    let mut f_grad = vec![0.0; n];
    let mut dx = vec![0.0; n];

    for i in 0..n.min(simplex.points.len() - 1) {
        let xi_vals: Vec<f64> = simplex.points[i + 1].to_vec();
        let mut dx_norm_sq = 0.0;
        for j in 0..n {
            dx[j] = xi_vals[j] - x0_vals[j];
            dx_norm_sq += dx[j] * dx[j];
        }
        if dx_norm_sq < 1e-30 {
            continue;
        }

        let df = simplex.fvals[i + 1] - f0;
        for j in 0..n {
            f_grad[j] += df * dx[j] / dx_norm_sq;
        }
    }

    f_grad
}

/// Find trial point that minimizes objective improvement within the trust region.
fn find_trial_point<R, C>(
    client: &C,
    x0: &Tensor<R>,
    f_grad: &[f64],
    rho: f64,
    n: usize,
) -> OptimizeResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    // Simple approach: steepest descent direction within trust region radius
    // d = -rho * f_grad / |f_grad|
    let grad_norm: f64 = f_grad.iter().map(|g| g * g).sum::<f64>().sqrt();

    if grad_norm < 1e-15 {
        return Ok(x0.clone());
    }

    let step_size = rho / grad_norm;
    let d: Vec<f64> = f_grad.iter().map(|g| -step_size * g).collect();

    // Note: from_slice is acceptable at the algorithm boundary where we work with Vec<f64>
    let d_tensor = Tensor::<R>::from_slice(&d, &[n], x0.device())?;
    client
        .add(x0, &d_tensor)
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("cobyla trial: add - {}", e),
        })
}

fn find_worst_simplex_point<R: Runtime<DType = DType>>(simplex: &Simplex<R>) -> usize {
    let mut worst_idx = 0;
    let mut worst_score = f64::NEG_INFINITY;

    for i in 0..simplex.fvals.len() {
        let viol = max_violation_from_vec(&simplex.cvals[i]);
        // Score: infeasible points are worse, among feasible pick highest f
        let score = if viol > 1e-10 {
            1e20 + viol
        } else {
            simplex.fvals[i]
        };
        if score > worst_score {
            worst_score = score;
            worst_idx = i;
        }
    }
    worst_idx
}

#[allow(clippy::too_many_arguments)]
fn build_simplex<R, C, F>(
    client: &C,
    f: &F,
    constraints: &[Constraint<'_, R>],
    bounds: &Bounds<R>,
    lower_vec: Option<&[f64]>,
    upper_vec: Option<&[f64]>,
    center: &Tensor<R>,
    rho: f64,
    n: usize,
    require_finite_center: bool,
    simplex: &mut Simplex<R>,
    nfev: &mut usize,
) -> OptimizeResult<()>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    simplex.points.clear();
    simplex.fvals.clear();
    simplex.cvals.clear();

    let center_clamped = apply_bounds_cobyla(client, center, bounds)?;
    let fc = f(&center_clamped).map_err(|e| OptimizeError::NumericalError {
        message: format!("cobyla simplex: f center - {}", e),
    })?;
    if require_finite_center && !fc.is_finite() {
        return Err(OptimizeError::NumericalError {
            message: "cobyla: initial f eval returned non-finite value".to_string(),
        });
    }
    *nfev += 1;
    let cc = evaluate_all_constraints(&center_clamped, constraints, lower_vec, upper_vec)?;
    *nfev += constraints.len();

    simplex.points.push(center_clamped.clone());
    simplex.fvals.push(fc);
    simplex.cvals.push(cc);

    let identity = client
        .eye(n, None, DType::F64)
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("cobyla simplex: identity - {}", e),
        })?;
    let rho_identity =
        client
            .mul_scalar(&identity, rho)
            .map_err(|e| OptimizeError::NumericalError {
                message: format!("cobyla simplex: scale - {}", e),
            })?;

    for i in 0..n {
        let delta = rho_identity
            .narrow(0, i, 1)
            .map_err(|e| OptimizeError::NumericalError {
                message: format!("cobyla simplex: narrow {} - {}", i, e),
            })?
            .contiguous()
            .map_err(|e| OptimizeError::NumericalError {
                message: format!("cobyla simplex: contiguous {} - {}", i, e),
            })?
            .reshape(&[n])
            .map_err(|e| OptimizeError::NumericalError {
                message: format!("cobyla simplex: reshape {} - {}", i, e),
            })?;
        let xi =
            client
                .add(&center_clamped, &delta)
                .map_err(|e| OptimizeError::NumericalError {
                    message: format!("cobyla simplex: add {} - {}", i, e),
                })?;
        let xi = apply_bounds_cobyla(client, &xi, bounds)?;
        let fi = f(&xi).map_err(|e| OptimizeError::NumericalError {
            message: format!("cobyla simplex: f {} - {}", i, e),
        })?;
        *nfev += 1;
        let ci = evaluate_all_constraints(&xi, constraints, lower_vec, upper_vec)?;
        *nfev += constraints.len();

        simplex.points.push(xi);
        simplex.fvals.push(fi);
        simplex.cvals.push(ci);
    }

    Ok(())
}

fn apply_bounds_cobyla<R, C>(
    client: &C,
    x: &Tensor<R>,
    bounds: &Bounds<R>,
) -> OptimizeResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    let mut result = x.clone();
    if let Some(ref lower) = bounds.lower {
        result = client
            .maximum(&result, lower)
            .map_err(|e| OptimizeError::NumericalError {
                message: format!("cobyla bounds: max - {}", e),
            })?;
    }
    if let Some(ref upper) = bounds.upper {
        result = client
            .minimum(&result, upper)
            .map_err(|e| OptimizeError::NumericalError {
                message: format!("cobyla bounds: min - {}", e),
            })?;
    }
    Ok(result)
}
