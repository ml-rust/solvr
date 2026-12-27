//! Sequential quadratic programming, shared by SLSQP and trust-constr.
//!
//! Each step minimises a quadratic model of the Lagrangian under linearised
//! constraints. A merit function, the objective plus a price on violated
//! constraints, decides whether the step is taken.

use std::cell::Cell;

use crate::common::host_f64;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::error::Result;
use numr::ops::{CompareOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::constrained::traits::types::{
    Bounds, ConstrainedOptions, ConstrainedResult, Constraint, ConstraintType,
};
use crate::optimize::error::{OptimizeError, OptimizeResult};
use crate::optimize::minimize::impl_generic::utils::{
    finite_difference_gradient_bounded, finite_difference_jacobian_bounded, tensor_dot, tensor_norm,
};

use super::qp_subproblem::{QpSubproblemResult, qp_subproblem_impl};

/// How a step that does not improve the merit function is shortened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Shorten {
    /// Try shorter steps in the same direction.
    LineSearch,
    /// Solve the subproblem again inside a smaller box.
    TrustRegion,
}

/// Constraint values, equalities and inequalities apart.
struct Values<R: Runtime<DType = DType>> {
    eq: Option<Tensor<R>>,
    ineq: Option<Tensor<R>>,
    /// Sum and maximum of the violations.
    total: f64,
    worst: f64,
}

/// Everything known about the current point.
struct Point<R: Runtime<DType = DType>> {
    x: Tensor<R>,
    fx: f64,
    values: Values<R>,
    grad: Tensor<R>,
    jac_eq: Option<Tensor<R>>,
    jac_ineq: Option<Tensor<R>>,
}

struct Problem<'a, R: Runtime<DType = DType>, C, F> {
    name: &'static str,
    client: &'a C,
    f: F,
    constraints: &'a [Constraint<'a, R>],
    lower: Option<Vec<f64>>,
    upper: Option<Vec<f64>>,
    lower_t: Option<Tensor<R>>,
    upper_t: Option<Tensor<R>>,
    eps: f64,
    nfev: Cell<usize>,
}

/// Minimise `f` under constraints and bounds. The bounds hold at every point
/// where `f` or a constraint is evaluated.
#[allow(clippy::too_many_arguments)]
pub(super) fn sqp<R, C, F>(
    name: &'static str,
    shorten: Shorten,
    client: &C,
    f: F,
    x0: &Tensor<R>,
    constraints: &[Constraint<'_, R>],
    bounds: &Bounds<R>,
    options: &ConstrainedOptions,
) -> OptimizeResult<ConstrainedResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + CompareOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    let n = x0.shape().first().copied().unwrap_or(0);
    if n == 0 {
        return Err(OptimizeError::InvalidInput {
            context: format!("{name}: empty initial guess"),
        });
    }
    let read = |b: &Option<Tensor<R>>| b.as_ref().map(host_f64).transpose();
    let lower = read(&bounds.lower)?;
    let upper = read(&bounds.upper)?;
    for b in [&lower, &upper].into_iter().flatten() {
        if b.len() != n {
            return Err(OptimizeError::InvalidInput {
                context: format!("{name}: {} bounds for {n} variables", b.len()),
            });
        }
    }
    let to_f64 = |v: &Option<Vec<f64>>| {
        v.as_deref()
            .map(|s| Tensor::<R>::from_slice(s, &[n], client.device()))
            .transpose()
    };
    let problem = Problem {
        name,
        client,
        f,
        constraints,
        lower_t: to_f64(&lower)?,
        upper_t: to_f64(&upper)?,
        lower,
        upper,
        eps: options.eps,
        nfev: Cell::new(0),
    };

    let x0_f64 = Tensor::<R>::from_slice(&host_f64(x0)?, &[n], client.device())?;
    let start = problem.clamp_tensor(&x0_f64)?;
    let fx = (problem.f)(&start)?;
    problem.nfev.set(1);
    if !fx.is_finite() {
        return Err(OptimizeError::NumericalError {
            message: format!("{name}: initial f eval returned non-finite value"),
        });
    }
    let values = problem.values(&start)?;
    let mut here = problem.point(start, fx, values)?;

    // Approximates the Hessian of the Lagrangian, always positive definite.
    let identity = client.eye(n, None, DType::F64)?;
    let mut hess = identity.clone();
    let mut fresh = true;
    let mut price = 0.0f64;
    let mut radius = 1.0f64;

    let finish = |p: Point<R>, iterations: usize, converged: bool, message: &str| {
        Ok(ConstrainedResult {
            x: p.x,
            fun: p.fx,
            iterations,
            nfev: problem.nfev.get(),
            converged,
            constraint_violation: p.values.worst,
            message: message.to_string(),
        })
    };

    for iter in 0..options.max_iter {
        let reach = match shorten {
            Shorten::LineSearch => f64::INFINITY,
            Shorten::TrustRegion => radius,
        };
        let step = problem.subproblem(&here, &hess, reach, None)?;
        let d = &step.d;
        let slope = tensor_dot(client, &here.grad, d)?;
        let bend = tensor_dot(client, d, &problem.times(&hess, d)?)?;
        let d_size = client.max(&client.abs(d)?, &[0], false)?.item::<f64>()?;

        // What the objective can still gain, and the price of the violations.
        let mut weight = 0.0f64;
        let mut change = slope.abs();
        for (l, c) in [
            (&step.lambda_eq, &here.values.eq),
            (&step.lambda_ineq, &here.values.ineq),
        ] {
            if let (Some(l), Some(c)) = (l, c) {
                let l_max = client.max(&client.abs(l)?, &[0], false)?.item::<f64>()?;
                let lc_sum = client
                    .sum(&client.abs(&client.mul(l, c)?)?, &[0], false)?
                    .item::<f64>()?;
                weight = weight.max(l_max);
                change += lc_sum;
            }
        }
        let feasible = here.values.worst < options.constraint_tol;
        let scale = 1.0 + here.fx.abs();
        if feasible && change <= 1e-4 * options.tol * scale {
            return finish(here, iter + 1, true, "Optimization converged");
        }
        if step.relaxation > 0.999 && !feasible && d_size < options.tol {
            return finish(
                here,
                iter + 1,
                false,
                "No nearby point meets the constraints",
            );
        }
        if price < 1.1 * weight {
            price = 2.0 * weight;
        }

        let merit = |fx: f64, v: &Values<R>| fx + price * v.total;
        let now = merit(here.fx, &here.values);
        let relief = price * here.values.total * (1.0 - step.relaxation);
        let noise = 4.0 * f64::EPSILON * now.abs();
        // The merit that a step of length `alpha` must reach.
        let enough = |alpha: f64| match shorten {
            Shorten::LineSearch => now - 1e-4 * alpha * (relief - slope).max(0.0) + noise,
            Shorten::TrustRegion => now - 0.05 * (relief - slope - 0.5 * bend).max(0.0) + noise,
        };

        let mut any_finite = false;
        let mut taken = None;
        let mut alpha = 1.0;
        let tries = match shorten {
            Shorten::LineSearch => 40,
            Shorten::TrustRegion => 1,
        };
        for _ in 0..tries {
            if let Some((x, fx, values)) = problem.trial(&here.x, d, alpha)? {
                any_finite = true;
                if merit(fx, &values) <= enough(alpha) {
                    taken = Some((x, fx, values));
                    break;
                }
                // Curved constraints can spoil even a perfect full step.
                // Repeat it against their values at its end.
                if alpha == 1.0 && values.total > here.values.total {
                    let bent = problem.subproblem(&here, &hess, reach, Some((d, &values)))?;
                    if let Some((x, fx, values)) = problem.trial(&here.x, &bent.d, 1.0)?
                        && merit(fx, &values) <= enough(1.0)
                    {
                        taken = Some((x, fx, values));
                        break;
                    }
                }
            }
            alpha *= 0.5;
        }

        let Some((x, fx, values)) = taken else {
            radius = 0.25 * radius.min(d_size);
            let stuck = match shorten {
                Shorten::LineSearch => fresh,
                Shorten::TrustRegion => radius < 1e-14,
            };
            if stuck {
                if !any_finite {
                    return Err(OptimizeError::NumericalError {
                        message: format!("{name}: no trial point has a finite value"),
                    });
                }
                let done = feasible && change <= options.tol * scale;
                return finish(here, iter + 1, done, "No step improves the solution");
            }
            if shorten == Shorten::LineSearch {
                hess = identity.clone();
                fresh = true;
            }
            continue;
        };
        if d_size > 0.9 * radius {
            radius = (2.0 * radius).min(1e10);
        }

        let there = problem.point(x, fx, values)?;
        let s = client.sub(&there.x, &here.x)?;
        let y = client.sub(
            &problem.lagrangian_gradient(&there, &step)?,
            &problem.lagrangian_gradient(&here, &step)?,
        )?;
        if fresh {
            // Start from the curvature that the first step met.
            let (sy, yy) = (tensor_dot(client, &s, &y)?, tensor_dot(client, &y, &y)?);
            if sy > 1e-12 * yy.sqrt() && yy > 0.0 {
                hess = client.mul_scalar(&identity, (yy / sy).clamp(1e-6, 1e6))?;
            }
        }
        hess = damped_bfgs(client, &hess, &s, &y, n)?;
        fresh = false;
        here = there;
    }
    finish(here, options.max_iter, false, "Maximum iterations reached")
}

impl<R, C, F> Problem<'_, R, C, F>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + CompareOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    fn count(&self, evaluations: usize) {
        self.nfev.set(self.nfev.get() + evaluations);
    }

    fn times(&self, a: &Tensor<R>, x: &Tensor<R>) -> OptimizeResult<Tensor<R>> {
        let product = self.client.matmul(a, &x.reshape(&[x.numel(), 1])?)?;
        Ok(product.reshape(&[a.shape()[0]])?)
    }

    fn clamp_tensor(&self, x: &Tensor<R>) -> OptimizeResult<Tensor<R>> {
        let mut x = x.clone();
        if let Some(lower) = &self.lower_t {
            x = self.client.maximum(&x, lower)?;
        }
        if let Some(upper) = &self.upper_t {
            x = self.client.minimum(&x, upper)?;
        }
        Ok(x)
    }

    /// `x + alpha * d` inside the bounds, `None` where a value is not finite.
    #[allow(clippy::type_complexity)]
    fn trial(
        &self,
        x: &Tensor<R>,
        d: &Tensor<R>,
        alpha: f64,
    ) -> OptimizeResult<Option<(Tensor<R>, f64, Values<R>)>> {
        let x = self.client.add(x, &self.client.mul_scalar(d, alpha)?)?;
        let x = self.clamp_tensor(&x)?;
        self.count(1);
        let fx = match (self.f)(&x) {
            Ok(fx) if fx.is_finite() => fx,
            _ => return Ok(None),
        };
        Ok(match self.values(&x) {
            Ok(values) if values.total.is_finite() => Some((x, fx, values)),
            _ => None,
        })
    }

    fn values(&self, x: &Tensor<R>) -> OptimizeResult<Values<R>> {
        let (mut total, mut worst) = (0.0f64, 0.0f64);
        let mut collect = |kind: ConstraintType| -> OptimizeResult<Option<Tensor<R>>> {
            let mut all = Vec::new();
            for c in self.constraints.iter().filter(|c| c.kind == kind) {
                let value = (c.fun)(x)?;
                self.count(1);
                if value.shape().len() != 1 {
                    return Err(OptimizeError::InvalidInput {
                        context: format!(
                            "{}: a constraint must return a 1D tensor, got {:?}",
                            self.name,
                            value.shape()
                        ),
                    });
                }
                all.extend(host_f64(&value)?);
            }
            for &c in &all {
                let by = match kind {
                    ConstraintType::Equality => c.abs(),
                    ConstraintType::Inequality if c.is_nan() => c,
                    ConstraintType::Inequality => (-c).max(0.0),
                };
                total += by;
                worst = worst.max(by);
            }
            Ok(if all.is_empty() {
                None
            } else {
                Some(Tensor::from_slice(
                    &all,
                    &[all.len()],
                    self.client.device(),
                )?)
            })
        };
        let eq = collect(ConstraintType::Equality)?;
        let ineq = collect(ConstraintType::Inequality)?;
        Ok(Values {
            eq,
            ineq,
            total,
            worst,
        })
    }

    fn point(&self, x: Tensor<R>, fx: f64, values: Values<R>) -> OptimizeResult<Point<R>> {
        let n = x.numel();
        let (lower, upper) = (self.lower.as_deref(), self.upper.as_deref());
        let grad = finite_difference_gradient_bounded(
            self.client,
            &self.f,
            &x,
            fx,
            self.eps,
            lower,
            upper,
        )?;
        self.count(n);
        if !self
            .client
            .sum(&self.client.abs(&grad)?, &[0], false)?
            .item::<f64>()?
            .is_finite()
        {
            return Err(OptimizeError::NumericalError {
                message: format!("{}: the gradient is not finite", self.name),
            });
        }
        let jacobian = |kind: ConstraintType| -> OptimizeResult<Option<Tensor<R>>> {
            let mut parts = Vec::new();
            for c in self.constraints.iter().filter(|c| c.kind == kind) {
                parts.push(match c.jac {
                    Some(jac) => {
                        self.count(1);
                        jac(&x)?
                    }
                    None => {
                        self.count(n + 1);
                        let value = (c.fun)(&x)?;
                        finite_difference_jacobian_bounded(
                            self.client,
                            &|x: &Tensor<R>| (c.fun)(x),
                            &x,
                            &value,
                            value.numel(),
                            n,
                            self.eps,
                            lower,
                            upper,
                        )?
                    }
                });
            }
            let refs: Vec<&Tensor<R>> = parts.iter().filter(|p| p.numel() > 0).collect();
            Ok(if refs.is_empty() {
                None
            } else {
                Some(self.client.cat(&refs, 0)?)
            })
        };
        let jac_eq = jacobian(ConstraintType::Equality)?;
        let jac_ineq = jacobian(ConstraintType::Inequality)?;
        Ok(Point {
            x,
            fx,
            values,
            grad,
            jac_eq,
            jac_ineq,
        })
    }

    /// The best step under linearised constraints, no component beyond `reach`.
    ///
    /// With `bend`, the constraints take the values they have after the step
    /// `bend.0` instead of those that the Jacobian predicts there.
    fn subproblem(
        &self,
        p: &Point<R>,
        hess: &Tensor<R>,
        reach: f64,
        bend: Option<(&Tensor<R>, &Values<R>)>,
    ) -> OptimizeResult<QpSubproblemResult<R>> {
        let client = self.client;
        let n = p.x.numel();
        let shifted = |jac: &Option<Tensor<R>>,
                       now: &Option<Tensor<R>>,
                       then: Option<&Option<Tensor<R>>>|
         -> OptimizeResult<Option<Tensor<R>>> {
            Ok(match (jac, then, bend) {
                (Some(jac), Some(Some(then)), Some((d, _))) => {
                    Some(client.sub(then, &self.times(jac, d)?)?)
                }
                _ => now.clone(),
            })
        };
        let c_eq = shifted(&p.jac_eq, &p.values.eq, bend.map(|b| &b.1.eq))?;
        let c_ineq = shifted(&p.jac_ineq, &p.values.ineq, bend.map(|b| &b.1.ineq))?;

        // Bounds and the trust region, as rows `+-d_i + room >= 0`.
        let x = host_f64(&p.x)?;
        let (mut rows, mut room) = (Vec::new(), Vec::new());
        for i in 0..n {
            let below = self.lower.as_ref().map_or(f64::INFINITY, |l| x[i] - l[i]);
            let above = self.upper.as_ref().map_or(f64::INFINITY, |u| u[i] - x[i]);
            for (sign, space) in [(1.0, below), (-1.0, above)] {
                let space = space.min(reach);
                if space.is_finite() {
                    let at = rows.len();
                    rows.resize(at + n, 0.0);
                    rows[at + i] = sign;
                    room.push(space.max(0.0));
                }
            }
        }
        let own = c_ineq.as_ref().map_or(0, |c| c.numel());
        let (a_ineq, c_ineq) = if room.is_empty() {
            (p.jac_ineq.clone(), c_ineq)
        } else {
            let device = client.device();
            let rows = Tensor::<R>::from_slice(&rows, &[room.len(), n], device)?;
            let room = Tensor::<R>::from_slice(&room, &[room.len()], device)?;
            match (&p.jac_ineq, &c_ineq) {
                (Some(a), Some(c)) => (
                    Some(client.cat(&[a, &rows], 0)?),
                    Some(client.cat(&[c, &room], 0)?),
                ),
                _ => (Some(rows), Some(room)),
            }
        };
        let mut step = qp_subproblem_impl(
            client,
            hess,
            &p.grad,
            p.jac_eq.as_ref(),
            c_eq.as_ref(),
            a_ineq.as_ref(),
            c_ineq.as_ref(),
        )?;
        // Keep the multipliers of the caller's constraints only.
        step.lambda_ineq = match step.lambda_ineq {
            Some(l) if own > 0 => Some(l.narrow(0, 0, own)?.contiguous()?),
            _ => None,
        };
        Ok(step)
    }

    /// Gradient of `f + y'c_eq - z'c_ineq` with the multipliers of `step`.
    fn lagrangian_gradient(
        &self,
        p: &Point<R>,
        step: &QpSubproblemResult<R>,
    ) -> OptimizeResult<Tensor<R>> {
        let mut grad = p.grad.clone();
        for (jac, l, sign) in [
            (&p.jac_eq, &step.lambda_eq, 1.0),
            (&p.jac_ineq, &step.lambda_ineq, -1.0),
        ] {
            if let (Some(jac), Some(l)) = (jac, l) {
                let pull = self.times(&jac.transpose(0, 1)?.contiguous()?, l)?;
                grad = self
                    .client
                    .add(&grad, &self.client.mul_scalar(&pull, sign)?)?;
            }
        }
        Ok(grad)
    }
}

/// BFGS update with Powell's damping, which keeps `b` positive definite.
fn damped_bfgs<R, C>(
    client: &C,
    b: &Tensor<R>,
    s: &Tensor<R>,
    y: &Tensor<R>,
    n: usize,
) -> OptimizeResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let bs = client.matmul(b, &s.reshape(&[n, 1])?)?.reshape(&[n])?;
    let sbs = tensor_dot(client, s, &bs)?;
    if sbs <= 1e-300 || tensor_norm(client, s)? < 1e-15 {
        return Ok(b.clone());
    }
    let sy = tensor_dot(client, s, y)?;
    let keep = if sy >= 0.2 * sbs {
        1.0
    } else {
        0.8 * sbs / (sbs - sy)
    };
    let r = client.add(
        &client.mul_scalar(y, keep)?,
        &client.mul_scalar(&bs, 1.0 - keep)?,
    )?;
    let sr = tensor_dot(client, s, &r)?;
    let outer = |v: &Tensor<R>, by: f64| -> Result<Tensor<R>> {
        let product = client.matmul(&v.reshape(&[n, 1])?, &v.reshape(&[1, n])?)?;
        client.mul_scalar(&product, by)
    };
    let next = client.sub(b, &outer(&bs, 1.0 / sbs)?)?;
    Ok(client.add(&next, &outer(&r, 1.0 / sr)?)?)
}
