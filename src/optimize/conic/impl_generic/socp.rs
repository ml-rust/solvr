//! SOCP interior point solver.
//!
//! Follows the central path of the logarithmic barrier with Newton steps. A
//! first phase finds a point strictly inside every cone.

use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::common::host_f64;
use crate::optimize::conic::traits::socp::{SocConstraint, SocpOptions, SocpResult};
use crate::optimize::error::{OptimizeError, OptimizeResult};
use crate::optimize::minimize::impl_generic::utils::{tensor_dot, tensor_norm};

/// Growth of the weight of the cost from one stage to the next.
const STAGE: f64 = 20.0;

/// Violation below which a cone without an interior counts as met.
const FLAT_CONE: f64 = 1e-7;

/// Radii of the ball that keeps the path bounded, tried in turn while the ball
/// itself holds the solution back.
const BALLS: [f64; 3] = [1e3, 1e6, 1e9];

/// How a walk along the central path ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Converged,
    Stopped,
    Unbounded,
    OutOfSteps,
}

/// SOCP interior point implementation.
///
/// Not converging is not an error. An unbounded program ends with
/// `converged` false and a cost of minus infinity.
///
/// # Errors
///
/// An error when no point meets the constraints, or on mismatched shapes.
pub fn socp_impl<R, C>(
    client: &C,
    cost: &Tensor<R>,
    constraints: &[SocConstraint<R>],
    options: &SocpOptions,
) -> OptimizeResult<SocpResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + RuntimeClient<R>,
{
    let n = cost.numel();
    for (i, k) in constraints.iter().enumerate() {
        let m = k.b.numel();
        if k.a.shape() != [m, n] || k.c.shape() != [n] || !k.d.is_finite() {
            return Err(OptimizeError::InvalidInput {
                context: format!(
                    "socp: cone {i} has A {:?}, b {:?}, c {:?} for {n} variables",
                    k.a.shape(),
                    k.b.shape(),
                    k.c.shape()
                ),
            });
        }
    }
    let origin = client.fill(&[n], 0.0, DType::F64)?;
    if tensor_norm(client, cost)? == 0.0 && constraints.is_empty() {
        return Ok(SocpResult {
            x: origin,
            fun: 0.0,
            iterations: 0,
            converged: true,
        });
    }
    if constraints.is_empty() {
        return Ok(SocpResult {
            x: origin,
            fun: f64::NEG_INFINITY,
            iterations: 0,
            converged: false,
        });
    }

    let mut cones = constraints.to_vec();
    let (mut x, mut steps) = (origin, 0);
    let (mut excess, mut size) = (f64::NEG_INFINITY, 1.0f64);
    for k in &cones {
        let length = tensor_norm(client, &k.b)?;
        excess = excess.max(length - k.d);
        size = size.max(length + k.d.abs());
    }
    let ball = |radius: f64, width: usize| -> OptimizeResult<SocConstraint<R>> {
        let mut eye = vec![0.0; n * width];
        for i in 0..n {
            eye[i * width + i] = 1.0;
        }
        Ok(SocConstraint {
            a: Tensor::from_slice(&eye, &[n, width], client.device())?,
            b: client.fill(&[n], 0.0, DType::F64)?,
            c: client.fill(&[width], 0.0, DType::F64)?,
            d: radius * size,
        })
    };
    let held_back = |x: &Tensor<R>, radius: f64| -> OptimizeResult<bool> {
        Ok(tensor_norm(client, x)? > 0.99 * radius * size)
    };
    let mut balls = BALLS.iter().copied().peekable();
    if excess >= 0.0 {
        // Widen every cone by one more variable and shrink that below zero.
        let device = client.device();
        let extend = |k: &SocConstraint<R>| -> OptimizeResult<SocConstraint<R>> {
            let column = client.fill(&[k.b.numel(), 1], 0.0, DType::F64)?;
            let one = client.fill(&[1], 1.0, DType::F64)?;
            Ok(SocConstraint {
                a: client.cat(&[&k.a, &column], 1)?,
                b: k.b.clone(),
                c: client.cat(&[&k.c, &one], 0)?,
                d: k.d,
            })
        };
        let mut wide = cones.iter().map(extend).collect::<Result<Vec<_>, _>>()?;
        let mut last = vec![0.0; n + 1];
        last[n] = 1.0;
        let last = Tensor::<R>::from_slice(&last, &[n + 1], device)?;
        // Keeps the new variable above -size, so that the phase is bounded.
        wide.push(SocConstraint {
            a: client.fill(&[1, n + 1], 0.0, DType::F64)?,
            b: client.fill(&[1], 0.0, DType::F64)?,
            c: last.clone(),
            d: size,
        });
        let mut start = vec![0.0; n + 1];
        start[n] = excess + size;
        let mut start = Tensor::<R>::from_slice(&start, &[n + 1], device)?;
        let precise = SocpOptions {
            max_iter: options.max_iter,
            tol: 1e-2 * FLAT_CONE,
        };
        let inside = |x: &Tensor<R>| Ok(host_f64(x)?[n] < 0.0);
        let mut excess = excess;
        while let Some(&radius) = balls.peek() {
            wide.push(ball(radius, n + 1)?);
            let (found, _) = follow_path(
                client,
                &last,
                &wide,
                start,
                &precise,
                &mut steps,
                Some(&inside),
            )?;
            wide.pop();
            excess = host_f64(&found)?[n];
            x = found.narrow(0, 0, n)?.contiguous()?;
            start = found;
            if excess < 0.0 || !held_back(&x, radius)? {
                break;
            }
            balls.next();
        }
        if excess >= FLAT_CONE * size {
            return Err(OptimizeError::NumericalError {
                message: format!(
                    "socp: no point meets the constraints, the closest found misses by {excess:e}"
                ),
            });
        }
        if excess >= 0.0 {
            // The cones only touch: give them that much of an interior.
            for k in &mut cones {
                k.d += excess + FLAT_CONE * size;
            }
        }
    }

    let mut end = End::Unbounded;
    for radius in balls {
        cones.push(ball(radius, n)?);
        (x, end) = follow_path(client, cost, &cones, x, options, &mut steps, None)?;
        cones.pop();
        if end != End::Converged || !held_back(&x, radius)? {
            break;
        }
        end = End::Unbounded;
    }
    let fun = match end {
        End::Unbounded => f64::NEG_INFINITY,
        _ => tensor_dot(client, cost, &x)?,
    };
    Ok(SocpResult {
        x,
        fun,
        iterations: steps,
        converged: end == End::Converged,
    })
}

type Stop<'a, R> = Option<&'a dyn Fn(&Tensor<R>) -> OptimizeResult<bool>>;

/// Minimise `cost . x` from the strictly feasible `x`, until the duality gap
/// is below the tolerance or `stop` agrees after a stage.
fn follow_path<R, C>(
    client: &C,
    cost: &Tensor<R>,
    cones: &[SocConstraint<R>],
    mut x: Tensor<R>,
    options: &SocpOptions,
    steps: &mut usize,
    stop: Stop<'_, R>,
) -> OptimizeResult<(Tensor<R>, End)>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + RuntimeClient<R>,
{
    let n = x.numel();
    let cost_size = tensor_norm(client, cost)?;
    if cost_size == 0.0 {
        return Ok((x, End::Converged));
    }
    // On the path the gap is the barrier parameter, 2 per cone, over the weight.
    let parameter = 2.0 * cones.len() as f64;
    let mut weight = 1.0 / cost_size;
    let limit = *steps + options.max_iter;

    loop {
        // Centre: minimise weight * cost . x + barrier.
        loop {
            let (barrier_grad, hess) = derivatives(client, cones, &x)?;
            let grad = client.add(&client.mul_scalar(cost, weight)?, &barrier_grad)?;
            let rhs = client.mul_scalar(&grad, -1.0)?.reshape(&[n, 1])?;
            let grad_size = tensor_norm(client, &grad)?;
            let mut d = LinearAlgebraAlgorithms::solve(client, &hess, &rhs).ok();
            let left = |d: &Tensor<R>| -> OptimizeResult<Tensor<R>> {
                Ok(client.sub(&rhs, &client.matmul(&hess, d)?)?.reshape(&[n])?)
            };
            if let Some(found) = &d {
                let left = tensor_norm(client, &left(found)?)?;
                if left.is_nan() || left >= 1e-8 * grad_size {
                    d = None;
                }
            }
            let d = match d {
                Some(d) => d,
                None => {
                    // The cones leave a direction free. The cost must too.
                    let d = LinearAlgebraAlgorithms::lstsq(client, &hess, &rhs)?;
                    if tensor_norm(client, &left(&d)?)? > 1e-6 * grad_size {
                        return Ok((x, End::Unbounded));
                    }
                    d
                }
            }
            .reshape(&[n])?;
            let decrement = -tensor_dot(client, &grad, &d)?;
            if decrement.is_nan() || decrement <= 1e-10 {
                break;
            }
            if *steps >= limit {
                return Ok((x, End::OutOfSteps));
            }
            *steps += 1;

            let decrement = decrement.sqrt();
            let at = |alpha: f64| -> OptimizeResult<Tensor<R>> {
                Ok(client.add(&x, &client.mul_scalar(&d, alpha)?)?)
            };
            let height = |x: &Tensor<R>| -> OptimizeResult<Option<f64>> {
                let Some(b) = barrier(client, cones, x)? else {
                    return Ok(None);
                };
                Ok(Some(weight * tensor_dot(client, cost, x)? + b))
            };
            // Full steps are safe near the path. Farther out, the damped step
            // is, and the search looks for a longer one first.
            let safe = if decrement < 0.25 {
                1.0
            } else {
                1.0 / (1.0 + decrement)
            };
            let mut next = None;
            if safe < 1.0
                && let Some(now) = height(&x)?
            {
                let mut alpha = 1.0;
                while alpha > safe {
                    let trial = at(alpha)?;
                    if let Some(h) = height(&trial)?
                        && h < now - 0.1 * alpha * decrement * decrement
                    {
                        next = Some(trial);
                        break;
                    }
                    alpha *= 0.6;
                }
            }
            x = match next {
                Some(next) => next,
                None => at(safe)?,
            };
            if barrier(client, cones, &x)?.is_none() {
                return Err(OptimizeError::NumericalError {
                    message: "socp: rounding pushed a step out of the cones".to_string(),
                });
            }
        }
        if let Some(stop) = stop
            && stop(&x)?
        {
            return Ok((x, End::Stopped));
        }
        let fun = tensor_dot(client, cost, &x)?;
        if parameter / weight <= options.tol * (1.0 + fun.abs()) {
            return Ok((x, End::Converged));
        }
        weight *= STAGE;
    }
}

/// `A x + b` and `c . x + d` of one cone.
fn sides<R, C>(
    client: &C,
    cone: &SocConstraint<R>,
    x: &Tensor<R>,
) -> OptimizeResult<(Tensor<R>, f64)>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let m = cone.b.numel();
    let ax = client.matmul(&cone.a, &x.reshape(&[x.numel(), 1])?)?;
    let u = client.add(&ax.reshape(&[m])?, &cone.b)?;
    Ok((u, tensor_dot(client, &cone.c, x)? + cone.d))
}

/// `t^2 - |u|^2` where `t > |u|`, written so that it keeps its digits.
fn room(length: f64, t: f64) -> Option<f64> {
    (t > length).then_some((t - length) * (t + length))
}

/// The barrier `-sum log(t^2 - |u|^2)`, `None` outside the cones.
fn barrier<R, C>(
    client: &C,
    cones: &[SocConstraint<R>],
    x: &Tensor<R>,
) -> OptimizeResult<Option<f64>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let mut total = 0.0;
    for cone in cones {
        let (u, t) = sides(client, cone, x)?;
        match room(tensor_norm(client, &u)?, t) {
            Some(q) => total -= q.ln(),
            None => return Ok(None),
        }
    }
    Ok(total.is_finite().then_some(total))
}

/// Gradient and Hessian of the barrier.
fn derivatives<R, C>(
    client: &C,
    cones: &[SocConstraint<R>],
    x: &Tensor<R>,
) -> OptimizeResult<(Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let n = x.numel();
    let mut grad = client.fill(&[n], 0.0, DType::F64)?;
    let mut hess = client.fill(&[n, n], 0.0, DType::F64)?;
    let outer = |v: &Tensor<R>| client.matmul(&v.reshape(&[n, 1])?, &v.reshape(&[1, n])?);
    for cone in cones {
        let (u, t) = sides(client, cone, x)?;
        let Some(q) = room(tensor_norm(client, &u)?, t) else {
            return Err(OptimizeError::NumericalError {
                message: "socp: the point left the cones".to_string(),
            });
        };
        // w = t c - A'u is half the gradient of q.
        let a_t = cone.a.transpose(0, 1)?.contiguous()?;
        let pull = client.matmul(&a_t, &u.reshape(&[u.numel(), 1])?)?;
        let w = client.sub(&client.mul_scalar(&cone.c, t)?, &pull.reshape(&[n])?)?;
        grad = client.add(&grad, &client.mul_scalar(&w, -2.0 / q)?)?;
        // 4 w w' / q^2 - 2 (c c' - A'A) / q
        let w = client.mul_scalar(&w, 2.0 / q)?;
        let bend = client.sub(&client.matmul(&a_t, &cone.a)?, &outer(&cone.c)?)?;
        hess = client.add(&hess, &outer(&w)?)?;
        hess = client.add(&hess, &client.mul_scalar(&bend, 2.0 / q)?)?;
    }
    Ok((grad, hess))
}
