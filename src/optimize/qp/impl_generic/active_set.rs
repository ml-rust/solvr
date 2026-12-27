//! Active set method for quadratic programming.
//!
//! Solves: min 0.5*x'*Q*x + c'*x s.t. linear constraints.

use crate::common::host_f64;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{CompareOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::error::{OptimizeError, OptimizeResult};
use crate::optimize::linprog::LinProgOptions;
use crate::optimize::linprog::impl_generic::{TensorLinearConstraints, simplex_impl};
use crate::optimize::minimize::impl_generic::utils::{tensor_dot, tensor_norm};
use crate::optimize::qp::traits::{QpOptions, QpResult};

/// Steps of length zero before constraints leave the set in index order,
/// which cannot cycle.
const STALL_LIMIT: usize = 10;

/// Active set QP solver.
///
/// Starts from a point that meets every constraint, found by the simplex
/// method when the origin does not, and stays feasible from there. The
/// constraint that stops a step joins the working set, and the one with the
/// most negative multiplier leaves it.
///
/// # Errors
///
/// An error when no point meets the constraints, or on mismatched shapes.
#[allow(clippy::too_many_arguments)]
pub fn active_set_qp_impl<R, C>(
    client: &C,
    q: &Tensor<R>,
    c_vec: &Tensor<R>,
    a_eq: Option<&Tensor<R>>,
    b_eq: Option<&Tensor<R>>,
    a_ineq: Option<&Tensor<R>>,
    b_ineq: Option<&Tensor<R>>,
    options: &QpOptions,
) -> OptimizeResult<QpResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + CompareOps<R> + RuntimeClient<R>,
{
    let n = c_vec.shape()[0];
    let device = client.device();
    let eq = rows_of(a_eq, b_eq, n, "equality")?;
    let ineq = rows_of(a_ineq, b_ineq, n, "inequality")?;
    let m_eq = eq.map_or(0, |(a, _)| a.shape()[0]);
    let m_ineq = ineq.map_or(0, |(a, _)| a.shape()[0]);

    let mut x = feasible_start(client, eq, ineq, n)?;
    let limits = match ineq {
        Some((_, b)) => host_f64(b)?,
        None => vec![],
    };

    // Rows of the inequality matrix that hold with equality.
    let mut working: Vec<usize> = Vec::new();
    let mut stalled = 0;

    for iter in 0..options.max_iter {
        let grad = client.add(&times(client, q, &x)?, c_vec)?;
        let grad_norm = tensor_norm(client, &grad)?;

        // [Q  A'] [d]        [-grad]
        // [A  0 ] [lambda] = [0    ]
        let mut parts: Vec<Tensor<R>> = eq.iter().map(|(a, _)| (*a).clone()).collect();
        if let Some((a, _)) = ineq {
            for &row in &working {
                parts.push(a.narrow(0, row, 1)?.contiguous()?);
            }
        }
        let (d, lambda, rest) = kkt_step(client, q, &parts, &grad, n)?;

        // What a singular system leaves over is a downhill direction without
        // curvature: the cost falls along it until a constraint stops it.
        let flat = tensor_norm(client, &rest)? > 1e-9 * (1.0 + grad_norm);
        let d = if flat { rest } else { d };

        let size = 1.0 + tensor_norm(client, &x)?;
        if !flat && tensor_norm(client, &d)? < options.tol * size {
            // Best point of this working set. The multiplier of a'x >= b is
            // -lambda, and a negative one means that the cost falls inwards.
            let weights: Vec<f64> = lambda[m_eq..].iter().map(|l| -l).collect();
            let leaves = |&k: &usize| weights[k] < -options.tol * (1.0 + grad_norm);
            let leaving = if stalled > STALL_LIMIT {
                (0..weights.len())
                    .filter(leaves)
                    .min_by_key(|&k| working[k])
            } else {
                (0..weights.len())
                    .filter(leaves)
                    .min_by(|&i, &j| weights[i].total_cmp(&weights[j]))
            };
            if let Some(k) = leaving {
                working.remove(k);
                continue;
            }
            let fun = compute_qp_objective(client, q, c_vec, &x)?;
            let dual_eq = if m_eq > 0 {
                Some(Tensor::from_slice(&lambda[..m_eq], &[m_eq], device)?)
            } else {
                None
            };
            let dual_ineq = if m_ineq > 0 {
                let mut all = vec![0.0; m_ineq];
                for (&row, w) in working.iter().zip(&weights) {
                    all[row] = w.max(0.0);
                }
                Some(Tensor::from_slice(&all, &[m_ineq], device)?)
            } else {
                None
            };
            return Ok(QpResult {
                x,
                fun,
                iterations: iter + 1,
                converged: true,
                dual_eq,
                dual_ineq,
            });
        }

        // Step until the first constraint outside the working set is reached.
        let mut step = if flat { f64::INFINITY } else { 1.0 };
        let mut blocking = None;
        if let Some((a, _)) = ineq {
            let slope = host_f64(&times(client, a, &d)?)?;
            let value = host_f64(&times(client, a, &x)?)?;
            let least = 1e-12 * tensor_norm(client, &d)?;
            for i in 0..m_ineq {
                if slope[i] < -least && !working.contains(&i) {
                    let limit = ((limits[i] - value[i]) / slope[i]).max(0.0);
                    if limit < step {
                        step = limit;
                        blocking = Some(i);
                    }
                }
            }
        }
        if step.is_infinite() {
            // The cost falls for ever.
            return Ok(QpResult {
                x,
                fun: f64::NEG_INFINITY,
                iterations: iter + 1,
                converged: false,
                dual_eq: None,
                dual_ineq: None,
            });
        }
        x = client.add(&x, &client.mul_scalar(&d, step)?)?;
        working.extend(blocking);
        stalled = if step > 0.0 { 0 } else { stalled + 1 };
    }

    let fun = compute_qp_objective(client, q, c_vec, &x)?;
    Ok(QpResult {
        x,
        fun,
        iterations: options.max_iter,
        converged: false,
        dual_eq: None,
        dual_ineq: None,
    })
}

type Rows<'a, R> = Option<(&'a Tensor<R>, &'a Tensor<R>)>;

/// Pair a constraint matrix with its right-hand side, `None` without rows.
fn rows_of<'a, R: Runtime<DType = DType>>(
    a: Option<&'a Tensor<R>>,
    b: Option<&'a Tensor<R>>,
    n: usize,
    kind: &str,
) -> OptimizeResult<Rows<'a, R>> {
    match (a, b) {
        (None, None) => Ok(None),
        (Some(a), Some(b)) => {
            if a.shape().len() != 2 || a.shape()[1] != n || a.shape()[0] != b.numel() {
                return Err(OptimizeError::InvalidInput {
                    context: format!(
                        "active_set: {kind} constraints of shape {:?} and {:?} for {n} variables",
                        a.shape(),
                        b.shape()
                    ),
                });
            }
            Ok((a.shape()[0] > 0).then_some((a, b)))
        }
        _ => Err(OptimizeError::InvalidInput {
            context: format!("active_set: {kind} constraints need a matrix and a right-hand side"),
        }),
    }
}

/// `a * x` for a matrix and a vector.
fn times<R, C>(client: &C, a: &Tensor<R>, x: &Tensor<R>) -> OptimizeResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    let product = client.matmul(a, &x.reshape(&[x.numel(), 1])?)?;
    Ok(product.reshape(&[a.shape()[0]])?)
}

/// The origin or the smallest solution of the equalities when it is feasible,
/// otherwise a vertex from the simplex method.
fn feasible_start<R, C>(
    client: &C,
    eq: Rows<'_, R>,
    ineq: Rows<'_, R>,
    n: usize,
) -> OptimizeResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + CompareOps<R> + RuntimeClient<R>,
{
    let x = match eq {
        Some((a, b)) => {
            let b = b.reshape(&[b.numel(), 1])?;
            LinearAlgebraAlgorithms::lstsq(client, a, &b)?.reshape(&[n])?
        }
        None => client.fill(&[n], 0.0, DType::F64)?,
    };
    // How far below zero each `a.x - b` may be through rounding.
    let slacks = |(a, b): (&Tensor<R>, &Tensor<R>)| -> OptimizeResult<Vec<f64>> {
        let value = host_f64(&times(client, a, &x)?)?;
        let b = host_f64(b)?;
        Ok(value
            .iter()
            .zip(&b)
            .map(|(v, b)| (v - b) / (1.0 + b.abs()))
            .collect())
    };
    let meets_eq = match eq {
        Some(rows) => slacks(rows)?.iter().all(|s| s.abs() < 1e-9),
        None => true,
    };
    let meets_ineq = match ineq {
        Some(rows) => slacks(rows)?.iter().all(|&s| s > -1e-12),
        None => true,
    };
    if meets_eq && meets_ineq {
        return Ok(x);
    }

    let negated = |t: &Tensor<R>| client.mul_scalar(t, -1.0);
    let constraints = TensorLinearConstraints {
        a_ub: ineq.map(|(a, _)| negated(a)).transpose()?,
        b_ub: ineq.map(|(_, b)| negated(b)).transpose()?,
        a_eq: eq.map(|(a, _)| a.clone()),
        b_eq: eq.map(|(_, b)| b.clone()),
        lower_bounds: Some(client.fill(&[n], f64::NEG_INFINITY, DType::F64)?),
        upper_bounds: None,
    };
    let zero = client.fill(&[n], 0.0, DType::F64)?;
    let start = simplex_impl(client, &zero, &constraints, &LinProgOptions::default())?;
    if !start.success {
        return Err(OptimizeError::NumericalError {
            message: format!(
                "active_set: no point meets the constraints - {}",
                start.message
            ),
        });
    }
    Ok(start.x)
}

/// Solve the KKT system with the rows `a`: the step, the multipliers, and what
/// is left of the first `n` equations.
fn kkt_step<R, C>(
    client: &C,
    q: &Tensor<R>,
    a: &[Tensor<R>],
    grad: &Tensor<R>,
    n: usize,
) -> OptimizeResult<(Tensor<R>, Vec<f64>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + RuntimeClient<R>,
{
    let m: usize = a.iter().map(|a| a.shape()[0]).sum();
    let neg_grad = client.mul_scalar(grad, -1.0)?;
    let (kkt, rhs) = if m == 0 {
        (q.contiguous()?, neg_grad)
    } else {
        let refs: Vec<&Tensor<R>> = a.iter().collect();
        let a = client.cat(&refs, 0)?;
        let zeros = client.fill(&[m, m], 0.0, DType::F64)?;
        let top = client.cat(&[q, &a.transpose(0, 1)?.contiguous()?], 1)?;
        let bottom = client.cat(&[&a, &zeros], 1)?;
        let zeros = client.fill(&[m], 0.0, DType::F64)?;
        (
            client.cat(&[&top, &bottom], 0)?,
            client.cat(&[&neg_grad, &zeros], 0)?,
        )
    };
    let rhs = rhs.reshape(&[n + m, 1])?;
    let left_over = |s: &Tensor<R>| -> OptimizeResult<(Tensor<R>, f64)> {
        let rest = client.sub(&rhs, &client.matmul(&kkt, s)?)?;
        let rest = rest.reshape(&[n + m])?;
        let size = tensor_norm(client, &rest)?;
        Ok((rest, size))
    };
    let scale = 1.0 + tensor_norm(client, &rhs.reshape(&[n + m])?)?;

    // Dependent constraints or a semidefinite Q make the system singular, and
    // least squares still gives its solution or the direction without one.
    let direct = LinearAlgebraAlgorithms::solve(client, &kkt, &rhs)
        .ok()
        .and_then(|s| left_over(&s).ok().map(|(rest, size)| (s, rest, size)))
        .filter(|(_, _, size)| *size < 1e-11 * scale);
    let (solution, rest) = match direct {
        Some((s, rest, _)) => (s, rest),
        None => {
            let s = LinearAlgebraAlgorithms::lstsq(client, &kkt, &rhs)?;
            let (rest, _) = left_over(&s)?;
            (s, rest)
        }
    };
    let solution = solution.reshape(&[n + m])?;
    let lambda = host_f64(&solution)?.split_off(n);
    Ok((
        solution.narrow(0, 0, n)?.contiguous()?,
        lambda,
        rest.narrow(0, 0, n)?.contiguous()?,
    ))
}

fn compute_qp_objective<R, C>(
    client: &C,
    q: &Tensor<R>,
    c: &Tensor<R>,
    x: &Tensor<R>,
) -> OptimizeResult<f64>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let qx = times(client, q, x)?;
    Ok(0.5 * tensor_dot(client, x, &qx)? + tensor_dot(client, c, x)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    fn setup() -> (CpuDevice, CpuClient) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (device, client)
    }

    fn t(data: &[f64], shape: &[usize], device: &CpuDevice) -> Tensor<CpuRuntime> {
        Tensor::<CpuRuntime>::from_slice(data, shape, device).unwrap()
    }

    fn eye3() -> Vec<f64> {
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    }

    #[test]
    fn test_active_set_fewer_equalities_than_variables() {
        // min 0.5|x|^2 s.t. x1 + x2 + x3 = 3. One row, three unknowns.
        // Solution x = (1, 1, 1), objective 1.5, multiplier -1.
        let (device, client) = setup();
        let q = t(&eye3(), &[3, 3], &device);
        let c = t(&[0.0; 3], &[3], &device);
        let a = t(&[1.0, 1.0, 1.0], &[1, 3], &device);
        let b = t(&[3.0], &[1], &device);
        let opts = QpOptions::default();
        let r = active_set_qp_impl(&client, &q, &c, Some(&a), Some(&b), None, None, &opts).unwrap();
        assert!(r.converged);
        let x: Vec<f64> = r.x.to_vec();
        for xi in &x {
            assert!((xi - 1.0).abs() < 1e-8, "x = {:?}", x);
        }
        assert!((r.fun - 1.5).abs() < 1e-8, "fun = {}", r.fun);
        let lam: Vec<f64> = r.dual_eq.unwrap().to_vec();
        // Stationarity: Qx + c + A' lambda = 0.
        assert!((x[0] + lam[0]).abs() < 1e-8, "lambda = {:?}", lam);
    }

    #[test]
    fn test_active_set_dependent_equalities() {
        // Rows (1,1,1) and (2,2,2) are dependent and consistent (b = 3, 6).
        // Solution x = (1, 1, 1). Min-norm multipliers satisfy l1 + 2 l2 = -1.
        let (device, client) = setup();
        let q = t(&eye3(), &[3, 3], &device);
        let c = t(&[0.0; 3], &[3], &device);
        let a = t(&[1.0, 1.0, 1.0, 2.0, 2.0, 2.0], &[2, 3], &device);
        let b = t(&[3.0, 6.0], &[2], &device);
        let opts = QpOptions::default();
        let r = active_set_qp_impl(&client, &q, &c, Some(&a), Some(&b), None, None, &opts).unwrap();
        assert!(r.converged);
        let x: Vec<f64> = r.x.to_vec();
        for xi in &x {
            assert!(xi.is_finite() && (xi - 1.0).abs() < 1e-8, "x = {:?}", x);
        }
        let lam: Vec<f64> = r.dual_eq.unwrap().to_vec();
        assert!(lam.iter().all(|l| l.is_finite()));
        assert!(
            (lam[0] + 2.0 * lam[1] + 1.0).abs() < 1e-8,
            "lambda = {:?}",
            lam
        );
        assert!((x.iter().sum::<f64>() - 3.0).abs() < 1e-8);
    }

    #[test]
    fn test_active_set_one_active_inequality_of_three_variables() {
        // min 0.5|x - (2,2,2)|^2 s.t. -(x1 + x2 + x3) >= -3.
        // Projection onto the half-space: x = (1, 1, 1), objective -4.5.
        // The origin is feasible. One active row, three unknowns.
        let (device, client) = setup();
        let q = t(&eye3(), &[3, 3], &device);
        let c = t(&[-2.0; 3], &[3], &device);
        let a = t(&[-1.0, -1.0, -1.0], &[1, 3], &device);
        let b = t(&[-3.0], &[1], &device);
        let opts = QpOptions {
            method: crate::optimize::qp::traits::QpMethod::ActiveSet,
            ..QpOptions::default()
        };
        let r = active_set_qp_impl(&client, &q, &c, None, None, Some(&a), Some(&b), &opts).unwrap();
        assert!(r.converged);
        let x: Vec<f64> = r.x.to_vec();
        for xi in &x {
            assert!((xi - 1.0).abs() < 1e-8, "x = {:?}", x);
        }
        assert!((r.fun + 4.5).abs() < 1e-8, "fun = {}", r.fun);
        let z: Vec<f64> = r.dual_ineq.unwrap().to_vec();
        // Stationarity: x + c - a' z = 0 gives (1 - 2) + z = 0, so z = 1.
        assert!((z[0] - 1.0).abs() < 1e-8, "z = {:?}", z);
    }

    #[test]
    fn test_active_set_drops_only_the_negative_second_multiplier() {
        // min 0.5|x|^2 + 2 x1 - x2  s.t.  row 0: x1 >= 0,  row 1: x1 + x2 >= 0.
        //
        // The origin lies on both rows, and the unconstrained step d = -c = (-2, 1)
        // leaves both, so both enter the working set at the origin. There
        // c = 3 a0 - 1 a1, so the multipliers are z = (3, -1). Only row 1 has a
        // negative multiplier and must leave. Dropping row 0 instead cycles at the
        // origin and never converges.
        //
        // Optimum with row 0 active: x = (0, 1), objective -0.5.
        // KKT: x + c - A' z = (2, 0) - z0 (1, 0) - z1 (1, 1) = 0 gives z = (2, 0).
        // Primal: x1 = 0 >= 0, x1 + x2 = 1 >= 0. Complementarity: z1 * 1 = 0.
        let (device, client) = setup();
        let q = t(&[1.0, 0.0, 0.0, 1.0], &[2, 2], &device);
        let c = t(&[2.0, -1.0], &[2], &device);
        let a = t(&[1.0, 0.0, 1.0, 1.0], &[2, 2], &device);
        let b = t(&[0.0, 0.0], &[2], &device);
        let opts = QpOptions {
            method: crate::optimize::qp::traits::QpMethod::ActiveSet,
            ..QpOptions::default()
        };
        let r = active_set_qp_impl(&client, &q, &c, None, None, Some(&a), Some(&b), &opts).unwrap();
        assert!(r.converged, "iterations = {}", r.iterations);

        let x: Vec<f64> = r.x.to_vec();
        assert!(
            x[0].abs() < 1e-8 && (x[1] - 1.0).abs() < 1e-8,
            "x = {:?}",
            x
        );
        assert!((r.fun + 0.5).abs() < 1e-8, "fun = {}", r.fun);

        let z: Vec<f64> = r.dual_ineq.unwrap().to_vec();
        assert_eq!(z.len(), 2);
        assert!(
            (z[0] - 2.0).abs() < 1e-8 && z[1].abs() < 1e-8,
            "z = {:?}",
            z
        );

        // Stationarity, dual feasibility, primal feasibility, complementarity.
        let stat = [x[0] + 2.0 - z[0] - z[1], x[1] - 1.0 - z[1]];
        assert!(
            stat.iter().all(|s| s.abs() < 1e-8),
            "stationarity = {:?}",
            stat
        );
        assert!(z.iter().all(|&zi| zi >= -1e-10), "z = {:?}", z);
        let slack = [x[0], x[0] + x[1]];
        assert!(slack.iter().all(|&s| s >= -1e-10), "slack = {:?}", slack);
        assert!((z[0] * slack[0]).abs() < 1e-8 && (z[1] * slack[1]).abs() < 1e-8);
    }
}
