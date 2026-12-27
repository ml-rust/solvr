//! QP subproblem of the sequential quadratic programming methods.

use crate::common::host_f64;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{CompareOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::error::OptimizeResult;
use crate::optimize::qp::impl_generic::active_set_qp_impl;
use crate::optimize::qp::traits::{QpMethod, QpOptions, QpResult};

/// Result of QP subproblem.
pub struct QpSubproblemResult<R: Runtime<DType = DType>> {
    /// Search direction.
    pub d: Tensor<R>,
    /// Lagrange multipliers for equality constraints.
    pub lambda_eq: Option<Tensor<R>>,
    /// Lagrange multipliers for inequality constraints.
    pub lambda_ineq: Option<Tensor<R>>,
    /// Share of the present violation that `d` leaves, 0 when the linearised
    /// constraints can be met and 1 when nothing reduces them.
    pub relaxation: f64,
}

/// Solve the QP subproblem.
///
/// ```text
/// min  0.5*d'*B*d + g'd
/// s.t. A_eq*d + c_eq = 0        (linearized equality constraints)
///      A_ineq*d + c_ineq >= 0   (linearized inequality constraints)
/// ```
///
/// Linearised constraints can contradict each other although the original ones
/// do not. Then as little as possible of the violation is left standing.
///
/// `b` must be symmetric positive definite.
pub fn qp_subproblem_impl<R, C>(
    client: &C,
    b: &Tensor<R>,
    g: &Tensor<R>,
    a_eq: Option<&Tensor<R>>,
    c_eq: Option<&Tensor<R>>,
    a_ineq: Option<&Tensor<R>>,
    c_ineq: Option<&Tensor<R>>,
) -> OptimizeResult<QpSubproblemResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + CompareOps<R> + RuntimeClient<R>,
{
    let n = g.shape()[0];
    let device = client.device();
    let count = |c: Option<&Tensor<R>>| c.map_or(0, |c| c.numel());
    let options = QpOptions {
        method: QpMethod::ActiveSet,
        max_iter: 20 * (n + count(c_eq) + count(c_ineq)) + 50,
        tol: 1e-10,
    };
    let negated = |c: Option<&Tensor<R>>| c.map(|c| client.mul_scalar(c, -1.0)).transpose();
    let (b_eq, b_ineq) = (negated(c_eq)?, negated(c_ineq)?);
    let exact = active_set_qp_impl(
        client,
        b,
        g,
        a_eq,
        b_eq.as_ref(),
        a_ineq,
        b_ineq.as_ref(),
        &options,
    );
    if let Ok(QpResult {
        x,
        converged: true,
        dual_eq,
        dual_ineq,
        ..
    }) = exact
    {
        return Ok(QpSubproblemResult {
            d: x,
            lambda_eq: dual_eq,
            lambda_ineq: dual_ineq,
            relaxation: 0.0,
        });
    }

    // One more variable in 0..=1 scales the violation, at a high cost:
    // d = 0 with all of it left is always feasible.
    let column = |values: &[f64]| Tensor::<R>::from_slice(values, &[values.len(), 1], device);
    let weight = 1e3 * (1.0 + host_f64(g)?.iter().fold(0.0f64, |m, g| m.max(g.abs())));
    let zeros = vec![0.0; n];
    let top = client.cat(&[b, &column(&zeros)?], 1)?;
    let mut corner = zeros.clone();
    corner.push(weight);
    let corner = Tensor::<R>::from_slice(&corner, &[1, n + 1], device)?;
    let q = client.cat(&[&top, &corner], 0)?;
    let weight = Tensor::<R>::from_slice(&[weight], &[1], device)?;
    let cost = client.cat(&[g, &weight], 0)?;
    let a_eq = match (a_eq, c_eq) {
        (Some(a), Some(c)) => {
            let extra: Vec<f64> = host_f64(c)?.iter().map(|c| -c).collect();
            Some(client.cat(&[a, &column(&extra)?], 1)?)
        }
        _ => None,
    };
    let mut rows = vec![0.0; 2 * (n + 1)];
    rows[n] = 1.0;
    rows[2 * n + 1] = -1.0;
    let share = Tensor::<R>::from_slice(&rows, &[2, n + 1], device)?;
    let share_limits = Tensor::<R>::from_slice(&[0.0, -1.0], &[2], device)?;
    let (a_ineq, b_ineq) = match (a_ineq, c_ineq, &b_ineq) {
        (Some(a), Some(c), Some(b)) => {
            let extra: Vec<f64> = host_f64(c)?.iter().map(|c| (-c).max(0.0)).collect();
            let a = client.cat(&[a, &column(&extra)?], 1)?;
            (
                client.cat(&[&a, &share], 0)?,
                client.cat(&[b, &share_limits], 0)?,
            )
        }
        _ => (share, share_limits),
    };
    let relaxed = active_set_qp_impl(
        client,
        &q,
        &cost,
        a_eq.as_ref(),
        b_eq.as_ref(),
        Some(&a_ineq),
        Some(&b_ineq),
        &options,
    )?;
    let m_ineq = count(c_ineq);
    let lambda_ineq = match relaxed.dual_ineq {
        Some(z) if m_ineq > 0 => Some(z.narrow(0, 0, m_ineq)?.contiguous()?),
        _ => None,
    };
    Ok(QpSubproblemResult {
        d: relaxed.x.narrow(0, 0, n)?.contiguous()?,
        lambda_eq: relaxed.dual_eq,
        lambda_ineq,
        relaxation: host_f64(&relaxed.x)?[n].clamp(0.0, 1.0),
    })
}
