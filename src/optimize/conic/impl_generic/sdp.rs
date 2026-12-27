//! SDP interior point solver.
//!
//! Infeasible-start primal-dual path following for
//!
//! ```text
//! min  trace(C*X)                max  b'y
//! s.t. trace(A_i*X) = b_i        s.t. C - sum_i y_i*A_i = S
//!      X >= 0                         S >= 0
//! ```
//!
//! with the search direction of Helmberg, Kojima and Monteiro.

use crate::common::host_f64;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::error::Result;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::conic::traits::sdp::{SdpOptions, SdpResult};
use crate::optimize::error::{OptimizeError, OptimizeResult};
use crate::optimize::minimize::impl_generic::utils::{tensor_dot, tensor_norm};

/// SDP interior point implementation.
///
/// `C` and every `A_i` enter through their symmetric parts, which is all that
/// a symmetric `X` sees of them. `dual` holds `y`. An infeasible or unbounded
/// program ends with `converged` false.
pub fn sdp_impl<R, C>(
    client: &C,
    c_mat: &Tensor<R>,
    a_mats: &[Tensor<R>],
    b_vec: &Tensor<R>,
    options: &SdpOptions,
) -> OptimizeResult<SdpResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + RuntimeClient<R>,
{
    let shape = c_mat.shape();
    if shape.len() != 2 || shape[0] != shape[1] || shape[0] == 0 {
        return Err(OptimizeError::InvalidInput {
            context: "sdp: C must be square matrix".to_string(),
        });
    }
    let (n, m) = (shape[0], a_mats.len());
    if b_vec.numel() != m || a_mats.iter().any(|a| a.shape() != shape) {
        return Err(OptimizeError::InvalidInput {
            context: format!("sdp: every A must be [{n}, {n}] and b must hold one value for each"),
        });
    }

    let symmetric = |t: &Tensor<R>| -> Result<Tensor<R>> {
        let sum = client.add(t, &t.transpose(0, 1)?.contiguous()?)?;
        client.mul_scalar(&sum, 0.5)
    };
    // Cholesky succeeds exactly for positive definite matrices.
    let definite = |t: &Tensor<R>| -> bool {
        LinearAlgebraAlgorithms::cholesky_decompose(client, t)
            .and_then(|f| host_f64(&f.l))
            .is_ok_and(|l| l.iter().all(|v| v.is_finite()))
    };
    let inner = |a: &Tensor<R>, b: &Tensor<R>| -> Result<f64> {
        tensor_dot(client, &a.reshape(&[n * n])?, &b.reshape(&[n * n])?)
    };
    let size = |t: &Tensor<R>| -> Result<f64> { tensor_norm(client, &t.reshape(&[t.numel()])?) };

    let cost = symmetric(c_mat)?;
    let eye = client.eye(n, None, DType::F64)?;
    let cost_size = size(&cost)?;

    if m == 0 {
        // The cost is a sum of eigenvalues of C with weights of our choice.
        let raised = client.add(&cost, &client.mul_scalar(&eye, 1e-12 * (1.0 + cost_size))?)?;
        let bounded = definite(&raised);
        return Ok(SdpResult {
            x: client.fill(&[n, n], 0.0, DType::F64)?,
            fun: if bounded { 0.0 } else { f64::NEG_INFINITY },
            dual: client.fill(&[0], 0.0, DType::F64)?,
            iterations: 0,
            converged: bounded,
        });
    }

    // One flattened A_i per row.
    let rows = a_mats
        .iter()
        .map(|a| symmetric(a)?.reshape(&[1, n * n]))
        .collect::<Result<Vec<_>>>()?;
    let a = client.cat(&rows.iter().collect::<Vec<_>>(), 0)?;
    let a_t = a.transpose(0, 1)?.contiguous()?;
    // trace(A_i * X) for every i, and sum_i y_i * A_i.
    let apply = |x: &Tensor<R>| -> Result<Tensor<R>> {
        client.matmul(&a, &x.reshape(&[n * n, 1])?)?.reshape(&[m])
    };
    let combine = |y: &Tensor<R>| -> Result<Tensor<R>> {
        client.matmul(&a_t, &y.reshape(&[m, 1])?)?.reshape(&[n, n])
    };

    // Start from multiples of the identity that dwarf the data.
    let b_size = size(b_vec)?;
    let mut a_size = 0.0f64;
    let mut need = 0.0f64;
    for (row, b) in rows.iter().zip(host_f64(b_vec)?) {
        let s = size(row)?;
        a_size = a_size.max(s);
        need = need.max((1.0 + b.abs()) / (1.0 + s));
    }
    let root = (n as f64).sqrt();
    let mut x = client.mul_scalar(&eye, (n as f64 * need).max(root).max(10.0))?;
    let mut s = client.mul_scalar(&eye, a_size.max(cost_size).max(root).max(10.0))?;
    let mut y = client.fill(&[m], 0.0, DType::F64)?;
    let mut centring = 0.3;

    let mut iter = 0;
    loop {
        // What the equations of X and of S still miss.
        let miss_x = client.sub(b_vec, &apply(&x)?)?;
        let miss_s = client.sub(&client.sub(&cost, &combine(&y)?)?, &s)?;
        let gap = inner(&x, &s)?;
        let fun = inner(&cost, &x)?;
        let done = size(&miss_x)? <= options.tol * (1.0 + b_size)
            && size(&miss_s)? <= options.tol * (1.0 + cost_size)
            && gap <= options.tol * (1.0 + fun.abs());
        if done || iter == options.max_iter {
            return Ok(SdpResult {
                x,
                fun,
                dual: y,
                iterations: iter,
                converged: done,
            });
        }

        // X S = target I, linearised, with dS = miss_s - sum_i dy_i A_i:
        //   dX = target S^-1 - X - X dS S^-1
        let target = centring * gap / n as f64;
        let s_inv = LinearAlgebraAlgorithms::inverse(client, &s)?;
        let through = |t: &Tensor<R>| client.matmul(&client.matmul(&x, t)?, &s_inv);
        let fixed = client.sub(
            &client.sub(&client.mul_scalar(&s_inv, target)?, &x)?,
            &through(&miss_s)?,
        )?;
        let pulled = rows
            .iter()
            .map(|row| through(&row.reshape(&[n, n])?)?.reshape(&[1, n * n]))
            .collect::<Result<Vec<_>>>()?;
        let pulled = client.cat(&pulled.iter().collect::<Vec<_>>(), 0)?;
        let schur = client.matmul(&pulled, &a_t)?;
        let rhs = client.sub(&miss_x, &apply(&fixed)?)?.reshape(&[m, 1])?;
        // Repeated constraints make the system singular but keep it solvable.
        let dy = LinearAlgebraAlgorithms::solve(client, &schur, &rhs)
            .ok()
            .filter(|dy| {
                host_f64(dy).is_ok_and(|v| v.iter().all(|v| v.is_finite()))
                    && client
                        .matmul(&schur, dy)
                        .and_then(|r| client.sub(&r, &rhs))
                        .and_then(|r| Ok(size(&r)? <= 1e-8 * size(&rhs)?))
                        .unwrap_or(false)
            })
            .map_or_else(|| LinearAlgebraAlgorithms::lstsq(client, &schur, &rhs), Ok)?
            .reshape(&[m])?;
        let ds = client.sub(&miss_s, &combine(&dy)?)?;
        let dx = client.sub(
            &client.sub(&client.mul_scalar(&s_inv, target)?, &x)?,
            &through(&ds)?,
        )?;
        let (dx, ds) = (symmetric(&dx)?, symmetric(&ds)?);

        // The longest step that stays definite, a little less than that.
        let longest = |at: &Tensor<R>, d: &Tensor<R>| -> Result<f64> {
            let mut alpha = 1.0;
            for _ in 0..100 {
                let reach = if alpha == 1.0 { 1.0 } else { alpha / 0.95 };
                if definite(&client.add(at, &client.mul_scalar(d, reach)?)?) {
                    return Ok(alpha);
                }
                alpha *= 0.85;
            }
            Ok(0.0)
        };
        let (step_x, step_s) = (longest(&x, &dx)?, longest(&s, &ds)?);
        x = client.add(&x, &client.mul_scalar(&dx, step_x)?)?;
        s = client.add(&s, &client.mul_scalar(&ds, step_s)?)?;
        y = client.add(&y, &client.mul_scalar(&dy, step_s)?)?;
        centring = if step_x.min(step_s) > 0.7 { 0.1 } else { 0.4 };
        iter += 1;
    }
}
