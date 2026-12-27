//! Powell's method for multivariate minimization.

use numr::dtype::DType;
use numr::error::Result;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::error::{OptimizeError, OptimizeResult};
use crate::optimize::minimize::MinimizeOptions;

use super::helpers::{TensorMinimizeResult, line_minimum};
use super::utils::SINGULAR_THRESHOLD;

/// Powell's method for minimization using tensors.
///
/// All operations use tensor ops to stay on device (CPU/GPU).
pub fn powell_impl<R, C, F>(
    client: &C,
    f: F,
    x0: &Tensor<R>,
    options: &MinimizeOptions,
) -> OptimizeResult<TensorMinimizeResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    let n = x0.shape()[0];
    if n == 0 {
        return Err(OptimizeError::InvalidInput {
            context: "powell: empty initial guess".to_string(),
        });
    }

    let mut x = x0.clone();
    let mut fx = f(&x).map_err(|e| OptimizeError::NumericalError {
        message: format!("powell: initial evaluation - {}", e),
    })?;
    let mut nfev = 1;

    // Initialize direction set to identity matrix [n, n]
    // directions[i, :] is the i-th search direction
    let mut directions = create_identity_matrix::<R, C>(client, n)?;

    for iter in 0..options.max_iter {
        let x_start = x.clone();
        let fx_start = fx;

        let mut max_decrease = 0.0;
        let mut max_decrease_idx = 0;

        // Line search along each direction
        for i in 0..n {
            // Extract i-th direction (row i of directions matrix)
            let direction = extract_row(client, &directions, i)?;

            // Line search along this direction
            let (x_new, fx_new, evals) = line_minimum(client, &f, &x, &direction, fx)?;
            nfev += evals;

            let decrease = fx - fx_new;
            if decrease > max_decrease {
                max_decrease = decrease;
                max_decrease_idx = i;
            }

            x = x_new;
            fx = fx_new;
        }

        // Check convergence
        if 2.0 * (fx_start - fx).abs()
            <= options.f_tol * (fx_start.abs() + fx.abs() + SINGULAR_THRESHOLD)
        {
            return Ok(TensorMinimizeResult {
                x,
                fun: fx,
                iterations: iter + 1,
                nfev,
                converged: true,
            });
        }

        // Go as far again the way this round went. If that is still downhill, and
        // the round was not the work of a single direction, replace that direction.
        let moved = |e| OptimizeError::NumericalError {
            message: format!("powell: new direction - {e}"),
        };
        let new_direction = client.sub(&x, &x_start).map_err(moved)?;
        let beyond = client.add(&x, &new_direction).map_err(moved)?;
        let f_beyond = f(&beyond).map_err(moved)?;
        nfev += 1;
        let gained = fx_start - fx - max_decrease;
        let curve = 2.0 * (fx_start - 2.0 * fx + f_beyond) * gained * gained;
        if f_beyond < fx_start && curve < max_decrease * (fx_start - f_beyond).powi(2) {
            let (x_new, fx_new, evals) = line_minimum(client, &f, &x, &new_direction, fx)?;
            nfev += evals;
            x = x_new;
            fx = fx_new;
            directions =
                update_direction_set(client, &directions, max_decrease_idx, &new_direction, n)?;
        }
    }

    Ok(TensorMinimizeResult {
        x,
        fun: fx,
        iterations: options.max_iter,
        nfev,
        converged: false,
    })
}

/// Create an n x n identity matrix using tensor ops.
fn create_identity_matrix<R, C>(client: &C, n: usize) -> OptimizeResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    client
        .eye(n, None, DType::F64)
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("powell: create identity - {}", e),
        })
}

/// Extract row i from a 2D tensor as a 1D tensor using narrow().
fn extract_row<R, C>(_client: &C, matrix: &Tensor<R>, row: usize) -> OptimizeResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let n = matrix.shape()[1];
    // Use narrow instead of index_select to avoid from_slice
    matrix
        .narrow(0, row, 1)
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("powell: narrow row - {}", e),
        })?
        .contiguous()
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("powell: contiguous row - {}", e),
        })?
        .reshape(&[n])
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("powell: reshape row - {}", e),
        })
}

/// Update direction set by removing direction at idx and adding new_direction at the end.
///
/// Uses tensor ops (narrow, cat) to stay on device.
fn update_direction_set<R, C>(
    client: &C,
    directions: &Tensor<R>,
    remove_idx: usize,
    new_direction: &Tensor<R>,
    n: usize,
) -> OptimizeResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    // Reshape new_direction to [1, n] for concatenation
    let new_dir_row = new_direction
        .contiguous()
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("powell: contiguous new dir - {}", e),
        })?
        .unsqueeze(0)
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("powell: unsqueeze new dir - {}", e),
        })?;

    // Collect rows to keep (all except remove_idx)
    let mut rows_to_cat: Vec<Tensor<R>> = Vec::with_capacity(n);

    for i in 0..n {
        if i == remove_idx {
            continue;
        }
        let row = directions
            .narrow(0, i, 1)
            .map_err(|e| OptimizeError::NumericalError {
                message: format!("powell: narrow row {} - {}", i, e),
            })?
            .contiguous()
            .map_err(|e| OptimizeError::NumericalError {
                message: format!("powell: contiguous row {} - {}", i, e),
            })?;
        rows_to_cat.push(row);
    }

    // Add new direction as last row
    rows_to_cat.push(new_dir_row);

    // Concatenate all rows
    let refs: Vec<&Tensor<R>> = rows_to_cat.iter().collect();
    client
        .cat(&refs, 0)
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("powell: concat directions - {}", e),
        })
}
