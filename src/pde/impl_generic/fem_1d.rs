//! 1D finite element method: -u'' = f(x) on `[a,b]` with Dirichlet BCs.
//!
//! Uses linear hat basis functions on an arbitrary node set.
//! Assembles tridiagonal stiffness matrix, solves it by elimination.
use crate::DType;

use numr::ops::{LinalgOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::pde::error::{PdeError, PdeResult};
use crate::pde::types::{BoundarySpec, FdmOptions, FemResult};

use super::boundary::extract_dirichlet_1d_bcs;
use super::time::grid_values;

/// Solve 1D BVP: -u'' = f(x) using linear FEM.
///
/// The node set x_nodes defines the element boundaries.
/// f_rhs contains f(x) evaluated at each node.
pub fn fem_1d_impl<R, C>(
    client: &C,
    f_rhs: &Tensor<R>,
    x_nodes: &Tensor<R>,
    boundary: &[BoundarySpec<R>],
    _options: &FdmOptions,
) -> PdeResult<FemResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinalgOps<R> + RuntimeClient<R>,
{
    let n = x_nodes.shape()[0];
    let device = client.device();

    if n < 3 {
        return Err(PdeError::InvalidGrid {
            context: format!("Need at least 3 nodes for 1D FEM, got {}", n),
        });
    }

    let x_data = grid_values(x_nodes, &[n], "x_nodes")?;
    let f_data = grid_values(f_rhs, &[n], "f_rhs")?;

    // Extract boundary values
    let (bc_left, bc_right) = extract_dirichlet_1d_bcs(boundary, "1D FEM")?;

    // Assemble tridiagonal stiffness matrix K and load vector F
    // For linear elements on [x_i, x_{i+1}] with length h_i:
    //   K_local = (1/h_i) * [[1, -1], [-1, 1]]
    //   F_local = (h_i/2) * [f_i, f_{i+1}]  (lumped load)
    let mut widths = Vec::with_capacity(n - 1);
    for (e, pair) in x_data.windows(2).enumerate() {
        let h = pair[1] - pair[0];
        if !(h > 0.0 && h.is_finite()) {
            return Err(PdeError::InvalidGrid {
                context: format!("Non-positive element length at element {}", e),
            });
        }
        widths.push(h);
    }

    // Gaussian elimination on the three diagonals, stable without pivoting
    // because the matrix is positive definite.
    let mut pivots = vec![1.0; n];
    let mut full_solution = vec![bc_left; n];
    for i in 1..n - 1 {
        let (before, after) = (1.0 / widths[i - 1], 1.0 / widths[i]);
        let load = (widths[i - 1] + widths[i]) / 2.0 * f_data[i];
        // Row 0 holds the boundary value, with nothing to the right of it.
        let factor = before / pivots[i - 1];
        let coupling = if i > 1 { before * factor } else { 0.0 };
        pivots[i] = before + after - coupling;
        full_solution[i] = load + factor * full_solution[i - 1];
    }
    full_solution[n - 1] = bc_right;
    for i in (1..n - 1).rev() {
        full_solution[i] = (full_solution[i] + full_solution[i + 1] / widths[i]) / pivots[i];
    }

    let solution = Tensor::<R>::from_slice(&full_solution, &[n], device)?;

    Ok(FemResult {
        solution,
        nodes: x_nodes.clone(),
        iterations: 1, // Direct solve
        residual_norm: 0.0,
    })
}
