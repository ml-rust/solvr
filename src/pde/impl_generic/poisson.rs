//! Poisson equation solver: -nabla^2 u = f on 2D grid.
use crate::DType;

use numr::algorithm::iterative::IterativeSolvers;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::pde::error::PdeResult;
use crate::pde::types::{BoundarySpec, FdmOptions, FdmResult, Grid2D};

use super::boundary::read_boundary;
use super::solve_sparse::solve_sparse_system;
use super::stencil::Stencil;
use super::time::{check_axes, grid_values};

/// Solve the Poisson equation -nabla^2 u = f on a 2D grid.
///
/// Each side may be Dirichlet, Neumann (outward `du/dn`) or, together with its
/// opposite, periodic. The system is symmetric positive definite for every mix
/// of them, so the default CG solver always applies.
///
/// Without a Dirichlet side the solution is only defined up to a constant, and
/// exists only when the source and the fluxes balance. The solver then removes
/// the mean imbalance and returns the solution with `u[0,0] = 0`.
pub fn poisson_impl<R, C>(
    client: &C,
    f: &Tensor<R>,
    grid: &Grid2D,
    boundary: &[BoundarySpec<R>],
    options: &FdmOptions,
) -> PdeResult<FdmResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + IterativeSolvers<R> + RuntimeClient<R>,
{
    let dims = [grid.nx, grid.ny];
    let steps = [grid.dx, grid.dy];
    check_axes(&dims, &steps)?;
    let f = grid_values(f, &dims, "f")?;
    let stencil = Stencil::new(&dims, &steps, &read_boundary(boundary, &dims)?);
    let (a, rhs) = stencil.steady::<R>(&f, client.device())?;
    let result = solve_sparse_system(client, &a, &rhs, options, "Poisson solver")?;
    Ok(FdmResult {
        solution: result.solution.reshape(&dims)?,
        iterations: result.iterations,
        residual_norm: result.residual_norm,
    })
}
