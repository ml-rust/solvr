//! 2D wave equation solver: d^2u/dt^2 = c^2 * nabla^2 u + source.
use crate::DType;

use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::sparse::SparseOps;
use numr::tensor::Tensor;

use crate::integrate::IntegrationAlgorithms;
use crate::pde::error::PdeResult;
use crate::pde::types::{BoundarySpec, FdmOptions, Grid2D, TimeDependentOptions, TimeResult};

use super::time::Evolution;

/// Solve the 2D wave equation as a first-order system of `u` and `du/dt` with RK45.
#[allow(clippy::too_many_arguments)]
pub fn wave_impl<R, C>(
    client: &C,
    u0: &Tensor<R>,
    v0: &Tensor<R>,
    c: f64,
    source: Option<&Tensor<R>>,
    grid: &Grid2D,
    boundary: &[BoundarySpec<R>],
    time_opts: &TimeDependentOptions,
    _options: &FdmOptions,
) -> PdeResult<TimeResult<R>>
where
    R: Runtime<DType = DType>,
    R::Client: SparseOps<R>,
    C: TensorOps<R> + ScalarOps<R> + IntegrationAlgorithms<R> + RuntimeClient<R>,
{
    Evolution {
        dims: &[grid.nx, grid.ny],
        steps: &[grid.dx, grid.dy],
        u0,
        v0: Some(v0),
        factor: c * c,
        source,
        boundary,
        time: time_opts,
        tolerances: [1e-8, 1e-10],
    }
    .solve(client)
}
