//! 3D heat equation solver: du/dt = alpha * nabla^2 u + source.
use crate::DType;

use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::sparse::SparseOps;
use numr::tensor::Tensor;

use crate::integrate::IntegrationAlgorithms;
use crate::pde::error::PdeResult;
use crate::pde::types::{BoundarySpec, FdmOptions, Grid3D, TimeDependentOptions, TimeResult};

use super::time::Evolution;

/// Solve the 3D heat equation using method of lines and RK45.
#[allow(clippy::too_many_arguments)]
pub fn heat_3d_impl<R, C>(
    client: &C,
    u0: &Tensor<R>,
    alpha: f64,
    source: Option<&Tensor<R>>,
    grid: &Grid3D,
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
        dims: &[grid.nx, grid.ny, grid.nz],
        steps: &[grid.dx, grid.dy, grid.dz],
        u0,
        v0: None,
        factor: alpha,
        source,
        boundary,
        time: time_opts,
        tolerances: [1e-6, 1e-9],
    }
    .solve(client)
}
