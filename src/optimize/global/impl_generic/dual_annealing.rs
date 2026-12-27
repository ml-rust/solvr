//! Tensor-based dual annealing implementation.

use numr::dtype::DType;
use numr::error::Result;
use numr::ops::{CompareOps, RandomOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::error::OptimizeResult;
use crate::optimize::global::GlobalOptions;

use super::annealing::anneal;

/// Tensor-based result from dual annealing.
#[derive(Debug, Clone)]
pub struct DualAnnealingTensorResult<R: Runtime<DType = DType>> {
    pub x: Tensor<R>,
    pub fun: f64,
    pub iterations: usize,
    pub nfev: usize,
    pub converged: bool,
}

/// Generalised simulated annealing with local searches from what it finds.
///
/// Ends as converged when many temperature steps in a row found nothing better.
pub fn dual_annealing_impl<R, C, F>(
    client: &C,
    f: F,
    lower_bounds: &Tensor<R>,
    upper_bounds: &Tensor<R>,
    options: &GlobalOptions,
) -> OptimizeResult<DualAnnealingTensorResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + CompareOps<R> + RandomOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    let s = anneal(
        "dual_annealing",
        client,
        f,
        lower_bounds,
        upper_bounds,
        options,
        true,
    )?;
    Ok(DualAnnealingTensorResult {
        x: s.x,
        fun: s.fun,
        iterations: s.iterations,
        nfev: s.nfev,
        converged: s.converged,
    })
}
