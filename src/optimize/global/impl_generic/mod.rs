//! Generic implementations of global optimization algorithms.
//!
//! All algorithms use tensor operations and are generic over `R: Runtime<DType = DType>`.
use crate::DType;
use crate::common::host_vec;

mod annealing;
pub mod basinhopping;
pub mod differential_evolution;
pub mod dual_annealing;
pub mod shgo;
pub mod simulated_annealing;

pub use basinhopping::basinhopping_impl;
pub use differential_evolution::differential_evolution_impl;
pub use dual_annealing::dual_annealing_impl;
pub use shgo::shgo_impl;
pub use simulated_annealing::simulated_annealing_impl;

use std::cell::Cell;

use numr::error::Result;
use numr::ops::{CompareOps, RandomOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::error::{OptimizeError, OptimizeResult};

/// Uniform random tensors, the same ones again for the same seed.
pub(crate) struct Draws<'a, C> {
    client: &'a C,
    next: Option<Cell<u64>>,
}

impl<'a, C> Draws<'a, C> {
    pub(crate) fn new(client: &'a C, seed: Option<u64>) -> Self {
        Self {
            client,
            next: seed.map(Cell::new),
        }
    }

    pub(crate) fn rand<R>(&self, shape: &[usize], dtype: DType) -> Result<Tensor<R>>
    where
        R: Runtime<DType = DType>,
        C: RandomOps<R>,
    {
        let Some(next) = &self.next else {
            return self.client.rand(shape, dtype);
        };
        // SplitMix64, so that each draw starts from an unrelated seed.
        next.set(next.get().wrapping_add(0x9E37_79B9_7F4A_7C15));
        let mut z = next.get();
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.client.rand_seeded(shape, dtype, z ^ (z >> 31))
    }
}

/// Validate that lower < upper for all dimensions using tensor ops.
pub(crate) fn validate_bounds<R, C>(
    client: &C,
    lower: &Tensor<R>,
    upper: &Tensor<R>,
) -> OptimizeResult<()>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + CompareOps<R> + RuntimeClient<R>,
{
    let violations = client
        .ge(lower, upper)
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("bounds check - {}", e),
        })?;

    let violation_sum =
        client
            .sum(&violations, &[0], false)
            .map_err(|e| OptimizeError::NumericalError {
                message: format!("sum violations - {}", e),
            })?;

    let sum_val: Vec<f64> = host_vec(&violation_sum)?;
    if sum_val[0] > 0.0 {
        return Err(OptimizeError::InvalidInput {
            context: "lower bounds must be less than upper bounds".to_string(),
        });
    }

    Ok(())
}

/// Clamp tensor to bounds: max(lower, min(upper, x))
pub(crate) fn clamp_to_bounds<R, C>(
    client: &C,
    x: &Tensor<R>,
    lower: &Tensor<R>,
    upper: &Tensor<R>,
) -> OptimizeResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R>,
{
    let clamped_upper = client
        .minimum(x, upper)
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("clamp: min with upper - {}", e),
        })?;
    client
        .maximum(&clamped_upper, lower)
        .map_err(|e| OptimizeError::NumericalError {
            message: format!("clamp: max with lower - {}", e),
        })
}
