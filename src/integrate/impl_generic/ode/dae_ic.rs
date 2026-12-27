//! Consistent initial condition computation for DAE solvers.
//!
//! For a DAE F(t, y, y') = 0, user-provided (y0, yp0) may not satisfy
//! F(t0, y0, yp0) = 0. Newton's method then changes the values that the
//! equations determine: `y'` of the differential variables and `y` of the
//! algebraic ones. The `y` of differential variables stays as given.

use numr::autograd::DualTensor;
use numr::dtype::DType;
use numr::error::Result;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

use crate::common::host_f64;
use crate::integrate::error::{IntegrateError, IntegrateResult};
use crate::integrate::ode::{DAEOptions, DAEVariableType};

use super::dae_jacobian::{dae_partials, eval_dae_primal};
use super::jacobian::compute_norm_scalar;
use super::stiff_client::StiffSolverClient;

/// Refine initial conditions to satisfy F(t0, y0, yp0) = 0.
///
/// Without variable types in the options, the variables whose `y'` does not
/// enter the equations at the start count as algebraic.
///
/// Returns the refined `y0` and `yp0`, and the number of iterations.
///
/// # Errors
///
/// An error when `f` fails or the iteration does not converge.
pub fn compute_consistent_ic<R, C, F>(
    client: &C,
    f: &F,
    t0: f64,
    y0: &Tensor<R>,
    yp0: &Tensor<R>,
    dae_options: &DAEOptions<R>,
) -> IntegrateResult<(Tensor<R>, Tensor<R>, usize)>
where
    R: Runtime<DType = DType>,
    C: StiffSolverClient<R>,
    F: Fn(&DualTensor<R>, &DualTensor<R>, &DualTensor<R>, &C) -> Result<DualTensor<R>>,
{
    let n = y0.numel();
    let t = Tensor::<R>::from_slice(&[t0], &[1], client.device())?;
    let (mut y, mut yp) = (y0.clone(), yp0.clone());
    // 1 for the variables whose y' is unknown, 0 for those whose y is.
    let mut moving: Option<Tensor<R>> = None;
    for iteration in 0.. {
        let residual = eval_dae_primal(client, f, &t, &y, &yp)?;
        let size = compute_norm_scalar(client, &residual, 2.0)?;
        if size < dae_options.ic_tol {
            return Ok((y, yp, iteration));
        }
        let failed = IntegrateError::InconsistentInitialConditions {
            residual_norm: size,
            tolerance: dae_options.ic_tol,
            iterations: iteration,
        };
        if iteration >= dae_options.max_ic_iter || !size.is_finite() {
            return Err(failed);
        }

        let (dy, dyp) = dae_partials(client, f, &t, &y, &yp)?;
        let moving = match &moving {
            Some(m) => m,
            None => {
                let mask: Vec<f64> = match &dae_options.variable_types {
                    Some(types) => types
                        .iter()
                        .map(|t| f64::from(*t == DAEVariableType::Differential))
                        .collect(),
                    None => host_f64(&client.sum(&client.abs(&dyp)?, &[0], false)?)?
                        .iter()
                        .map(|&weight| f64::from(weight != 0.0))
                        .collect(),
                };
                moving.insert(Tensor::from_slice(&mask, &[n], client.device())?)
            }
        };
        // Column j is dF/dy'_j or dF/dy_j, whichever is unknown.
        let still = client.add_scalar(&client.neg(moving)?, 1.0)?;
        let matrix = client.add(&client.mul(&dyp, moving)?, &client.mul(&dy, &still)?)?;
        let rhs = client.neg(&residual)?.reshape(&[n, 1])?;
        let Ok(change) = client.solve(&matrix, &rhs) else {
            return Err(failed);
        };
        let change = change.reshape(&[n])?;
        y = client.add(&y, &client.mul(&change, &still)?)?;
        yp = client.add(&yp, &client.mul(&change, moving)?)?;
    }
    unreachable!("the iterations are limited")
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::autograd::dual_ops::{dual_mul_scalar, dual_sub};
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    fn setup() -> (CpuDevice, CpuClient) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (device, client)
    }

    #[test]
    fn test_consistent_ic_already_consistent() {
        let (device, client) = setup();

        // F = y' - 2*y = 0, with y=1, y'=2 (consistent)
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], &device).unwrap();
        let yp0 = Tensor::<CpuRuntime>::from_slice(&[2.0], &[1], &device).unwrap();

        let f = |_t: &DualTensor<CpuRuntime>,
                 y: &DualTensor<CpuRuntime>,
                 yp: &DualTensor<CpuRuntime>,
                 c: &CpuClient| {
            let two_y = dual_mul_scalar(y, 2.0, c)?;
            dual_sub(yp, &two_y, c)
        };

        let dae_opts = DAEOptions::<CpuRuntime>::default();
        let (y_refined, yp_refined, n_iter) =
            compute_consistent_ic(&client, &f, 0.0, &y0, &yp0, &dae_opts).unwrap();

        assert_eq!(n_iter, 0); // Already consistent
        assert!((y_refined.to_vec::<f64>()[0] - 1.0).abs() < 1e-10);
        assert!((yp_refined.to_vec::<f64>()[0] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_consistent_ic_needs_refinement() {
        let (device, client) = setup();

        // F = y' - y = 0, with y=1, y'=0 (inconsistent, should become y'=1)
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], &device).unwrap();
        let yp0 = Tensor::<CpuRuntime>::from_slice(&[0.0], &[1], &device).unwrap();

        let f = |_t: &DualTensor<CpuRuntime>,
                 y: &DualTensor<CpuRuntime>,
                 yp: &DualTensor<CpuRuntime>,
                 c: &CpuClient| { dual_sub(yp, y, c) };

        let dae_opts = DAEOptions::<CpuRuntime>::default();
        let (y_refined, yp_refined, n_iter) =
            compute_consistent_ic(&client, &f, 0.0, &y0, &yp0, &dae_opts).unwrap();

        assert!(n_iter > 0);
        // y should remain 1.0 (we fix y, solve for yp)
        assert!((y_refined.to_vec::<f64>()[0] - 1.0).abs() < 1e-10);
        // yp should be refined to 1.0
        assert!((yp_refined.to_vec::<f64>()[0] - 1.0).abs() < 1e-8);
    }

    #[test]
    fn test_consistent_ic_with_variable_types() {
        let (device, client) = setup();

        // Simple DAE with variable types: F = y' - y = 0
        // With y[0] as differential, we test that variable types are respected.
        // IC: y=1, y'=0 (inconsistent), should converge to y'=1.

        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], &device).unwrap();
        let yp0 = Tensor::<CpuRuntime>::from_slice(&[0.0], &[1], &device).unwrap();

        let f = |_t: &DualTensor<CpuRuntime>,
                 y: &DualTensor<CpuRuntime>,
                 yp: &DualTensor<CpuRuntime>,
                 c: &CpuClient| { dual_sub(yp, y, c) };

        let dae_opts = DAEOptions::<CpuRuntime>::default()
            .with_variable_types(vec![DAEVariableType::Differential]);

        let result = compute_consistent_ic(&client, &f, 0.0, &y0, &yp0, &dae_opts);

        match result {
            Ok((y_refined, yp_refined, n_iter)) => {
                // y should remain 1.0 (fixed), yp should be refined to 1.0
                assert!(n_iter > 0);
                assert!((y_refined.to_vec::<f64>()[0] - 1.0).abs() < 1e-10);
                assert!((yp_refined.to_vec::<f64>()[0] - 1.0).abs() < 1e-8);
            }
            Err(e) => panic!("Unexpected error: {}", e),
        }
    }
}
