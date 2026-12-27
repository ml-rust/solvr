//! Backward Differentiation Formula (BDF) solver for stiff ODEs.
//!
//! Variable-order BDF methods (orders 1-5) with Newton iteration for the
//! implicit equations. Jacobians come from forward-mode automatic
//! differentiation of the user's `DualTensor` function.

use numr::autograd::DualTensor;
use numr::dtype::DType;
use numr::error::Result;
use numr::ops::{ScalarOps, TensorOps, UtilityOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::common::len_1d;
use crate::integrate::error::IntegrateResult;
use crate::integrate::impl_generic::ode::{ODEResultParams, ODEResultTensor, build_ode_result};
use crate::integrate::ode::{BDFOptions, ODEMethod, ODEOptions};

use super::jacobian::{compute_jacobian_autograd, eval_primal};
use super::multistep::{Implicit, LinearSolver, NewtonLimits, Path, Scale, integrate_bdf};
use super::stiff_client::StiffSolverClient;

/// `y' = f(t, y)` as `y' - f(t, y) = 0`.
pub(super) struct Explicit<'a, F>(pub &'a F);

impl<R, C, F> Implicit<R, C> for Explicit<'_, F>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + UtilityOps<R> + RuntimeClient<R>,
    F: Fn(&DualTensor<R>, &DualTensor<R>, &C) -> Result<DualTensor<R>>,
{
    fn residual(
        &self,
        client: &C,
        t: &Tensor<R>,
        y: &Tensor<R>,
        yp: &Tensor<R>,
    ) -> Result<Tensor<R>> {
        client.sub(yp, &eval_primal(client, self.0, t, y)?)
    }

    fn partials(
        &self,
        client: &C,
        t: &Tensor<R>,
        y: &Tensor<R>,
        _yp: &Tensor<R>,
    ) -> Result<(Tensor<R>, Tensor<R>)> {
        let slope = compute_jacobian_autograd(client, self.0, t, y)?;
        Ok((client.neg(&slope)?, client.eye(y.numel(), None, y.dtype())?))
    }
}

/// The result of an ODE solver that followed `path`.
pub(super) fn ode_result<R, C>(
    client: &C,
    path: Path<R>,
    method: ODEMethod,
) -> IntegrateResult<ODEResultTensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    build_ode_result(
        client,
        ODEResultParams {
            t_values: &path.t,
            y_values: &path.y,
            success: path.failure.is_none(),
            message: path.failure,
            nfev: path.counts.evaluations,
            naccept: path.counts.accepted,
            nreject: path.counts.rejected,
        },
        method,
    )
}

/// BDF solver implementation with automatic Jacobian computation.
///
/// Integrates backwards in time when `t_span` descends.
///
/// # Function Signature
///
/// The ODE function `f(t, y, client)` must use `DualTensor` and `dual_*` operations
/// from `numr::autograd::dual_ops`. This enables automatic Jacobian computation
/// without finite differences.
///
/// # Errors
///
/// An error for unusable inputs, when `f` fails, and when no step is short
/// enough to meet the tolerances.
pub fn bdf_impl<R, C, F>(
    client: &C,
    f: F,
    t_span: [f64; 2],
    y0: &Tensor<R>,
    options: &ODEOptions,
    bdf_options: &BDFOptions<R>,
) -> IntegrateResult<ODEResultTensor<R>>
where
    R: Runtime<DType = DType>,
    C: StiffSolverClient<R>,
    F: Fn(&DualTensor<R>, &DualTensor<R>, &C) -> Result<DualTensor<R>>,
{
    let n = len_1d(y0, "y0")?;
    let t0 = Tensor::<R>::from_slice(&[t_span[0]], &[1], client.device())?;
    let f0 = eval_primal(client, &f, &t0, y0)?;
    let limits = NewtonLimits::new(
        bdf_options.newton_tol,
        bdf_options.max_newton_iter,
        options.rtol,
    );
    let mut path = integrate_bdf(
        client,
        &Explicit(&f),
        t_span,
        y0,
        &f0,
        options,
        &Scale::new(options),
        &limits,
        bdf_options.max_order,
        LinearSolver::new(Some(&bdf_options.sparse_jacobian), n, "BDF"),
        "BDF",
    )?;
    path.counts.evaluations += 1;
    ode_result(client, path, ODEMethod::BDF)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::autograd::dual_ops::dual_mul_scalar;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    fn setup() -> (CpuDevice, CpuClient) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (device, client)
    }

    #[test]
    fn test_bdf_exponential_decay() {
        let (_device, client) = setup();

        // dy/dt = -y, y(0) = 1, solution: y(t) = exp(-t)
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], client.device()).unwrap();

        let result = bdf_impl(
            &client,
            |_t, y, c| dual_mul_scalar(y, -1.0, c),
            [0.0, 5.0],
            &y0,
            &ODEOptions::with_tolerances(1e-4, 1e-6),
            &BDFOptions::<CpuRuntime>::default(),
        )
        .unwrap();

        assert!(result.success, "BDF should succeed: {:?}", result.message);

        let y_final = result.y_final_vec();
        let exact = (-5.0_f64).exp();

        assert!(
            (y_final[0] - exact).abs() < 1e-3,
            "y_final = {}, exact = {}",
            y_final[0],
            exact
        );
    }

    #[test]
    fn test_bdf_stiff_decay() {
        let (_device, client) = setup();

        // Stiff system: dy/dt = -1000*y
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], client.device()).unwrap();

        let result = bdf_impl(
            &client,
            |_t, y, c| dual_mul_scalar(y, -1000.0, c),
            [0.0, 0.1],
            &y0,
            &ODEOptions::with_tolerances(1e-4, 1e-6),
            &BDFOptions::<CpuRuntime>::default(),
        )
        .unwrap();

        assert!(
            result.success,
            "BDF should handle stiff system: {:?}",
            result.message
        );

        let y_final = result.y_final_vec();
        assert!(
            y_final[0].abs() < 1e-6,
            "y_final = {}, should be close to 0",
            y_final[0]
        );
    }

    #[test]
    fn test_bdf_system() {
        let (_device, client) = setup();

        // System: dy1/dt = -y1, dy2/dt = y1 - y2
        // Using dual operations for coupled system
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0, 0.0], &[2], client.device()).unwrap();

        let mut opts = ODEOptions::with_tolerances(1e-4, 1e-6);
        opts.max_steps = 50000;

        let result = bdf_impl(
            &client,
            |_t, y, c| {
                // For coupled systems, extract primal for indexing, then build dual result
                let y_data: Vec<f64> = y.primal().to_vec();
                let dy = [-y_data[0], y_data[0] - y_data[1]];
                // Create output DualTensor - tangent will be computed by autograd
                let dy_tensor = Tensor::<CpuRuntime>::from_slice(&dy, &[2], c.device())?;
                Ok(DualTensor::new(dy_tensor, None))
            },
            [0.0, 2.0],
            &y0,
            &opts,
            &BDFOptions::<CpuRuntime>::default(),
        )
        .unwrap();

        assert!(result.success, "BDF system failed: {:?}", result.message);

        let y_final = result.y_final_vec();
        let t_final: f64 = 2.0;
        let y1_exact = (-t_final).exp();
        let y2_exact = t_final * (-t_final).exp();

        assert!(
            (y_final[0] - y1_exact).abs() < 5e-3,
            "y1_final = {}, exact = {}",
            y_final[0],
            y1_exact
        );
        assert!(
            (y_final[1] - y2_exact).abs() < 5e-3,
            "y2_final = {}, exact = {}",
            y_final[1],
            y2_exact
        );
    }
}
