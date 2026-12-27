//! BDF-based DAE (Differential-Algebraic Equation) solver.
//!
//! Solves systems of the form F(t, y, y') = 0 using variable-order BDF methods.
//! Both dF/dy and dF/dy' come from forward-mode automatic differentiation, and
//! the initial values are refined to be consistent.
use crate::DType;

use numr::autograd::DualTensor;
use numr::error::Result;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::common::len_1d;
use crate::integrate::error::{IntegrateError, IntegrateResult};
use crate::integrate::ode::{DAEOptions, DAEResultTensor, DAEVariableType, ODEOptions};

use super::dae_ic::compute_consistent_ic;
use super::dae_jacobian::{dae_partials, eval_dae_primal};
use super::multistep::{Implicit, LinearSolver, NewtonLimits, Scale, integrate_bdf};
use super::stiff_client::StiffSolverClient;

struct Residual<'a, F>(&'a F);

impl<R, C, F> Implicit<R, C> for Residual<'_, F>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    F: Fn(&DualTensor<R>, &DualTensor<R>, &DualTensor<R>, &C) -> Result<DualTensor<R>>,
{
    fn residual(
        &self,
        client: &C,
        t: &Tensor<R>,
        y: &Tensor<R>,
        yp: &Tensor<R>,
    ) -> Result<Tensor<R>> {
        eval_dae_primal(client, self.0, t, y, yp)
    }

    fn partials(
        &self,
        client: &C,
        t: &Tensor<R>,
        y: &Tensor<R>,
        yp: &Tensor<R>,
    ) -> Result<(Tensor<R>, Tensor<R>)> {
        dae_partials(client, self.0, t, y, yp)
    }
}

/// DAE solver implementation using BDF methods.
///
/// Solves F(t, y, y') = 0 with automatic Jacobian computation, backwards in
/// time when `t_span` descends.
///
/// # Errors
///
/// An error for unusable inputs, when no consistent initial values are found,
/// when `f` fails, and when no step is short enough to meet the tolerances.
pub fn dae_impl<R, C, F>(
    client: &C,
    f: F,
    t_span: [f64; 2],
    y0: &Tensor<R>,
    yp0: &Tensor<R>,
    options: &ODEOptions,
    dae_options: &DAEOptions<R>,
) -> IntegrateResult<DAEResultTensor<R>>
where
    R: Runtime<DType = DType>,
    C: StiffSolverClient<R>,
    F: Fn(&DualTensor<R>, &DualTensor<R>, &DualTensor<R>, &C) -> Result<DualTensor<R>>,
{
    let n = len_1d(y0, "y0")?;
    if y0.shape() != yp0.shape() {
        return Err(IntegrateError::InvalidInput {
            context: format!(
                "y0 and yp0 must have same shape: {:?} vs {:?}",
                y0.shape(),
                yp0.shape()
            ),
        });
    }
    let types = dae_options.variable_types.as_ref();
    if let Some(types) = types.filter(|types| types.len() != n) {
        return Err(IntegrateError::InvalidInput {
            context: format!(
                "variable_types length {} doesn't match state dimension {n}",
                types.len(),
            ),
        });
    }

    let (y, yp, n_ic_iter) = compute_consistent_ic(client, &f, t_span[0], y0, yp0, dae_options)?;

    let mut scale = Scale::new(options);
    if let Some(types) = types.filter(|_| dae_options.exclude_algebraic_from_error) {
        let mask: Vec<f64> = types
            .iter()
            .map(|t| f64::from(*t == DAEVariableType::Differential))
            .collect();
        let count: f64 = mask.iter().sum();
        // Without differential variables, the constraints are all there is.
        if count > 0.0 {
            let mask = Tensor::<R>::from_slice(&mask, &[n], client.device())?;
            scale.mask = Some((mask, count));
        }
    }
    let limits = NewtonLimits::new(
        dae_options.newton_tol,
        dae_options.max_newton_iter,
        options.rtol,
    );
    let path = integrate_bdf(
        client,
        &Residual(&f),
        t_span,
        &y,
        &yp,
        options,
        &scale,
        &limits,
        dae_options.max_order,
        LinearSolver::new(Some(&dae_options.sparse_jacobian), n, "DAE"),
        "DAE",
    )?;

    let rates = path.yp.iter().collect::<Vec<_>>();
    Ok(DAEResultTensor {
        t: Tensor::from_slice(&path.t, &[path.t.len()], client.device())?,
        y: client.stack(&path.y.iter().collect::<Vec<_>>(), 0)?,
        yp: match dae_options.return_yp {
            true => Some(client.stack(&rates, 0)?),
            false => None,
        },
        success: path.failure.is_none(),
        message: path.failure,
        nfev: path.counts.evaluations + 1,
        njac: path.counts.jacobians,
        n_ic_iter,
        naccept: path.counts.accepted,
        nreject: path.counts.rejected,
    })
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
    fn test_dae_simple_ode() {
        let (device, client) = setup();

        // dy/dt = -y as DAE: F(t, y, y') = y' + y = 0
        // y(0) = 1, exact: y(t) = exp(-t)
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], &device).unwrap();
        let yp0 = Tensor::<CpuRuntime>::from_slice(&[-1.0], &[1], &device).unwrap();

        let f = |_t: &DualTensor<CpuRuntime>,
                 y: &DualTensor<CpuRuntime>,
                 yp: &DualTensor<CpuRuntime>,
                 c: &CpuClient| {
            // F = y' + y (note: this gives ∂F/∂y=1, ∂F/∂y'=1)
            use numr::autograd::dual_ops::dual_add;
            dual_add(yp, y, c)
        };

        let mut ode_opts = ODEOptions::with_tolerances(1e-2, 1e-4);
        ode_opts.h0 = Some(0.1);
        ode_opts.min_step = Some(1e-10);
        let dae_opts = DAEOptions::<CpuRuntime>::default().with_newton_params(1e-4, 50);

        let result = dae_impl(&client, f, [0.0, 2.0], &y0, &yp0, &ode_opts, &dae_opts).unwrap();

        assert!(result.success, "DAE solve failed: {:?}", result.message);

        let y_final = result.y_final_vec();
        let exact = (-2.0_f64).exp();
        assert!(
            (y_final[0] - exact).abs() < 0.1,
            "y_final = {}, exact = {}",
            y_final[0],
            exact
        );
    }

    #[test]
    fn test_dae_stiff_decay() {
        let (device, client) = setup();

        // Stiff: dy/dt = -1000*y as DAE
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], &device).unwrap();
        let yp0 = Tensor::<CpuRuntime>::from_slice(&[-1000.0], &[1], &device).unwrap();

        let f = |_t: &DualTensor<CpuRuntime>,
                 y: &DualTensor<CpuRuntime>,
                 yp: &DualTensor<CpuRuntime>,
                 c: &CpuClient| {
            // F = y' + 1000*y
            let neg_1000_y = dual_mul_scalar(y, -1000.0, c)?;
            dual_sub(yp, &neg_1000_y, c)
        };

        let ode_opts = ODEOptions::with_tolerances(1e-4, 1e-6);
        let dae_opts = DAEOptions::<CpuRuntime>::default();

        let result = dae_impl(&client, f, [0.0, 0.05], &y0, &yp0, &ode_opts, &dae_opts).unwrap();

        assert!(result.success, "Stiff DAE failed: {:?}", result.message);

        let y_final = result.y_final_vec();
        // After t=0.05, exp(-1000*0.05) ≈ 1.93e-22
        // Due to tolerances, we just check it's very small
        assert!(
            y_final[0].abs() < 1e-6,
            "y_final = {}, should be ~0",
            y_final[0]
        );
    }

    #[test]
    fn test_dae_with_return_yp() {
        let (device, client) = setup();

        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], &device).unwrap();
        let yp0 = Tensor::<CpuRuntime>::from_slice(&[-1.0], &[1], &device).unwrap();

        let f = |_t: &DualTensor<CpuRuntime>,
                 y: &DualTensor<CpuRuntime>,
                 yp: &DualTensor<CpuRuntime>,
                 c: &CpuClient| { dual_sub(yp, &dual_mul_scalar(y, -1.0, c)?, c) };

        let ode_opts = ODEOptions::with_tolerances(1e-4, 1e-6);
        let dae_opts = DAEOptions::<CpuRuntime>::default().with_return_yp(true);

        let result = dae_impl(&client, f, [0.0, 1.0], &y0, &yp0, &ode_opts, &dae_opts).unwrap();

        assert!(result.yp.is_some(), "yp should be returned");
        let yp_final = result.yp_final_vec().unwrap();

        // At t=1, y ≈ e^-1 ≈ 0.368, so y' ≈ -y ≈ -0.368
        let y_final = result.y_final_vec();
        assert!(
            (yp_final[0] + y_final[0]).abs() < 0.1,
            "y' should equal -y: y'={}, y={}",
            yp_final[0],
            y_final[0]
        );
    }
}
