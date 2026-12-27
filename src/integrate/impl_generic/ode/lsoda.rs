//! LSODA - Automatic stiff/non-stiff method switching.
//!
//! Switches between Adams (non-stiff) and BDF (stiff) formulas based on
//! detected stiffness. Jacobians of the stiff mode come from forward-mode
//! automatic differentiation of the user's `DualTensor` function.

use numr::autograd::DualTensor;
use numr::dtype::DType;
use numr::error::Result;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

use crate::common::len_1d;
use crate::integrate::error::IntegrateResult;
use crate::integrate::impl_generic::ode::ODEResultTensor;
use crate::integrate::ode::{LSODAOptions, ODEMethod, ODEOptions};

use super::bdf::{Explicit, ode_result};
use super::jacobian::eval_primal;
use super::multistep::{Adams, Bdf, Clock, LinearSolver, NewtonLimits, Path, Scale, first_step};
use super::stiff_client::StiffSolverClient;

/// `|h df/dy|` below which the Adams formulas are stable at any order.
const CALM: f64 = 0.15;

enum Mode<R: Runtime<DType = DType>> {
    Adams(Adams<R>),
    Bdf(Box<Bdf<R>>),
}

/// LSODA implementation with automatic method switching and autograd-based Jacobians.
///
/// Integrates backwards in time when `t_span` descends.
///
/// # Errors
///
/// An error for unusable inputs, when `f` fails, and when no step is short
/// enough to meet the tolerances.
pub fn lsoda_impl<R, C, F>(
    client: &C,
    f: F,
    t_span: [f64; 2],
    y0: &Tensor<R>,
    options: &ODEOptions,
    lsoda_options: &LSODAOptions,
) -> IntegrateResult<ODEResultTensor<R>>
where
    R: Runtime<DType = DType>,
    C: StiffSolverClient<R>,
    F: Fn(&DualTensor<R>, &DualTensor<R>, &C) -> Result<DualTensor<R>>,
{
    let n = len_1d(y0, "y0")?;
    let mut clock = Clock::new(t_span, options, "LSODA")?;
    let rate = |t: &Tensor<R>, y: &Tensor<R>| eval_primal(client, &f, t, y);
    let t0 = Tensor::<R>::from_slice(&[clock.t], &[1], client.device())?;
    let f0 = rate(&t0, y0)?;
    let scale = Scale::new(options);
    let limits = NewtonLimits::new(1e-3, 10, options.rtol);
    let mut solver = LinearSolver::new(None, n, "LSODA");
    clock.start(first_step(client, &scale, y0, &f0, t_span, options)?);

    let mut path = Path::new(clock.t, y0, &f0);
    path.counts.evaluations = 1;
    let mut mode = Mode::Adams(Adams::new(client, &f0, lsoda_options.max_adams_order)?);
    // Steps in a row that speak for the other method.
    let mut votes = 0;
    while !clock.done() && !path.exhausted(options, clock.t) {
        let next = match &mut mode {
            Mode::Adams(adams) => {
                let y = path.y.last().expect("the first state");
                let counts = &mut path.counts;
                let Some(step) = adams.step(client, &rate, y, &mut clock, &scale, counts)? else {
                    continue;
                };
                votes = if step.stiff { votes + 1 } else { 0 };
                let next = if votes >= lsoda_options.stiff_threshold.max(1) {
                    let order = lsoda_options.max_bdf_order;
                    let bdf = Bdf::new(client, &step.y, &step.f, clock.h, order)?;
                    Some(Mode::Bdf(Box::new(bdf)))
                } else {
                    None
                };
                path.push(clock.t, step.y, step.f);
                next
            }
            Mode::Bdf(bdf) => {
                let problem = Explicit(&f);
                let Some((y, yp)) = bdf.step(
                    client,
                    &problem,
                    &mut clock,
                    &scale,
                    &limits,
                    &mut solver,
                    &mut path.counts,
                )?
                else {
                    votes = 0;
                    continue;
                };
                let slope = match bdf.slope() {
                    Some(m) => {
                        let rows = client.sum(&client.abs(m)?, &[1], false)?;
                        client.max(&rows, &[0], false)?.item()?
                    }
                    None => f64::INFINITY,
                };
                let calm = clock.h.abs() * slope < CALM;
                votes = if calm { votes + 1 } else { 0 };
                let next = if votes >= lsoda_options.nonstiff_threshold.max(1) {
                    let order = lsoda_options.max_adams_order;
                    Some(Mode::Adams(Adams::new(client, &yp, order)?))
                } else {
                    None
                };
                path.push(clock.t, y, yp);
                next
            }
        };
        if let Some(next) = next {
            mode = next;
            votes = 0;
        }
    }
    ode_result(client, path, ODEMethod::LSODA)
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
    fn test_lsoda_nonstiff() {
        let (device, client) = setup();

        // Non-stiff: dy/dt = -y using dual operations
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], &device).unwrap();

        let result = lsoda_impl(
            &client,
            |_t, y, c| dual_mul_scalar(y, -1.0, c),
            [0.0, 5.0],
            &y0,
            &ODEOptions::with_tolerances(1e-4, 1e-6),
            &LSODAOptions::default(),
        )
        .unwrap();

        assert!(result.success);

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
    fn test_lsoda_stiff() {
        let (device, client) = setup();

        // Stiff: dy/dt = -1000*y using dual operations
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], &device).unwrap();

        let result = lsoda_impl(
            &client,
            |_t, y, c| dual_mul_scalar(y, -1000.0, c),
            [0.0, 0.1],
            &y0,
            &ODEOptions::with_tolerances(1e-4, 1e-6),
            &LSODAOptions::default(),
        )
        .unwrap();

        assert!(
            result.success,
            "LSODA should handle stiff: {:?}",
            result.message
        );

        let y_final = result.y_final_vec();
        // exp(-1000 * 0.1) = exp(-100) ≈ 3.7e-44
        // With solver tolerances, just verify it's very small
        assert!(
            y_final[0].abs() < 1e-5,
            "y_final = {}, should be close to 0",
            y_final[0]
        );
    }
}
