//! Adjoint sensitivity analysis implementation.
//!
//! Computes parameter gradients by the **continuous adjoint** method:
//!
//! - The forward pass integrates dy/dt = f(t, y, p) with the chosen ODE solver
//!   and keeps every step.
//! - The backward pass integrates the adjoint ODE dλ/dt = -λᵀ·(∂f/∂y) from the
//!   end to the start with its own solver and tolerances. It reads `y` from a
//!   polynomial through the nearest forward steps, and gets the products with
//!   the Jacobians from reverse-mode autograd (`vjp_with_params`).
//! - The gradient is the integral of λᵀ·(∂f/∂p). An explicit solver takes it
//!   along as part of the state. After an implicit one, for which more unknowns
//!   are costly, it is summed up with Gauss points in every step.
use crate::DType;
use crate::common::{host_f64, len_1d};

use numr::autograd::{DualTensor, Var, backward};
use numr::error::Result;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use super::checkpointing::CheckpointManager;
use crate::common::jacobian::vjp_with_params;
use crate::integrate::error::{IntegrateError, IntegrateResult};
use crate::integrate::impl_generic::ode::stiff_client::StiffSolverClient;
use crate::integrate::impl_generic::ode::{
    ODEResultTensor, bdf_impl, lsoda_impl, radau_impl, solve_ivp_impl,
};
use crate::integrate::ode::{BDFOptions, LSODAOptions, ODEMethod, ODEOptions, RadauOptions};
use crate::integrate::sensitivity::traits::{SensitivityOptions, SensitivityResult};

/// Highest Adams order of LSODA whose steps the polynomials can follow.
const ADAMS_ORDER: usize = 5;

/// Implement adjoint sensitivity analysis.
///
/// # Arguments
///
/// * `client` - Runtime client
/// * `f` - ODE function f(t, y, p) as Var-based closure
/// * `g` - Cost function g(y_final) as Var-based closure
/// * `t_span` - Integration interval [t0, T]
/// * `y0` - Initial condition
/// * `p` - Parameters
/// * `ode_opts` - Options for forward ODE integration
/// * `sens_opts` - Options for sensitivity analysis
///
/// # Errors
///
/// An error for unusable inputs, for symplectic methods, when `f` or `g` fails,
/// and when either pass does not reach its end.
#[allow(clippy::too_many_arguments)]
pub fn adjoint_sensitivity_impl<R, C, F, G>(
    client: &C,
    f: F,
    g: G,
    t_span: [f64; 2],
    y0: &Tensor<R>,
    p: &Tensor<R>,
    ode_opts: &ODEOptions,
    sens_opts: &SensitivityOptions,
) -> IntegrateResult<SensitivityResult<R>>
where
    R: Runtime<DType = DType>,
    C: StiffSolverClient<R>,
    R::Client: TensorOps<R>,
    F: Fn(&Var<R>, &Var<R>, &Var<R>, &C) -> Result<Var<R>>,
    G: Fn(&Var<R>, &C) -> Result<Var<R>>,
{
    let [t0, tf] = t_span;
    if t0.is_nan() || tf.is_nan() || t0 >= tf {
        return Err(IntegrateError::InvalidInterval {
            a: t0,
            b: tf,
            context: "adjoint_sensitivity".to_string(),
        });
    }
    let n = len_1d(y0, "y0")?;

    let rate = |t: &Tensor<R>, y: &Tensor<R>| -> Result<Tensor<R>> {
        let fixed = |v: &Tensor<R>| Var::new(v.clone(), false);
        Ok(f(&fixed(t), &fixed(y), &fixed(p), client)?.tensor().clone())
    };
    // The implicit solvers ask for derivatives along a direction.
    let along = |t: &Tensor<R>, y: &Tensor<R>, v: &Tensor<R>, here: &Tensor<R>| {
        let step = 1e-7;
        let there = rate(t, &client.add(y, &client.mul_scalar(v, step)?)?)?;
        client.mul_scalar(&client.sub(&there, here)?, 1.0 / step)
    };
    let forward = run(client, &rate, &along, t_span, y0, ode_opts, "forward")?;
    let mut path = Path::read(&forward, ode_opts)?;
    if !is_implicit(ode_opts.method) {
        for step in path.steps.checkpoints() {
            let t = Tensor::<R>::from_slice(&[step.t], &[1], client.device())?;
            path.slopes.push(rate(&t, &step.y)?);
        }
    }
    let y_final = forward.y_final()?;
    let (cost, lambda) = compute_terminal_adjoint(client, &g, &y_final)?;
    let lambda = lambda.reshape(&[n])?;

    let vjp = |t: f64, v: &Tensor<R>| -> Result<(Tensor<R>, Tensor<R>)> {
        let y = path.at(client, t)?;
        let (_, by_y, by_p) = vjp_with_params(client, &f, t, &y, p, v)?;
        Ok((by_y.reshape(&[n])?, by_p.reshape(&[p.numel()])?))
    };
    let options = ODEOptions {
        method: sens_opts.adjoint_method,
        rtol: sens_opts.adjoint_rtol,
        atol: sens_opts.adjoint_atol,
        max_steps: sens_opts.adjoint_max_steps,
        ..Default::default()
    };
    let (gradient, nfev_adjoint) = integrate_adjoint(client, &vjp, [tf, t0], &lambda, p, &options)?;

    Ok(SensitivityResult {
        gradient,
        cost,
        y_final,
        nfev_forward: forward.nfev + path.slopes.len(),
        nfev_adjoint,
        n_checkpoints: path.steps.len(),
    })
}

fn is_implicit(method: ODEMethod) -> bool {
    matches!(method, ODEMethod::BDF | ODEMethod::Radau | ODEMethod::LSODA)
}

/// Integrate `rate(t, y)` with any solver. `along(t, y, v, rate(t, y))` is its
/// derivative in `y` along `v`.
fn run<R, C, F, D>(
    client: &C,
    rate: &F,
    along: &D,
    t_span: [f64; 2],
    y0: &Tensor<R>,
    options: &ODEOptions,
    pass: &str,
) -> IntegrateResult<ODEResultTensor<R>>
where
    R: Runtime<DType = DType>,
    C: StiffSolverClient<R>,
    F: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
    D: Fn(&Tensor<R>, &Tensor<R>, &Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
{
    let dual = |t: &DualTensor<R>, y: &DualTensor<R>, _: &C| -> Result<DualTensor<R>> {
        let (t, state) = (t.primal(), y.primal());
        let here = rate(t, state)?;
        let tangent = match y.tangent() {
            Some(v) => Some(along(t, state, v, &here)?),
            None => None,
        };
        Ok(DualTensor::new(here, tangent))
    };
    let solved = match options.method {
        ODEMethod::RK23 | ODEMethod::RK45 | ODEMethod::DOP853 => {
            solve_ivp_impl(client, rate, t_span, y0, options)
        }
        ODEMethod::BDF => bdf_impl(client, dual, t_span, y0, options, &BDFOptions::default()),
        ODEMethod::Radau => radau_impl(client, dual, t_span, y0, options, &RadauOptions::default()),
        ODEMethod::LSODA => {
            let lsoda = LSODAOptions {
                max_adams_order: ADAMS_ORDER,
                ..Default::default()
            };
            lsoda_impl(client, dual, t_span, y0, options, &lsoda)
        }
        // They need separate positions and momenta.
        ODEMethod::Verlet | ODEMethod::Leapfrog => Err(IntegrateError::InvalidInput {
            context: format!(
                "Symplectic method {:?} cannot be used for adjoint sensitivity: \
                 symplectic integrators require separate position/momentum coordinates \
                 (q, p) and are not general ODE solvers. Use RK45, RK23, DOP853, \
                 BDF, Radau, or LSODA instead.",
                options.method
            ),
        }),
    }?;
    if !solved.success {
        return Err(IntegrateError::DidNotConverge {
            iterations: solved.naccept + solved.nreject,
            tolerance: options.rtol,
            context: format!(
                "adjoint sensitivity, {pass} pass: {}",
                solved.message.as_deref().unwrap_or("stopped early")
            ),
        });
    }
    Ok(solved)
}

/// Steps of a solver, with polynomials through neighbouring ones in between.
struct Path<R: Runtime<DType = DType>> {
    /// In ascending time.
    steps: CheckpointManager<R>,
    /// Derivatives at the steps, or none. They sharpen the polynomials, but not
    /// for stiff equations, which blow up the errors of the steps in them.
    slopes: Vec<Tensor<R>>,
}

impl<R: Runtime<DType = DType>> Path<R> {
    fn read(solved: &ODEResultTensor<R>, options: &ODEOptions) -> IntegrateResult<Self> {
        let times = host_f64(&solved.t)?;
        let (Some(&first), Some(&last)) = (times.first(), times.last()) else {
            return Err(IntegrateError::NumericalError {
                message: format!("{:?} returned no steps", options.method),
            });
        };
        let mut order: Vec<usize> = (0..times.len()).collect();
        if last < first {
            order.reverse();
        }
        let span = [first.min(last), first.max(last)];
        let mut steps = CheckpointManager::new(times.len(), Default::default(), span);
        let width = solved.y.numel() / times.len();
        for i in order {
            let y = solved.y.narrow(0, i, 1)?.contiguous()?.reshape(&[width])?;
            steps.add_checkpoint(times[i], y);
        }
        Ok(Self {
            steps,
            slopes: vec![],
        })
    }

    /// The state at `t`.
    fn at<C>(&self, client: &C, t: f64) -> Result<Tensor<R>>
    where
        C: TensorOps<R> + ScalarOps<R>,
    {
        let steps = self.steps.checkpoints();
        let sloped = !self.slopes.is_empty();
        // Half of the nodes lie on either side of t, except near the ends.
        let count = steps.len().min(if sloped { 4 } else { 6 });
        let after = steps.partition_point(|s| s.t <= t);
        let start = after.saturating_sub(count / 2).min(steps.len() - count);
        let nodes = &steps[start..start + count];
        let mut sum: Option<Tensor<R>> = None;
        let mut add = |weight: f64, v: &Tensor<R>| -> Result<()> {
            let term = client.mul_scalar(v, weight)?;
            sum = Some(match sum.take() {
                Some(s) => client.add(&s, &term)?,
                None => term,
            });
            Ok(())
        };
        for (k, node) in nodes.iter().enumerate() {
            let others = || (0..count).filter(|&j| j != k).map(|j| nodes[j].t);
            let lagrange: f64 = others().map(|o| (t - o) / (node.t - o)).product();
            if !sloped {
                add(lagrange, &node.y)?;
                continue;
            }
            let bend: f64 = others().map(|o| 1.0 / (node.t - o)).sum();
            let (away, square) = (t - node.t, lagrange * lagrange);
            add((1.0 - 2.0 * away * bend) * square, &node.y)?;
            add(away * square, &self.slopes[start + k])?;
        }
        sum.ok_or(numr::error::Error::InvalidArgument {
            arg: "steps",
            reason: "nothing to interpolate".to_string(),
        })
    }
}

/// Compute terminal adjoint condition λ(T) = ∂g/∂y(T).
fn compute_terminal_adjoint<R, C, G>(
    client: &C,
    g: &G,
    y_final: &Tensor<R>,
) -> IntegrateResult<(f64, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
    R::Client: TensorOps<R>,
    G: Fn(&Var<R>, &C) -> Result<Var<R>>,
{
    let y = Var::new(y_final.clone(), true);
    let cost = g(&y, client)?;
    let value = cost
        .tensor()
        .item::<f64>()
        .map_err(|_| IntegrateError::InvalidInput {
            context: "Cost function must return a scalar".to_string(),
        })?;
    let gradients = backward(&cost, client)?;
    let lambda = gradients
        .get(y.id())
        .cloned()
        .ok_or_else(|| IntegrateError::NumericalError {
            message: "No gradient for y_final in cost function".to_string(),
        })?;
    Ok((value, lambda))
}

/// Integrate the adjoint ODE along `t_span`, which descends, and the gradient
/// with it. `vjp(t, λ)` gives λᵀ·(∂f/∂y) and λᵀ·(∂f/∂p).
fn integrate_adjoint<R, C, V>(
    client: &C,
    vjp: &V,
    t_span: [f64; 2],
    lambda: &Tensor<R>,
    p: &Tensor<R>,
    options: &ODEOptions,
) -> IntegrateResult<(Tensor<R>, usize)>
where
    R: Runtime<DType = DType>,
    C: StiffSolverClient<R>,
    V: Fn(f64, &Tensor<R>) -> Result<(Tensor<R>, Tensor<R>)>,
{
    let (n, parameters) = (lambda.numel(), p.numel());
    let nothing = Tensor::<R>::zeros(&[parameters], lambda.dtype(), client.device())?;
    if !is_implicit(options.method) {
        let rate = |t: &Tensor<R>, state: &Tensor<R>| -> Result<Tensor<R>> {
            let lambda = state.narrow(0, 0, n)?.contiguous()?;
            let (by_y, by_p) = vjp(t.item()?, &lambda)?;
            client.neg(&client.cat(&[&by_y, &by_p], 0)?)
        };
        let along =
            |_: &Tensor<R>, _: &Tensor<R>, _: &Tensor<R>, here: &Tensor<R>| Ok(here.clone());
        let start = client.cat(&[lambda, &nothing], 0)?;
        let solved = run(client, &rate, &along, t_span, &start, options, "backward")?;
        let end = solved.y_final()?;
        let gradient = end.narrow(0, n, parameters)?.contiguous()?;
        return Ok((gradient, solved.nfev));
    }

    let rate = |t: &Tensor<R>, lambda: &Tensor<R>| client.neg(&vjp(t.item()?, lambda)?.0);
    // Linear in λ, so the derivative along v is the function at v.
    let along = |t: &Tensor<R>, _: &Tensor<R>, v: &Tensor<R>, _: &Tensor<R>| rate(t, v);
    let solved = run(client, &rate, &along, t_span, lambda, options, "backward")?;
    let mut path = Path::read(&solved, options)?;
    let mut evaluations = solved.nfev;
    if options.method == ODEMethod::Radau {
        // Its long steps are too far apart for polynomials through the states
        // alone, and its states are exact enough for their slopes to hold.
        for step in path.steps.checkpoints() {
            path.slopes.push(client.neg(&vjp(step.t, &step.y)?.0)?);
        }
        evaluations += path.slopes.len();
    }
    let mut gradient = nothing;
    let shift = 0.6f64.sqrt() / 2.0;
    for pair in path.steps.checkpoints().windows(2) {
        let h = pair[1].t - pair[0].t;
        for (at, weight) in [(0.5 - shift, 5.0), (0.5, 8.0), (0.5 + shift, 5.0)] {
            let t = pair[0].t + at * h;
            let (_, by_p) = vjp(t, &path.at(client, t)?)?;
            gradient = client.add(&gradient, &client.mul_scalar(&by_p, h * weight / 18.0)?)?;
            evaluations += 1;
        }
    }
    Ok((gradient, evaluations))
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::autograd::{var_mul, var_mul_scalar};
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    fn setup() -> (CpuDevice, CpuClient) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (device, client)
    }

    /// Build the standard ODE function and cost for y' = -k*y, J = y(T)²,
    /// and compute adjoint gradient with the given ODEOptions.
    ///
    /// Returns (adjoint_gradient, analytical_gradient) as f64.
    fn run_exponential_decay_adjoint(ode_opts: ODEOptions) -> (f64, f64) {
        let (device, client) = setup();

        let t_span = [0.0, 1.0];
        let k_val = 0.5f64;
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0f64], &[1], &device).unwrap();
        let k = Tensor::<CpuRuntime>::from_slice(&[k_val], &[1], &device).unwrap();

        // ODE: dy/dt = -k * y
        let f = |_t: &Var<CpuRuntime>,
                 y: &Var<CpuRuntime>,
                 p: &Var<CpuRuntime>,
                 c: &CpuClient|
         -> Result<Var<CpuRuntime>> {
            let ky = var_mul(p, y, c)?;
            var_mul_scalar(&ky, -1.0, c)
        };

        // Cost: J = y²
        let g =
            |y: &Var<CpuRuntime>, c: &CpuClient| -> Result<Var<CpuRuntime>> { var_mul(y, y, c) };

        let sens_opts = SensitivityOptions::default()
            .with_checkpoints(10)
            .with_adjoint_tolerances(1e-6, 1e-8);

        let result =
            adjoint_sensitivity_impl(&client, f, g, t_span, &y0, &k, &ode_opts, &sens_opts)
                .expect("adjoint_sensitivity_impl should not return Err");

        let grad_val = result.gradient.to_vec::<f64>()[0];

        // Analytical: y(T) = exp(-k*T), J = exp(-2kT), dJ/dk = -2T*exp(-2kT)
        let t_final = 1.0f64;
        let y_analytical = (-k_val * t_final).exp();
        let grad_analytical = -2.0 * t_final * y_analytical * y_analytical;

        (grad_val, grad_analytical)
    }

    #[test]
    fn test_adjoint_exponential_decay() {
        // ODE: dy/dt = -k*y, y(0) = 1
        // Solution: y(t) = exp(-k*t)
        // Cost: J = y(T)² = exp(-2kT)
        // Analytical gradient: ∂J/∂k = -2T * exp(-2kT)
        let (device, client) = setup();

        let t_span = [0.0, 1.0];
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0f64], &[1], &device).unwrap();
        let k = Tensor::<CpuRuntime>::from_slice(&[0.5f64], &[1], &device).unwrap();

        // ODE: dy/dt = -k * y
        let f = |_t: &Var<CpuRuntime>,
                 y: &Var<CpuRuntime>,
                 p: &Var<CpuRuntime>,
                 c: &CpuClient|
         -> Result<Var<CpuRuntime>> {
            let ky = var_mul(p, y, c)?;
            var_mul_scalar(&ky, -1.0, c)
        };

        // Cost: J = y²
        let g =
            |y: &Var<CpuRuntime>, c: &CpuClient| -> Result<Var<CpuRuntime>> { var_mul(y, y, c) };

        let ode_opts = ODEOptions::with_tolerances(1e-8, 1e-10);

        let sens_opts = SensitivityOptions::default()
            .with_checkpoints(10)
            .with_adjoint_tolerances(1e-6, 1e-8);

        let result =
            adjoint_sensitivity_impl(&client, f, g, t_span, &y0, &k, &ode_opts, &sens_opts)
                .unwrap();

        // Analytical values
        let k_val: f64 = 0.5;
        let t_final: f64 = 1.0;
        let y_analytical = (-k_val * t_final).exp();
        let cost_analytical = y_analytical * y_analytical;
        let grad_analytical = -2.0 * t_final * cost_analytical;

        // Check results
        let y_final_val = result.y_final.to_vec::<f64>()[0];
        let grad_val = result.gradient.to_vec::<f64>()[0];

        assert!(
            (y_final_val - y_analytical).abs() < 1e-5,
            "y_final: expected {}, got {}",
            y_analytical,
            y_final_val
        );

        assert!(
            (result.cost - cost_analytical).abs() < 1e-5,
            "cost: expected {}, got {}",
            cost_analytical,
            result.cost
        );

        // Gradient tolerance is looser due to numerical integration
        assert!(
            (grad_val - grad_analytical).abs() < 0.05 * grad_analytical.abs(),
            "gradient: expected {}, got {} (error = {}%)",
            grad_analytical,
            grad_val,
            100.0 * (grad_val - grad_analytical).abs() / grad_analytical.abs()
        );
    }

    /// Regression test: BDF no longer returns InvalidInput.
    ///
    /// Before this fix, ODEMethod::BDF in the forward pass returned
    /// `Err(IntegrateError::InvalidInput { ... })` immediately. This test
    /// asserts the call succeeds (no panic or Err on the method-dispatch path).
    #[test]
    fn test_bdf_no_longer_returns_invalid_input() {
        let ode_opts = ODEOptions::with_tolerances(1e-6, 1e-8).method(ODEMethod::BDF);
        // Just ensure it doesn't return Err — the gradient is checked in
        // test_bdf_adjoint_stiff_linear_ode with a stricter assertion.
        let (grad_val, _) = run_exponential_decay_adjoint(ode_opts);
        // Gradient should be finite (not NaN/Inf), which would indicate a crash path.
        assert!(
            grad_val.is_finite(),
            "BDF adjoint gradient should be finite, got {}",
            grad_val
        );
    }

    /// Regression test: Radau no longer returns InvalidInput.
    #[test]
    fn test_radau_no_longer_returns_invalid_input() {
        let ode_opts = ODEOptions::with_tolerances(1e-6, 1e-8).method(ODEMethod::Radau);
        let (grad_val, _) = run_exponential_decay_adjoint(ode_opts);
        assert!(
            grad_val.is_finite(),
            "Radau adjoint gradient should be finite, got {}",
            grad_val
        );
    }

    /// Regression test: LSODA no longer returns InvalidInput.
    #[test]
    fn test_lsoda_no_longer_returns_invalid_input() {
        let ode_opts = ODEOptions::with_tolerances(1e-6, 1e-8).method(ODEMethod::LSODA);
        let (grad_val, _) = run_exponential_decay_adjoint(ode_opts);
        assert!(
            grad_val.is_finite(),
            "LSODA adjoint gradient should be finite, got {}",
            grad_val
        );
    }

    /// BDF adjoint gradient on a stiff linear ODE.
    ///
    /// ODE: dy/dt = -k*y, k = 50 (stiff for explicit methods, step constraint ~1e-4).
    /// Cost: J = y(T)², T = 0.1.
    /// Analytical: dJ/dk = -2T * exp(-2kT).
    ///
    /// The gradient is also cross-checked against a central finite-difference
    /// estimate using BDF forward passes, so the test validates both that the
    /// adjoint method gives correct gradients and that BDF integrates correctly.
    #[test]
    fn test_bdf_adjoint_stiff_linear_ode() {
        let (device, client) = setup();

        let k_val = 50.0f64;
        let t_span = [0.0, 0.1];
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0f64], &[1], &device).unwrap();
        let k = Tensor::<CpuRuntime>::from_slice(&[k_val], &[1], &device).unwrap();

        // ODE: dy/dt = -k * y  (stiff for large k)
        let f = |_t: &Var<CpuRuntime>,
                 y: &Var<CpuRuntime>,
                 p: &Var<CpuRuntime>,
                 c: &CpuClient|
         -> Result<Var<CpuRuntime>> {
            let ky = var_mul(p, y, c)?;
            var_mul_scalar(&ky, -1.0, c)
        };

        // Cost: J = y²
        let g =
            |y: &Var<CpuRuntime>, c: &CpuClient| -> Result<Var<CpuRuntime>> { var_mul(y, y, c) };

        let ode_opts = ODEOptions::with_tolerances(1e-8, 1e-10).method(ODEMethod::BDF);
        let sens_opts = SensitivityOptions::default()
            .with_checkpoints(20)
            .with_adjoint_tolerances(1e-6, 1e-8);

        let result =
            adjoint_sensitivity_impl(&client, f, g, t_span, &y0, &k, &ode_opts, &sens_opts)
                .expect("BDF adjoint should succeed on stiff linear ODE");

        let adjoint_grad = result.gradient.to_vec::<f64>()[0];

        // Analytical gradient: dJ/dk = -2T * exp(-2kT)
        let t_final = t_span[1];
        let y_analytical = (-k_val * t_final).exp();
        let grad_analytical = -2.0 * t_final * y_analytical * y_analytical;

        // 5% relative tolerance: the continuous adjoint backward pass uses
        // fixed-step Euler, so some numerical error is expected vs. analytical.
        let rel_err = (adjoint_grad - grad_analytical).abs() / grad_analytical.abs();
        assert!(
            rel_err < 0.05,
            "BDF adjoint gradient: expected {:.6e}, got {:.6e} (rel error {:.2}%)",
            grad_analytical,
            adjoint_grad,
            rel_err * 100.0
        );

        // Cross-check: finite-difference estimate of dJ/dk using two BDF forward passes.
        // This validates the BDF forward trajectory is correct independently of the
        // adjoint backward pass.
        let eps = 1e-4;
        let k_plus = Tensor::<CpuRuntime>::from_slice(&[k_val + eps], &[1], &device).unwrap();
        let k_minus = Tensor::<CpuRuntime>::from_slice(&[k_val - eps], &[1], &device).unwrap();

        let f_for_fd = |_t: &Var<CpuRuntime>,
                        y: &Var<CpuRuntime>,
                        p: &Var<CpuRuntime>,
                        c: &CpuClient|
         -> Result<Var<CpuRuntime>> {
            let ky = var_mul(p, y, c)?;
            var_mul_scalar(&ky, -1.0, c)
        };
        let g_for_fd =
            |y: &Var<CpuRuntime>, c: &CpuClient| -> Result<Var<CpuRuntime>> { var_mul(y, y, c) };

        let ode_opts_fd = ODEOptions::with_tolerances(1e-10, 1e-12).method(ODEMethod::BDF);
        let sens_opts_fd = SensitivityOptions::default().with_checkpoints(5);

        let res_plus = adjoint_sensitivity_impl(
            &client,
            f_for_fd,
            g_for_fd,
            t_span,
            &y0,
            &k_plus,
            &ode_opts_fd,
            &sens_opts_fd,
        )
        .expect("BDF adjoint (k+eps) should succeed");

        let f_for_fd2 = |_t: &Var<CpuRuntime>,
                         y: &Var<CpuRuntime>,
                         p: &Var<CpuRuntime>,
                         c: &CpuClient|
         -> Result<Var<CpuRuntime>> {
            let ky = var_mul(p, y, c)?;
            var_mul_scalar(&ky, -1.0, c)
        };
        let g_for_fd2 =
            |y: &Var<CpuRuntime>, c: &CpuClient| -> Result<Var<CpuRuntime>> { var_mul(y, y, c) };

        let res_minus = adjoint_sensitivity_impl(
            &client,
            f_for_fd2,
            g_for_fd2,
            t_span,
            &y0,
            &k_minus,
            &ode_opts_fd,
            &sens_opts_fd,
        )
        .expect("BDF adjoint (k-eps) should succeed");

        let fd_grad = (res_plus.cost - res_minus.cost) / (2.0 * eps);

        // FD gradient vs analytical should be very tight
        let fd_err = (fd_grad - grad_analytical).abs() / grad_analytical.abs();
        assert!(
            fd_err < 1e-3,
            "BDF finite-difference gradient: expected {:.6e}, got {:.6e} (rel error {:.4}%)",
            grad_analytical,
            fd_grad,
            fd_err * 100.0
        );

        // Adjoint gradient vs FD gradient (additional cross-check)
        let adj_fd_err = (adjoint_grad - fd_grad).abs() / fd_grad.abs();
        assert!(
            adj_fd_err < 0.05,
            "BDF adjoint vs FD: adjoint = {:.6e}, fd = {:.6e} (rel error {:.2}%)",
            adjoint_grad,
            fd_grad,
            adj_fd_err * 100.0
        );
    }

    /// Helper to call adjoint_sensitivity_impl with a simple exponential decay ODE
    /// and return only whether it errors.
    fn adjoint_with_method(method: ODEMethod) -> bool {
        let (device, client) = setup();
        let t_span = [0.0, 1.0];
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0f64], &[1], &device).unwrap();
        let k = Tensor::<CpuRuntime>::from_slice(&[0.5f64], &[1], &device).unwrap();

        let f = |_t: &Var<CpuRuntime>,
                 y: &Var<CpuRuntime>,
                 p: &Var<CpuRuntime>,
                 c: &CpuClient|
         -> Result<Var<CpuRuntime>> {
            let ky = var_mul(p, y, c)?;
            var_mul_scalar(&ky, -1.0, c)
        };
        let g =
            |y: &Var<CpuRuntime>, c: &CpuClient| -> Result<Var<CpuRuntime>> { var_mul(y, y, c) };

        let ode_opts = ODEOptions::with_method(method);
        let sens_opts = SensitivityOptions::default().with_checkpoints(5);

        adjoint_sensitivity_impl(&client, f, g, t_span, &y0, &k, &ode_opts, &sens_opts).is_err()
    }

    /// Helper to get the error message string when adjoint_sensitivity_impl returns Err.
    fn adjoint_error_msg(method: ODEMethod) -> String {
        let (device, client) = setup();
        let t_span = [0.0, 1.0];
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0f64], &[1], &device).unwrap();
        let k = Tensor::<CpuRuntime>::from_slice(&[0.5f64], &[1], &device).unwrap();

        let f = |_t: &Var<CpuRuntime>,
                 y: &Var<CpuRuntime>,
                 p: &Var<CpuRuntime>,
                 c: &CpuClient|
         -> Result<Var<CpuRuntime>> {
            let ky = var_mul(p, y, c)?;
            var_mul_scalar(&ky, -1.0, c)
        };
        let g =
            |y: &Var<CpuRuntime>, c: &CpuClient| -> Result<Var<CpuRuntime>> { var_mul(y, y, c) };

        let ode_opts = ODEOptions::with_method(method);
        let sens_opts = SensitivityOptions::default().with_checkpoints(5);

        format!(
            "{:?}",
            adjoint_sensitivity_impl(&client, f, g, t_span, &y0, &k, &ode_opts, &sens_opts)
                .unwrap_err()
        )
    }

    /// Verlet returns a clear error — symplectic methods cannot be used as general
    /// ODE solvers for adjoint sensitivity.
    #[test]
    fn test_verlet_returns_meaningful_error() {
        assert!(
            adjoint_with_method(ODEMethod::Verlet),
            "Verlet should return Err for adjoint sensitivity"
        );
        let msg = adjoint_error_msg(ODEMethod::Verlet);
        assert!(
            msg.contains("symplectic") || msg.contains("Verlet"),
            "Error should mention symplectic nature: {}",
            msg
        );
    }

    /// Leapfrog returns a clear error — same reason as Verlet.
    #[test]
    fn test_leapfrog_returns_meaningful_error() {
        assert!(
            adjoint_with_method(ODEMethod::Leapfrog),
            "Leapfrog should return Err for adjoint sensitivity"
        );
        let msg = adjoint_error_msg(ODEMethod::Leapfrog);
        assert!(
            msg.contains("symplectic") || msg.contains("Leapfrog"),
            "Error should mention symplectic nature: {}",
            msg
        );
    }
}
