//! Radau IIA order 5 implicit Runge-Kutta solver.
//!
//! A 3-stage implicit method particularly effective for very stiff problems.
//! Jacobians come from forward-mode automatic differentiation of the user's
//! `DualTensor` function. The stages are solved together, in the basis that
//! splits their system into one of size `n` and one of size `2 n` (Hairer and
//! Wanner, "Solving Ordinary Differential Equations II", section IV.8).

use numr::autograd::DualTensor;
use numr::dtype::DType;
use numr::error::Result;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

use crate::common::len_1d;
use crate::integrate::error::IntegrateResult;
use crate::integrate::impl_generic::ode::ODEResultTensor;
use crate::integrate::ode::{ODEMethod, ODEOptions, RadauOptions};

use super::bdf::ode_result;
use super::jacobian::{compute_jacobian_autograd, eval_primal};
use super::multistep::{Clock, LinearSolver, NewtonLimits, Path, Scale, combine, first_step};
use super::stiff_client::StiffSolverClient;

const SQRT6: f64 = 2.449489742783178;

/// Times of the stages.
const NODES: [f64; 3] = [(4.0 - SQRT6) / 10.0, (4.0 + SQRT6) / 10.0, 1.0];

/// Weights of the error estimate.
const ERROR: [f64; 3] = [
    (-13.0 - 7.0 * SQRT6) / 3.0,
    (-13.0 + 7.0 * SQRT6) / 3.0,
    -1.0 / 3.0,
];

/// The inverse of the Butcher matrix is `T D TI`, where `D` holds the real
/// eigenvalue and the block `[[re, -im], [im, re]]` of the complex pair.
const T: [[f64; 3]; 3] = [
    [
        0.09443876248897524,
        -0.1412552950209542,
        0.03002919410514742,
    ],
    [0.2502131229653333, 0.20412935229379994, -0.3829421127572619],
    [1.0, 1.0, 0.0],
];
const TI: [[f64; 3]; 3] = [
    [4.178718591551904, 0.32768282076106237, 0.5233764454994495],
    [
        -4.178718591551904,
        -0.32768282076106237,
        0.47662355450055044,
    ],
    [0.5028726349457868, -2.571926949855605, 0.5960392048282249],
];

/// The real eigenvalue, and the real and imaginary part of the others.
fn eigenvalues() -> (f64, f64, f64) {
    let cube = 3f64.cbrt();
    let square = cube * cube;
    (
        3.0 + square - cube,
        3.0 + 0.5 * (cube - square),
        -0.5 * (3f64.powf(5.0 / 6.0) + 3f64.powf(7.0 / 6.0)),
    )
}

const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;

/// Values at the points `0, NODES` of the cubic through zero and `NODES`, at `x`.
fn cubic_weights(x: f64) -> [f64; 3] {
    std::array::from_fn(|i| {
        let others = (0..3).filter(|&j| j != i);
        let at = NODES[i];
        x / at
            * others
                .map(|j| (x - NODES[j]) / (at - NODES[j]))
                .product::<f64>()
    })
}

/// Radau IIA order 5 implementation with automatic Jacobian computation.
///
/// Integrates backwards in time when `t_span` descends.
///
/// # Errors
///
/// An error for unusable inputs, when `f` fails, and when no step is short
/// enough to meet the tolerances.
pub fn radau_impl<R, C, F>(
    client: &C,
    f: F,
    t_span: [f64; 2],
    y0: &Tensor<R>,
    options: &ODEOptions,
    radau_options: &RadauOptions<R>,
) -> IntegrateResult<ODEResultTensor<R>>
where
    R: Runtime<DType = DType>,
    C: StiffSolverClient<R>,
    F: Fn(&DualTensor<R>, &DualTensor<R>, &C) -> Result<DualTensor<R>>,
{
    let n = len_1d(y0, "y0")?;
    let mut clock = Clock::new(t_span, options, "Radau")?;
    let at = |t: f64| Tensor::<R>::from_slice(&[t], &[1], client.device());
    let rate = |t: f64, y: &Tensor<R>| eval_primal(client, &f, &at(t)?, y);

    let mut y = y0.clone();
    let mut slope = rate(clock.t, &y)?;
    let mut path = Path::new(clock.t, &y, &slope);
    path.counts.evaluations = 1;
    let scale = Scale::new(options);
    clock.start(first_step(client, &scale, &y, &slope, t_span, options)?);

    let limits = NewtonLimits::new(
        radau_options.newton_tol,
        radau_options.max_newton_iter,
        options.rtol,
    );
    let sparse = &radau_options.sparse_jacobian;
    let mut real_solver = LinearSolver::new(Some(sparse), n, "Radau");
    let mut pair_solver = LinearSolver::new(Some(sparse), 2 * n, "Radau");
    let (real, re, im) = eigenvalues();
    let identity = client.eye(n, None, y.dtype())?;

    let mut jacobian: Option<Tensor<R>> = None;
    let mut fresh = false;
    // The two system matrices, and the step size that they are for.
    let mut systems: Option<(f64, Tensor<R>, Tensor<R>)> = None;
    // Stages, length and error of the last accepted step.
    let mut last: Option<([Tensor<R>; 3], f64, f64)> = None;
    let mut refused = false;

    while !clock.done() && !path.exhausted(options, clock.t) {
        clock.h *= clock.fit();
        let h = clock.h;
        let j = match &jacobian {
            Some(j) => j,
            None => {
                fresh = true;
                path.counts.jacobians += 1;
                path.counts.evaluations += n;
                jacobian.insert(compute_jacobian_autograd(client, &f, &at(clock.t)?, &y)?)
            }
        };
        if systems.as_ref().is_none_or(|s| s.0 != h) {
            let shifted = |v: f64| client.sub(&client.mul_scalar(&identity, v / h)?, j);
            let real = shifted(real)?;
            let diagonal = shifted(re)?;
            let cross = client.mul_scalar(&identity, im / h)?;
            let top = client.cat(&[&diagonal, &client.neg(&cross)?], 1)?;
            let bottom = client.cat(&[&cross, &diagonal], 1)?;
            systems = Some((h, real, client.cat(&[&top, &bottom], 0)?));
        }
        let (_, real_matrix, pair_matrix) = systems.as_ref().expect("set above");

        // Stages relative to y, first guessed from the last step's polynomial.
        let zero = client.mul_scalar(&y, 0.0)?;
        let mut z = [zero.clone(), zero.clone(), zero];
        if let Some((old, old_h, _)) = &last {
            for (z, node) in z.iter_mut().zip(NODES) {
                let w = cubic_weights(1.0 + node * h / old_h);
                let terms = [(w[0], &old[0]), (w[1], &old[1]), (w[2] - 1.0, &old[2])];
                *z = combine(client, &terms)?;
            }
        }
        let mix = |m: &[f64; 3], v: &[Tensor<R>; 3]| {
            combine(client, &[(m[0], &v[0]), (m[1], &v[1]), (m[2], &v[2])])
        };
        let mut w = [mix(&TI[0], &z)?, mix(&TI[1], &z)?, mix(&TI[2], &z)?];
        let tolerance = scale.at(client, &y)?;
        let (mut before, mut found) = (None, None);
        for k in 0..limits.max_iterations {
            let stage = |i: usize| rate(clock.t + NODES[i] * h, &client.add(&y, &z[i])?);
            let rates = [stage(0)?, stage(1)?, stage(2)?];
            path.counts.evaluations += 3;
            let first = client.sub(&mix(&TI[0], &rates)?, &client.mul_scalar(&w[0], real / h)?)?;
            let spin = |row: usize, a: f64, b: f64| -> Result<Tensor<R>> {
                let turned = combine(client, &[(a / h, &w[1]), (b / h, &w[2])])?;
                client.sub(&mix(&TI[row], &rates)?, &turned)
            };
            let pair = client.cat(&[&spin(1, re, -im)?, &spin(2, im, re)?], 0)?;
            let (Ok(first), Ok(pair)) = (
                real_solver.solve(client, real_matrix, &first),
                pair_solver.solve(client, pair_matrix, &pair),
            ) else {
                break;
            };
            let second = pair.narrow(0, 0, n)?.contiguous()?;
            let third = pair.narrow(0, n, n)?.contiguous()?;
            let mut size = 0.0;
            for change in [&first, &second, &third] {
                size += Scale::norm(client, change, &tolerance)?.powi(2) / 3.0;
            }
            let size = size.sqrt();
            let verdict = limits.judge(k, size, before);
            if verdict == Some(false) {
                break;
            }
            for (w, change) in w.iter_mut().zip([first, second, third]) {
                *w = client.add(w, &change)?;
            }
            z = [mix(&T[0], &w)?, mix(&T[1], &w)?, mix(&T[2], &w)?];
            if verdict == Some(true) {
                found = Some((k + 1, before.map_or(0.0, |b| size / b)));
                break;
            }
            before = Some(size);
        }
        let Some((iterations, contraction)) = found else {
            // Try again with the slopes of this step before shortening it.
            jacobian = None;
            systems = None;
            if fresh {
                path.counts.rejected += 1;
                clock.h *= 0.5;
                clock.check()?;
            }
            continue;
        };

        let y_new = client.add(&y, &z[2])?;
        let tolerance = {
            let larger = client.maximum(&client.abs(&y)?, &client.abs(&y_new)?)?;
            scale.at(client, &larger)?
        };
        let bend = client.mul_scalar(&mix(&ERROR, &z)?, 1.0 / h)?;
        let mut guess = real_solver.solve(client, real_matrix, &client.add(&slope, &bend)?)?;
        let mut error = Scale::norm(client, &guess, &tolerance)?;
        if refused && error > 1.0 {
            // Filter out the fast parts that the step has damped away.
            let moved = rate(clock.t, &client.add(&y, &guess)?)?;
            path.counts.evaluations += 1;
            guess = real_solver.solve(client, real_matrix, &client.add(&moved, &bend)?)?;
            error = Scale::norm(client, &guess, &tolerance)?;
        }

        // Predict the next error from the trend of the last two.
        let trend = match &last {
            Some((_, old_h, old)) if error > 0.0 => (h / old_h).abs() * (old / error).powf(0.25),
            _ => 1.0,
        };
        let factor = limits.safety(iterations) * trend.min(1.0) * error.powf(-0.25);
        if error.is_nan() || error > 1.0 {
            path.counts.rejected += 1;
            refused = true;
            clock.h *= factor.max(MIN_FACTOR);
            clock.check()?;
            continue;
        }

        path.counts.accepted += 1;
        refused = false;
        clock.t = clock.next();
        y = y_new;
        slope = rate(clock.t, &y)?;
        path.counts.evaluations += 1;
        path.push(clock.t, y.clone(), slope.clone());
        last = Some((z, h, error));
        fresh = false;
        let renew = !radau_options.simplified_newton || (iterations > 2 && contraction > 1e-3);
        if renew {
            jacobian = None;
            systems = None;
        }
        // Small gains are not worth new matrices.
        if renew || !(1.0..1.2).contains(&factor) {
            clock.h *= factor.clamp(MIN_FACTOR, MAX_FACTOR);
        }
    }
    ode_result(client, path, ODEMethod::Radau)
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
    fn test_radau_exponential() {
        let (device, client) = setup();

        // Radau is optimized for very stiff problems
        // Use same parameters that work in very_stiff test
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], &device).unwrap();

        let mut opts = ODEOptions::with_tolerances(1e-2, 1e-4);
        opts.max_steps = 50000;

        // Stiff problem: dy/dt = -1000*y using dual operations
        let result = radau_impl(
            &client,
            |_t, y, c| dual_mul_scalar(y, -1000.0, c),
            [0.0, 0.01],
            &y0,
            &opts,
            &RadauOptions::<CpuRuntime>::default(),
        )
        .unwrap();

        assert!(result.success, "Radau should succeed: {:?}", result.message);

        let y_final = result.y_final_vec();
        let exact = (-10.0_f64).exp(); // exp(-1000 * 0.01)

        assert!(
            (y_final[0] - exact).abs() < 1e-3,
            "y_final = {}, exact = {}",
            y_final[0],
            exact
        );
    }

    #[test]
    fn test_radau_very_stiff() {
        let (device, client) = setup();

        // Very stiff: dy/dt = -10000*y
        let y0 = Tensor::<CpuRuntime>::from_slice(&[1.0], &[1], &device).unwrap();

        let mut opts = ODEOptions::with_tolerances(1e-2, 1e-4);
        opts.max_steps = 50000;

        // Very stiff problem using dual operations
        let result = radau_impl(
            &client,
            |_t, y, c| dual_mul_scalar(y, -10000.0, c),
            [0.0, 0.01],
            &y0,
            &opts,
            &RadauOptions::<CpuRuntime>::default(),
        )
        .unwrap();

        assert!(
            result.success,
            "Radau should handle very stiff: {:?}",
            result.message
        );

        let y_final = result.y_final_vec();
        // exp(-10000 * 0.01) = exp(-100) ≈ 0
        // With relaxed tolerances, just check it's small
        assert!(
            y_final[0].abs() < 1e-6,
            "y_final = {}, should be close to 0",
            y_final[0]
        );
    }

    #[test]
    fn the_basis_splits_the_butcher_matrix() {
        let s = SQRT6;
        let a = [
            [
                (88.0 - 7.0 * s) / 360.0,
                (296.0 - 169.0 * s) / 1800.0,
                (-2.0 + 3.0 * s) / 225.0,
            ],
            [
                (296.0 + 169.0 * s) / 1800.0,
                (88.0 + 7.0 * s) / 360.0,
                (-2.0 - 3.0 * s) / 225.0,
            ],
            [(16.0 - s) / 36.0, (16.0 + s) / 36.0, 1.0 / 9.0],
        ];
        let (real, re, im) = eigenvalues();
        let d = [[real, 0.0, 0.0], [0.0, re, -im], [0.0, im, re]];
        let times = |x: &[[f64; 3]; 3], y: &[[f64; 3]; 3]| -> [[f64; 3]; 3] {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| (0..3).map(|k| x[i][k] * y[k][j]).sum())
            })
        };
        let product = times(&a, &times(&T, &times(&d, &TI)));
        for (i, row) in product.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                assert!((v - f64::from(i == j)).abs() < 1e-12, "{product:?}");
            }
        }
    }
}
