//! Stiff, boundary value, algebraic and symplectic solvers against closed forms.

use numr::autograd::DualTensor;
use numr::autograd::dual_ops::*;
use numr::error::Result;
use numr::ops::{BinaryOps, ScalarOps, ShapeOps, UnaryOps};
use numr::prelude::{CpuClient, CpuDevice, CpuRuntime, Tensor};
use solvr::integrate::*;

type T = Tensor<CpuRuntime>;
type D = DualTensor<CpuRuntime>;

fn cpu() -> CpuClient {
    CpuClient::new(CpuDevice::new())
}

fn t(v: &[f64], shape: &[usize]) -> T {
    T::from_slice(v, shape, &CpuDevice::new()).unwrap()
}

fn line(v: &[f64]) -> T {
    t(v, &[v.len()])
}

fn v(t: &T) -> Vec<f64> {
    t.contiguous().unwrap().to_vec()
}

#[track_caller]
fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "{what}: value {i} is {g}, expected {w}"
        );
    }
}

/// Run one problem through every stiff solver and compare all its steps.
fn all_stiff(
    what: &str,
    f: impl Fn(&D, &D, &CpuClient) -> Result<D> + Copy,
    span: [f64; 2],
    y0: &[f64],
    want: impl Fn(f64) -> Vec<f64>,
    steps: usize,
) {
    let c = cpu();
    for (tol, slack) in [(1e-5, 2e-3), (1e-8, 1e-5)] {
        let options = ODEOptions::with_tolerances(tol, tol);
        let y0 = line(y0);
        for (name, s) in [
            (
                "bdf",
                c.solve_ivp_bdf(f, span, &y0, &options, &BDFOptions::default()),
            ),
            (
                "radau",
                c.solve_ivp_radau(f, span, &y0, &options, &RadauOptions::default()),
            ),
            (
                "lsoda",
                c.solve_ivp_lsoda(f, span, &y0, &options, &LSODAOptions::default()),
            ),
        ] {
            let what = format!("{what}, {name} at {tol:e}");
            let s = s.unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(s.success, "{what}: {:?}", s.message);
            let times = v(&s.t);
            println!("{what}: {} steps, {} evaluations", times.len(), s.nfev);
            assert_eq!(
                (times[0], *times.last().unwrap()),
                (span[0], span[1]),
                "{what}"
            );
            assert!(times.len() < steps, "{what} took {} steps", times.len());
            for (&time, y) in times.iter().zip(v(&s.y).chunks(y0.numel())) {
                close(y, &want(time), slack, &format!("{what}, t = {time}"));
            }
        }
    }
}

#[test]
fn stiff_solvers_follow_known_solutions() {
    // y' = -1000 (y - cos t) - sin t stays on cos t.
    all_stiff(
        "relaxation",
        |t, y, c| {
            let gap = dual_sub(y, &dual_cos(t, c)?, c)?;
            dual_sub(&dual_mul_scalar(&gap, -1000.0, c)?, &dual_sin(t, c)?, c)
        },
        [0.0, 3.0],
        &[1.0],
        |t| vec![t.cos()],
        3000,
    );
    // Two coupled rates, -1 and -1000, from the matrix [[998, 1998], [-999, -1999]].
    all_stiff(
        "coupled",
        |_t, y, c| {
            let a = D::constant(t(&[998.0, 1998.0, -999.0, -1999.0], &[2, 2]));
            let y = dual_reshape(y, &[2, 1])?;
            dual_reshape(&dual_matmul(&a, &y, c)?, &[2])
        },
        [0.0, 5.0],
        &[1.0, 0.0],
        |t| {
            let (slow, fast) = ((-t).exp(), (-1000.0 * t).exp());
            vec![2.0 * slow - fast, fast - slow]
        },
        3000,
    );
    // Logistic growth, not stiff, and a run backwards in time.
    let logistic = |_t: &D, y: &D, c: &CpuClient| {
        let rest = dual_add_scalar(&dual_neg(y, c)?, 1.0, c)?;
        dual_mul(y, &rest, c)
    };
    let grown = |t: f64| vec![1.0 / (1.0 + 9.0 * (-t).exp())];
    all_stiff("logistic", logistic, [0.0, 4.0], &[0.1], grown, 3000);
    all_stiff("backwards", logistic, [2.0, 0.0], &grown(2.0), grown, 3000);
}

#[test]
fn boundary_value_problems_meet_both_ends() {
    let c = cpu();
    let options = BVPOptions::with_tolerances(1e-6, 1e-8);
    let n = 11;
    let mesh: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
    let row = |y: &T, i: usize| y.narrow(0, i, 1)?.contiguous();
    // y'' = -y with y(0) = 0 and y(1) = 1.
    let s = c
        .solve_bvp(
            |_x, y| c.cat(&[&row(y, 1)?, &c.neg(&row(y, 0)?)?], 0),
            |a, b| c.cat(&[&row(a, 0)?, &c.sub_scalar(&row(b, 0)?, 1.0)?], 0),
            &line(&mesh),
            &t(&vec![0.0; 2 * n], &[2, n]),
            &options,
        )
        .unwrap();
    assert!(s.success, "{:?}", s.message);
    let x = v(&s.x);
    let want: Vec<f64> = x
        .iter()
        .map(|x| x.sin() / 1f64.sin())
        .chain(x.iter().map(|x| x.cos() / 1f64.sin()))
        .collect();
    close(&v(&s.y), &want, 1e-5, "swing");
    // y'' = 1.5 y^2, y(0) = 4, y(1) = 1 has the solution 4 / (1 + x)^2.
    let s = c
        .solve_bvp(
            |_x, y| {
                let u = row(y, 0)?;
                c.cat(&[&row(y, 1)?, &c.mul_scalar(&c.mul(&u, &u)?, 1.5)?], 0)
            },
            |a, b| {
                let low = c.sub_scalar(&row(a, 0)?, 4.0)?;
                c.cat(&[&low, &c.sub_scalar(&row(b, 0)?, 1.0)?], 0)
            },
            &line(&mesh),
            &t(&[[1.0; 11], [0.0; 11]].concat(), &[2, n]),
            &options,
        )
        .unwrap();
    assert!(s.success, "{:?}", s.message);
    let x = v(&s.x);
    let want: Vec<f64> = x
        .iter()
        .map(|x| 4.0 / (1.0 + x).powi(2))
        .chain(x.iter().map(|x| -8.0 / (1.0 + x).powi(3)))
        .collect();
    close(&v(&s.y), &want, 1e-4, "curved");
}

#[test]
fn algebraic_constraints_hold_along_the_way() {
    let c = cpu();
    // y0' = -y0 + y1 with 0 = y0 + y1 - 2 cos t: a rate and a constraint.
    // y0 = a e^{-2t} + (4 cos t + 2 sin t) / 5.
    let f = |t: &D, y: &D, yp: &D, c: &CpuClient| {
        let part = |v: &D, i| dual_narrow(v, 0, i, 1);
        let (y0, y1) = (part(y, 0)?, part(y, 1)?);
        let rate = dual_sub(&dual_add(&part(yp, 0)?, &y0, c)?, &y1, c)?;
        let time = dual_reshape(t, &[1])?;
        let sum = dual_add(&y0, &y1, c)?;
        let rule = dual_sub(&sum, &dual_mul_scalar(&dual_cos(&time, c)?, 2.0, c)?, c)?;
        let join = |a: &T, b: &T| c.cat(&[a, b], 0);
        let tangent = match (rate.tangent(), rule.tangent()) {
            (None, None) => None,
            (a, b) => {
                let zero = c.mul_scalar(rate.primal(), 0.0)?;
                Some(join(a.unwrap_or(&zero), b.unwrap_or(&zero))?)
            }
        };
        Ok(D::new(join(rate.primal(), rule.primal())?, tangent))
    };
    let want = |t: f64| {
        let y0 = 0.2 * (-2.0 * t).exp() + (4.0 * t.cos() + 2.0 * t.sin()) / 5.0;
        vec![y0, 2.0 * t.cos() - y0]
    };
    let dae = DAEOptions::default();
    for (tol, slack) in [(1e-5, 1e-3), (1e-7, 1e-4)] {
        let s = c
            .solve_dae(
                f,
                [0.0, 4.0],
                &line(&want(0.0)),
                &line(&[0.0, 0.0]),
                &ODEOptions::with_tolerances(tol, tol),
                &dae,
            )
            .unwrap();
        assert!(s.success, "{:?}", s.message);
        let times = v(&s.t);
        println!("dae: {} steps at {tol:e}", times.len());
        assert_eq!(*times.last().unwrap(), 4.0);
        for (&time, y) in times.iter().zip(v(&s.y).chunks(2)) {
            close(y, &want(time), slack, &format!("dae at {time}"));
        }
    }
}

#[test]
fn symplectic_steps_are_second_order_and_keep_the_energy() {
    let c = cpu();
    let error = |dt: f64, back: bool, leap: bool| {
        let options = SymplecticOptions::with_dt(dt);
        let span = if back { [10.0, 0.0] } else { [0.0, 10.0] };
        let (q0, p0) = (line(&[1.0]), line(&[0.0]));
        let force = |q: &T| c.neg(q);
        let s = if leap {
            c.leapfrog(force, span, &q0, &p0, &options)
        } else {
            c.verlet(force, span, &q0, &p0, &options)
        }
        .unwrap();
        let times = v(&s.t);
        assert!((times.last().unwrap() - span[1]).abs() < 1e-9, "{times:?}");
        let (q, p) = (v(&s.q), v(&s.p));
        times
            .iter()
            .enumerate()
            .map(|(k, t)| {
                let since = t - span[0];
                assert!((q[k] * q[k] + p[k] * p[k] - 1.0).abs() < dt * dt);
                (q[k] - since.cos()).abs().max((p[k] + since.sin()).abs())
            })
            .fold(0.0, f64::max)
    };
    for (back, leap) in [(false, false), (false, true), (true, false), (true, true)] {
        let ratio = error(0.1, back, leap) / error(0.05, back, leap);
        assert!(
            (3.8..4.2).contains(&ratio),
            "back {back}, leapfrog {leap}: {ratio}"
        );
        // A step that does not divide the span.
        assert!(error(0.03, back, leap) < 1e-3);
    }
}

#[test]
fn sparse_newton_systems_follow_a_changing_pattern() {
    use solvr::integrate::impl_generic::ode::{
        DirectSolverConfig, DirectSparseSolver, SparseSolverStrategy,
    };
    let c = cpu();
    // Matrices with holes on the diagonal, and new entries from one to the next.
    let mut state = 7u64;
    let mut random = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as f64 / (1u64 << 31) as f64
    };
    for equilibrate in [false, true] {
        let config = DirectSolverConfig {
            equilibrate,
            ..Default::default()
        };
        let mut solver = DirectSparseSolver::<CpuRuntime>::new(&config);
        for round in 0..200 {
            let n = 6;
            let mut m = vec![0.0; n * n];
            for (k, v) in m.iter_mut().enumerate() {
                // A shifted diagonal keeps the matrix regular.
                if (k / n + 1) % n == k % n {
                    *v = 5.0 + random();
                } else if random() < 0.25 {
                    *v = random() - 0.5;
                }
            }
            let want: Vec<f64> = (0..n).map(|_| random()).collect();
            let b: Vec<f64> = m
                .chunks(n)
                .map(|row| row.iter().zip(&want).map(|(a, x)| a * x).sum())
                .collect();
            let x = solver.solve(&c, &t(&m, &[n, n]), &line(&b)).unwrap();
            close(&v(&x), &want, 1e-9, &format!("sparse system {round}"));
        }
    }

    // Heat in a rod whose coupling only starts to act once it has moved.
    let n = 8;
    let f = |_t: &D, y: &D, c: &CpuClient| {
        let inner = |i| dual_narrow(y, 0, i, n - 1);
        let step = dual_sub(&inner(1)?, &inner(0)?, c)?;
        let flow = dual_mul_scalar(&dual_mul(&dual_square(&step, c)?, &step, c)?, 500.0, c)?;
        let zero = Tensor::zeros(&[1], numr::dtype::DType::F64, &CpuDevice::new())?;
        let pad = |first: bool| -> Result<D> {
            let join = |v: &T| {
                if first {
                    c.cat(&[&zero, v], 0)
                } else {
                    c.cat(&[v, &zero], 0)
                }
            };
            let tangent = flow.tangent().map(join).transpose()?;
            Ok(D::new(join(flow.primal())?, tangent))
        };
        dual_sub(&pad(false)?, &pad(true)?, c)
    };
    let mut start = vec![0.0; n];
    start[0] = 1.0;
    let options = ODEOptions::with_tolerances(1e-7, 1e-9);
    let run = |sparse: Option<SparseSolverStrategy>, radau: bool| {
        let mut config = solvr::integrate::ode::SparseJacobianConfig::default();
        if let Some(strategy) = sparse {
            config.enabled = true;
            config.solver_strategy = strategy;
        }
        let y0 = line(&start);
        let s = if radau {
            let radau = RadauOptions::default().with_sparse_jacobian(config);
            c.solve_ivp_radau(f, [0.0, 2.0], &y0, &options, &radau)
        } else {
            let bdf = BDFOptions::default().with_sparse_jacobian(config);
            c.solve_ivp_bdf(f, [0.0, 2.0], &y0, &options, &bdf)
        }
        .unwrap();
        assert!(s.success, "{:?}", s.message);
        s.y_final_vec()
    };
    let want = run(None, true);
    assert!((want.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    for strategy in [
        SparseSolverStrategy::DirectLU,
        SparseSolverStrategy::Gmres,
        SparseSolverStrategy::Auto,
    ] {
        for radau in [false, true] {
            let got = run(Some(strategy), radau);
            close(
                &got,
                &want,
                1e-5,
                &format!("rod, {strategy:?}, radau {radau}"),
            );
        }
    }
}

#[test]
fn gradients_by_the_adjoint_match_their_formulas() {
    use numr::autograd::{Var, var_mul, var_narrow, var_sub, var_sum};
    use solvr::integrate::sensitivity::*;
    let c = cpu();
    // y0' = -k y0 + b with y(T) = b/k + (y0 - b/k) e^{-kT}, and J = y(T)^2.
    let f = |_t: &Var<CpuRuntime>, y: &Var<CpuRuntime>, p: &Var<CpuRuntime>, c: &CpuClient| {
        let (k, b) = (var_narrow(p, 0, 0, 1)?, var_narrow(p, 0, 1, 1)?);
        var_sub(&b, &var_mul(&k, y, c)?, c)
    };
    let g = |y: &Var<CpuRuntime>, c: &CpuClient| var_sum(&var_mul(y, y, c)?, &[0], false, c);
    let methods = [
        ODEMethod::RK23,
        ODEMethod::RK45,
        ODEMethod::DOP853,
        ODEMethod::BDF,
        ODEMethod::Radau,
        ODEMethod::LSODA,
    ];
    for (k, b, end) in [(0.8, 0.3, 2.0), (400.0, 100.0, 1.0)] {
        for forward in methods {
            for backward in methods {
                let sens = SensitivityOptions::default()
                    .with_adjoint_tolerances(1e-7, 1e-10)
                    .with_adjoint_method(backward);
                let s = c
                    .adjoint_sensitivity(
                        f,
                        g,
                        [0.0, end],
                        &line(&[2.0]),
                        &line(&[k, b]),
                        &ODEOptions::with_tolerances(1e-8, 1e-10).method(forward),
                        &sens,
                    )
                    .unwrap_or_else(|e| panic!("{forward:?} and {backward:?} at {k}: {e}"));
                let (rest, decay) = (b / k, (-k * end).exp());
                let y = rest + (2.0 - rest) * decay;
                let by_k = -rest / k * (1.0 - decay) - (2.0 - rest) * end * decay;
                let want = [2.0 * y * by_k, 2.0 * y * (1.0 - decay) / k];
                let size = want[0].abs().max(want[1].abs());
                close(
                    &v(&s.gradient),
                    &want,
                    2e-5 * size,
                    &format!("gradient at {k} by {forward:?} and {backward:?}"),
                );
            }
        }
    }
}

#[test]
fn inconsistent_starts_are_corrected() {
    let c = cpu();
    // y0' = y1 and 0 = y1 + 3 y0 with a wrong y1 and no y0'.
    let f = |_t: &D, y: &D, yp: &D, c: &CpuClient| {
        // [[1, 0], [0, 0]] y' + [[0, -1], [3, 1]] y
        let m = |v: &[f64]| D::constant(t(v, &[2, 2]));
        let column = |v: &D| dual_reshape(v, &[2, 1]);
        let rates = dual_matmul(&m(&[1.0, 0.0, 0.0, 0.0]), &column(yp)?, c)?;
        let rest = dual_matmul(&m(&[0.0, -1.0, 3.0, 1.0]), &column(y)?, c)?;
        dual_reshape(&dual_add(&rates, &rest, c)?, &[2])
    };
    let types = vec![DAEVariableType::Differential, DAEVariableType::Algebraic];
    for options in [
        DAEOptions::default(),
        DAEOptions::default().with_variable_types(types),
    ] {
        for end in [1.5, -1.5] {
            let s = c
                .solve_dae(
                    f,
                    [0.0, end],
                    &line(&[2.0, 9.0]),
                    &line(&[0.0, 0.0]),
                    &ODEOptions::with_tolerances(1e-8, 1e-10),
                    &options.clone().with_return_yp(true),
                )
                .unwrap();
            for (k, time) in v(&s.t).iter().enumerate() {
                let y = 2.0 * (-3.0 * time).exp();
                let row = |t: &T| v(t)[2 * k..2 * k + 2].to_vec();
                close(&row(&s.y), &[y, -3.0 * y], 1e-5 * y.max(1.0), "dae state");
                let rate = row(s.yp.as_ref().unwrap())[0];
                close(&[rate], &[-3.0 * y], 1e-3 * y.max(1.0), "dae rate");
            }
        }
    }
}
