//! Linear, quadratic, conic and constrained programs, root systems and fits
//! against exhaustive answers or the conditions that define an optimum.

use numr::prelude::{CpuClient, CpuDevice, CpuRuntime, Tensor};
use solvr::optimize::conic::*;
use solvr::optimize::constrained::*;
use solvr::optimize::global::*;
use solvr::optimize::linprog::*;
use solvr::optimize::roots::*;
use solvr::optimize::*;

type T = Tensor<CpuRuntime>;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
    fn whole(&mut self, low: i64, high: i64) -> f64 {
        (low + self.below((high - low + 1) as usize) as i64) as f64
    }
}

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

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[track_caller]
fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{what}: element {i} is {g}, expected {w}\ngot  {got:?}\nwant {want:?}"
        );
    }
}

/// Solve a small square system, or `None` if it is singular.
#[allow(clippy::needless_range_loop)]
fn solve(rows: &[Vec<f64>], rhs: &[f64]) -> Option<Vec<f64>> {
    let n = rhs.len();
    let mut a: Vec<Vec<f64>> = rows
        .iter()
        .zip(rhs)
        .map(|(r, &b)| [r.clone(), vec![b]].concat())
        .collect();
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs()))?;
        if a[p][k].abs() < 1e-9 {
            return None;
        }
        a.swap(k, p);
        for i in (0..n).filter(|&i| i != k) {
            let m = a[i][k] / a[k][k];
            for j in k..=n {
                a[i][j] -= m * a[k][j];
            }
        }
    }
    Some((0..n).map(|i| a[i][n] / a[i][i]).collect())
}

/// Every way to choose `k` of `0..n`.
fn choices(n: usize, k: usize) -> Vec<Vec<usize>> {
    (0u32..1 << n)
        .filter(|b| b.count_ones() as usize == k)
        .map(|b| (0..n).filter(|i| b >> i & 1 == 1).collect())
        .collect()
}

#[test]
fn linear_programs_end_at_the_best_vertex() {
    let (c, mut r) = (cpu(), Rng(1));
    let (mut solved, mut refused) = (0, 0);
    for round in 0..400 {
        let (n, m, e) = (1 + r.below(3), r.below(4), r.below(2));
        let e = e.min(n - 1);
        let cost: Vec<f64> = (0..n).map(|_| r.whole(-5, 5)).collect();
        let a: Vec<Vec<f64>> = (0..m)
            .map(|_| (0..n).map(|_| r.whole(-4, 5)).collect())
            .collect();
        let b: Vec<f64> = (0..m).map(|_| r.whole(-3, 10)).collect();
        let ae: Vec<Vec<f64>> = (0..e)
            .map(|_| (0..n).map(|_| r.whole(-2, 4)).collect())
            .collect();
        let be: Vec<f64> = (0..e).map(|_| r.whole(0, 6)).collect();
        let low: Vec<f64> = (0..n)
            .map(|_| if round % 3 == 0 { r.whole(-4, 1) } else { 0.0 })
            .collect();
        let high: Vec<f64> = low.iter().map(|l| l + r.whole(0, 7)).collect();

        // All planes, each as `row . x <= bound`.
        let mut planes: Vec<(Vec<f64>, f64)> = a.iter().cloned().zip(b.iter().copied()).collect();
        for i in 0..n {
            let unit = |s: f64| {
                (0..n)
                    .map(|j| if i == j { s } else { 0.0 })
                    .collect::<Vec<_>>()
            };
            planes.push((unit(1.0), high[i]));
            planes.push((unit(-1.0), -low[i]));
        }
        let mut best = f64::INFINITY;
        for pick in choices(planes.len(), n - e) {
            let rows: Vec<Vec<f64>> = ae
                .iter()
                .cloned()
                .chain(pick.iter().map(|&i| planes[i].0.clone()))
                .collect();
            let rhs: Vec<f64> = be
                .iter()
                .copied()
                .chain(pick.iter().map(|&i| planes[i].1))
                .collect();
            if let Some(x) = solve(&rows, &rhs)
                && planes.iter().all(|(p, b)| dot(p, &x) <= b + 1e-7)
            {
                best = best.min(dot(&cost, &x));
            }
        }
        // With a dependent equality no vertex is found although points may exist.
        if best.is_infinite() && ae.iter().any(|row| row.iter().all(|&a| a == 0.0)) {
            continue;
        }

        let some =
            |rows: &[Vec<f64>]| (!rows.is_empty()).then(|| t(&rows.concat(), &[rows.len(), n]));
        let vector = |v: &[f64]| (!v.is_empty()).then(|| line(v));
        let constraints = LinProgTensorConstraints {
            a_ub: some(&a),
            b_ub: vector(&b),
            a_eq: some(&ae),
            b_eq: vector(&be),
            lower_bounds: Some(line(&low)),
            upper_bounds: Some(line(&high)),
        };
        let what = format!(
            "round {round}: min {cost:?} s.t. {a:?} <= {b:?}, {ae:?} = {be:?}, {low:?} to {high:?}"
        );
        match c.linprog(&line(&cost), &constraints, &LinProgOptions::default()) {
            Ok(s) if s.success => {
                let x = v(&s.x);
                assert!(best.is_finite(), "{what}: no point exists, got {x:?}");
                assert!(
                    (s.fun - best).abs() < 1e-6,
                    "{what}: {} at {x:?}, best {best}",
                    s.fun
                );
                assert!((dot(&cost, &x) - best).abs() < 1e-6, "{what}: {x:?}");
                assert!(
                    planes.iter().all(|(p, b)| dot(p, &x) <= b + 1e-6),
                    "{what}: {x:?} breaks a bound"
                );
                assert!(
                    ae.iter()
                        .zip(&be)
                        .all(|(p, b)| (dot(p, &x) - b).abs() < 1e-6),
                    "{what}: {x:?}"
                );
                solved += 1;
            }
            other => {
                let why = other.map(|s| s.message);
                assert!(best.is_infinite(), "{what}: {why:?}, best {best}");
                refused += 1;
            }
        }

        // The same with whole numbers.
        let mut best = f64::INFINITY;
        let mut x = low.clone();
        'all: loop {
            if planes.iter().all(|(p, b)| dot(p, &x) <= b + 1e-9)
                && ae.iter().zip(&be).all(|(p, b)| dot(p, &x) == *b)
            {
                best = best.min(dot(&cost, &x));
            }
            for i in 0..=n {
                if i == n {
                    break 'all;
                }
                x[i] += 1.0;
                if x[i] <= high[i] {
                    break;
                }
                x[i] = low[i];
            }
        }
        match c.milp(
            &line(&cost),
            &constraints,
            &line(&vec![1.0; n]),
            &MilpOptions::default(),
        ) {
            Ok(s) if s.success => assert!(
                (s.fun - best).abs() < 1e-5,
                "whole {what}: {} at {:?}, best {best}",
                s.fun,
                v(&s.x)
            ),
            other => assert!(
                best.is_infinite(),
                "whole {what}: {:?}, best {best}",
                other.map(|s| s.message)
            ),
        }
    }
    assert!(
        solved > 100 && refused > 20,
        "{solved} solved, {refused} without a solution"
    );
    // Without an upper bound the cost falls for ever.
    let open = LinProgTensorConstraints {
        a_ub: Some(t(&[1.0, -1.0], &[1, 2])),
        b_ub: Some(line(&[1.0])),
        a_eq: None,
        b_eq: None,
        lower_bounds: None,
        upper_bounds: None,
    };
    assert!(
        !c.linprog(&line(&[-1.0, -1.0]), &open, &LinProgOptions::default())
            .is_ok_and(|s| s.success)
    );
}

#[test]
fn quadratic_programs_meet_the_optimality_conditions() {
    let (c, mut r) = (cpu(), Rng(2));
    for round in 0..200 {
        let (n, m) = (2 + r.below(3), r.below(5));
        let e = r.below(2);
        let g: Vec<f64> = (0..n * n).map(|_| r.whole(-3, 3)).collect();
        let q: Vec<f64> = (0..n * n)
            .map(|k| {
                (0..n)
                    .map(|l| g[k / n * n + l] * g[k % n * n + l])
                    .sum::<f64>()
                    + f64::from(k / n == k % n)
            })
            .collect();
        let cost: Vec<f64> = (0..n).map(|_| r.whole(-6, 6)).collect();
        let a: Vec<f64> = (0..m * n).map(|_| r.whole(-3, 3)).collect();
        let ae: Vec<f64> = (0..e * n).map(|_| r.whole(1, 3)).collect();
        // Bounds that a known point meets.
        let inside: Vec<f64> = (0..n).map(|_| r.whole(-2, 2)).collect();
        let b: Vec<f64> = (0..m)
            .map(|i| dot(&a[i * n..][..n], &inside) - r.whole(0, 2))
            .collect();
        let be: Vec<f64> = (0..e).map(|i| dot(&ae[i * n..][..n], &inside)).collect();
        for method in [QpMethod::ActiveSet, QpMethod::InteriorPoint] {
            let what = format!(
                "round {round} {method:?} q {q:?} c {cost:?} a {a:?} b {b:?} ae {ae:?} be {be:?}"
            );
            let options = QpOptions {
                method,
                ..Default::default()
            };
            let (am, bm) = (t(&a, &[m, n]), line(&b));
            let (aem, bem) = (t(&ae, &[e, n]), line(&be));
            let s = c
                .solve_qp(
                    &t(&q, &[n, n]),
                    &line(&cost),
                    (e > 0).then_some(&aem),
                    (e > 0).then_some(&bem),
                    (m > 0).then_some(&am),
                    (m > 0).then_some(&bm),
                    &options,
                )
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(s.converged, "{what}");
            let x = v(&s.x);
            let y = s.dual_eq.as_ref().map(v).unwrap_or_default();
            let z = s.dual_ineq.as_ref().map(v).unwrap_or_default();
            assert_eq!((y.len(), z.len()), (e, m), "{what}");
            for i in 0..n {
                let slope = dot(&q[i * n..][..n], &x)
                    + cost[i]
                    + (0..e).map(|k| ae[k * n + i] * y[k]).sum::<f64>()
                    - (0..m).map(|k| a[k * n + i] * z[k]).sum::<f64>();
                assert!(slope.abs() < 1e-5, "{what}: slope {slope} at {x:?}");
            }
            for k in 0..m {
                let slack = dot(&a[k * n..][..n], &x) - b[k];
                assert!(
                    slack > -1e-6 && z[k] > -1e-6 && (slack * z[k]).abs() < 1e-5,
                    "{what}: row {k} slack {slack} weight {}",
                    z[k]
                );
            }
            for k in 0..e {
                assert!((dot(&ae[k * n..][..n], &x) - be[k]).abs() < 1e-6, "{what}");
            }
            let fun = (0..n)
                .map(|i| x[i] * dot(&q[i * n..][..n], &x))
                .sum::<f64>()
                / 2.0
                + dot(&cost, &x);
            assert!(
                (s.fun - fun).abs() < 1e-7 * (1.0 + fun.abs()),
                "{what}: fun {} is {fun}",
                s.fun
            );
        }
    }
}

#[test]
fn cone_programs_reach_known_optima() {
    let (c, mut r) = (cpu(), Rng(3));
    for _ in 0..30 {
        // The lowest point of a ball: centre - radius * c / |c|.
        let n = 2 + r.below(3);
        let cost: Vec<f64> = (0..n).map(|_| r.whole(1, 5)).collect();
        let centre: Vec<f64> = (0..n).map(|_| r.whole(-3, 3)).collect();
        let radius = r.whole(1, 4);
        let eye: Vec<f64> = (0..n * n).map(|k| f64::from(k / n == k % n)).collect();
        let ball = SocConstraint {
            a: t(&eye, &[n, n]),
            b: line(&centre.iter().map(|c| -c).collect::<Vec<_>>()),
            c: line(&vec![0.0; n]),
            d: radius,
        };
        let s = c
            .solve_socp(&line(&cost), &[ball], &SocpOptions::default())
            .unwrap();
        let length = dot(&cost, &cost).sqrt();
        let want: Vec<f64> = centre
            .iter()
            .zip(&cost)
            .map(|(x, c)| x - radius * c / length)
            .collect();
        assert!(s.converged);
        close(&v(&s.x), &want, 1e-4, "the lowest point of a ball");
        close(
            &[s.fun],
            &[dot(&centre, &cost) - radius * length],
            1e-5,
            "its height",
        );

        // The smallest eigenvalue: min <C, X> with trace X = 1.
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let x = r.whole(-4, 4);
                (m[i * n + j], m[j * n + i]) = (x, x);
            }
        }
        let s = c
            .solve_sdp(
                &t(&m, &[n, n]),
                &[t(&eye, &[n, n])],
                &line(&[1.0]),
                &SdpOptions::default(),
            )
            .unwrap();
        // Power iteration on a shifted matrix.
        let mut x: Vec<f64> = (0..n).map(|i| 1.0 + i as f64 * 0.37).collect();
        let mut low = 0.0;
        for _ in 0..20000 {
            let y: Vec<f64> = (0..n)
                .map(|i| 30.0 * x[i] - dot(&m[i * n..][..n], &x))
                .collect();
            let l = dot(&y, &y).sqrt();
            low = 30.0 - l / dot(&x, &x).sqrt();
            x = y.iter().map(|y| y / l).collect();
        }
        assert!(s.converged, "{m:?}");
        close(
            &[s.fun],
            &[low],
            1e-5,
            &format!("smallest eigenvalue of {m:?}"),
        );
    }
}

#[test]
fn constrained_minimisers_agree_with_theory() {
    let c = cpu();
    let bounds = Bounds::default();
    let options = ConstrainedOptions {
        max_iter: 2000,
        ..Default::default()
    };
    // The nearest point of a disc of radius 1 to (2, 1).
    let near = |x: &T| {
        let x = v(x);
        Ok((x[0] - 2.0).powi(2) + (x[1] - 1.0).powi(2))
    };
    let disc = |x: &T| {
        let x = v(x);
        Ok(line(&[1.0 - x[0] * x[0] - x[1] * x[1]]))
    };
    // The point on x + y = 1 nearest to it.
    let row = |x: &T| {
        let x = v(x);
        Ok(line(&[x[0] + x[1] - 1.0]))
    };
    let l = 5f64.sqrt();
    let start = line(&[0.1, 0.2]);
    for (what, kind, fun, want) in [
        (
            "disc",
            ConstraintType::Inequality,
            &disc as &dyn Fn(&T) -> numr::error::Result<T>,
            [2.0 / l, 1.0 / l],
        ),
        ("line", ConstraintType::Equality, &row, [1.0, 0.0]),
    ] {
        for method in 0..3 {
            let rule = Constraint {
                kind: match kind {
                    ConstraintType::Equality => ConstraintType::Equality,
                    _ => ConstraintType::Inequality,
                },
                fun,
                jac: None,
            };
            let (name, s) = match method {
                0 => ("slsqp", c.slsqp(near, &start, &[rule], &bounds, &options)),
                1 => (
                    "trust-constr",
                    c.trust_constr(near, &start, &[rule], &bounds, &options),
                ),
                _ => ("cobyla", c.cobyla(near, &start, &[rule], &bounds, &options)),
            };
            let s = s.unwrap_or_else(|e| panic!("{name} on the {what}: {e}"));
            close(
                &v(&s.x),
                &want,
                2e-4,
                &format!("{name} on the {what}, {}", s.message),
            );
        }
    }
    // Bounds alone: the corner of a box.
    let boxed = Bounds {
        lower: Some(line(&[-1.0, -1.0])),
        upper: Some(line(&[1.5, 0.25])),
    };
    for method in 0..3 {
        let (name, s) = match method {
            0 => ("slsqp", c.slsqp(near, &start, &[], &boxed, &options)),
            1 => (
                "trust-constr",
                c.trust_constr(near, &start, &[], &boxed, &options),
            ),
            _ => ("cobyla", c.cobyla(near, &start, &[], &boxed, &options)),
        };
        close(
            &v(&s.unwrap().x),
            &[1.5, 0.25],
            2e-4,
            &format!("{name} in a box"),
        );
    }
}

#[test]
fn systems_and_fits_reach_their_solutions() {
    let c = cpu();
    // x^2 + y^2 = 4, x y = 1, near (1.9, 0.5).
    let f = |x: &T| {
        let x = v(x);
        Ok(line(&[x[0] * x[0] + x[1] * x[1] - 4.0, x[0] * x[1] - 1.0]))
    };
    let want = [
        (6f64.sqrt() + 2f64.sqrt()) / 2.0,
        (6f64.sqrt() - 2f64.sqrt()) / 2.0,
    ];
    let start = line(&[1.6, 0.8]);
    let options = RootOptions::default();
    for (name, s) in [
        ("newton", c.newton_system(f, &start, &options)),
        ("broyden", c.broyden1(f, &start, &options)),
        (
            "levenberg-marquardt",
            c.levenberg_marquardt(f, &start, &options),
        ),
        ("powell hybrid", c.powell_hybrid(f, &start, &options)),
    ] {
        let s = s.unwrap_or_else(|e| panic!("{name}: {e}"));
        close(&v(&s.x), &want, 1e-6, name);
        assert!(s.converged, "{name}");
    }
    let cosine = |x: &T| Ok(line(&v(x).iter().map(|x| x.cos()).collect::<Vec<_>>()));
    let s = c
        .anderson(cosine, &line(&[0.2, 1.3]), &AndersonOptions::default())
        .unwrap();
    close(&v(&s.x), &[0.739_085_133_215_16; 2], 1e-7, "anderson");

    // a exp(-b x) + d through exact samples.
    let at: Vec<f64> = (0..20).map(|i| i as f64 / 5.0).collect();
    let y: Vec<f64> = at.iter().map(|x| 2.5 * (-1.3 * x).exp() + 0.5).collect();
    let miss = |p: &T| {
        let p = v(p);
        Ok(line(
            &at.iter()
                .zip(&y)
                .map(|(x, y)| p[0] * (-p[1] * x).exp() + p[2] - y)
                .collect::<Vec<_>>(),
        ))
    };
    let start = line(&[1.0, 1.0, 0.0]);
    let options = LeastSquaresOptions {
        f_tol: 1e-14,
        x_tol: 1e-12,
        g_tol: 1e-12,
        ..Default::default()
    };
    close(
        &v(&c.leastsq(miss, &start, &options).unwrap().x),
        &[2.5, 1.3, 0.5],
        1e-5,
        "leastsq",
    );
    close(
        &v(&c.least_squares(miss, &start, None, &options).unwrap().x),
        &[2.5, 1.3, 0.5],
        1e-5,
        "least_squares",
    );
    // Held at a bound, the others adapt: the fit of a line through (0, 1) (1, 2) (2, 4)
    // with a slope of at most 1 has the mean 7/3 - 1 at 0.
    let slope = |p: &T| {
        let p = v(p);
        Ok(line(&[
            p[1] - 1.0,
            p[0] + p[1] - 2.0,
            2.0 * p[0] + p[1] - 4.0,
        ]))
    };
    let (low, high) = (line(&[-5.0, -5.0]), line(&[1.0, 5.0]));
    let s = c
        .least_squares(slope, &line(&[0.0, 0.0]), Some((&low, &high)), &options)
        .unwrap();
    close(&v(&s.x), &[1.0, 4.0 / 3.0], 1e-5, "a bounded fit");
}

#[test]
fn global_searches_leave_local_minima() {
    let c = cpu();
    // Rastrigin: about 100 local minima in this box, the lowest at (0.5, -0.25).
    let f = |x: &T| {
        let x = v(x);
        Ok([x[0] - 0.5, x[1] + 0.25]
            .iter()
            .map(|x| x * x - 10.0 * (2.0 * std::f64::consts::PI * x).cos() + 10.0)
            .sum())
    };
    let (low, high) = (line(&[-5.0, -5.0]), line(&[5.0, 5.0]));
    let options = GlobalOptions {
        seed: Some(7),
        ..Default::default()
    };
    let s = c.differential_evolution(f, &low, &high, &options).unwrap();
    close(&v(&s.x), &[0.5, -0.25], 1e-3, "differential evolution");
    let s = c.dual_annealing(f, &low, &high, &options).unwrap();
    close(&v(&s.x), &[0.5, -0.25], 1e-3, "dual annealing");
    let s = c.shgo(f, &low, &high, &options).unwrap();
    close(&v(&s.x), &[0.5, -0.25], 1e-3, "shgo");
    let s = c
        .basinhopping(f, &line(&[3.0, 3.0]), &low, &high, &options)
        .unwrap();
    close(&v(&s.x), &[0.5, -0.25], 1e-3, "basin hopping");
}

#[test]
fn searches_repeat_with_a_seed_and_reach_negative_minima() {
    let c = cpu();
    // Styblinski-Tang: four valleys, the lowest near (-2.9035, -2.9035) at -78.33.
    let f = |x: &T| {
        Ok(v(x)
            .iter()
            .map(|x| (x.powi(4) - 16.0 * x * x + 5.0 * x) / 2.0)
            .sum())
    };
    let (low, high) = (line(&[-5.0, -5.0]), line(&[5.0, 5.0]));
    let want = [-2.903_534; 2];
    let start = line(&[4.0, 4.0]);
    for seed in 0..5 {
        let options = GlobalOptions {
            seed: Some(seed),
            ..Default::default()
        };
        let run = || {
            [
                c.differential_evolution(f, &low, &high, &options)
                    .unwrap()
                    .x,
                c.dual_annealing(f, &low, &high, &options).unwrap().x,
                c.basinhopping(f, &start, &low, &high, &options).unwrap().x,
                c.shgo(f, &low, &high, &options).unwrap().x,
                c.simulated_annealing(f, &low, &high, &options).unwrap().x,
            ]
            .map(|x| v(&x))
        };
        let (first, again) = (run(), run());
        assert_eq!(first, again, "seed {seed}");
        for (k, x) in first.iter().enumerate() {
            let tol = if k == 4 { 2e-2 } else { 1e-4 };
            close(x, &want, tol, &format!("search {k}, seed {seed}"));
        }
    }
}

#[test]
fn hard_constrained_problems_reach_published_optima() {
    let c = cpu();
    let options = ConstrainedOptions {
        max_iter: 3000,
        ..Default::default()
    };
    // Hock and Schittkowski, problem 71.
    let f = |x: &T| {
        let x = v(x);
        Ok(x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2])
    };
    let product = |x: &T| Ok(line(&[v(x).iter().product::<f64>() - 25.0]));
    let squares = |x: &T| Ok(line(&[v(x).iter().map(|x| x * x).sum::<f64>() - 40.0]));
    let rules = || {
        [
            Constraint {
                kind: ConstraintType::Inequality,
                fun: &product,
                jac: None,
            },
            Constraint {
                kind: ConstraintType::Equality,
                fun: &squares,
                jac: None,
            },
        ]
    };
    let bounds = Bounds {
        lower: Some(line(&[1.0; 4])),
        upper: Some(line(&[5.0; 4])),
    };
    let start = line(&[1.0, 5.0, 5.0, 1.0]);
    // Rosenbrock's valley inside a disc of radius sqrt 2 around the origin, optimum on its edge,
    // and the same with a disc that cuts the valley off.
    let valley = |x: &T| {
        let x = v(x);
        Ok((1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2))
    };
    let small = |x: &T| Ok(line(&[1.0 - v(x).iter().map(|x| x * x).sum::<f64>()]));
    let disc = || {
        [Constraint {
            kind: ConstraintType::Inequality,
            fun: &small,
            jac: None,
        }]
    };
    let nothing = Bounds::default();
    let from = line(&[-0.5, 0.5]);
    // Two constraints that no point meets.
    let never = |x: &T| Ok(line(&[-1.0 - v(x)[0] * v(x)[0]]));
    let impossible = || {
        [Constraint {
            kind: ConstraintType::Inequality,
            fun: &never,
            jac: None,
        }]
    };
    for method in 0..3 {
        let name = ["slsqp", "trust-constr", "cobyla"][method];
        let run = |f: &dyn Fn(&T) -> numr::error::Result<f64>,
                   x: &T,
                   r: &[Constraint<'_, CpuRuntime>],
                   b: &Bounds<CpuRuntime>| {
            match method {
                0 => c.slsqp(f, x, r, b, &options),
                1 => c.trust_constr(f, x, r, b, &options),
                _ => c.cobyla(f, x, r, b, &options),
            }
            .unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        let s = run(&f, &start, &rules(), &bounds);
        let what = format!(
            "{name}: {} after {} steps, {} evaluations",
            s.message, s.iterations, s.nfev
        );
        close(&[s.fun], &[17.014_017_3], 1e-5, &what);
        close(
            &v(&s.x),
            &[1.0, 4.742_999_6, 3.821_149_9, 1.379_408_3],
            1e-3,
            &what,
        );
        assert!(s.converged, "{what}");
        let s = run(&valley, &from, &disc(), &nothing);
        let what = format!(
            "{name} in the valley: {} after {} steps, {} evaluations",
            s.message, s.iterations, s.nfev
        );
        close(&v(&s.x), &[0.786_415_1, 0.617_698_3], 1e-3, &what);
        assert!(s.converged, "{what}");
        let s = run(&valley, &from, &impossible(), &nothing);
        assert!(
            !s.converged,
            "{name} claims to meet the impossible: {}",
            s.message
        );
        assert!(s.constraint_violation >= 1.0);
    }
}

#[test]
fn cone_programs_with_endless_sets_are_solved_or_called_unbounded() {
    let c = cpu();
    // Half planes `a . x + d >= 0` as cones without a left-hand side.
    let half = |a: &[f64], d: f64| SocConstraint {
        a: t(&vec![0.0; a.len()], &[1, a.len()]),
        b: line(&[0.0]),
        c: line(a),
        d,
    };
    let solve = |cost: &[f64], cones: &[SocConstraint<CpuRuntime>]| {
        c.solve_socp(&line(cost), cones, &SocpOptions::default())
    };
    // The solutions of the first two form an endless ray, and x + y only has to
    // stay above |x - y| in the third.
    let quadrant = [half(&[1.0, 0.0], -2.0), half(&[0.0, 1.0], -3.0)];
    let s = solve(&[0.0, 1.0], &quadrant).unwrap();
    assert!(s.converged);
    close(&[s.fun], &[3.0], 1e-5, "least height over a quadrant");
    let s = solve(&[0.0, 1.0], &[half(&[0.0, 1.0], -3.0)]).unwrap();
    assert!(s.converged);
    close(&[s.fun], &[3.0], 1e-5, "least height over a half plane");
    let wedge = SocConstraint {
        a: t(&[1.0, -1.0], &[1, 2]),
        b: line(&[0.0]),
        c: line(&[1.0, 1.0]),
        d: 0.0,
    };
    let s = solve(&[1.0, 2.0], std::slice::from_ref(&wedge)).unwrap();
    assert!(s.converged);
    close(&[s.fun], &[0.0], 1e-4, "tip of a wedge");
    // Far away, but finite.
    let s = solve(&[1.0], &[half(&[1e-3], -50.0)]).unwrap();
    assert!(s.converged && (s.fun - 5e4).abs() < 0.1, "{s:?}");
    let s = solve(&[-1.0, 1.0], &quadrant).unwrap();
    assert!(!s.converged && s.fun == f64::NEG_INFINITY, "{s:?}");
    assert!(solve(&[1.0], &[half(&[1.0], -1.0), half(&[-1.0], 0.0)]).is_err());
}
