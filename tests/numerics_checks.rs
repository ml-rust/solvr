//! Interpolation, integration, differential equations and minimisation against
//! problems with a known answer.

use numr::ops::{BinaryOps, ScalarOps, UnaryOps};
use numr::prelude::{CpuClient, CpuDevice, CpuRuntime, Tensor};
use solvr::integrate::*;
use solvr::interpolate::*;
use solvr::optimize::scalar::ScalarOptions;
use solvr::optimize::*;

type T = Tensor<CpuRuntime>;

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
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{what}: element {i} is {g}, expected {w}\ngot  {got:?}\nwant {want:?}"
        );
    }
}

const KNOTS: [f64; 8] = [-1.0, -0.4, 0.1, 0.9, 1.3, 2.0, 2.2, 3.0];

fn between() -> Vec<f64> {
    (0..=60).map(|i| -1.0 + i as f64 / 15.0).collect()
}

fn cubic(x: f64) -> f64 {
    1.0 - 2.0 * x + 0.5 * x * x + 0.3 * x * x * x
}

#[test]
fn splines_reproduce_cubics() {
    let c = cpu();
    let (x, y) = (line(&KNOTS), line(&KNOTS.map(cubic)));
    let q = between();
    let want: Vec<f64> = q.iter().map(|&x| cubic(x)).collect();
    let slope = |x: f64| -2.0 + x + 0.9 * x * x;

    let fit = |coefficients: (T, T, T, T)| -> Vec<f64> {
        let [a, b, c, d] = [
            &coefficients.0,
            &coefficients.1,
            &coefficients.2,
            &coefficients.3,
        ]
        .map(v);
        q.iter()
            .map(|&x| {
                let i = (0..KNOTS.len() - 1).rfind(|&i| KNOTS[i] <= x).unwrap();
                let h = x - KNOTS[i];
                a[i] + h * (b[i] + h * (c[i] + h * d[i]))
            })
            .collect()
    };
    let clamped = SplineBoundary::Clamped {
        left: slope(-1.0),
        right: slope(3.0),
    };
    close(
        &fit(c.cubic_spline_coefficients(&x, &y, &clamped).unwrap()),
        &want,
        1e-10,
        "clamped spline",
    );
    close(
        &fit(c
            .cubic_spline_coefficients(&x, &y, &SplineBoundary::NotAKnot)
            .unwrap()),
        &want,
        1e-10,
        "not-a-knot spline",
    );

    // Two and three points.
    let x2 = line(&[1.0, 3.0]);
    let (a, b, cc, d) = c
        .cubic_spline_coefficients(
            &x2,
            &line(&[cubic(1.0), cubic(3.0)]),
            &SplineBoundary::Clamped {
                left: slope(1.0),
                right: slope(3.0),
            },
        )
        .unwrap();
    close(
        &[v(&a)[0], v(&b)[0], v(&cc)[0], v(&d)[0]],
        &[cubic(1.0), slope(1.0), 0.5 + 0.9, 0.3],
        1e-10,
        "one clamped piece",
    );
    let (_, b, cc, d) = c
        .cubic_spline_coefficients(&x2, &line(&[2.0, 5.0]), &SplineBoundary::NotAKnot)
        .unwrap();
    close(
        &[v(&b)[0], v(&cc)[0], v(&d)[0]],
        &[1.5, 0.0, 0.0],
        1e-12,
        "a line",
    );
    let x3 = [0.0, 1.0, 3.0];
    let (_, b, cc, d) = c
        .cubic_spline_coefficients(
            &line(&x3),
            &line(&x3.map(|x| 2.0 * x * x - x)),
            &SplineBoundary::NotAKnot,
        )
        .unwrap();
    close(
        &[v(&b)[0], v(&cc)[0], v(&d)[0]],
        &[-1.0, 2.0, 0.0],
        1e-12,
        "a parabola",
    );

    let q = line(&q);
    let clamped = BSplineBoundary::Clamped {
        left: slope(-1.0),
        right: slope(3.0),
    };
    for (what, edge) in [
        ("clamped", clamped),
        ("not-a-knot", BSplineBoundary::NotAKnot),
    ] {
        let s = c.make_interp_spline(&x, &y, 3, &edge).unwrap();
        close(
            &v(&c.bspline_evaluate(&s, &q).unwrap()),
            &want,
            1e-9,
            &format!("{what} b-spline"),
        );
        let first: Vec<f64> = between().iter().map(|&x| slope(x)).collect();
        close(
            &v(&c.bspline_derivative(&s, &q, 1).unwrap()),
            &first,
            1e-8,
            &format!("{what} b-spline slope"),
        );
        let second: Vec<f64> = between().iter().map(|&x| 1.0 + 1.8 * x).collect();
        close(
            &v(&c.bspline_derivative(&s, &q, 2).unwrap()),
            &second,
            1e-7,
            &format!("{what} b-spline second derivative"),
        );
        let area = |x: f64| x - x * x + x.powi(3) / 6.0 + 0.075 * x.powi(4);
        for (a, b) in [(-1.0, 3.0), (-0.3, 1.9), (1.5, 1.6), (2.5, 0.0)] {
            close(
                &v(&c.bspline_integrate(&s, a, b).unwrap()),
                &[area(b) - area(a)],
                1e-8,
                &format!("{what} b-spline integral {a} {b}"),
            );
        }
    }
    // A natural spline has no curvature at its ends and passes through the data.
    let s = c
        .make_interp_spline(&x, &y, 3, &BSplineBoundary::Natural)
        .unwrap();
    close(
        &v(&c.bspline_evaluate(&s, &x).unwrap()),
        &KNOTS.map(cubic),
        1e-9,
        "natural b-spline",
    );
    close(
        &v(&c.bspline_derivative(&s, &line(&[-1.0, 3.0]), 2).unwrap()),
        &[0.0, 0.0],
        1e-8,
        "natural ends",
    );
    for degree in 1..6 {
        let s = c
            .make_interp_spline(&x, &y, degree, &BSplineBoundary::NotAKnot)
            .unwrap();
        close(
            &v(&c.bspline_evaluate(&s, &x).unwrap()),
            &KNOTS.map(cubic),
            1e-8,
            &format!("degree {degree}"),
        );
    }
}

#[test]
fn slopes_match_their_formulas() {
    let c = cpu();
    let y = [0.0, 1.0, 1.5, 1.2, 1.2, 3.0, 4.0, 4.1];
    let h: Vec<f64> = KNOTS.windows(2).map(|x| x[1] - x[0]).collect();
    let d: Vec<f64> = (0..7).map(|i| (y[i + 1] - y[i]) / h[i]).collect();
    // Fritsch and Butland's weighted harmonic mean inside.
    let got = v(&c.pchip_slopes(&line(&KNOTS), &line(&y)).unwrap());
    for i in 1..7 {
        let want = if d[i - 1] * d[i] <= 0.0 {
            0.0
        } else {
            let (a, b) = (2.0 * h[i] + h[i - 1], h[i] + 2.0 * h[i - 1]);
            (a + b) / (a / d[i - 1] + b / d[i])
        };
        assert!(
            (got[i] - want).abs() < 1e-10,
            "pchip slope {i}: {} {want}",
            got[i]
        );
    }
    // Akima, with the slopes beyond the ends extrapolated linearly.
    let mut m = vec![0.0; 2];
    m.extend(&d);
    m[1] = 2.0 * m[2] - m[3];
    m[0] = 2.0 * m[1] - m[2];
    m.push(2.0 * m[8] - m[7]);
    m.push(2.0 * m[9] - m[8]);
    let want: Vec<f64> = (0..8)
        .map(|i| {
            let (a, b) = ((m[i + 3] - m[i + 2]).abs(), (m[i + 1] - m[i]).abs());
            if a + b < 1e-12 {
                (m[i + 1] + m[i + 2]) / 2.0
            } else {
                (a * m[i + 1] + b * m[i + 2]) / (a + b)
            }
        })
        .collect();
    close(
        &v(&c.akima_slopes(&line(&KNOTS), &line(&y)).unwrap()),
        &want,
        1e-10,
        "akima slopes",
    );
}

#[test]
fn surfaces_and_scattered_fits_reproduce_their_functions() {
    let c = cpu();
    let xs = [0.0, 0.5, 1.1, 1.8, 2.5, 3.0];
    let ys = [-1.0, -0.2, 0.3, 1.0, 1.4];
    let f =
        |x: f64, y: f64| 1.0 + x - 2.0 * y + 0.5 * x * y + 0.2 * x * x * y - 0.1 * x * y.powi(3);
    let grid: Vec<f64> = xs.iter().flat_map(|&x| ys.map(|y| f(x, y))).collect();
    let s = c
        .rect_bivariate_spline_fit(
            &line(&xs),
            &line(&ys),
            &t(&grid, &[6, 5]),
            3,
            3,
            &BSplineBoundary::NotAKnot,
        )
        .unwrap();
    let (px, py) = ([0.1, 0.9, 1.7, 2.9, 3.0], [-0.9, 0.0, 0.5, 1.2, 1.4]);
    let at = |g: &dyn Fn(f64, f64) -> f64| -> Vec<f64> {
        px.iter().zip(py).map(|(&x, y)| g(x, y)).collect()
    };
    let (qx, qy) = (line(&px), line(&py));
    close(
        &v(&c.rect_bivariate_spline_evaluate(&s, &qx, &qy).unwrap()),
        &at(&f),
        1e-9,
        "surface",
    );
    let all: Vec<f64> = px.iter().flat_map(|&x| py.map(|y| f(x, y))).collect();
    close(
        &v(&c.rect_bivariate_spline_evaluate_grid(&s, &qx, &qy).unwrap()),
        &all,
        1e-9,
        "surface on a grid",
    );
    close(
        &v(&c
            .rect_bivariate_spline_partial_derivative(&s, &qx, &qy, 1, 0)
            .unwrap()),
        &at(&|x, y| 1.0 + 0.5 * y + 0.4 * x * y - 0.1 * y.powi(3)),
        1e-8,
        "d/dx",
    );
    close(
        &v(&c
            .rect_bivariate_spline_partial_derivative(&s, &qx, &qy, 1, 1)
            .unwrap()),
        &at(&|x, y| 0.5 + 0.4 * x - 0.3 * y * y),
        1e-8,
        "d2/dxdy",
    );
    let area = |x: f64, y: f64| {
        x * y + x * x * y / 2.0 - x * y * y + x * x * y * y / 8.0 + x.powi(3) * y * y / 30.0
            - x * x * y.powi(4) / 80.0
    };
    let want = area(2.0, 1.0) - area(0.3, 1.0) - area(2.0, -0.5) + area(0.3, -0.5);
    close(
        &v(&c
            .rect_bivariate_spline_integrate(&s, 0.3, 2.0, -0.5, 1.0)
            .unwrap()),
        &[want],
        1e-8,
        "volume",
    );

    let g = |x: f64, y: f64| 2.0 - x + 3.0 * y;
    let flat: Vec<f64> = xs.iter().flat_map(|&x| ys.map(|y| g(x, y))).collect();
    let query: Vec<f64> = px.iter().zip(py).flat_map(|(&x, y)| [x, y]).collect();
    let query = t(&query, &[5, 2]);
    let points: Vec<f64> = xs
        .iter()
        .flat_map(|&x| ys.iter().flat_map(move |&y| [x, y]))
        .collect();
    let points = t(&points, &[30, 2]);
    for way in [
        ExtrapolateMode::Error,
        ExtrapolateMode::Nan,
        ExtrapolateMode::Extrapolate,
    ] {
        let got = c
            .interpnd(
                &[&line(&xs), &line(&ys)],
                &t(&flat, &[6, 5]),
                &query,
                InterpNdMethod::Linear,
                way,
            )
            .unwrap();
        close(&v(&got), &at(&g), 1e-10, "linear on a grid");
    }
    let far = t(&[4.0, 2.0], &[1, 2]);
    let at_far = |way, method| {
        c.interpnd(
            &[&line(&xs), &line(&ys)],
            &t(&flat, &[6, 5]),
            &far,
            method,
            way,
        )
    };
    assert!(at_far(ExtrapolateMode::Error, InterpNdMethod::Linear).is_err());
    assert!(v(&at_far(ExtrapolateMode::Nan, InterpNdMethod::Linear).unwrap())[0].is_nan());
    assert!(v(&at_far(ExtrapolateMode::Nan, InterpNdMethod::Nearest).unwrap())[0].is_nan());
    close(
        &v(&at_far(ExtrapolateMode::Extrapolate, InterpNdMethod::Nearest).unwrap()),
        &[g(3.0, 1.4)],
        1e-12,
        "nearest beyond a grid",
    );
    let corners = c
        .interpnd(
            &[&line(&xs), &line(&ys)],
            &t(&flat, &[6, 5]),
            &t(&[0.0, -1.0, 3.0, 1.4], &[2, 2]),
            InterpNdMethod::Linear,
            ExtrapolateMode::Nan,
        )
        .unwrap();
    close(
        &v(&corners),
        &[g(0.0, -1.0), g(3.0, 1.4)],
        1e-12,
        "corners of a grid",
    );
    let got = c
        .interpnd(
            &[&line(&xs), &line(&ys)],
            &t(&flat, &[6, 5]),
            &far,
            InterpNdMethod::Linear,
            ExtrapolateMode::Extrapolate,
        )
        .unwrap();
    close(&v(&got), &[g(4.0, 2.0)], 1e-10, "linear beyond a grid");
    let got = c
        .griddata(&points, &t(&flat, &[30]), &query, ScatteredMethod::Linear)
        .unwrap();
    close(&v(&got), &at(&g), 1e-9, "linear on triangles");
    let ct = c
        .clough_tocher_fit(&points, &t(&flat, &[30]), f64::NAN)
        .unwrap();
    close(
        &v(&c.clough_tocher_evaluate(&ct, &query).unwrap()),
        &at(&g),
        1e-9,
        "clough-tocher",
    );
    for kernel in [
        RbfKernel::ThinPlateSpline,
        RbfKernel::Multiquadric,
        RbfKernel::InverseMultiquadric,
        RbfKernel::Gaussian,
        RbfKernel::Linear,
        RbfKernel::Cubic,
        RbfKernel::Quintic,
    ] {
        let name = format!("{kernel:?}");
        let m = c
            .rbf_fit(&points, &t(&grid, &[30]), kernel, None, 0.0)
            .unwrap();
        close(
            &v(&c.rbf_evaluate(&m, &points).unwrap()),
            &grid,
            1e-5,
            &format!("{name} through its points"),
        );
    }
}

#[test]
fn curves_match_their_basis() {
    let c = cpu();
    // Points on a cubic Bezier curve by de Casteljau's halving.
    let p = [[0.0, 0.0], [1.0, 2.0], [3.0, -1.0], [4.0, 1.0]];
    let flat: Vec<f64> = p.iter().flatten().copied().collect();
    let curve = BezierCurve {
        control_points: t(&flat, &[4, 2]),
        degree: 3,
    };
    let ts = [0.0, 0.2, 0.5, 0.77, 1.0];
    let bezier = |p: &[[f64; 2]], t: f64| -> [f64; 2] {
        let mut p = p.to_vec();
        while p.len() > 1 {
            p = p
                .windows(2)
                .map(|w| [0, 1].map(|k| w[0][k] * (1.0 - t) + w[1][k] * t))
                .collect();
        }
        p[0]
    };
    let want: Vec<f64> = ts.iter().flat_map(|&t| bezier(&p, t)).collect();
    close(
        &v(&c.bezier_evaluate(&curve, &line(&ts)).unwrap()),
        &want,
        1e-12,
        "bezier",
    );
    let hodograph: Vec<[f64; 2]> = p
        .windows(2)
        .map(|w| [0, 1].map(|k| 3.0 * (w[1][k] - w[0][k])))
        .collect();
    let slope: Vec<f64> = ts.iter().flat_map(|&t| bezier(&hodograph, t)).collect();
    close(
        &v(&c.bezier_derivative(&curve, &line(&ts), 1).unwrap()),
        &slope,
        1e-12,
        "bezier slope",
    );
    let (left, right) = c.bezier_subdivide(&curve, 0.3).unwrap();
    for u in ts {
        close(
            &v(&c.bezier_evaluate(&left, &line(&[u])).unwrap()),
            &bezier(&p, 0.3 * u),
            1e-12,
            "left half",
        );
        close(
            &v(&c.bezier_evaluate(&right, &line(&[u])).unwrap()),
            &bezier(&p, 0.3 + 0.7 * u),
            1e-12,
            "right half",
        );
    }
    // A clamped knot vector without inner knots is the same curve; so is a NURBS
    // with equal weights, and a quarter circle needs unequal ones.
    let knots = line(&[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    let b = BSplineCurve {
        control_points: t(&flat, &[4, 2]),
        knots: knots.clone(),
        degree: 3,
    };
    close(
        &v(&c.bspline_curve_evaluate(&b, &line(&ts)).unwrap()),
        &want,
        1e-12,
        "b-spline curve",
    );
    close(
        &v(&c.bspline_curve_derivative(&b, &line(&ts), 1).unwrap()),
        &slope,
        1e-11,
        "b-spline curve slope",
    );
    let n = NurbsCurve {
        control_points: t(&flat, &[4, 2]),
        weights: line(&[2.0; 4]),
        knots,
        degree: 3,
    };
    close(
        &v(&c.nurbs_curve_evaluate(&n, &line(&ts)).unwrap()),
        &want,
        1e-12,
        "nurbs",
    );
    close(
        &v(&c.nurbs_curve_derivative(&n, &line(&ts), 1).unwrap()),
        &slope,
        1e-11,
        "nurbs slope",
    );
    let arc = NurbsCurve {
        control_points: t(&[1.0, 0.0, 1.0, 1.0, 0.0, 1.0], &[3, 2]),
        weights: line(&[1.0, 0.5f64.sqrt(), 1.0]),
        knots: line(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        degree: 2,
    };
    let on = v(&c.nurbs_curve_evaluate(&arc, &line(&ts)).unwrap());
    let along = v(&c.nurbs_curve_derivative(&arc, &line(&ts), 1).unwrap());
    for (p, d) in on.chunks(2).zip(along.chunks(2)) {
        assert!(
            (p[0].hypot(p[1]) - 1.0).abs() < 1e-12,
            "on the circle {p:?}"
        );
        assert!(
            (p[0] * d[0] + p[1] * d[1]).abs() < 1e-12,
            "along the circle {p:?} {d:?}"
        );
    }
    // Inner knots, and halves that together are the curve.
    let ks = [0.0, 0.0, 0.0, 0.0, 0.4, 0.7, 1.0, 1.0, 1.0, 1.0];
    let cp: Vec<f64> = (0..12).map(|i| ((i * 7) % 5) as f64 - 2.0).collect();
    let b = BSplineCurve {
        control_points: t(&cp, &[6, 2]),
        knots: line(&ks),
        degree: 3,
    };
    fn basis(k: &[f64], i: usize, p: usize, t: f64) -> f64 {
        if p == 0 {
            return f64::from(k[i] <= t && t < k[i + 1]);
        }
        let part = |a: f64, b: f64| if b == 0.0 { 0.0 } else { a / b };
        part(t - k[i], k[i + p] - k[i]) * basis(k, i, p - 1, t)
            + part(k[i + p + 1] - t, k[i + p + 1] - k[i + 1]) * basis(k, i + 1, p - 1, t)
    }
    let value = |u: f64| -> Vec<f64> {
        (0..2)
            .map(|a| (0..6).map(|i| basis(&ks, i, 3, u) * cp[i * 2 + a]).sum())
            .collect()
    };
    let us = [0.0, 0.1, 0.39, 0.4, 0.55, 0.7, 0.99];
    let want: Vec<f64> = us.iter().flat_map(|&u| value(u)).collect();
    close(
        &v(&c.bspline_curve_evaluate(&b, &line(&us)).unwrap()),
        &want,
        1e-12,
        "b-spline with inner knots",
    );
    let h = 1e-5;
    let slope: Vec<f64> = [0.1, 0.55, 0.9]
        .iter()
        .flat_map(|&u| {
            value(u + h)
                .into_iter()
                .zip(value(u - h))
                .map(|(a, b)| (a - b) / (2.0 * h))
                .collect::<Vec<_>>()
        })
        .collect();
    close(
        &v(&c
            .bspline_curve_derivative(&b, &line(&[0.1, 0.55, 0.9]), 1)
            .unwrap()),
        &slope,
        1e-7,
        "its slope",
    );
    let bend: Vec<f64> = [0.1, 0.55, 0.9]
        .iter()
        .flat_map(|&u| {
            (0..2)
                .map(move |a| (value(u + 1e-3)[a] - 2.0 * value(u)[a] + value(u - 1e-3)[a]) / 1e-6)
                .collect::<Vec<_>>()
        })
        .collect();
    close(
        &v(&c
            .bspline_curve_derivative(&b, &line(&[0.1, 0.55, 0.9]), 2)
            .unwrap()),
        &bend,
        1e-6,
        "its second derivative",
    );
}

#[test]
fn quadrature_finds_known_areas() {
    let c = cpu();
    let x = [0.0, 0.3, 1.0, 1.1, 2.0];
    let y = x.map(|x| 3.0 * x + 1.0);
    close(
        &v(&c.trapezoid(&line(&y), &line(&x)).unwrap()),
        &[8.0],
        1e-12,
        "trapezoid",
    );
    let sum: Vec<f64> = x[1..].iter().map(|x| 1.5 * x * x + x).collect();
    close(
        &v(&c
            .cumulative_trapezoid(&line(&y), Some(&line(&x)), 1.0)
            .unwrap()),
        &sum,
        1e-12,
        "running trapezoid",
    );
    for n in [4usize, 6, 7, 10] {
        let h = 2.0 / (n - 1) as f64;
        let y: Vec<f64> = (0..n).map(|i| (i as f64 * h).powi(2)).collect();
        close(
            &v(&c.simpson(&line(&y), None, h).unwrap()),
            &[8.0 / 3.0],
            1e-11,
            "simpson on a parabola",
        );
    }
    for n in [3usize, 5, 9] {
        let h = 2.0 / (n - 1) as f64;
        let y: Vec<f64> = (0..n).map(|i| cubic(i as f64 * h)).collect();
        close(
            &v(&c.simpson(&line(&y), None, h).unwrap()),
            &[2.0 - 4.0 + 4.0 / 3.0 + 1.2],
            1e-11,
            "simpson",
        );
    }
    // Uneven spacing, an odd and an even number of points: exact for a parabola.
    for n in [5usize, 6, 8] {
        let x = &KNOTS[..n];
        let y: Vec<f64> = x.iter().map(|x| x * x - x).collect();
        let area = |x: f64| x * x * x / 3.0 - x * x / 2.0;
        close(
            &v(&c.simpson(&line(&y), Some(&line(x)), 1.0).unwrap()),
            &[area(x[n - 1]) - area(-1.0)],
            1e-10,
            &format!("simpson over {n} uneven points"),
        );
    }

    let wave = |x: &T| c.mul(&c.exp(&c.neg(x)?)?, &c.sin(&c.mul_scalar(x, 3.0)?)?);
    // -e^-x (sin 3x + 3 cos 3x) / 10
    let area = |x: f64| -(-x).exp() * ((3.0 * x).sin() + 3.0 * (3.0 * x).cos()) / 10.0;
    for (a, b) in [(0.0, 2.0), (-1.0, 4.0), (0.5, 2.0)] {
        let want = [area(b) - area(a)];
        close(
            &v(&c.fixed_quad(wave, a, b, 5).unwrap()),
            &want,
            0.2,
            "fixed quadrature",
        );
        close(
            &v(&c
                .quad(wave, a, b, &QuadOptions::default())
                .unwrap()
                .integral),
            &want,
            1e-8,
            &format!("quad {a} {b}"),
        );
        close(
            &v(&c
                .romberg(wave, a, b, &RombergOptions::default())
                .unwrap()
                .integral),
            &want,
            1e-7,
            &format!("romberg {a} {b}"),
        );
        close(
            &v(&c
                .tanh_sinh(wave, a, b, &TanhSinhOptions::default())
                .unwrap()
                .integral),
            &want,
            1e-7,
            &format!("tanh-sinh {a} {b}"),
        );
    }
}

#[test]
fn solvers_follow_known_solutions() {
    let c = cpu();
    // A swinging spring: y'' = -4 y.
    let spring = |_: &T, y: &T| {
        let y = v(y);
        Ok(line(&[y[1], -4.0 * y[0]]))
    };
    let y0 = line(&[1.0, 0.0]);
    let end = |t: f64| [(2.0 * t).cos(), -2.0 * (2.0 * t).sin()];
    for method in [ODEMethod::RK23, ODEMethod::RK45, ODEMethod::DOP853] {
        for goal in [3.0, -2.0] {
            let options = ODEOptions {
                method,
                rtol: 1e-8,
                atol: 1e-10,
                max_steps: 200_000,
                ..Default::default()
            };
            let name = format!("{method:?} to {goal}");
            let s = c.solve_ivp(spring, [0.0, goal], &y0, &options).unwrap();
            assert!(s.success, "{name}: {:?}", s.message);
            let (t, y) = (v(&s.t), v(&s.y));
            assert_eq!(*t.last().unwrap(), goal, "{name}");
            close(&y[y.len() - 2..], &end(goal), 1e-5, &name);
            for (t, y) in t.iter().zip(y.chunks(2)) {
                close(y, &end(*t), 1e-5, &format!("{name} at {t}"));
            }
        }
    }
    // Conserved energy, and the position at the end of the swing.
    let force = |q: &T| c.mul_scalar(q, -4.0);
    let options = SymplecticOptions {
        dt: 1e-3,
        ..Default::default()
    };
    for (name, s) in [
        (
            "verlet",
            c.verlet(force, [0.0, 3.0], &line(&[1.0]), &line(&[0.0]), &options),
        ),
        (
            "leapfrog",
            c.leapfrog(force, [0.0, 3.0], &line(&[1.0]), &line(&[0.0]), &options),
        ),
    ] {
        let s = s.unwrap();
        let (q, p) = (v(&s.q), v(&s.p));
        close(&[q[q.len() - 1], p[p.len() - 1]], &end(3.0), 1e-4, name);
    }
}

#[test]
fn minimisers_reach_the_minimum() {
    let c = cpu();
    let valley = |x: &T| {
        let x = v(x);
        Ok(100.0 * (x[1] - x[0] * x[0]).powi(2) + (1.0 - x[0]).powi(2))
    };
    let bowl = |x: &T| {
        let x = v(x);
        Ok(x.iter()
            .enumerate()
            .map(|(i, x)| (i + 1) as f64 * (x - i as f64).powi(2))
            .sum::<f64>()
            + 3.0)
    };
    let options = MinimizeOptions {
        max_iter: 5000,
        f_tol: 1e-14,
        x_tol: 1e-10,
        g_tol: 1e-7,
        ..Default::default()
    };
    let limited = LbfgsOptions {
        base: options.clone(),
        m: 10,
    };
    let start = line(&[-1.2, 1.0]);
    for (name, r) in [
        ("bfgs", c.bfgs(valley, &start, &options)),
        ("lbfgs", c.lbfgs(valley, &start, &limited)),
        ("nelder-mead", c.nelder_mead(valley, &start, &options)),
        ("powell", c.powell(valley, &start, &options)),
        (
            "conjugate gradient",
            c.conjugate_gradient(valley, &start, &options),
        ),
    ] {
        let r = r.unwrap();
        close(
            &v(&r.x),
            &[1.0, 1.0],
            1e-3,
            &format!(
                "{name} after {} steps, converged {}",
                r.iterations, r.converged
            ),
        );
    }
    let start = line(&[4.0, -3.0, 2.5, 9.0]);
    for (name, r) in [
        ("bfgs", c.bfgs(bowl, &start, &options)),
        ("lbfgs", c.lbfgs(bowl, &start, &limited)),
        ("nelder-mead", c.nelder_mead(bowl, &start, &options)),
        ("powell", c.powell(bowl, &start, &options)),
        (
            "conjugate gradient",
            c.conjugate_gradient(bowl, &start, &options),
        ),
    ] {
        let r = r.unwrap();
        close(
            &v(&r.x),
            &[0.0, 1.0, 2.0, 3.0],
            1e-3,
            &format!("{name} in a bowl"),
        );
        assert!((r.fun - 3.0).abs() < 1e-6 && r.converged, "{name} {r:?}");
    }

    let options = ScalarOptions::default();
    let f = |x: f64| x.cos() - x;
    let root = 0.739_085_133_215_160_6;
    close(
        &[c.bisect(f, 0.0, 1.0, &options).unwrap().root],
        &[root],
        1e-10,
        "bisection",
    );
    close(
        &[c.brentq(f, 0.0, 1.0, &options).unwrap().root],
        &[root],
        1e-10,
        "brent",
    );
    close(
        &[c.newton(f, |x| -x.sin() - 1.0, 0.2, &options).unwrap().root],
        &[root],
        1e-10,
        "newton",
    );
    let g = |x: f64| (x - 2.0).powi(4) + (x - 2.0).powi(2) + 1.0;
    for bracket in [None, Some((0.0, 1.0, 5.0)), Some((0.0, 3.5, 5.0))] {
        let r = c.minimize_scalar_brent(g, bracket, &options).unwrap();
        close(
            &[r.x],
            &[2.0],
            1e-6,
            &format!("brent's minimum from {bracket:?}"),
        );
    }
}

#[test]
fn clough_tocher_is_smooth_across_its_triangles() {
    let c = cpu();
    let mut points = vec![];
    for i in 0..5 {
        for j in 0..5 {
            let shift = ((i * 7 + j * 3) % 5) as f64 / 20.0;
            points.extend([i as f64 / 4.0 + shift, j as f64 / 4.0 - shift]);
        }
    }
    let f = |x: f64, y: f64| (3.0 * x).sin() * (2.0 * y).cos();
    let values: Vec<f64> = points.chunks(2).map(|p| f(p[0], p[1])).collect();
    let points = t(&points, &[25, 2]);
    let ct = c
        .clough_tocher_fit(&points, &line(&values), f64::NAN)
        .unwrap();
    close(
        &v(&c.clough_tocher_evaluate(&ct, &points).unwrap()),
        &values,
        1e-9,
        "through its points",
    );
    // Along a line through many triangles the slope never jumps: halving the
    // step halves the largest change of slope.
    let largest = |n: usize| {
        let h = 0.6 / n as f64;
        let at: Vec<f64> = (0..=n)
            .flat_map(|i| [0.3 + i as f64 * h, 0.27 + 0.61 * i as f64 * h])
            .collect();
        let y = v(&c.clough_tocher_evaluate(&ct, &t(&at, &[n + 1, 2])).unwrap());
        assert!(y.iter().all(|y| y.is_finite()));
        y.windows(3)
            .map(|y| ((y[2] - 2.0 * y[1] + y[0]) / h).abs())
            .fold(0.0, f64::max)
    };
    let (coarse, fine) = (largest(500), largest(4000));
    assert!(fine < coarse / 6.0, "slope jumps by {fine}, was {coarse}");
}

#[test]
fn errors_follow_the_tolerance() {
    let c = cpu();
    for method in [ODEMethod::RK23, ODEMethod::RK45, ODEMethod::DOP853] {
        let grow = |_: &T, y: &T| Ok(y.clone());
        for rtol in [1e-4f64, 1e-7, 1e-10] {
            let options = ODEOptions {
                method,
                rtol,
                atol: rtol,
                max_steps: 1_000_000,
                ..Default::default()
            };
            let s = c
                .solve_ivp(grow, [0.0, 2.0], &line(&[1.0]), &options)
                .unwrap();
            let end = *v(&s.y).last().unwrap();
            assert!(
                (end - 2f64.exp()).abs() < 1000.0 * rtol.max(1e-9),
                "{method:?} at {rtol}: {end}"
            );
        }
    }
}
