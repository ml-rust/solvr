//! Geometric and algebraic results checked by the property that defines them.

use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::prelude::{CpuClient, CpuDevice, CpuRuntime, Tensor};
use solvr::linalg::impl_generic::ordschur::{EigenvalueSelector, ordqz_impl, ordschur_impl};
use solvr::linalg::*;
use solvr::signal::*;
use solvr::spatial::*;
use solvr::stats::*;

type T = Tensor<CpuRuntime>;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn vec(&mut self, n: usize) -> Vec<f64> {
        (0..n)
            .map(|_| (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
            .collect()
    }
}

fn cpu() -> CpuClient {
    CpuClient::new(CpuDevice::new())
}

fn t(v: &[f64], shape: &[usize]) -> T {
    T::from_slice(v, shape, &CpuDevice::new()).unwrap()
}

fn v(t: &T) -> Vec<f64> {
    t.contiguous().unwrap().to_vec()
}

fn vi(t: &T) -> Vec<i64> {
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

fn matmul(a: &[f64], b: &[f64], n: usize, k: usize, m: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * m];
    for i in 0..n {
        for j in 0..m {
            out[i * m + j] = (0..k).map(|l| a[i * k + l] * b[l * m + j]).sum();
        }
    }
    out
}

fn transpose(a: &[f64], n: usize, m: usize) -> Vec<f64> {
    (0..m)
        .flat_map(|j| (0..n).map(move |i| a[i * m + j]))
        .collect()
}

fn cross(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

#[test]
fn delaunay_circles_are_empty_and_cover_the_hull() {
    let (c, mut r) = (cpu(), Rng(1));
    for _ in 0..80 {
        let n = 3 + r.below(30);
        let x = r.vec(n * 2);
        let p = |i: usize| [x[i * 2], x[i * 2 + 1]];
        let points = t(&x, &[n, 2]);
        let tri = c.delaunay(&points).unwrap();
        let simplices = vi(&tri.simplices);
        let mut area = 0.0;
        for s in simplices.chunks(3) {
            let [a, b, d] = [p(s[0] as usize), p(s[1] as usize), p(s[2] as usize)];
            let twice = cross(a, b, d);
            area += twice.abs() / 2.0;
            let sq = |q: [f64; 2]| q[0] * q[0] + q[1] * q[1];
            let ux = (sq(a) * (b[1] - d[1]) + sq(b) * (d[1] - a[1]) + sq(d) * (a[1] - b[1]))
                / (2.0 * twice);
            let uy = (sq(a) * (d[0] - b[0]) + sq(b) * (a[0] - d[0]) + sq(d) * (b[0] - a[0]))
                / (2.0 * twice);
            let radius = (a[0] - ux).hypot(a[1] - uy);
            for i in 0..n {
                let far = (x[i * 2] - ux).hypot(x[i * 2 + 1] - uy);
                assert!(
                    far >= radius * (1.0 - 1e-9),
                    "point {i} lies in the circle of {s:?}"
                );
            }
        }

        // Gift wrapping, for the hull.
        let mut hull = vec![(0..n).min_by(|&a, &b| p(a)[0].total_cmp(&p(b)[0])).unwrap()];
        loop {
            let last = *hull.last().unwrap();
            let mut next = usize::from(last == 0);
            for i in 0..n {
                if i != last && cross(p(last), p(next), p(i)) < 0.0 {
                    next = i;
                }
            }
            if next == hull[0] {
                break;
            }
            hull.push(next);
        }
        let hull_area: f64 = (1..hull.len() - 1)
            .map(|i| cross(p(hull[0]), p(hull[i]), p(hull[i + 1])) / 2.0)
            .sum();
        close(&[area], &[hull_area], 1e-9, "area of the triangles");

        let got = c.convex_hull(&points).unwrap();
        let mut vertices = vi(&got.vertices);
        vertices.sort_unstable();
        hull.sort_unstable();
        assert_eq!(vertices, hull.iter().map(|&i| i as i64).collect::<Vec<_>>());

        let q = r.vec(40);
        let query = t(&q, &[20, 2]);
        let found = vi(&c.delaunay_find_simplex(&tri, &query).unwrap());
        let inside: Vec<f64> = c
            .convex_hull_contains(&got, &query)
            .unwrap()
            .contiguous()
            .and_then(|t| {
                solvr::DType::F64
                    .eq(&t.dtype())
                    .then(|| t.clone())
                    .map_or_else(
                        || numr::ops::TypeConversionOps::cast(&c, &t, solvr::DType::F64),
                        Ok,
                    )
            })
            .unwrap()
            .to_vec();
        for (k, q) in q.chunks(2).enumerate() {
            let q = [q[0], q[1]];
            let holds = |s: &[i64]| {
                let [a, b, d] = [p(s[0] as usize), p(s[1] as usize), p(s[2] as usize)];
                let (u, v, w) = (cross(a, b, q), cross(b, d, q), cross(d, a, q));
                (u >= 0.0 && v >= 0.0 && w >= 0.0) || (u <= 0.0 && v <= 0.0 && w <= 0.0)
            };
            let within = simplices.chunks(3).any(holds);
            assert_eq!(found[k] >= 0, within, "query {q:?}");
            assert_eq!(inside[k] != 0.0, within, "hull contains {q:?}");
            if within {
                let s = found[k] as usize * 3;
                assert!(
                    holds(&simplices[s..s + 3]),
                    "query {q:?} is not in its simplex"
                );
            }
        }
    }
}

const ORDERS: [EulerOrder; 6] = [
    EulerOrder::XYZ,
    EulerOrder::XZY,
    EulerOrder::YXZ,
    EulerOrder::YZX,
    EulerOrder::ZXY,
    EulerOrder::ZYX,
];

#[test]
fn rotations_survive_every_representation() {
    let (c, mut r) = (cpu(), Rng(2));
    for round in 0..60 {
        let n = 1 + r.below(5);
        let q = c.rotation_from_quat(&t(&r.vec(n * 4), &[n, 4])).unwrap();
        let points = t(&r.vec(n * 3), &[n, 3]);
        let want = v(&c.rotation_apply(&q, &points).unwrap());
        let same = |got: Rotation<CpuRuntime>, what: &str| {
            close(
                &v(&c.rotation_apply(&got, &points).unwrap()),
                &want,
                1e-9,
                what,
            );
        };
        let m = c.rotation_as_matrix(&q).unwrap();
        same(c.rotation_from_matrix(&m).unwrap(), "matrix");
        same(
            c.rotation_from_rotvec(&c.rotation_as_rotvec(&q).unwrap())
                .unwrap(),
            "rotvec",
        );
        same(
            c.rotation_from_quat(&c.rotation_as_quat(&q).unwrap())
                .unwrap(),
            "quaternion",
        );
        let order = ORDERS[round % 6];
        let angles = c.rotation_as_euler(&q, order).unwrap();
        same(
            c.rotation_from_euler(&angles, order).unwrap(),
            &format!("euler {order:?}"),
        );

        // The matrix turns the vectors the same way and is orthogonal.
        let m = v(&m);
        let points = v(&points);
        // Every rotation turns every point: [n, n, 3].
        let turn = |m: &[f64], points: &[f64]| -> Vec<f64> {
            matmul(points, &transpose(m, 3, 3), n, 3, 3)
        };
        let by_matrix: Vec<f64> = m.chunks(9).flat_map(|m| turn(m, &points)).collect();
        close(&by_matrix, &want, 1e-9, "matrix times vector");

        let s = c.rotation_from_quat(&t(&r.vec(n * 4), &[n, 4])).unwrap();
        let both = c.rotation_compose(&q, &s).unwrap();
        let ms = v(&c.rotation_as_matrix(&s).unwrap());
        let inner = ms.chunks(9).map(|s| turn(s, &points));
        let twice: Vec<f64> = m
            .chunks(9)
            .zip(inner)
            .flat_map(|(m, p)| turn(m, &p))
            .collect();
        close(
            &v(&c.rotation_apply(&both, &t(&points, &[n, 3])).unwrap()),
            &twice,
            1e-9,
            "composition applies the second rotation first",
        );
        let back = v(&c
            .rotation_as_matrix(&c.rotation_inverse(&q).unwrap())
            .unwrap());
        let transposed: Vec<f64> = m.chunks(9).flat_map(|m| transpose(m, 3, 3)).collect();
        close(&back, &transposed, 1e-9, "inverse");
        for (at, end) in [(0.0, &q), (1.0, &s)] {
            let mid = c.rotation_slerp(&q, &s, at).unwrap();
            close(
                &v(&c.rotation_as_matrix(&mid).unwrap()),
                &v(&c.rotation_as_matrix(end).unwrap()),
                1e-7,
                "slerp ends",
            );
        }
    }
}

#[test]
fn matrix_equations_leave_no_residual() {
    let (c, mut r) = (cpu(), Rng(3));
    for _ in 0..60 {
        let (n, m) = (1 + r.below(6), 1 + r.below(6));
        let (a, b, q) = (r.vec(n * n), r.vec(m * m), r.vec(n * m));
        let shifted: Vec<f64> = b
            .iter()
            .enumerate()
            .map(|(i, x)| x + if i % (m + 1) == 0 { 9.0 } else { 0.0 })
            .collect();
        let x = v(&c
            .solve_sylvester(&t(&a, &[n, n]), &t(&shifted, &[m, m]), &t(&q, &[n, m]))
            .unwrap());
        let sum: Vec<f64> = matmul(&a, &x, n, n, m)
            .iter()
            .zip(matmul(&x, &shifted, n, m, m))
            .map(|(p, q)| p + q)
            .collect();
        close(&sum, &q, 1e-8, "AX + XB");

        // Q symmetric positive, A shrinking.
        let g = r.vec(n * n);
        let s = matmul(&g, &transpose(&g, n, n), n, n, n);
        let small: Vec<f64> = a.iter().map(|x| x * 0.9 / n as f64).collect();
        let x = v(&c
            .solve_discrete_lyapunov(&t(&small, &[n, n]), &t(&s, &[n, n]))
            .unwrap());
        let axa = matmul(
            &matmul(&small, &x, n, n, n),
            &transpose(&small, n, n),
            n,
            n,
            n,
        );
        let left: Vec<f64> = x.iter().zip(&axa).map(|(x, y)| x - y).collect();
        close(&left, &s, 1e-7, "X - AXA'");
        let x = v(&c
            .solve_discrete_lyapunov_iterative(&t(&small, &[n, n]), &t(&s, &[n, n]))
            .unwrap());
        let axa = matmul(
            &matmul(&small, &x, n, n, n),
            &transpose(&small, n, n),
            n,
            n,
            n,
        );
        let left: Vec<f64> = x.iter().zip(&axa).map(|(x, y)| x - y).collect();
        close(&left, &s, 1e-7, "X - AXA', doubling");

        // Eigenvalues left of the axis: A - 9 I.
        let stable: Vec<f64> = (0..n * n)
            .map(|i| a[i] - if i % (n + 1) == 0 { 9.0 } else { 0.0 })
            .collect();
        let x = v(&c
            .solve_continuous_lyapunov(&t(&stable, &[n, n]), &t(&s, &[n, n]))
            .unwrap());
        let ax = matmul(&stable, &x, n, n, n);
        let sum: Vec<f64> = ax
            .iter()
            .zip(transpose(&ax, n, n))
            .map(|(p, q)| p + q)
            .collect();
        let minus: Vec<f64> = s.iter().map(|x| -x).collect();
        let sign = if sum.iter().zip(&s).all(|(x, y)| (x - y).abs() < 1e-7) {
            &s
        } else {
            &minus
        };
        close(&sum, sign, 1e-8, "AX + XA'");
    }
}

#[test]
fn riccati_equations_leave_no_residual() {
    let (c, mut r) = (cpu(), Rng(4));
    let eye = |n: usize, k: f64| -> Vec<f64> {
        (0..n * n)
            .map(|i| if i % (n + 1) == 0 { k } else { 0.0 })
            .collect()
    };
    let add = |x: &[f64], y: &[f64], k: f64| -> Vec<f64> {
        x.iter().zip(y).map(|(x, y)| x + k * y).collect()
    };
    for _ in 0..60 {
        let (n, m) = (1 + r.below(5), 1 + r.below(3));
        let (a, b) = (r.vec(n * n), r.vec(n * m));
        let (g, h) = (r.vec(n * n), r.vec(m * m));
        let q = add(
            &matmul(&g, &transpose(&g, n, n), n, n, n),
            &eye(n, 0.5),
            1.0,
        );
        let w = add(
            &matmul(&h, &transpose(&h, m, m), m, m, m),
            &eye(m, 0.5),
            1.0,
        );
        let (ta, tb) = (t(&a, &[n, n]), t(&b, &[n, m]));
        let (tq, tw) = (t(&q, &[n, n]), t(&w, &[m, m]));
        let (at, bt) = (transpose(&a, n, n), transpose(&b, n, m));
        let inverse = |x: &[f64]| v(&c.inverse(&t(x, &[m, m])).unwrap());

        for (way, x) in [
            ("schur", c.solve_care(&ta, &tb, &tq, &tw)),
            ("sign", c.solve_care_iterative(&ta, &tb, &tq, &tw)),
        ] {
            let x = v(&x.unwrap());
            let size = 1.0 + x.iter().fold(0.0f64, |m, x| m.max(x.abs())).powi(2);
            let bx = matmul(&bt, &x, m, n, n);
            let gain = matmul(
                &transpose(&bx, m, n),
                &matmul(&inverse(&w), &bx, m, m, n),
                n,
                m,
                n,
            );
            let ax = matmul(&at, &x, n, n, n);
            let sum = add(
                &add(&add(&ax, &transpose(&ax, n, n), 1.0), &gain, -1.0),
                &q,
                1.0,
            );
            close(
                &sum,
                &vec![0.0; n * n],
                1e-7 * size,
                &format!("care by {way}"),
            );
        }
        for (way, x) in [
            ("schur", c.solve_dare(&ta, &tb, &tq, &tw)),
            ("sign", c.solve_dare_iterative(&ta, &tb, &tq, &tw)),
        ] {
            let x = v(&x.unwrap());
            let size = 1.0 + x.iter().fold(0.0f64, |m, x| m.max(x.abs())).powi(2);
            let bx = matmul(&bt, &x, m, n, n);
            let bxa = matmul(&bx, &a, m, n, n);
            let inner = inverse(&add(&w, &matmul(&bx, &b, m, n, m), 1.0));
            let gain = matmul(
                &transpose(&bxa, m, n),
                &matmul(&inner, &bxa, m, m, n),
                n,
                m,
                n,
            );
            let axa = matmul(&matmul(&at, &x, n, n, n), &a, n, n, n);
            let sum = add(&add(&add(&axa, &x, -1.0), &gain, -1.0), &q, 1.0);
            close(
                &sum,
                &vec![0.0; n * n],
                1e-6 * size,
                &format!("dare by {way}"),
            );
        }
    }
}

#[test]
fn filters_match_the_difference_equation() {
    let (c, mut r) = (cpu(), Rng(4));
    for _ in 0..60 {
        let (n, nb, na) = (1 + r.below(20), 1 + r.below(4), 1 + r.below(4));
        let (b, mut a, x) = (r.vec(nb), r.vec(na), r.vec(n));
        a[0] = 1.5;
        let mut want = vec![0.0; n];
        for i in 0..n {
            let feed: f64 = (0..nb.min(i + 1)).map(|k| b[k] * x[i - k]).sum();
            let back: f64 = (1..na.min(i + 1)).map(|k| a[k] * want[i - k]).sum();
            want[i] = (feed - back) / a[0];
        }
        let got = c
            .lfilter(&t(&b, &[nb]), &t(&a, &[na]), &t(&x, &[n]), None)
            .unwrap();
        close(&v(&got.y), &want, 1e-9, "lfilter");
    }
}

#[test]
fn stft_round_trips() {
    let (c, mut r) = (cpu(), Rng(5));
    for (n_fft, hop) in [(16, 4), (32, 8), (16, 8)] {
        for normalized in [false, true] {
            let x = r.vec(200);
            let s = c
                .stft(&t(&x, &[200]), n_fft, Some(hop), None, true, normalized)
                .unwrap();
            let y = v(&c
                .istft(&s, Some(hop), None, true, Some(200), normalized)
                .unwrap());
            close(
                &y,
                &x,
                1e-9,
                &format!("n_fft {n_fft} hop {hop} normalized {normalized}"),
            );
        }
    }
}

#[test]
fn descriptive_statistics_match_their_definitions() {
    let (c, mut r) = (cpu(), Rng(6));
    for _ in 0..40 {
        let n = 4 + r.below(20);
        let x = r.vec(n);
        let xt = t(&x, &[n]);
        let mean = x.iter().sum::<f64>() / n as f64;
        let m = |k: i32| x.iter().map(|v| (v - mean).powi(k)).sum::<f64>() / n as f64;
        close(
            &v(&c.skewness(&xt).unwrap()),
            &[m(3) / m(2).powf(1.5)],
            1e-9,
            "skewness",
        );
        close(
            &v(&DescriptiveStatisticsAlgorithms::kurtosis(&c, &xt).unwrap()),
            &[m(4) / m(2).powi(2) - 3.0],
            1e-9,
            "kurtosis",
        );
        let sample = (m(2) * n as f64 / (n - 1) as f64).sqrt();
        close(
            &v(&c.sem(&xt).unwrap()),
            &[sample / (n as f64).sqrt()],
            1e-9,
            "sem",
        );
        let mut sorted = x.clone();
        sorted.sort_by(f64::total_cmp);
        let p = 100.0 * r.below(101) as f64 / 100.0;
        let at = p / 100.0 * (n - 1) as f64;
        let (lo, hi) = (at.floor() as usize, at.ceil() as usize);
        let want = sorted[lo] + (sorted[hi] - sorted[lo]) * (at - lo as f64);
        close(
            &v(&DescriptiveStatisticsAlgorithms::percentile(&c, &xt, p).unwrap()),
            &[want],
            1e-9,
            "percentile",
        );
    }
}

/// Values from SciPy for fixed samples.
#[test]
fn hypothesis_tests_match_known_values() {
    let c = cpu();
    let a = t(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5]);
    let b = t(&[2.0, 4.0, 5.0, 4.0, 5.0], &[5]);
    let both = |r: numr::error::Result<TensorTestResult<CpuRuntime>>| {
        let r = r.unwrap();
        [v(&r.statistic)[0], v(&r.pvalue)[0]]
    };
    // r = 6 / sqrt(10 * 6), p from t = r * sqrt(3 / (1 - r^2)) with 3 degrees.
    let cdf = |x: f64, nu: f64| StudentT::new(nu).unwrap().cdf(x);
    let r = 6.0 / 60f64.sqrt();
    let p = 2.0 * (1.0 - cdf(r * (3.0 / (1.0 - r * r)).sqrt(), 3.0));
    close(&both(c.pearsonr(&a, &b)), &[r, p], 1e-9, "pearson");
    // Welch: variances 2.5 and 1.5 over 5 values each, 0.8² / (0.5²/4 + 0.3²/4)
    // degrees of freedom.
    let stat = -1.0 / 0.8f64.sqrt();
    close(
        &both(c.ttest_ind(&a, &b)),
        &[stat, 2.0 * cdf(stat, 0.64 / 0.085)],
        1e-9,
        "independent t",
    );
    // Differences -1, -2, -2, 0, 0: mean -1, variance 1.
    let stat = -(5f64.sqrt());
    close(
        &both(c.ttest_rel(&a, &b)),
        &[stat, 2.0 * cdf(stat, 4.0)],
        1e-9,
        "paired t",
    );
    // Two groups: F is t squared.
    let f = both(c.f_oneway(&[&a, &b]));
    close(
        &f,
        &[1.25, 2.0 * cdf(-(1.25f64.sqrt()), 8.0)],
        1e-9,
        "one-way anova",
    );
    // Mid ranks of b: 1, 2.5, 4.5, 2.5, 4.5.
    let rho = 7.0 / (10.0 * 9.0f64).sqrt();
    assert!(
        (both(c.spearmanr(&a, &b))[0] - rho).abs() < 1e-9,
        "spearman {:?}",
        both(c.spearmanr(&a, &b))
    );
    // Every value ranked by hand; ties share their mean rank and shrink the
    // largest value the statistic can take.
    let d = t(&[3.0, 3.0, 6.0, 7.0, 1.0], &[5]);
    // Over all 15: 1 1 2 2 3 3 3 4 4 4 5 5 5 6 7.
    let ranks = [
        [1.5, 3.5, 6.0, 9.0, 12.0],
        [3.5, 9.0, 12.0, 9.0, 12.0],
        [6.0, 6.0, 14.0, 15.0, 1.5],
    ];
    let sums: f64 = ranks
        .iter()
        .map(|r| r.iter().sum::<f64>().powi(2) / 5.0)
        .sum();
    let ties = 2.0 * 6.0 + 3.0 * 24.0;
    let h = (12.0 / (15.0 * 16.0) * sums - 48.0) / (1.0 - ties / (15.0 * 224.0));
    close(
        &both(c.kruskal(&[&a, &b, &d])),
        &[h, (-h / 2.0).exp()],
        1e-9,
        "kruskal",
    );
    // By column of (a, b, d): (1,2,3) (2,4,3) (3,5,6) (4,4,7) (5,5,1).
    let sums: [f64; 3] = [
        1.0 + 1.0 + 1.0 + 1.5 + 2.5,
        2.0 + 3.0 + 2.0 + 1.5 + 2.5,
        3.0 + 2.0 + 3.0 + 3.0 + 1.0,
    ];
    let squares: f64 = sums.iter().map(|r| r * r).sum();
    let f = (12.0 / 60.0 * squares - 60.0) / (1.0 - 12.0 / (5.0 * 24.0));
    close(
        &both(c.friedmanchisquare(&[&a, &b, &d])),
        &[f, (-f / 2.0).exp()],
        1e-9,
        "friedman",
    );
}

#[test]
fn reordered_forms_keep_the_matrix() {
    let (c, mut r) = (cpu(), Rng(5));
    let mul3 = |a: &[f64], b: &[f64], z: &[f64], n: usize| {
        matmul(&matmul(a, b, n, n, n), &transpose(z, n, n), n, n, n)
    };
    let rounds = [
        EigenvalueSelector::LeftHalfPlane,
        EigenvalueSelector::InsideUnitCircle,
    ];
    let picked = |selector: EigenvalueSelector, re: f64, im: f64| match selector {
        EigenvalueSelector::LeftHalfPlane => re < 0.0,
        EigenvalueSelector::InsideUnitCircle => re.hypot(im) < 1.0,
    };
    for round in 0..120 {
        let n = 1 + r.below(8);
        let selector = rounds[round % 2];
        let (a, b) = (r.vec(n * n), r.vec(n * n));
        let (ta, tb) = (t(&a, &[n, n]), t(&b, &[n, n]));

        let form = c.schur_decompose(&ta).unwrap();
        let o = ordschur_impl(&c, &form.z, &form.t, selector).unwrap();
        let (z, s) = (v(&o.z), v(&o.t));
        close(&mul3(&z, &s, &z, n), &a, 1e-9, "ordered schur");
        // The values of the leading block are the chosen ones.
        let k = o.num_selected;
        let lead: Vec<f64> = (0..k * k).map(|i| s[i / k * n + i % k]).collect();
        let e = c.eig_decompose(&t(&lead, &[k, k])).unwrap();
        for (re, im) in v(&e.eigenvalues_real).iter().zip(v(&e.eigenvalues_imag)) {
            assert!(
                picked(selector, *re, im),
                "round {round}: {re} {im} is not selected"
            );
        }
        for i in k..n {
            assert!(
                (0..k).all(|j| s[i * n + j] == 0.0),
                "round {round}: not separated"
            );
        }

        let g = c.qz_decompose(&ta, &tb).unwrap();
        let o = ordqz_impl(&c, &g.q, &g.z, &g.s, &g.t, selector).unwrap();
        let (q, z, s, u) = (v(&o.q), v(&o.z), v(&o.s), v(&o.t));
        close(&mul3(&q, &s, &z, n), &a, 1e-9, "ordered qz, A");
        close(&mul3(&q, &u, &z, n), &b, 1e-9, "ordered qz, B");
        let k = o.num_selected;
        for i in 0..n {
            for j in 0..i {
                assert!(u[i * n + j].abs() < 1e-12, "round {round}: T is triangular");
                assert!(
                    i < k || j >= k || s[i * n + j] == 0.0,
                    "round {round}: not separated"
                );
            }
        }
        let block = |m: &[f64]| -> Vec<f64> { (0..k * k).map(|i| m[i / k * n + i % k]).collect() };
        let lead = c
            .qz_decompose(&t(&block(&s), &[k, k]), &t(&block(&u), &[k, k]))
            .unwrap();
        for (re, im) in v(&lead.eigenvalues_real)
            .iter()
            .zip(v(&lead.eigenvalues_imag))
        {
            assert!(
                picked(selector, *re, im),
                "round {round}: {re} {im} is not selected"
            );
        }
    }
}
