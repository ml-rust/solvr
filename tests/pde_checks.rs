//! PDE solvers against solutions that their schemes reproduce exactly, or that
//! are known in closed form.

use numr::prelude::{CpuClient, CpuDevice, CpuRuntime, Tensor};
use solvr::pde::*;
use std::f64::consts::PI;

type T = Tensor<CpuRuntime>;

fn cpu() -> CpuClient {
    CpuClient::new(CpuDevice::new())
}

fn t(v: &[f64], shape: &[usize]) -> T {
    T::from_slice(v, shape, &CpuDevice::new()).unwrap()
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
            "{what}: node {i} is {g}, expected {w}"
        );
    }
}

/// Nodes of a grid as coordinates, row-major.
fn points(axes: &[Vec<f64>]) -> Vec<Vec<f64>> {
    axes.iter().fold(vec![vec![]], |all, axis| {
        all.iter()
            .flat_map(|p| axis.iter().map(move |&x| [p.clone(), vec![x]].concat()))
            .collect()
    })
}

fn axis(n: usize, low: f64, h: f64) -> Vec<f64> {
    (0..n).map(|i| low + i as f64 * h).collect()
}

fn field(p: &[Vec<f64>], f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    p.iter().map(|p| f(p)).collect()
}

/// Values of `f` at the nodes with `x[a] == at`.
fn side(p: &[Vec<f64>], a: usize, at: f64, f: impl Fn(&[f64]) -> f64) -> T {
    let values: Vec<f64> = p.iter().filter(|p| p[a] == at).map(|p| f(p)).collect();
    t(&values, &[values.len()])
}

fn spec(side: BoundarySide, condition: BoundaryCondition<CpuRuntime>) -> BoundarySpec<CpuRuntime> {
    BoundarySpec { side, condition }
}

const SIDES: [[BoundarySide; 2]; 3] = [
    [BoundarySide::Left, BoundarySide::Right],
    [BoundarySide::Bottom, BoundarySide::Top],
    [BoundarySide::Front, BoundarySide::Back],
];

/// Conditions that make `f` with the gradient `slope` the solution, a flux on
/// every side whose bit in `fluxes` is set.
fn conditions(
    p: &[Vec<f64>],
    axes: &[Vec<f64>],
    f: impl Fn(&[f64]) -> f64 + Copy,
    slope: impl Fn(&[f64], usize) -> f64 + Copy,
    fluxes: usize,
) -> Vec<BoundarySpec<CpuRuntime>> {
    let mut all = vec![];
    for (a, axis) in axes.iter().enumerate() {
        for (end, &name) in SIDES[a].iter().enumerate() {
            let at = if end == 0 {
                axis[0]
            } else {
                axis[axis.len() - 1]
            };
            let sign = if end == 0 { -1.0 } else { 1.0 };
            all.push(spec(
                name,
                if fluxes >> (2 * a + end) & 1 == 1 {
                    BoundaryCondition::Neumann(side(p, a, at, |p| sign * slope(p, a)))
                } else {
                    BoundaryCondition::Dirichlet(side(p, a, at, f))
                },
            ));
        }
    }
    all
}

fn grid_2d(nx: usize, ny: usize, dx: f64, dy: f64) -> Grid2D {
    Grid2D {
        nx,
        ny,
        dx,
        dy,
        x_range: [1.0, 1.0 + (nx - 1) as f64 * dx],
        y_range: [-2.0, -2.0 + (ny - 1) as f64 * dy],
    }
}

#[test]
fn poisson_reproduces_quadratics_for_every_mix_of_sides() {
    let c = cpu();
    // Second differences are exact for quadratics.
    let u =
        |p: &[f64]| 1.0 + 2.0 * p[0] - p[1] + 1.5 * p[0] * p[0] - 0.5 * p[1] * p[1] + p[0] * p[1];
    let slope = |p: &[f64], a: usize| {
        if a == 0 {
            2.0 + 3.0 * p[0] + p[1]
        } else {
            -1.0 - p[1] + p[0]
        }
    };
    let (dx, dy) = (0.25, 0.5);
    let grid = grid_2d(7, 5, dx, dy);
    let axes = [axis(7, 1.0, dx), axis(5, -2.0, dy)];
    let p = points(&axes);
    let want = field(&p, u);
    let f = t(&vec![-(3.0 - 1.0); 35], &[7, 5]);
    for fluxes in 0..16 {
        let s = c
            .fdm_poisson(
                &f,
                &grid,
                &conditions(&p, &axes, u, slope, fluxes),
                &FdmOptions::default(),
            )
            .unwrap_or_else(|e| panic!("fluxes {fluxes:04b}: {e}"));
        let shift = if fluxes == 15 { want[0] } else { 0.0 };
        let want: Vec<f64> = want.iter().map(|w| w - shift).collect();
        close(
            &v(&s.solution),
            &want,
            1e-7,
            &format!("fluxes {fluxes:04b}"),
        );
    }
    let bad = |c: BoundaryCondition<CpuRuntime>| vec![spec(BoundarySide::Left, c)];
    let options = FdmOptions::default();
    let two = BoundaryCondition::Dirichlet(t(&[1.0, 2.0], &[2]));
    assert!(c.fdm_poisson(&f, &grid, &bad(two), &options).is_err());
    let short = t(&[1.0; 20], &[4, 5]);
    assert!(c.fdm_poisson(&short, &grid, &[], &options).is_err());
}

#[test]
fn heat_settles_on_the_steady_state_of_its_boundary() {
    let c = cpu();
    let (dx, dy) = (0.25, 0.5);
    let grid = grid_2d(6, 4, dx, dy);
    let axes = [axis(6, 1.0, dx), axis(4, -2.0, dy)];
    let p = points(&axes);
    let u = |p: &[f64]| p[0] * p[0] + 3.0 * p[1] - p[0] * p[1];
    let slope = |p: &[f64], a: usize| {
        if a == 0 {
            2.0 * p[0] - p[1]
        } else {
            3.0 - p[0]
        }
    };
    let alpha = 0.7;
    // alpha * laplacian u = 1.4 is balanced by the source.
    let source = t(&[-1.4; 24], &[6, 4]);
    let time = TimeDependentOptions {
        t_span: [0.0, 60.0],
        dt: None,
        save_every: 0,
    };
    for fluxes in [0, 0b0001, 0b0110, 0b1110] {
        let s = c
            .fdm_heat_2d(
                &t(&[0.0; 24], &[6, 4]),
                alpha,
                Some(&source),
                &grid,
                &conditions(&p, &axes, u, slope, fluxes),
                &time,
                &FdmOptions::default(),
            )
            .unwrap();
        assert_eq!((s.solutions.len(), v(&s.times)), (1, vec![60.0]));
        close(
            &v(&s.solutions[0]),
            &field(&p, u),
            2e-5,
            &format!("heat with fluxes {fluxes:04b}"),
        );
    }

    let axes = [axis(4, 0.0, 0.5), axis(3, 1.0, 0.25), axis(5, 0.0, 0.25)];
    let p = points(&axes);
    let u = |p: &[f64]| p[0] + 2.0 * p[1] * p[2] + p[2] * p[2];
    let slope = |p: &[f64], a: usize| [1.0, 2.0 * p[2], 2.0 * p[1] + 2.0 * p[2]][a];
    let grid = Grid3D {
        nx: 4,
        ny: 3,
        nz: 5,
        dx: 0.5,
        dy: 0.25,
        dz: 0.25,
        x_range: [0.0, 1.5],
        y_range: [1.0, 1.5],
        z_range: [0.0, 1.0],
    };
    let time = TimeDependentOptions {
        t_span: [0.0, 30.0],
        ..time
    };
    for fluxes in [0, 0b100110] {
        let s = c
            .fdm_heat_3d(
                &t(&[1.0; 60], &[4, 3, 5]),
                1.0,
                Some(&t(&[-2.0; 60], &[4, 3, 5])),
                &grid,
                &conditions(&p, &axes, u, slope, fluxes),
                &time,
                &FdmOptions::default(),
            )
            .unwrap();
        close(&v(&s.solutions[0]), &field(&p, u), 2e-5, "3-D heat");
    }
}

#[test]
fn modes_decay_and_swing_at_the_rate_of_the_grid() {
    let c = cpu();
    // sin(pi x) sin(pi y) is a mode of the difference operator with u = 0 around it,
    // cos(pi x) one of the insulated box, and cos(2 pi x) one of the periodic one.
    let n = 9;
    let h = 1.0 / (n - 1) as f64;
    let axes = [axis(n, 0.0, h), axis(n, 0.0, h)];
    let p = points(&axes);
    let grid = Grid2D {
        nx: n,
        ny: n,
        dx: h,
        dy: h,
        x_range: [0.0, 1.0],
        y_range: [0.0, 1.0],
    };
    let rate = |k: f64, h: f64| (2.0 - 2.0 * (k * h).cos()) / (h * h);
    let zero = t(&vec![0.0; n * n], &[n, n]);
    let options = FdmOptions::default();
    let closed = |p: &[f64]| (PI * p[0]).sin() * (PI * p[1]).sin();
    let open = |p: &[f64]| (PI * p[0]).cos();
    let insulated = [spec(
        BoundarySide::All,
        BoundaryCondition::Neumann(t(&[0.0], &[1])),
    )];
    let time = TimeDependentOptions {
        t_span: [0.0, 0.2],
        dt: Some(0.01),
        save_every: 5,
    };
    for (what, mode, l, boundary) in [
        (
            "closed",
            &closed as &dyn Fn(&[f64]) -> f64,
            2.0 * rate(PI, h),
            &[][..],
        ),
        ("insulated", &open, rate(PI, h), &insulated[..]),
    ] {
        let u0 = t(&field(&p, mode), &[n, n]);
        let s = c
            .fdm_heat_2d(&u0, 0.5, None, &grid, boundary, &time, &options)
            .unwrap();
        let times = v(&s.times);
        assert!(times.len() >= 5 && times[0] == 0.0, "{times:?}");
        assert!(
            times
                .windows(2)
                .all(|w| w[1] > w[0] && w[1] - w[0] <= 0.05 + 1e-12)
        );
        assert_eq!(times.len(), s.solutions.len());
        for (time, u) in times.iter().zip(&s.solutions) {
            let want = field(&p, |p| (-0.5 * l * time).exp() * mode(p));
            close(&v(u), &want, 1e-5, &format!("{what} heat at {time}"));
        }
        let s = c
            .fdm_wave(&u0, &zero, 1.5, None, &grid, boundary, &time, &options)
            .unwrap();
        for (time, u) in v(&s.times).iter().zip(&s.solutions) {
            let want = field(&p, |p| (1.5 * l.sqrt() * time).cos() * mode(p));
            close(&v(u), &want, 1e-6, &format!("{what} wave at {time}"));
        }
    }

    // Periodic in x with 8 nodes per turn.
    let axes = [axis(8, 0.0, 0.125), axis(4, 0.0, 0.5)];
    let p = points(&axes);
    let grid = Grid2D {
        nx: 8,
        ny: 4,
        dx: 0.125,
        dy: 0.5,
        x_range: [0.0, 1.0],
        y_range: [0.0, 1.5],
    };
    let around = [spec(BoundarySide::All, BoundaryCondition::Periodic)];
    let mode = |p: &[f64]| (2.0 * PI * p[0] + 0.3).cos();
    let l = rate(2.0 * PI, 0.125);
    let f: Vec<f64> = field(&p, |p| l * mode(p));
    let s = c
        .fdm_poisson(&t(&f, &[8, 4]), &grid, &around, &options)
        .unwrap();
    close(
        &v(&s.solution),
        &field(&p, |p| mode(p) - 0.3f64.cos()),
        1e-8,
        "periodic poisson",
    );
    let s = c
        .fdm_heat_2d(
            &t(&field(&p, mode), &[8, 4]),
            0.1,
            None,
            &grid,
            &around,
            &time,
            &options,
        )
        .unwrap();
    close(
        &v(s.solutions.last().unwrap()),
        &field(&p, |p| (-0.1 * l * 0.2).exp() * mode(p)),
        1e-5,
        "periodic heat",
    );
}

#[test]
fn finite_elements_reproduce_linear_and_quadratic_fields() {
    let c = cpu();
    // Nodal values of linear elements are exact for a constant load.
    let x = [-1.0, -0.4, 0.1, 0.2, 1.3, 2.0];
    let u = |x: f64| 3.0 - 2.0 * x - 1.5 * x * x;
    let ends = |l: f64, r: f64| {
        [
            spec(
                BoundarySide::Left,
                BoundaryCondition::Dirichlet(t(&[l], &[1])),
            ),
            spec(
                BoundarySide::Right,
                BoundaryCondition::Dirichlet(t(&[r], &[1])),
            ),
        ]
    };
    let options = FdmOptions::default();
    let s = c
        .fem_1d(
            &t(&[3.0; 6], &[6]),
            &t(&x, &[6]),
            &ends(u(-1.0), u(2.0)),
            &options,
        )
        .unwrap();
    close(&v(&s.solution), &x.map(u), 1e-12, "1-D elements");

    // A bent mesh of triangles reproduces linear fields.
    let (nx, ny) = (5, 4);
    let mut nodes = vec![];
    let (mut edge, mut inner) = (vec![], vec![]);
    for i in 0..nx {
        for j in 0..ny {
            let on_edge = i == 0 || i == nx - 1 || j == 0 || j == ny - 1;
            let bend = if on_edge {
                0.0
            } else {
                0.2 * ((i * 7 + j * 3) as f64).sin()
            };
            nodes.extend([i as f64 + bend, j as f64 - bend]);
            if on_edge { &mut edge } else { &mut inner }.push((i * ny + j) as i64);
        }
    }
    let mut triangles: Vec<i64> = vec![];
    for i in 0..nx - 1 {
        for j in 0..ny - 1 {
            let k = (i * ny + j) as i64;
            let n = ny as i64;
            triangles.extend([k, k + n, k + n + 1, k, k + 1, k + n + 1]);
        }
    }
    let u = |k: usize| 2.0 + 0.5 * nodes[2 * k] - 3.0 * nodes[2 * k + 1];
    let want: Vec<f64> = (0..nx * ny).map(u).collect();
    let held: Vec<f64> = edge.iter().map(|&k| want[k as usize]).collect();
    let d = CpuDevice::new();
    let whole = |v: &[i64], shape: &[usize]| T::from_slice(v, shape, &d).unwrap();
    let s = c
        .fem_triangular(
            &t(&vec![0.0; nx * ny], &[nx * ny]),
            &t(&nodes, &[nx * ny, 2]),
            &whole(&triangles, &[triangles.len() / 3, 3]),
            &whole(&edge, &[edge.len()]),
            &t(&held, &[held.len()]),
            &options,
        )
        .unwrap();
    close(&v(&s.solution), &want, 1e-8, "triangles");
}

#[test]
fn spectral_solutions_are_exact_to_rounding_with_unequal_ends() {
    let c = cpu();
    let u = |x: f64| (1.3 * x + 0.4).sin();
    let n = 20;
    let x: Vec<f64> = (0..=n).map(|j| (PI * j as f64 / n as f64).cos()).collect();
    let q: Vec<f64> = x.iter().map(|x| 2.0 + x).collect();
    let f: Vec<f64> = x.iter().zip(&q).map(|(&x, q)| (1.69 + q) * u(x)).collect();
    let ends = [
        spec(
            BoundarySide::Left,
            BoundaryCondition::Dirichlet(t(&[u(-1.0)], &[1])),
        ),
        spec(
            BoundarySide::Right,
            BoundaryCondition::Dirichlet(t(&[u(1.0)], &[1])),
        ),
    ];
    let s = c
        .spectral_1d(&t(&f, &[n + 1]), Some(&t(&q, &[n + 1])), n, &ends)
        .unwrap();
    close(&v(&s.nodes), &x, 1e-15, "nodes");
    let want: Vec<f64> = x.iter().map(|&x| u(x)).collect();
    close(&v(&s.solution), &want, 1e-10, "spectral 1-D");

    let (nx, ny) = (14, 12);
    let nodes =
        |n: usize| -> Vec<f64> { (0..=n).map(|j| (PI * j as f64 / n as f64).cos()).collect() };
    let axes = [nodes(nx), nodes(ny)];
    let p = points(&axes);
    let u = |p: &[f64]| (0.8 * p[0] - 0.2).exp() * (p[1] + 0.5).cos();
    let f = field(&p, |p| (1.0 - 0.64) * u(p));
    let sides: Vec<_> = (0..2)
        .flat_map(|a| {
            let (p, axes) = (&p, &axes);
            [0, 1].map(|end| {
                let at = if end == 0 {
                    axes[a][axes[a].len() - 1]
                } else {
                    axes[a][0]
                };
                spec(
                    SIDES[a][end],
                    BoundaryCondition::Dirichlet(side(p, a, at, u)),
                )
            })
        })
        .collect();
    let s = c
        .spectral_2d(&t(&f, &[nx + 1, ny + 1]), nx, ny, &sides)
        .unwrap();
    close(&v(&s.solution), &field(&p, u), 1e-9, "spectral 2-D");
}
