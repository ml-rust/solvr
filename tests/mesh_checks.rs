//! Meshes and point clouds checked by what must stay the same.

use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use solvr::spatial::{
    IcpAlgorithms, IcpConfig, Mesh, MeshAlgorithms, RigidTransform3D, SimplificationMethod,
};

type T = Tensor<CpuRuntime>;

fn client() -> CpuClient {
    CpuClient::new(CpuDevice::new())
}

fn tensor(data: &[f64], shape: &[usize]) -> T {
    Tensor::from_slice(data, shape, &CpuDevice::new()).unwrap()
}

/// The signed area of each triangle seen from above.
fn areas(mesh: &Mesh<CpuRuntime>) -> Vec<f64> {
    let dims = mesh.vertices.shape()[1];
    let v: Vec<f64> = mesh.vertices.to_vec();
    let t: Vec<f64> = mesh.triangles.to_vec();
    t.chunks(3)
        .map(|t| {
            let p = |k: usize| [v[t[k] as usize * dims], v[t[k] as usize * dims + 1]];
            let (a, b, c) = (p(0), p(1), p(2));
            ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2.0
        })
        .collect()
}

/// A square of `n` by `n` cells of unit size at the height `z` gives.
fn sheet(n: usize, z: impl Fn(f64, f64) -> f64) -> Mesh<CpuRuntime> {
    let mut vertices = Vec::new();
    for y in 0..=n {
        for x in 0..=n {
            let (x, y) = (x as f64, y as f64);
            vertices.extend([x, y, z(x, y)]);
        }
    }
    let mut triangles = Vec::new();
    for y in 0..n {
        for x in 0..n {
            let a = y * (n + 1) + x;
            let (b, c, d) = (a + 1, a + n + 1, a + n + 2);
            triangles.extend([a, b, d, a, d, c].map(|i| i as f64));
        }
    }
    Mesh {
        vertices: tensor(&vertices, &[(n + 1) * (n + 1), 3]),
        triangles: tensor(&triangles, &[2 * n * n, 3]),
        normals: None,
    }
}

#[test]
fn a_flat_sheet_keeps_its_outline_when_simplified() {
    let c = client();
    for target in [60, 20, 4, 2] {
        let small = c
            .mesh_simplify(
                &sheet(8, |_, _| 1.0),
                target,
                SimplificationMethod::QuadricError,
            )
            .unwrap();
        let areas = areas(&small);
        assert!(areas.len() <= target, "{} for {target}", areas.len());
        assert!(
            areas.iter().all(|a| *a > 0.0),
            "{target}: flipped {areas:?}"
        );
        let total: f64 = areas.iter().sum();
        assert!((total - 64.0).abs() < 1e-6, "{target}: area {total}");
    }
}

#[test]
fn a_ridge_keeps_its_height_when_simplified() {
    let c = client();
    let roof = sheet(8, |x, _| 4.0 - (x - 4.0).abs());
    let small = c
        .mesh_simplify(&roof, 8, SimplificationMethod::QuadricError)
        .unwrap();
    assert!(small.triangles.shape()[0] <= 8);
    let v: Vec<f64> = small.vertices.to_vec();
    for p in v.chunks(3) {
        let want = 4.0 - (p[0] - 4.0).abs();
        assert!((p[2] - want).abs() < 1e-6, "{p:?}");
    }
    let top = v.chunks(3).map(|p| p[2]).fold(0.0, f64::max);
    assert!((top - 4.0).abs() < 1e-6, "{top}");
}

#[test]
fn a_polygon_with_a_bridged_hole_is_triangulated_whole() {
    let c = client();
    // A square of side 4 with a hole of side 2, joined by a cut that both ways
    // along it name the same two corners.
    let outline = [
        0.0, 0.0, 4.0, 0.0, 4.0, 4.0, 0.0, 4.0, 0.0, 0.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 1.0,
        1.0, 1.0,
    ];
    let mesh = c.triangulate_polygon(&tensor(&outline, &[10, 2])).unwrap();
    let areas = areas(&mesh);
    assert_eq!(areas.len(), 8);
    let total: f64 = areas.iter().sum();
    assert!((total - 12.0).abs() < 1e-12, "{areas:?}");
}

#[test]
fn a_polygon_that_crosses_itself_is_refused_or_filled() {
    // No set of ears covers it, and part of it would be a wrong answer.
    let star = [0.0, 0.0, 4.0, 4.0, 4.0, 0.0, 0.0, 4.0, 6.0, 2.0, -2.0, 2.0];
    match client().triangulate_polygon(&tensor(&star, &[6, 2])) {
        Err(_) => {}
        Ok(mesh) => assert_eq!(mesh.triangles.shape()[0], 4),
    }
}

#[test]
fn clouds_in_map_coordinates_are_aligned() {
    let c = client();
    // Hills surveyed at the coordinates of a national grid.
    let origin = [512_300.0, 5_403_200.0, 120.0];
    let mut target = Vec::new();
    for i in 0..40 {
        for j in 0..40 {
            let (x, y) = (i as f64 * 0.25, j as f64 * 0.25);
            let z = (x * 0.9).sin() + (y * 0.7).cos() + 0.1 * x * (y * 0.4).sin();
            target.extend([origin[0] + x, origin[1] + y, origin[2] + z]);
        }
    }
    let shift = RigidTransform3D::from_rodrigues([0.01, -0.015, 0.02], [0.05, -0.04, 0.06]);
    let source: Vec<f64> = target
        .chunks(3)
        .flat_map(|p| {
            let local = shift.apply([0, 1, 2].map(|k| p[k] - origin[k]));
            [0, 1, 2].map(|k| local[k] + origin[k])
        })
        .collect();
    let config = IcpConfig {
        max_iterations: 60,
        ..Default::default()
    };
    let fit = c
        .register_icp_point_to_plane(
            &tensor(&source, &[1600, 3]),
            &tensor(&target, &[1600, 3]),
            &config,
        )
        .unwrap();
    let worst = source
        .chunks(3)
        .zip(target.chunks(3))
        .map(|(s, t)| {
            let p = fit.transform.apply([s[0], s[1], s[2]]);
            (0..3).map(|k| (p[k] - t[k]).powi(2)).sum::<f64>().sqrt()
        })
        .fold(0.0, f64::max);
    assert!(worst < 0.01, "off by {worst}, rms {}", fit.rms_residual);
}
