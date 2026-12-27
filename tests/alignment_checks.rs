//! Rotations, point-set alignment and spherical Voronoi regions, checked
//! against what defines them.

use numr::dtype::DType;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use solvr::spatial::{ProcrustesAlgorithms, RotationAlgorithms, SphericalVoronoiAlgorithms};
use std::f64::consts::PI;

type T = Tensor<CpuRuntime>;

fn client() -> CpuClient {
    CpuClient::new(CpuDevice::new())
}

fn tensor(data: &[f64], shape: &[usize]) -> T {
    Tensor::from_slice(data, shape, &CpuDevice::new()).unwrap()
}

/// A sequence that looks random and is the same on every run.
fn noise(i: usize) -> f64 {
    ((i as f64 * 12.9898).sin() * 43758.5453).fract()
}

fn length(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[test]
fn slerp_between_close_rotations_stays_a_rotation() {
    let c = client();
    let from = c.rotation_identity(None).unwrap();
    for angle in [1e-9, 1e-3, 0.05, 0.06, 1.0, 3.0] {
        let to = c
            .rotation_from_rotvec(&tensor(&[0.0, 0.0, angle], &[3]))
            .unwrap();
        for t in [0.0, 0.2, 0.5, 1.0] {
            let mid = c.rotation_slerp(&from, &to, t).unwrap();
            let q: Vec<f64> = mid.quaternions.to_vec();
            assert!((length(&q) - 1.0).abs() < 1e-12, "{angle} {t}: {q:?}");
            let turned: Vec<f64> = c.rotation_as_rotvec(&mid).unwrap().to_vec();
            assert!(
                (turned[2] - angle * t).abs() < 1e-12,
                "{angle} {t}: {turned:?}"
            );
        }
    }
}

#[test]
fn a_rotation_vector_takes_the_short_way() {
    let c = client();
    // 350 degrees one way is 10 degrees the other.
    let r = c
        .rotation_from_rotvec(&tensor(&[0.0, 350f64.to_radians(), 0.0], &[3]))
        .unwrap();
    let v: Vec<f64> = c.rotation_as_rotvec(&r).unwrap().to_vec();
    assert!((v[1] + 10f64.to_radians()).abs() < 1e-12, "{v:?}");
}

#[test]
fn rotations_of_f32_turn_f32_vectors() {
    let c = client();
    let device = CpuDevice::new();
    let q = T::from_slice(&[1.0f32, 0.0, 0.0, 1.0], &[4], &device).unwrap();
    let v = T::from_slice(&[1.0f32, 0.0, 0.0], &[3], &device).unwrap();
    let r = c.rotation_from_quat(&q).unwrap();
    let turned = c.rotation_apply(&r, &v).unwrap();
    assert_eq!(turned.dtype(), DType::F32);
    let turned: Vec<f32> = turned.to_vec();
    assert!((turned[1] - 1.0).abs() < 1e-6, "{turned:?}");
}

#[test]
fn a_batch_of_rotations_turns_one_vector() {
    let c = client();
    let r = c
        .rotation_from_rotvec(&tensor(&[0.0, 0.0, PI / 2.0, 0.0, 0.0, PI], &[2, 3]))
        .unwrap();
    let v = c
        .rotation_apply(&r, &tensor(&[1.0, 0.0, 0.0], &[3]))
        .unwrap();
    assert_eq!(v.shape(), &[2, 3]);
    let v: Vec<f64> = v.to_vec();
    for (got, want) in v.iter().zip([0.0, 1.0, 0.0, -1.0, 0.0, 0.0]) {
        assert!((got - want).abs() < 1e-12, "{v:?}");
    }
}

#[test]
fn mismatched_rotation_shapes_are_refused() {
    let c = client();
    assert!(c.rotation_from_rotvec(&tensor(&[1.0, 2.0], &[2])).is_err());
    let axis = tensor(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], &[3, 3]);
    assert!(
        c.rotation_from_axis_angle(&axis, &tensor(&[1.0, 2.0], &[2]))
            .is_err()
    );
    let two = c.rotation_identity(Some(2)).unwrap();
    let three = c.rotation_identity(Some(3)).unwrap();
    assert!(c.rotation_compose(&two, &three).is_err());
    assert!(c.rotation_slerp(&two, &three, 0.5).is_err());
}

#[test]
fn orthogonal_procrustes_undoes_a_known_turn() {
    let c = client();
    let a: Vec<f64> = (0..15).map(noise).collect();
    let a = tensor(&a, &[5, 3]);
    let turn = c
        .rotation_from_rotvec(&tensor(&[0.3, -0.8, 1.1], &[3]))
        .unwrap();
    let r = c.rotation_as_matrix(&turn).unwrap();
    let want: Vec<f64> = r.to_vec();
    let r = &want;
    // b = a @ r
    let rows: Vec<f64> = a.to_vec();
    let b: Vec<f64> = (0..15)
        .map(|i| (0..3).map(|k| rows[i / 3 * 3 + k] * r[k * 3 + i % 3]).sum())
        .collect();
    let (got, residual) = c.orthogonal_procrustes(&a, &tensor(&b, &[5, 3])).unwrap();
    let got: Vec<f64> = got.contiguous().unwrap().to_vec();
    assert!(residual < 1e-9, "residual {residual}");
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-9, "{got:?} {want:?}");
    }
}

#[test]
fn the_scale_is_the_best_one_when_a_reflection_is_not_allowed() {
    let c = client();
    let source: Vec<f64> = (0..24).map(noise).collect();
    // Mirrored in z and twice as large: no rotation fits.
    let target: Vec<f64> = source
        .iter()
        .enumerate()
        .map(|(i, v)| if i % 3 == 2 { -2.0 * v } else { 2.0 * v })
        .collect();
    let (s, t) = (tensor(&source, &[8, 3]), tensor(&target, &[8, 3]));
    let fit = c.procrustes(&s, &t, true, false).unwrap();
    let (r, scale) = (fit.rotation, fit.scale);
    let turned: Vec<f64> = c.rotation_apply(&r, &s).unwrap().to_vec();
    let centered = |x: &[f64]| -> Vec<f64> {
        let mean: Vec<f64> = (0..3)
            .map(|k| x.iter().skip(k).step_by(3).sum::<f64>() / 8.0)
            .collect();
        x.iter().enumerate().map(|(i, v)| v - mean[i % 3]).collect()
    };
    let (p, q) = (centered(&turned), centered(&target));
    let error = |k: f64| -> f64 { p.iter().zip(&q).map(|(p, q)| (k * p - q).powi(2)).sum() };
    let best = error(scale);
    assert!(
        best <= error(scale * 1.01) && best <= error(scale * 0.99),
        "scale {scale}"
    );
    assert!((best - fit.disparity).abs() < 1e-9);
}

/// The share of the sphere nearest to each point, by sampling it evenly.
fn sampled_areas(points: &[f64]) -> Vec<f64> {
    let samples = 200_000;
    let golden = PI * (3.0 - 5f64.sqrt());
    let mut count = vec![0usize; points.len() / 3];
    for i in 0..samples {
        let z = 1.0 - (2.0 * i as f64 + 1.0) / samples as f64;
        let r = (1.0 - z * z).sqrt();
        let (y, x) = (golden * i as f64).sin_cos();
        let v = [r * x, r * y, z];
        let near = |p: &[f64]| -> f64 { p.iter().zip(v).map(|(p, v)| p * v).sum() };
        let nearest = (0..count.len())
            .max_by(|&a, &b| {
                near(&points[a * 3..a * 3 + 3]).total_cmp(&near(&points[b * 3..b * 3 + 3]))
            })
            .unwrap();
        count[nearest] += 1;
    }
    count
        .iter()
        .map(|&k| 4.0 * PI * k as f64 / samples as f64)
        .collect()
}

#[test]
fn spherical_regions_have_the_area_nearest_their_point() {
    let c = client();
    let unit = |mut v: Vec<f64>| {
        let len = length(&v);
        v.iter_mut().for_each(|x| *x /= len);
        v
    };
    let around: Vec<f64> = (0..20)
        .flat_map(|i| unit(vec![noise(3 * i), noise(3 * i + 1), noise(3 * i + 2)]))
        .collect();
    // None below the equator, so the hull does not hold the center.
    let above: Vec<f64> = (0..12)
        .flat_map(|i| {
            unit(vec![
                noise(3 * i),
                noise(3 * i + 1),
                0.2 + noise(3 * i + 2).abs(),
            ])
        })
        .collect();
    // Four points of a cube share each vertex.
    let cube: Vec<f64> = (0..8)
        .flat_map(|i| {
            let side = |bit: usize| if i >> bit & 1 == 1 { 1.0 } else { -1.0 };
            unit(vec![side(0), side(1), side(2)])
        })
        .collect();
    for (name, points) in [("around", around), ("above", above), ("cube", cube)] {
        let n = points.len() / 3;
        let want = sampled_areas(&points);
        let (radius, center) = (2.5, [1.0, -2.0, 0.5]);
        let moved: Vec<f64> = points
            .iter()
            .enumerate()
            .map(|(i, v)| v * radius + center[i % 3])
            .collect();
        let sv = c
            .spherical_voronoi(
                &tensor(&moved, &[n, 3]),
                radius,
                Some(&tensor(&center, &[3])),
            )
            .unwrap();
        let sv = c.spherical_voronoi_sort_regions(&sv).unwrap();
        let areas: Vec<f64> = c.spherical_voronoi_region_areas(&sv).unwrap().to_vec();
        let total: f64 = areas.iter().sum();
        let sphere = 4.0 * PI * radius * radius;
        assert!((total - sphere).abs() < 1e-6, "{name}: {total} of {sphere}");
        for (i, (got, want)) in areas.iter().zip(want).enumerate() {
            let got = got / (radius * radius);
            assert!((got - want).abs() < 0.01, "{name} {i}: {got} {want}");
        }
    }
}
