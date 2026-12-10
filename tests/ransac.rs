//! Integration tests for RANSAC 3D shape fitting (plane, cylinder, sphere).

use std::f64::consts::PI;

use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use solvr::spatial::{IcpAlgorithms, RansacAlgorithms, RansacConfig};

fn setup() -> (CpuClient, CpuDevice) {
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    (client, device)
}

struct TestRng {
    state: u64,
}

impl TestRng {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[-1.0, 1.0]`.
    fn next_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let len = dot3(v, v).sqrt();
    [v[0] / len, v[1] / len, v[2] / len]
}

fn orthonormal_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_vec = if axis[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize3(cross3(axis, ref_vec));
    let v = cross3(axis, u);
    (u, v)
}

#[test]
fn test_fit_plane_ransac_noisy_with_outliers() {
    let (client, device) = setup();
    let mut rng = TestRng::new(0x1111_2222);

    let true_normal = normalize3([1.0, -2.0, 3.0]);
    let true_offset = 1.5;
    let origin = [
        true_normal[0] * true_offset,
        true_normal[1] * true_offset,
        true_normal[2] * true_offset,
    ];
    let (u, v) = orthonormal_basis(true_normal);

    let n_inliers = 200usize;
    let n_outliers = 60usize;
    let mut flat = Vec::with_capacity((n_inliers + n_outliers) * 3);

    for _ in 0..n_inliers {
        let su = 2.0 * rng.next_signed();
        let sv = 2.0 * rng.next_signed();
        let noise = 0.004 * rng.next_signed();
        let p = [
            origin[0] + su * u[0] + sv * v[0] + noise * true_normal[0],
            origin[1] + su * u[1] + sv * v[1] + noise * true_normal[1],
            origin[2] + su * u[2] + sv * v[2] + noise * true_normal[2],
        ];
        flat.extend_from_slice(&p);
    }

    let mut added = 0usize;
    while added < n_outliers {
        let p = [
            4.0 * rng.next_signed(),
            4.0 * rng.next_signed(),
            4.0 * rng.next_signed(),
        ];
        if (dot3(true_normal, p) - true_offset).abs() > 0.35 {
            flat.extend_from_slice(&p);
            added += 1;
        }
    }

    let n_total = n_inliers + n_outliers;
    let points = Tensor::<CpuRuntime>::from_slice(&flat, &[n_total, 3], &device).unwrap();
    let config = RansacConfig {
        distance_threshold: 0.02,
        min_inliers: 120,
        max_iterations: 400,
        seed: 42,
        ..RansacConfig::default()
    };

    // Fit without normals
    let plane = client
        .fit_plane_ransac(&points, None, &config)
        .unwrap()
        .expect("expected plane fit");

    let align = dot3(plane.normal, true_normal);
    assert!(
        align.abs() > 0.999,
        "plane normal mismatch: got {:?}, expected {:?}",
        plane.normal,
        true_normal
    );
    let signed_offset = if align >= 0.0 {
        plane.offset
    } else {
        -plane.offset
    };
    assert!(
        (signed_offset - true_offset).abs() < 0.02,
        "plane offset mismatch: got {signed_offset}, expected {true_offset}"
    );
    assert!(
        plane.inlier_indices.len() >= 195 && plane.inlier_indices.len() <= n_inliers,
        "unexpected plane inlier count: {}",
        plane.inlier_indices.len()
    );
    assert!(
        plane.rms_residual < 0.01,
        "plane RMS residual too high: {}",
        plane.rms_residual
    );

    // Determinism check
    let plane_repeat = client
        .fit_plane_ransac(&points, None, &config)
        .unwrap()
        .expect("expected deterministic plane fit");
    assert_eq!(plane, plane_repeat);

    // Fit with estimated normals
    let normals = client.estimate_normals(&points, 12).unwrap();
    let plane_with_normals = client
        .fit_plane_ransac(&points, Some(&normals), &config)
        .unwrap()
        .expect("expected normal-guided plane fit");
    assert!(dot3(plane_with_normals.normal, true_normal).abs() > 0.999);
    assert!(plane_with_normals.inlier_indices.len() >= 180);
}

#[test]
fn test_fit_cylinder_ransac_noisy_with_outliers() {
    let (client, device) = setup();
    let mut rng = TestRng::new(0x3333_4444);

    let true_axis = normalize3([0.2, -0.3, 0.93]);
    let (u, v) = orthonormal_basis(true_axis);
    let true_axis_pt = [
        1.2 * u[0] - 0.8 * v[0],
        1.2 * u[1] - 0.8 * v[1],
        1.2 * u[2] - 0.8 * v[2],
    ];
    let true_radius = 0.35;
    let h_min = -0.8;
    let h_max = 1.6;

    let n_angles = 24usize;
    let n_rings = 16usize;
    let n_inliers = n_angles * n_rings;
    let n_outliers = 50usize;
    let mut flat = Vec::with_capacity((n_inliers + n_outliers) * 3);

    for ring in 0..n_rings {
        let h = h_min + (h_max - h_min) * (ring as f64) / ((n_rings - 1) as f64);
        for ang in 0..n_angles {
            let theta = 2.0 * PI * (ang as f64) / (n_angles as f64);
            let r = true_radius + 0.002 * rng.next_signed();
            let c = theta.cos();
            let s = theta.sin();
            let p = [
                true_axis_pt[0] + h * true_axis[0] + r * (c * u[0] + s * v[0]),
                true_axis_pt[1] + h * true_axis[1] + r * (c * u[1] + s * v[1]),
                true_axis_pt[2] + h * true_axis[2] + r * (c * u[2] + s * v[2]),
            ];
            flat.extend_from_slice(&p);
        }
    }

    let mut added = 0usize;
    while added < n_outliers {
        let p = [
            3.5 * rng.next_signed(),
            3.5 * rng.next_signed(),
            3.5 * rng.next_signed(),
        ];
        let rel = [
            p[0] - true_axis_pt[0],
            p[1] - true_axis_pt[1],
            p[2] - true_axis_pt[2],
        ];
        let ax = dot3(rel, true_axis);
        let rad = [
            rel[0] - ax * true_axis[0],
            rel[1] - ax * true_axis[1],
            rel[2] - ax * true_axis[2],
        ];
        let dist = dot3(rad, rad).sqrt();
        if (dist - true_radius).abs() > 0.3 {
            flat.extend_from_slice(&p);
            added += 1;
        }
    }

    let n_total = n_inliers + n_outliers;
    let points = Tensor::<CpuRuntime>::from_slice(&flat, &[n_total, 3], &device).unwrap();
    let config = RansacConfig {
        distance_threshold: 0.02,
        normal_angle_threshold_deg: 20.0,
        min_inliers: 200,
        max_iterations: 800,
        min_radius: 0.1,
        max_radius: 1.0,
        normal_k_neighbors: 10,
        seed: 77,
    };

    let cyl = client
        .fit_cylinder_ransac(&points, None, &config)
        .unwrap()
        .expect("expected cylinder fit");

    assert!(
        dot3(cyl.axis_dir, true_axis).abs() > 0.995,
        "cylinder axis mismatch: got {:?}, expected {:?}",
        cyl.axis_dir,
        true_axis
    );
    assert!(
        (cyl.radius - true_radius).abs() < 0.015,
        "cylinder radius mismatch: got {}, expected {true_radius}",
        cyl.radius
    );
    let axis_diff = [
        cyl.axis_point[0] - true_axis_pt[0],
        cyl.axis_point[1] - true_axis_pt[1],
        cyl.axis_point[2] - true_axis_pt[2],
    ];
    let ax_proj = dot3(axis_diff, true_axis);
    let perp = [
        axis_diff[0] - ax_proj * true_axis[0],
        axis_diff[1] - ax_proj * true_axis[1],
        axis_diff[2] - ax_proj * true_axis[2],
    ];
    let axis_offset = dot3(perp, perp).sqrt();
    assert!(
        axis_offset < 0.02,
        "cylinder axis center offset too high: {axis_offset}"
    );
    assert!(
        ((cyl.height_max - cyl.height_min) - (h_max - h_min)).abs() < 0.1,
        "cylinder height span mismatch: [{}, {}]",
        cyl.height_min,
        cyl.height_max
    );
    assert!(
        cyl.inlier_indices.len() >= 340 && cyl.inlier_indices.len() <= n_inliers,
        "unexpected cylinder inlier count: {}",
        cyl.inlier_indices.len()
    );
    assert!(
        cyl.rms_residual < 0.01,
        "cylinder RMS residual too high: {}",
        cyl.rms_residual
    );
}

#[test]
fn test_fit_sphere_ransac_noisy_with_outliers() {
    let (client, device) = setup();
    let mut rng = TestRng::new(0x5555_6666);

    let true_center = [1.2, -0.8, 2.3];
    let true_radius = 0.75;
    let n_inliers = 240usize;
    let n_outliers = 60usize;
    let mut flat = Vec::with_capacity((n_inliers + n_outliers) * 3);

    // Fibonacci sphere points + small radial noise
    let golden_angle = PI * (3.0 - 5.0f64.sqrt());
    for i in 0..n_inliers {
        let y = 1.0 - 2.0 * ((i as f64) + 0.5) / (n_inliers as f64);
        let r_xy = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden_angle * (i as f64);
        let r = true_radius + 0.004 * rng.next_signed();
        let p = [
            true_center[0] + r * r_xy * theta.cos(),
            true_center[1] + r * y,
            true_center[2] + r * r_xy * theta.sin(),
        ];
        flat.extend_from_slice(&p);
    }

    let mut added = 0usize;
    while added < n_outliers {
        let p = [
            true_center[0] + 3.0 * rng.next_signed(),
            true_center[1] + 3.0 * rng.next_signed(),
            true_center[2] + 3.0 * rng.next_signed(),
        ];
        let d = [
            p[0] - true_center[0],
            p[1] - true_center[1],
            p[2] - true_center[2],
        ];
        if (dot3(d, d).sqrt() - true_radius).abs() > 0.3 {
            flat.extend_from_slice(&p);
            added += 1;
        }
    }

    let n_total = n_inliers + n_outliers;
    let points = Tensor::<CpuRuntime>::from_slice(&flat, &[n_total, 3], &device).unwrap();
    let config = RansacConfig {
        distance_threshold: 0.02,
        min_inliers: 150,
        max_iterations: 600,
        min_radius: 0.2,
        max_radius: 2.0,
        seed: 99,
        ..RansacConfig::default()
    };

    let sphere = client
        .fit_sphere_ransac(&points, &config)
        .unwrap()
        .expect("expected sphere fit");

    let center_err = [
        sphere.center[0] - true_center[0],
        sphere.center[1] - true_center[1],
        sphere.center[2] - true_center[2],
    ];
    let center_dist = dot3(center_err, center_err).sqrt();
    assert!(
        center_dist < 0.015,
        "sphere center mismatch: got {:?}, expected {:?}",
        sphere.center,
        true_center
    );
    assert!(
        (sphere.radius - true_radius).abs() < 0.015,
        "sphere radius mismatch: got {}, expected {true_radius}",
        sphere.radius
    );
    assert!(
        sphere.inlier_indices.len() >= 235 && sphere.inlier_indices.len() <= n_inliers,
        "unexpected sphere inlier count: {}",
        sphere.inlier_indices.len()
    );
    assert!(
        sphere.rms_residual < 0.01,
        "sphere RMS residual too high: {}",
        sphere.rms_residual
    );
}

#[test]
fn test_ransac_f32_support() {
    let (client, device) = setup();
    let mut flat = Vec::new();
    for i in 0..8 {
        for j in 0..8 {
            flat.push(i as f32 * 0.25);
            flat.push(j as f32 * 0.25);
            flat.push(2.0f32);
        }
    }
    let n = flat.len() / 3;
    let points = Tensor::<CpuRuntime>::from_slice(&flat, &[n, 3], &device).unwrap();
    let config = RansacConfig {
        distance_threshold: 0.01,
        min_inliers: 40,
        max_iterations: 100,
        seed: 7,
        ..RansacConfig::default()
    };
    let plane = client
        .fit_plane_ransac(&points, None, &config)
        .unwrap()
        .expect("expected f32 plane fit");
    assert!(plane.normal[2].abs() > 0.999);
    assert_eq!(plane.inlier_indices.len(), n);
}

#[test]
fn test_ransac_validation_errors_and_pure_noise_none() {
    let (client, device) = setup();

    // Config validation failures
    assert!(
        RansacConfig {
            distance_threshold: 0.0,
            ..RansacConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        RansacConfig {
            distance_threshold: f64::NAN,
            ..RansacConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        RansacConfig {
            normal_angle_threshold_deg: 0.0,
            ..RansacConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        RansacConfig {
            normal_angle_threshold_deg: 90.0,
            ..RansacConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        RansacConfig {
            min_inliers: 2,
            ..RansacConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        RansacConfig {
            max_iterations: 0,
            ..RansacConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        RansacConfig {
            min_radius: -0.1,
            ..RansacConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        RansacConfig {
            min_radius: 1.0,
            max_radius: 1.0,
            ..RansacConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        RansacConfig {
            normal_k_neighbors: 2,
            ..RansacConfig::default()
        }
        .validate()
        .is_err()
    );

    // Shape and NaN validation failures
    let pts_2d =
        Tensor::<CpuRuntime>::from_slice(&[0.0f64, 0.0, 1.0, 0.0, 0.0, 1.0], &[3, 2], &device)
            .unwrap();
    let cfg = RansacConfig::default();
    assert!(client.fit_plane_ransac(&pts_2d, None, &cfg).is_err());
    assert!(client.fit_cylinder_ransac(&pts_2d, None, &cfg).is_err());
    assert!(client.fit_sphere_ransac(&pts_2d, &cfg).is_err());

    let pts_valid = Tensor::<CpuRuntime>::from_slice(
        &[
            0.0f64, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
        ],
        &[4, 3],
        &device,
    )
    .unwrap();
    let normals_wrong_len = Tensor::<CpuRuntime>::from_slice(
        &[0.0f64, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        &[3, 3],
        &device,
    )
    .unwrap();
    assert!(
        client
            .fit_plane_ransac(&pts_valid, Some(&normals_wrong_len), &cfg)
            .is_err()
    );
    assert!(
        client
            .fit_cylinder_ransac(&pts_valid, Some(&normals_wrong_len), &cfg)
            .is_err()
    );

    let pts_nan = Tensor::<CpuRuntime>::from_slice(
        &[f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[3, 3],
        &device,
    )
    .unwrap();
    assert!(client.fit_sphere_ransac(&pts_nan, &cfg).is_err());

    // Too few points for min_inliers -> Ok(None)
    assert!(
        client
            .fit_plane_ransac(&pts_valid, None, &cfg)
            .unwrap()
            .is_none()
    );
    assert!(
        client
            .fit_cylinder_ransac(&pts_valid, None, &cfg)
            .unwrap()
            .is_none()
    );
    assert!(
        client
            .fit_sphere_ransac(&pts_valid, &cfg)
            .unwrap()
            .is_none()
    );

    // Pure uniform noise in [-10, 10]^3 -> Ok(None) for all three primitives
    let mut rng = TestRng::new(0xDEAD_BEEF);
    let n_noise = 80usize;
    let mut noise_flat = Vec::with_capacity(n_noise * 3);
    for _ in 0..n_noise {
        noise_flat.push(10.0 * rng.next_signed());
        noise_flat.push(10.0 * rng.next_signed());
        noise_flat.push(10.0 * rng.next_signed());
    }
    let noise_pts = Tensor::<CpuRuntime>::from_slice(&noise_flat, &[n_noise, 3], &device).unwrap();
    let strict_cfg = RansacConfig {
        distance_threshold: 0.01,
        min_inliers: 30,
        max_iterations: 200,
        min_radius: 0.1,
        max_radius: 5.0,
        seed: 123,
        ..RansacConfig::default()
    };
    assert!(
        client
            .fit_plane_ransac(&noise_pts, None, &strict_cfg)
            .unwrap()
            .is_none()
    );
    assert!(
        client
            .fit_cylinder_ransac(&noise_pts, None, &strict_cfg)
            .unwrap()
            .is_none()
    );
    assert!(
        client
            .fit_sphere_ransac(&noise_pts, &strict_cfg)
            .unwrap()
            .is_none()
    );
}
