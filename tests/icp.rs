//! Integration tests for PCA normal estimation and point-to-plane ICP registration.

use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use solvr::spatial::{IcpAlgorithms, IcpConfig, RigidTransform3D};

fn setup() -> (CpuClient, CpuDevice) {
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    (client, device)
}

#[test]
fn test_estimate_normals_planar_grid_f64() {
    let (client, device) = setup();
    let mut pts = Vec::new();
    for i in 0..5 {
        for j in 0..5 {
            pts.push(i as f64 * 0.5);
            pts.push(j as f64 * 0.5);
            pts.push(1.25);
        }
    }
    let n = pts.len() / 3;
    let tensor = Tensor::<CpuRuntime>::from_slice(&pts, &[n, 3], &device).unwrap();
    let normals = client.estimate_normals(&tensor, 8).unwrap();

    assert_eq!(normals.shape(), &[n, 3]);
    let data = normals.try_to_vec::<f64>().unwrap();
    for chunk in data.as_chunks::<3>().0 {
        let len = (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-12, "normal not unit length: {len}");
        assert!(
            chunk[2].abs() > 0.999,
            "planar grid normal not aligned with +/-Z: {:?}",
            chunk
        );
    }
}

#[test]
fn test_estimate_normals_planar_grid_f32() {
    let (client, device) = setup();
    let mut pts = Vec::new();
    for i in 0..4 {
        for j in 0..4 {
            pts.push(i as f32 * 0.5);
            pts.push(j as f32 * 0.5);
            pts.push(0.0f32);
        }
    }
    let n = pts.len() / 3;
    let tensor = Tensor::<CpuRuntime>::from_slice(&pts, &[n, 3], &device).unwrap();
    let normals = client.estimate_normals(&tensor, 6).unwrap();

    assert_eq!(normals.shape(), &[n, 3]);
    let data = normals.try_to_vec::<f32>().unwrap();
    for chunk in data.as_chunks::<3>().0 {
        let len = (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-5, "normal not unit length: {len}");
        assert!(
            chunk[2].abs() > 0.999,
            "planar grid normal not aligned with +/-Z: {:?}",
            chunk
        );
    }
}

#[test]
fn test_icp_point_to_plane_recovers_rigid_transform() {
    let (client, device) = setup();

    // Build a 3-plane L-corner point cloud so all 6 rigid DOFs are constrained.
    let mut target_pts = Vec::new();
    for i in 0..6 {
        for j in 0..6 {
            let u = i as f64 * 0.4;
            let v = j as f64 * 0.4;
            // XY plane (z = 0)
            target_pts.push([u, v, 0.0]);
            // XZ plane (y = 0)
            target_pts.push([u, 0.0, v + 0.2]);
            // YZ plane (x = 0)
            target_pts.push([0.0, u + 0.2, v + 0.2]);
        }
    }

    let true_transform = RigidTransform3D::from_rodrigues([0.05, -0.04, 0.06], [0.12, -0.08, 0.09]);
    let inv_true = true_transform.inverse();

    let mut target_flat = Vec::with_capacity(target_pts.len() * 3);
    let mut source_flat = Vec::with_capacity(target_pts.len() * 3);
    for &q in &target_pts {
        target_flat.extend_from_slice(&q);
        let s = inv_true.apply(q);
        source_flat.extend_from_slice(&s);
    }

    let n = target_pts.len();
    let source = Tensor::<CpuRuntime>::from_slice(&source_flat, &[n, 3], &device).unwrap();
    let target = Tensor::<CpuRuntime>::from_slice(&target_flat, &[n, 3], &device).unwrap();

    let config = IcpConfig {
        max_iterations: 60,
        tolerance: 1e-7,
        max_correspondence_dist: 1.5,
        normal_k_neighbors: 10,
    };

    let result = client
        .register_icp_point_to_plane(&source, &target, &config)
        .unwrap();

    assert!(result.converged, "ICP did not converge: {result:?}");
    assert!(
        result.rms_residual < 1e-5,
        "RMS residual too high: {}",
        result.rms_residual
    );
    assert_eq!(result.inlier_count, n);

    for axis in 0..3 {
        let dt = (result.transform.translation[axis] - true_transform.translation[axis]).abs();
        assert!(
            dt < 1e-4,
            "translation[{axis}] mismatch: got {}, expected {}",
            result.transform.translation[axis],
            true_transform.translation[axis]
        );
        for col in 0..3 {
            let dr =
                (result.transform.rotation[axis][col] - true_transform.rotation[axis][col]).abs();
            assert!(
                dr < 1e-4,
                "rotation[{axis}][{col}] mismatch: got {}, expected {}",
                result.transform.rotation[axis][col],
                true_transform.rotation[axis][col]
            );
        }
    }
}

#[test]
fn test_icp_validation_errors() {
    let (client, device) = setup();

    // Bad shape: [N, 2] instead of [N, 3]
    let pts_2d =
        Tensor::<CpuRuntime>::from_slice(&[0.0f64, 0.0, 1.0, 0.0, 0.0, 1.0], &[3, 2], &device)
            .unwrap();
    assert!(client.estimate_normals(&pts_2d, 3).is_err());

    // Bad shape: 1D
    let pts_1d = Tensor::<CpuRuntime>::from_slice(&[0.0f64, 1.0, 2.0], &[3], &device).unwrap();
    assert!(client.estimate_normals(&pts_1d, 3).is_err());

    // k < 3
    let pts_3d = Tensor::<CpuRuntime>::from_slice(
        &[0.0f64, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[3, 3],
        &device,
    )
    .unwrap();
    assert!(client.estimate_normals(&pts_3d, 2).is_err());

    // Invalid configs
    let bad_iter = IcpConfig {
        max_iterations: 0,
        ..IcpConfig::default()
    };
    assert!(bad_iter.validate().is_err());

    let bad_tol = IcpConfig {
        tolerance: 0.0,
        ..IcpConfig::default()
    };
    assert!(bad_tol.validate().is_err());

    let bad_dist = IcpConfig {
        max_correspondence_dist: -1.0,
        ..IcpConfig::default()
    };
    assert!(bad_dist.validate().is_err());

    let bad_k = IcpConfig {
        normal_k_neighbors: 2,
        ..IcpConfig::default()
    };
    assert!(bad_k.validate().is_err());

    // Too few points for ICP (< 6)
    assert!(
        client
            .register_icp_point_to_plane(&pts_3d, &pts_3d, &IcpConfig::default())
            .is_err()
    );
}
