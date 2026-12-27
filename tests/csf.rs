//! Integration tests for Cloth Simulation Filter (CSF) ground point classification.

use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use solvr::spatial::{CsfAlgorithms, CsfConfig};

fn setup() -> (CpuClient, CpuDevice) {
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    (client, device)
}

#[test]
fn test_csf_flat_ground_with_building_and_trees_exact_separation() {
    let (client, device) = setup();
    let mut flat = Vec::new();
    let mut is_true_ground = Vec::new();

    // Flat bare-earth ground over [0..20] x [0..20] at z = 5.0.
    // Building footprint at [7..12] x [7..12] replaces ground with roof at z = 13.0.
    for ix in 0..=20usize {
        for iy in 0..=20usize {
            let x = ix as f64;
            let y = iy as f64;
            if (7..=12).contains(&ix) && (7..=12).contains(&iy) {
                flat.extend_from_slice(&[x, y, 13.0]);
                is_true_ground.push(false);
            } else {
                flat.extend_from_slice(&[x, y, 5.0]);
                is_true_ground.push(true);
            }
        }
    }

    // Elevated tree canopy points above flat terrain.
    for i in 0..30usize {
        let x = 1.5 + ((i * 5) % 17) as f64;
        let y = 1.5 + ((i * 7) % 17) as f64;
        let z = 9.0 + (i % 4) as f64;
        flat.extend_from_slice(&[x, y, z]);
        is_true_ground.push(false);
    }

    let n = is_true_ground.len();
    let points = Tensor::<CpuRuntime>::from_slice(&flat, &[n, 3], &device).unwrap();
    let config = CsfConfig {
        cloth_resolution: 1.0,
        rigidness: 3,
        time_step: 0.65,
        gravity: 0.2,
        max_iterations: 400,
        class_threshold: 0.5,
    };

    let result = client.classify_ground_csf(&points, &config).unwrap();

    assert!(result.iterations >= 1 && result.iterations <= config.max_iterations);
    assert_eq!(result.ground_mask.len(), n);
    assert_eq!(
        result.ground_indices.len() + result.off_ground_indices.len(),
        n
    );

    let expected_ground: Vec<usize> = is_true_ground
        .iter()
        .enumerate()
        .filter_map(|(i, &g)| g.then_some(i))
        .collect();
    let expected_off_ground: Vec<usize> = is_true_ground
        .iter()
        .enumerate()
        .filter_map(|(i, &g)| (!g).then_some(i))
        .collect();

    assert_eq!(result.ground_mask, is_true_ground);
    assert_eq!(result.ground_indices, expected_ground);
    assert_eq!(result.off_ground_indices, expected_off_ground);
}

#[test]
fn test_csf_sloped_ground_with_building_and_canopy() {
    let (client, device) = setup();
    let mut flat = Vec::new();
    let mut is_true_ground = Vec::new();

    // Sloped bare-earth terrain over [0..30] x [0..30] with 1.0 spacing.
    for ix in 0..=30usize {
        for iy in 0..=30usize {
            let x = ix as f64;
            let y = iy as f64;
            let ground_z = 10.0 + 0.08 * x + 0.05 * y;

            if (10..=16).contains(&ix) && (10..=16).contains(&iy) {
                flat.extend_from_slice(&[x, y, ground_z + 8.0]);
                is_true_ground.push(false);
            } else {
                flat.extend_from_slice(&[x, y, ground_z]);
                is_true_ground.push(true);
            }
        }
    }

    // Elevated vegetation canopy points scattered above terrain.
    for i in 0..60usize {
        let x = 2.0 + ((i * 7) % 26) as f64 + 0.3;
        let y = 2.0 + ((i * 11) % 26) as f64 + 0.4;
        let ground_z = 10.0 + 0.08 * x + 0.05 * y;
        let canopy_h = 3.5 + (i % 5) as f64 * 0.8;
        flat.extend_from_slice(&[x, y, ground_z + canopy_h]);
        is_true_ground.push(false);
    }

    let n = is_true_ground.len();
    let points = Tensor::<CpuRuntime>::from_slice(&flat, &[n, 3], &device).unwrap();
    let config = CsfConfig {
        cloth_resolution: 1.0,
        rigidness: 3,
        time_step: 0.65,
        gravity: 0.2,
        max_iterations: 400,
        class_threshold: 0.5,
    };

    let result = client.classify_ground_csf(&points, &config).unwrap();
    assert_eq!(result.ground_mask.len(), n);
    assert_eq!(
        result.ground_indices.len() + result.off_ground_indices.len(),
        n
    );

    // Consistency between mask and index vectors.
    for &idx in &result.ground_indices {
        assert!(result.ground_mask[idx]);
    }
    for &idx in &result.off_ground_indices {
        assert!(!result.ground_mask[idx]);
    }

    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_count = 0usize;
    for (idx, &truth) in is_true_ground.iter().enumerate() {
        match (result.ground_mask[idx], truth) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_count += 1,
            (false, false) => {}
        }
    }
    let precision = tp as f64 / (tp + fp).max(1) as f64;
    let recall = tp as f64 / (tp + fn_count).max(1) as f64;
    let f1 = 2.0 * precision * recall / (precision + recall).max(1e-12);
    assert!(
        f1 > 0.95,
        "CSF ground F1 ({f1:.4}) below 0.95 (tp={tp}, fp={fp}, fn={fn_count})"
    );
}

#[test]
fn test_csf_f32_tensor_support() {
    let (client, device) = setup();
    let mut flat: Vec<f32> = Vec::new();
    let mut is_true_ground = Vec::new();

    for ix in 0..=15usize {
        for iy in 0..=15usize {
            let x = ix as f32;
            let y = iy as f32;
            let ground_z = 2.0 + 0.05 * x;
            if (5..=9).contains(&ix) && (5..=9).contains(&iy) {
                flat.extend_from_slice(&[x, y, ground_z + 6.0]);
                is_true_ground.push(false);
            } else {
                flat.extend_from_slice(&[x, y, ground_z]);
                is_true_ground.push(true);
            }
        }
    }

    let n = is_true_ground.len();
    let points = Tensor::<CpuRuntime>::from_slice(&flat, &[n, 3], &device).unwrap();
    let config = CsfConfig {
        rigidness: 3,
        ..CsfConfig::default()
    };

    let result = client.classify_ground_csf(&points, &config).unwrap();
    assert_eq!(result.ground_mask, is_true_ground);
    assert_eq!(
        result.ground_indices.len() + result.off_ground_indices.len(),
        n
    );
}

#[test]
fn test_csf_validation_errors() {
    let (client, device) = setup();

    // Config validation failures.
    assert!(
        CsfConfig {
            cloth_resolution: 0.0,
            ..CsfConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CsfConfig {
            cloth_resolution: f64::NAN,
            ..CsfConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CsfConfig {
            rigidness: 0,
            ..CsfConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CsfConfig {
            rigidness: 4,
            ..CsfConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CsfConfig {
            time_step: -0.1,
            ..CsfConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CsfConfig {
            gravity: 0.0,
            ..CsfConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CsfConfig {
            max_iterations: 0,
            ..CsfConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        CsfConfig {
            class_threshold: f64::INFINITY,
            ..CsfConfig::default()
        }
        .validate()
        .is_err()
    );

    let cfg = CsfConfig::default();

    // Bad shapes: [N, 2], 1D, and empty [0, 3].
    let pts_2d =
        Tensor::<CpuRuntime>::from_slice(&[0.0f64, 0.0, 1.0, 0.0, 0.0, 1.0], &[3, 2], &device)
            .unwrap();
    assert!(client.classify_ground_csf(&pts_2d, &cfg).is_err());

    let pts_1d = Tensor::<CpuRuntime>::from_slice(&[0.0f64, 0.0, 0.0], &[3], &device).unwrap();
    assert!(client.classify_ground_csf(&pts_1d, &cfg).is_err());

    let pts_empty = Tensor::<CpuRuntime>::from_slice(&[] as &[f64], &[0, 3], &device).unwrap();
    assert!(client.classify_ground_csf(&pts_empty, &cfg).is_err());

    // Non-finite coordinates: NaN and Inf.
    let pts_nan = Tensor::<CpuRuntime>::from_slice(
        &[f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[3, 3],
        &device,
    )
    .unwrap();
    assert!(client.classify_ground_csf(&pts_nan, &cfg).is_err());

    let pts_inf = Tensor::<CpuRuntime>::from_slice(
        &[0.0, f64::INFINITY, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[3, 3],
        &device,
    )
    .unwrap();
    assert!(client.classify_ground_csf(&pts_inf, &cfg).is_err());

    // Invalid config rejected by classify_ground_csf.
    let pts_valid = Tensor::<CpuRuntime>::from_slice(
        &[0.0f64, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        &[3, 3],
        &device,
    )
    .unwrap();
    let bad_cfg = CsfConfig {
        rigidness: 0,
        ..CsfConfig::default()
    };
    assert!(client.classify_ground_csf(&pts_valid, &bad_cfg).is_err());

    // Cloth grid safety cap (> 4M nodes) rejected.
    let pts_huge = Tensor::<CpuRuntime>::from_slice(
        &[0.0f64, 0.0, 0.0, 10_000.0, 10_000.0, 0.0],
        &[2, 3],
        &device,
    )
    .unwrap();
    let fine_cfg = CsfConfig {
        cloth_resolution: 1.0,
        ..CsfConfig::default()
    };
    assert!(client.classify_ground_csf(&pts_huge, &fine_cfg).is_err());
}

#[test]
fn a_small_time_step_still_drops_the_cloth() {
    let (client, device) = setup();
    // Flat ground at 5 m with one canopy point, and steps of 2e-5 m at first.
    let mut flat: Vec<f64> = (0..36)
        .flat_map(|i| [(i % 6) as f64, (i / 6) as f64, 5.0])
        .collect();
    flat.extend([2.5, 2.5, 9.0]);
    let points = Tensor::<CpuRuntime>::from_slice(&flat, &[37, 3], &device).unwrap();
    let config = CsfConfig {
        cloth_resolution: 1.0,
        rigidness: 3,
        time_step: 0.01,
        gravity: 0.2,
        max_iterations: 5000,
        class_threshold: 0.5,
    };
    let result = client.classify_ground_csf(&points, &config).unwrap();
    assert!(result.iterations > 1);
    assert_eq!(result.ground_indices.len(), 36);
    assert_eq!(result.off_ground_indices, [36]);
}
