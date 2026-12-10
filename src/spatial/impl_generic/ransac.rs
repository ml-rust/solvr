//! Generic deterministic SplitMix64 RANSAC 3D shape fitting (plane, cylinder, sphere).
//!
//! Reuses `[N, 3]` tensor extraction, validation, PCA normal estimation, and 3x3 symmetric
//! Jacobi eigendecomposition from [`super::icp`].

use crate::DType;
use crate::spatial::traits::ransac::{RansacConfig, RansacCylinder, RansacPlane, RansacSphere};
use crate::spatial::validate_points_dtype;
use numr::error::{Error, Result};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use super::icp::{
    cross3, dot3, estimate_pca_normals, extract_points_3d, normalize3, smallest_eigenvector_sym3,
    validate_points_3d,
};

/// Fits a 3D plane to `points` `[N, 3]` using seeded RANSAC and PCA least-squares refit.
pub fn fit_plane_ransac_impl<R, C>(
    _client: &C,
    points: &Tensor<R>,
    normals: Option<&Tensor<R>>,
    config: &RansacConfig,
) -> Result<Option<RansacPlane>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    const OP: &str = "fit_plane_ransac";
    config.validate()?;
    validate_points_dtype(points.dtype(), OP)?;
    validate_points_3d(points.shape(), OP)?;

    let pts = extract_points_3d(points, OP)?;
    let opt_normals = extract_optional_normals(normals, pts.len(), OP)?;

    let n_pts = pts.len();
    if n_pts < config.min_inliers {
        return Ok(None);
    }

    let cos_thresh = config.normal_angle_threshold_deg.to_radians().cos();
    let mut rng = SplitMix64::new(config.seed);
    let mut best_count = 0usize;
    let mut best_model: Option<([f64; 3], f64)> = None;

    for _ in 0..config.max_iterations {
        let [i0, i1, i2] = rng.sample_distinct::<3>(n_pts);
        let p0 = pts[i0];
        let Some(n) = normalize3(cross3(sub3(pts[i1], p0), sub3(pts[i2], p0))) else {
            continue;
        };

        if let Some(norms) = opt_normals.as_deref()
            && (dot3(n, norms[i0]).abs() < cos_thresh
                || dot3(n, norms[i1]).abs() < cos_thresh
                || dot3(n, norms[i2]).abs() < cos_thresh)
        {
            continue;
        }

        let d = dot3(n, p0);
        let mut count = 0usize;
        if let Some(norms) = opt_normals.as_deref() {
            for (&p, &pn) in pts.iter().zip(norms.iter()) {
                if (dot3(n, p) - d).abs() <= config.distance_threshold
                    && dot3(n, pn).abs() >= cos_thresh
                {
                    count += 1;
                }
            }
        } else {
            for &p in &pts {
                if (dot3(n, p) - d).abs() <= config.distance_threshold {
                    count += 1;
                }
            }
        }

        if count > best_count {
            best_count = count;
            best_model = Some((n, d));
        }
    }

    let Some((init_n, init_d)) = best_model else {
        return Ok(None);
    };
    if best_count < config.min_inliers {
        return Ok(None);
    }

    // Collect initial inliers and refine plane via PCA.
    let mut init_pts = Vec::with_capacity(best_count);
    if let Some(norms) = opt_normals.as_deref() {
        for (&p, &pn) in pts.iter().zip(norms.iter()) {
            if (dot3(init_n, p) - init_d).abs() <= config.distance_threshold
                && dot3(init_n, pn).abs() >= cos_thresh
            {
                init_pts.push(p);
            }
        }
    } else {
        for &p in &pts {
            if (dot3(init_n, p) - init_d).abs() <= config.distance_threshold {
                init_pts.push(p);
            }
        }
    }

    let Some((refined_n, refined_centroid)) = fit_plane_pca(&init_pts) else {
        return Ok(None);
    };
    let refined_n = canonicalize_dir(refined_n);
    let refined_d = dot3(refined_n, refined_centroid);

    // Re-collect final inliers and compute centroid, offset, and RMS residual.
    let mut inlier_indices = Vec::with_capacity(best_count);
    let mut centroid = [0.0; 3];
    if let Some(norms) = opt_normals.as_deref() {
        for (idx, (&p, &pn)) in pts.iter().zip(norms.iter()).enumerate() {
            if (dot3(refined_n, p) - refined_d).abs() <= config.distance_threshold
                && dot3(refined_n, pn).abs() >= cos_thresh
            {
                inlier_indices.push(idx);
                centroid[0] += p[0];
                centroid[1] += p[1];
                centroid[2] += p[2];
            }
        }
    } else {
        for (idx, &p) in pts.iter().enumerate() {
            if (dot3(refined_n, p) - refined_d).abs() <= config.distance_threshold {
                inlier_indices.push(idx);
                centroid[0] += p[0];
                centroid[1] += p[1];
                centroid[2] += p[2];
            }
        }
    }

    if inlier_indices.len() < config.min_inliers {
        return Ok(None);
    }

    let inv_n = 1.0 / (inlier_indices.len() as f64);
    centroid[0] *= inv_n;
    centroid[1] *= inv_n;
    centroid[2] *= inv_n;
    let offset = dot3(refined_n, centroid);

    let mut sq_err = 0.0f64;
    for &idx in &inlier_indices {
        let dist = dot3(refined_n, pts[idx]) - offset;
        sq_err += dist * dist;
    }
    let rms_residual = (sq_err * inv_n).sqrt();

    Ok(Some(RansacPlane {
        normal: refined_n,
        offset,
        centroid,
        inlier_indices,
        rms_residual,
    }))
}

/// Fits a 3D cylinder to `points` `[N, 3]` using 2-point normal-guided seeded RANSAC.
pub fn fit_cylinder_ransac_impl<R, C>(
    _client: &C,
    points: &Tensor<R>,
    normals: Option<&Tensor<R>>,
    config: &RansacConfig,
) -> Result<Option<RansacCylinder>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    const OP: &str = "fit_cylinder_ransac";
    config.validate()?;
    validate_points_dtype(points.dtype(), OP)?;
    validate_points_3d(points.shape(), OP)?;

    let pts = extract_points_3d(points, OP)?;
    let opt_normals = extract_optional_normals(normals, pts.len(), OP)?;

    let n_pts = pts.len();
    let min_needed = config.min_inliers.max(3);
    if n_pts < min_needed {
        return Ok(None);
    }

    let norms = match opt_normals {
        Some(n) => n,
        None => estimate_pca_normals(&pts, config.normal_k_neighbors.min(n_pts)),
    };

    let cos_thresh = config.normal_angle_threshold_deg.to_radians().cos();
    let mut rng = SplitMix64::new(config.seed);
    let mut best_count = 0usize;
    let mut best_cand: Option<([f64; 3], [f64; 3], f64)> = None;

    for _ in 0..config.max_iterations {
        let [i0, i1] = rng.sample_distinct::<2>(n_pts);
        let n0 = norms[i0];
        let n1 = norms[i1];
        let cross_n = cross3(n0, n1);
        let cross_len = norm3(cross_n);
        if cross_len < 0.15 {
            continue;
        }
        let axis = scale3(cross_n, 1.0 / cross_len);
        let (u, v) = orthonormal_basis(axis);

        let p0 = pts[i0];
        let p1 = pts[i1];
        let p0_2d = [dot3(p0, u), dot3(p0, v)];
        let p1_2d = [dot3(p1, u), dot3(p1, v)];
        let Some(d0_2d) = normalize2([dot3(n0, u), dot3(n0, v)]) else {
            continue;
        };
        let Some(d1_2d) = normalize2([dot3(n1, u), dot3(n1, v)]) else {
            continue;
        };

        // Closest-approach intersection of the projected normal lines in the (u, v) plane.
        let det = d0_2d[0] * (-d1_2d[1]) - d0_2d[1] * (-d1_2d[0]);
        if det.abs() < 1e-6 {
            continue;
        }
        let rhs = [p1_2d[0] - p0_2d[0], p1_2d[1] - p0_2d[1]];
        let t0 = (rhs[0] * (-d1_2d[1]) - rhs[1] * (-d1_2d[0])) / det;
        let c_2d = [p0_2d[0] + t0 * d0_2d[0], p0_2d[1] + t0 * d0_2d[1]];

        let r0 = (p0_2d[0] - c_2d[0]).hypot(p0_2d[1] - c_2d[1]);
        let r1 = (p1_2d[0] - c_2d[0]).hypot(p1_2d[1] - c_2d[1]);
        let radius = 0.5 * (r0 + r1);
        if !(config.min_radius..=config.max_radius).contains(&radius) {
            continue;
        }
        if (r0 - r1).abs() > config.distance_threshold {
            continue;
        }

        let origin = add3(scale3(u, c_2d[0]), scale3(v, c_2d[1]));

        let mut count = 0usize;
        for (&p, &pn) in pts.iter().zip(norms.iter()) {
            let rel = sub3(p, origin);
            let axial = dot3(rel, axis);
            let radial = sub3(rel, scale3(axis, axial));
            let rad_len = norm3(radial);
            if (rad_len - radius).abs() <= config.distance_threshold && rad_len > 1e-6 {
                let rad_dir = scale3(radial, 1.0 / rad_len);
                if dot3(rad_dir, pn).abs() >= cos_thresh {
                    count += 1;
                }
            }
        }

        if count > best_count {
            best_count = count;
            best_cand = Some((origin, axis, radius));
        }
    }

    let Some((init_origin, init_axis, init_radius)) = best_cand else {
        return Ok(None);
    };
    if best_count < config.min_inliers {
        return Ok(None);
    }

    // Refine axis direction as smallest eigenvector of sum(n_i * n_i^T) over inliers.
    let mut n_cov = [[0.0f64; 3]; 3];
    let mut init_pts = Vec::with_capacity(best_count);
    for (&p, &pn) in pts.iter().zip(norms.iter()) {
        let rel = sub3(p, init_origin);
        let axial = dot3(rel, init_axis);
        let radial = sub3(rel, scale3(init_axis, axial));
        let rad_len = norm3(radial);
        if (rad_len - init_radius).abs() <= config.distance_threshold && rad_len > 1e-6 {
            let rad_dir = scale3(radial, 1.0 / rad_len);
            if dot3(rad_dir, pn).abs() >= cos_thresh {
                init_pts.push(p);
                for r in 0..3 {
                    for c in r..3 {
                        n_cov[r][c] += pn[r] * pn[c];
                    }
                }
            }
        }
    }
    if init_pts.len() < config.min_inliers {
        return Ok(None);
    }
    n_cov[1][0] = n_cov[0][1];
    n_cov[2][0] = n_cov[0][2];
    n_cov[2][1] = n_cov[1][2];

    let ref_axis = canonicalize_dir(smallest_eigenvector_sym3(n_cov));
    let (u, v) = orthonormal_basis(ref_axis);
    let Some((cx, cy, ref_radius)) = fit_circle_kasa_projected(&init_pts, u, v) else {
        return Ok(None);
    };
    if !(config.min_radius..=config.max_radius).contains(&ref_radius) {
        return Ok(None);
    }
    let axis_point = add3(scale3(u, cx), scale3(v, cy));

    // Re-collect final inliers and compute axial bounds and RMS radial residual.
    let mut inlier_indices = Vec::with_capacity(best_count);
    let mut height_min = f64::INFINITY;
    let mut height_max = f64::NEG_INFINITY;
    let mut sq_err = 0.0f64;

    for (idx, (&p, &pn)) in pts.iter().zip(norms.iter()).enumerate() {
        let rel = sub3(p, axis_point);
        let axial = dot3(rel, ref_axis);
        let radial = sub3(rel, scale3(ref_axis, axial));
        let rad_len = norm3(radial);
        let err = rad_len - ref_radius;
        if err.abs() <= config.distance_threshold && rad_len > 1e-6 {
            let rad_dir = scale3(radial, 1.0 / rad_len);
            if dot3(rad_dir, pn).abs() >= cos_thresh {
                inlier_indices.push(idx);
                sq_err += err * err;
                height_min = height_min.min(axial);
                height_max = height_max.max(axial);
            }
        }
    }

    if inlier_indices.len() < config.min_inliers {
        return Ok(None);
    }

    let rms_residual = (sq_err / (inlier_indices.len() as f64)).sqrt();
    Ok(Some(RansacCylinder {
        axis_point,
        axis_dir: ref_axis,
        radius: ref_radius,
        height_min,
        height_max,
        inlier_indices,
        rms_residual,
    }))
}

/// Fits a 3D sphere to `points` `[N, 3]` using 4-point seeded RANSAC and algebraic refit.
pub fn fit_sphere_ransac_impl<R, C>(
    _client: &C,
    points: &Tensor<R>,
    config: &RansacConfig,
) -> Result<Option<RansacSphere>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    const OP: &str = "fit_sphere_ransac";
    config.validate()?;
    validate_points_dtype(points.dtype(), OP)?;
    validate_points_3d(points.shape(), OP)?;

    let pts = extract_points_3d(points, OP)?;
    let n_pts = pts.len();
    let min_needed = config.min_inliers.max(4);
    if n_pts < min_needed {
        return Ok(None);
    }

    let mut rng = SplitMix64::new(config.seed);
    let mut best_count = 0usize;
    let mut best_cand: Option<([f64; 3], f64)> = None;

    for _ in 0..config.max_iterations {
        let [i0, i1, i2, i3] = rng.sample_distinct::<4>(n_pts);
        let Some((center, radius)) = fit_sphere_4pt(pts[i0], pts[i1], pts[i2], pts[i3]) else {
            continue;
        };
        if !(config.min_radius..=config.max_radius).contains(&radius) {
            continue;
        }

        let mut count = 0usize;
        for &p in &pts {
            let err = (norm3(sub3(p, center)) - radius).abs();
            if err <= config.distance_threshold {
                count += 1;
            }
        }

        if count > best_count {
            best_count = count;
            best_cand = Some((center, radius));
        }
    }

    let Some((init_center, init_radius)) = best_cand else {
        return Ok(None);
    };
    if best_count < config.min_inliers {
        return Ok(None);
    }

    // Collect initial inliers and refine via centered algebraic least-squares fit.
    let mut init_pts = Vec::with_capacity(best_count);
    for &p in &pts {
        if (norm3(sub3(p, init_center)) - init_radius).abs() <= config.distance_threshold {
            init_pts.push(p);
        }
    }
    if init_pts.len() < min_needed {
        return Ok(None);
    }

    let Some((ref_center, ref_radius)) = fit_sphere_algebraic(&init_pts) else {
        return Ok(None);
    };
    if !(config.min_radius..=config.max_radius).contains(&ref_radius) {
        return Ok(None);
    }

    let mut inlier_indices = Vec::with_capacity(best_count);
    let mut sq_err = 0.0f64;
    for (idx, &p) in pts.iter().enumerate() {
        let err = norm3(sub3(p, ref_center)) - ref_radius;
        if err.abs() <= config.distance_threshold {
            inlier_indices.push(idx);
            sq_err += err * err;
        }
    }

    if inlier_indices.len() < config.min_inliers {
        return Ok(None);
    }

    let rms_residual = (sq_err / (inlier_indices.len() as f64)).sqrt();
    Ok(Some(RansacSphere {
        center: ref_center,
        radius: ref_radius,
        inlier_indices,
        rms_residual,
    }))
}

fn extract_optional_normals<R: Runtime<DType = DType>>(
    normals: Option<&Tensor<R>>,
    expected_n: usize,
    op: &'static str,
) -> Result<Option<Vec<[f64; 3]>>> {
    let Some(norm_tensor) = normals else {
        return Ok(None);
    };
    validate_points_dtype(norm_tensor.dtype(), op)?;
    validate_points_3d(norm_tensor.shape(), op)?;
    if norm_tensor.shape()[0] != expected_n {
        return Err(Error::ShapeMismatch {
            expected: vec![expected_n, 3],
            got: norm_tensor.shape().to_vec(),
        });
    }
    let raw = extract_points_3d(norm_tensor, op)?;
    let unit = raw
        .into_iter()
        .map(|n| normalize3(n).unwrap_or([0.0, 0.0, 0.0]))
        .collect();
    Ok(Some(unit))
}

fn fit_plane_pca(points: &[[f64; 3]]) -> Option<([f64; 3], [f64; 3])> {
    if points.len() < 3 {
        return None;
    }
    let inv_n = 1.0 / (points.len() as f64);
    let mut mean = [0.0; 3];
    for &p in points {
        mean[0] += p[0];
        mean[1] += p[1];
        mean[2] += p[2];
    }
    mean[0] *= inv_n;
    mean[1] *= inv_n;
    mean[2] *= inv_n;

    let mut cov = [[0.0; 3]; 3];
    for &p in points {
        let d = sub3(p, mean);
        for r in 0..3 {
            for c in r..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }
    cov[1][0] = cov[0][1];
    cov[2][0] = cov[0][2];
    cov[2][1] = cov[1][2];

    let normal = smallest_eigenvector_sym3(cov);
    Some((normal, mean))
}

/// Centered algebraic Kasa least-squares circle fit in 2D over points projected onto `(u, v)`.
fn fit_circle_kasa_projected(
    pts: &[[f64; 3]],
    u: [f64; 3],
    v: [f64; 3],
) -> Option<(f64, f64, f64)> {
    if pts.len() < 3 {
        return None;
    }
    let inv_n = 1.0 / (pts.len() as f64);
    let mut mx = 0.0;
    let mut my = 0.0;
    for &p in pts {
        mx += dot3(p, u);
        my += dot3(p, v);
    }
    mx *= inv_n;
    my *= inv_n;

    let mut ata = [[0.0f64; 3]; 3];
    let mut atb = [0.0f64; 3];
    for &p in pts {
        let x = dot3(p, u) - mx;
        let y = dot3(p, v) - my;
        let row = [2.0 * x, 2.0 * y, 1.0];
        let rhs = x * x + y * y;
        for r in 0..3 {
            atb[r] += row[r] * rhs;
            for c in r..3 {
                ata[r][c] += row[r] * row[c];
            }
        }
    }
    ata[1][0] = ata[0][1];
    ata[2][0] = ata[0][2];
    ata[2][1] = ata[1][2];

    let sol = solve_linear_3x3(ata, atb)?;
    let dcx = sol[0];
    let dcy = sol[1];
    let r2 = dcx * dcx + dcy * dcy + sol[2];
    if r2 <= 0.0 || !r2.is_finite() {
        return None;
    }
    Some((mx + dcx, my + dcy, r2.sqrt()))
}

/// Exact 4-point circumsphere via shifted `3x3` linear solve `(p_k - p_0) . c' = 0.5 * |p_k - p_0|^2`.
fn fit_sphere_4pt(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    p3: [f64; 3],
) -> Option<([f64; 3], f64)> {
    let u1 = sub3(p1, p0);
    let u2 = sub3(p2, p0);
    let u3 = sub3(p3, p0);
    let a = [u1, u2, u3];
    let b = [0.5 * dot3(u1, u1), 0.5 * dot3(u2, u2), 0.5 * dot3(u3, u3)];
    let c_local = solve_linear_3x3(a, b)?;
    let radius = norm3(c_local);
    if radius <= 0.0 || !radius.is_finite() {
        return None;
    }
    Some((add3(p0, c_local), radius))
}

/// Centered algebraic least-squares sphere fit with mean radial distance radius estimate.
fn fit_sphere_algebraic(pts: &[[f64; 3]]) -> Option<([f64; 3], f64)> {
    if pts.len() < 4 {
        return None;
    }
    let inv_n = 1.0 / (pts.len() as f64);
    let mut mean = [0.0; 3];
    for &p in pts {
        mean[0] += p[0];
        mean[1] += p[1];
        mean[2] += p[2];
    }
    mean[0] *= inv_n;
    mean[1] *= inv_n;
    mean[2] *= inv_n;

    let mut a = [[0.0f64; 3]; 3];
    let mut b = [0.0f64; 3];
    for &p in pts {
        let q = sub3(p, mean);
        let q2 = dot3(q, q);
        for r in 0..3 {
            b[r] += q2 * q[r];
            for c in r..3 {
                a[r][c] += 2.0 * q[r] * q[c];
            }
        }
    }
    a[1][0] = a[0][1];
    a[2][0] = a[0][2];
    a[2][1] = a[1][2];

    let c_local = solve_linear_3x3(a, b)?;
    let center = add3(mean, c_local);
    let mut radius_sum = 0.0f64;
    for &p in pts {
        radius_sum += norm3(sub3(p, center));
    }
    let radius = radius_sum * inv_n;
    if radius <= 0.0 || !radius.is_finite() {
        return None;
    }
    Some((center, radius))
}

fn solve_linear_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot_row = col;
        let mut pivot_val = a[col][col].abs();
        for (row, a_row) in a.iter().enumerate().skip(col + 1) {
            let v = a_row[col].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = row;
            }
        }
        if pivot_val < 1e-14 || !pivot_val.is_finite() {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 3];
    for row in (0..3).rev() {
        let mut sum = b[row];
        for k in (row + 1)..3 {
            sum -= a[row][k] * x[k];
        }
        let val = sum / a[row][row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }
    Some(x)
}

fn orthonormal_basis(axis: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_vec = if axis[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let u = normalize3(cross3(axis, ref_vec)).unwrap_or([1.0, 0.0, 0.0]);
    let v = cross3(axis, u);
    (u, v)
}

#[inline]
fn canonicalize_dir(v: [f64; 3]) -> [f64; 3] {
    let mut best_idx = 0usize;
    let mut best_abs = v[0].abs();
    for (i, &val) in v.iter().enumerate().skip(1) {
        let a = val.abs();
        if a > best_abs {
            best_abs = a;
            best_idx = i;
        }
    }
    if best_abs > 0.0 && v[best_idx] < 0.0 {
        [-v[0], -v[1], -v[2]]
    } else {
        v
    }
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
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

    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }

    fn sample_distinct<const K: usize>(&mut self, bound: usize) -> [usize; K] {
        let mut out = [0usize; K];
        let mut sorted = [0usize; K];
        for slot in 0..K {
            let mut v = self.next_usize(bound - slot);
            for &chosen in &sorted[..slot] {
                if v >= chosen {
                    v += 1;
                }
            }
            out[slot] = v;
            let mut pos = slot;
            while pos > 0 && sorted[pos - 1] > v {
                sorted[pos] = sorted[pos - 1];
                pos -= 1;
            }
            sorted[pos] = v;
        }
        out
    }
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

#[inline]
fn normalize2(v: [f64; 2]) -> Option<[f64; 2]> {
    let len = v[0].hypot(v[1]);
    if len > 1e-15 && len.is_finite() {
        Some([v[0] / len, v[1] / len])
    } else {
        None
    }
}
