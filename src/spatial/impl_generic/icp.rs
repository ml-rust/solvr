//! Generic PCA normal estimation and point-to-plane ICP implementation.
//!
//! Estimates surface normals via local k-NN PCA (`f64` 3x3 symmetric Jacobi
//! eigendecomposition), matches correspondences via a 3D spatial hash grid,
//! linearizes point-to-plane residuals into `6x6` normal equations solved by
//! partial-pivoting Gaussian elimination, and updates `SE(3)` via the Rodrigues
//! exponential map.

use std::collections::HashMap;

use crate::DType;
use crate::spatial::traits::icp::{IcpConfig, IcpResult, RigidTransform3D};
use crate::spatial::{validate_points_2d, validate_points_dtype};
use numr::error::{Error, Result};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Estimates unit surface normals for a 3D point cloud `[N, 3]` via local k-NN PCA.
pub fn estimate_normals_impl<R, C>(
    _client: &C,
    points: &Tensor<R>,
    k_neighbors: usize,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let dtype = points.dtype();
    validate_points_dtype(dtype, "estimate_normals")?;
    validate_points_3d(points.shape(), "estimate_normals")?;

    let n = points.shape()[0];
    if n < 3 {
        return Err(Error::InvalidArgument {
            arg: "points",
            reason: format!("estimate_normals requires at least 3 points, got {n}"),
        });
    }
    if k_neighbors < 3 {
        return Err(Error::InvalidArgument {
            arg: "k_neighbors",
            reason: format!("estimate_normals requires k_neighbors >= 3, got {k_neighbors}"),
        });
    }

    let pts = extract_points_3d(points, "estimate_normals")?;
    let normals = estimate_pca_normals(&pts, k_neighbors.min(n));

    let device = points.device();
    match dtype {
        DType::F64 => {
            let mut flat = Vec::with_capacity(n * 3);
            for normal in normals {
                flat.extend_from_slice(&normal);
            }
            Tensor::<R>::from_slice(&flat, &[n, 3], device)
        }
        DType::F32 => {
            let mut flat = Vec::with_capacity(n * 3);
            for normal in normals {
                flat.push(normal[0] as f32);
                flat.push(normal[1] as f32);
                flat.push(normal[2] as f32);
            }
            Tensor::<R>::from_slice(&flat, &[n, 3], device)
        }
        other => Err(Error::UnsupportedDType {
            dtype: other,
            op: "estimate_normals",
        }),
    }
}

/// Registers `source` `[N, 3]` onto `target` `[M, 3]` using point-to-plane ICP.
pub fn register_icp_point_to_plane_impl<R, C>(
    _client: &C,
    source: &Tensor<R>,
    target: &Tensor<R>,
    config: &IcpConfig,
) -> Result<IcpResult>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    config.validate()?;
    validate_points_dtype(source.dtype(), "register_icp_point_to_plane")?;
    validate_points_dtype(target.dtype(), "register_icp_point_to_plane")?;
    validate_points_3d(source.shape(), "register_icp_point_to_plane")?;
    validate_points_3d(target.shape(), "register_icp_point_to_plane")?;

    let src_n = source.shape()[0];
    let tgt_n = target.shape()[0];
    if src_n < 6 || tgt_n < 6 {
        return Err(Error::InvalidArgument {
            arg: "source",
            reason: format!(
                "ICP requires at least 6 source and 6 target points, got source={src_n}, target={tgt_n}"
            ),
        });
    }

    let mut src_pts = extract_points_3d(source, "register_icp_point_to_plane")?;
    let mut tgt_pts = extract_points_3d(target, "register_icp_point_to_plane")?;

    // Turning about a far origin, as map coordinates have it, looks the same as
    // moving. The fit is made about the center of the target.
    let center: [f64; 3] =
        std::array::from_fn(|k| tgt_pts.iter().map(|p| p[k]).sum::<f64>() / tgt_n as f64);
    for p in src_pts.iter_mut().chain(&mut tgt_pts) {
        for k in 0..3 {
            p[k] -= center[k];
        }
    }

    let corr_cell = (config.max_correspondence_dist * 0.5).max(0.05);
    let target_grid = SpatialHashGrid::build(&tgt_pts, corr_cell);
    let target_normals =
        estimate_pca_normals(&tgt_pts, config.normal_k_neighbors.min(tgt_pts.len()));

    let mut transform = RigidTransform3D::identity();
    let mut prev_rms = f64::INFINITY;
    let mut rms_residual = f64::INFINITY;
    let mut inlier_count = 0usize;
    let mut converged = false;
    let mut iterations = 0usize;
    let max_dist_sq = config.max_correspondence_dist * config.max_correspondence_dist;

    for iter in 0..config.max_iterations {
        iterations = iter + 1;
        let mut ata = [[0.0f64; 6]; 6];
        let mut atb = [0.0f64; 6];
        let mut sq_err_sum = 0.0f64;
        inlier_count = 0;

        for &s in &src_pts {
            let p = transform.apply(s);
            let Some((tgt_idx, _dist_sq)) = target_grid.nearest_within(p, &tgt_pts, max_dist_sq)
            else {
                continue;
            };
            let q = tgt_pts[tgt_idx];
            let n = target_normals[tgt_idx];
            let diff = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
            let r = dot3(diff, n);
            sq_err_sum += r * r;
            inlier_count += 1;

            let c = cross3(p, n);
            let j = [c[0], c[1], c[2], n[0], n[1], n[2]];
            for row in 0..6 {
                atb[row] -= j[row] * r;
                for col in row..6 {
                    ata[row][col] += j[row] * j[col];
                }
            }
        }

        if inlier_count < 6 {
            return Err(Error::InvalidArgument {
                arg: "max_correspondence_dist",
                reason: format!(
                    "ICP found only {inlier_count} inlier correspondences (minimum 6 required)"
                ),
            });
        }

        for row in 0..6 {
            for col in 0..row {
                ata[row][col] = ata[col][row];
            }
            // Small Levenberg-Marquardt regularization prevents singularity on planar clouds.
            ata[row][row] += 1e-10;
        }

        rms_residual = (sq_err_sum / (inlier_count as f64)).sqrt();

        let Some(dx) = solve_linear_6x6(ata, atb) else {
            break;
        };

        let omega = [dx[0], dx[1], dx[2]];
        let delta_t = [dx[3], dx[4], dx[5]];
        let delta = RigidTransform3D::from_rodrigues(omega, delta_t);
        transform = delta.compose(&transform);

        let rot_step = (omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]).sqrt();
        let trans_step =
            (delta_t[0] * delta_t[0] + delta_t[1] * delta_t[1] + delta_t[2] * delta_t[2]).sqrt();
        let rms_delta = (prev_rms - rms_residual).abs();

        if (rot_step < config.tolerance && trans_step < config.tolerance)
            || rms_delta < config.tolerance * 0.1
        {
            // Recompute final RMS after applying the last update.
            let mut final_sq = 0.0;
            let mut final_inliers = 0usize;
            for &s in &src_pts {
                let p = transform.apply(s);
                if let Some((tgt_idx, _)) = target_grid.nearest_within(p, &tgt_pts, max_dist_sq) {
                    let q = tgt_pts[tgt_idx];
                    let n = target_normals[tgt_idx];
                    let r = dot3([p[0] - q[0], p[1] - q[1], p[2] - q[2]], n);
                    final_sq += r * r;
                    final_inliers += 1;
                }
            }
            if final_inliers > 0 {
                rms_residual = (final_sq / (final_inliers as f64)).sqrt();
                inlier_count = final_inliers;
            }
            converged = true;
            break;
        }
        prev_rms = rms_residual;
    }

    // Back to the given coordinates: R (p - center) + t + center.
    let turned = transform.apply(center);
    for k in 0..3 {
        transform.translation[k] += center[k] - (turned[k] - transform.translation[k]);
    }

    Ok(IcpResult {
        transform,
        rms_residual,
        iterations,
        converged,
        inlier_count,
    })
}

pub(super) fn validate_points_3d(shape: &[usize], op: &'static str) -> Result<()> {
    validate_points_2d(shape, op)?;
    if shape[1] != 3 {
        return Err(Error::ShapeMismatch {
            expected: vec![shape[0], 3],
            got: shape.to_vec(),
        });
    }
    Ok(())
}

pub(super) fn extract_points_3d<R: Runtime<DType = DType>>(
    tensor: &Tensor<R>,
    op: &'static str,
) -> Result<Vec<[f64; 3]>> {
    let contig = tensor.contiguous()?;
    let flat: Vec<f64> = match tensor.dtype() {
        DType::F64 => contig.try_to_vec::<f64>()?,
        DType::F32 => contig
            .try_to_vec::<f32>()?
            .into_iter()
            .map(f64::from)
            .collect(),
        dtype => return Err(Error::UnsupportedDType { dtype, op }),
    };
    let n = tensor.shape()[0];
    let mut pts = Vec::with_capacity(n);
    for &p in flat.as_chunks::<3>().0 {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(Error::InvalidArgument {
                arg: "points",
                reason: format!("{op} input coordinates must be finite"),
            });
        }
        pts.push(p);
    }
    Ok(pts)
}

/// Fast `f64` 3D spatial hash grid for bounded nearest-neighbor queries.
struct SpatialHashGrid {
    inv_cell: f64,
    cell_size: f64,
    cells: HashMap<(i64, i64, i64), Vec<usize>>,
}

impl SpatialHashGrid {
    fn build(points: &[[f64; 3]], cell_size: f64) -> Self {
        let cell_size = cell_size.max(1e-6);
        let inv_cell = 1.0 / cell_size;
        let mut cells: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
        for (idx, &p) in points.iter().enumerate() {
            let key = Self::cell_key(p, inv_cell);
            cells.entry(key).or_default().push(idx);
        }
        Self {
            inv_cell,
            cell_size,
            cells,
        }
    }

    #[inline]
    fn cell_key(p: [f64; 3], inv_cell: f64) -> (i64, i64, i64) {
        (
            (p[0] * inv_cell).floor() as i64,
            (p[1] * inv_cell).floor() as i64,
            (p[2] * inv_cell).floor() as i64,
        )
    }

    fn nearest_within(
        &self,
        query: [f64; 3],
        points: &[[f64; 3]],
        max_dist_sq: f64,
    ) -> Option<(usize, f64)> {
        let (cx, cy, cz) = Self::cell_key(query, self.inv_cell);
        let max_r = (max_dist_sq.sqrt() * self.inv_cell).ceil() as i64;
        let mut best_idx = None;
        let mut best_d2 = max_dist_sq;

        for r in 0..=max_r {
            if best_idx.is_some() && r > 0 {
                let min_possible = ((r - 1) as f64) * self.cell_size;
                if min_possible * min_possible > best_d2 {
                    break;
                }
            }
            for dx in -r..=r {
                for dy in -r..=r {
                    for dz in -r..=r {
                        if r > 0 && dx.abs() != r && dy.abs() != r && dz.abs() != r {
                            continue;
                        }
                        if let Some(bucket) = self.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &idx in bucket {
                                let d2 = dist_sq3(query, points[idx]);
                                if d2 <= best_d2 {
                                    best_d2 = d2;
                                    best_idx = Some(idx);
                                }
                            }
                        }
                    }
                }
            }
        }
        best_idx.map(|idx| (idx, best_d2))
    }
}

/// Estimates unit surface normals via local k-NN PCA and 3x3 symmetric Jacobi eigendecomposition.
pub(super) fn estimate_pca_normals(points: &[[f64; 3]], k: usize) -> Vec<[f64; 3]> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    let k = k.clamp(3, n);

    let mut min_p = [f64::INFINITY; 3];
    let mut max_p = [f64::NEG_INFINITY; 3];
    for &p in points {
        for a in 0..3 {
            min_p[a] = min_p[a].min(p[a]);
            max_p[a] = max_p[a].max(p[a]);
        }
    }
    let span = [
        (max_p[0] - min_p[0]).max(1e-3),
        (max_p[1] - min_p[1]).max(1e-3),
        (max_p[2] - min_p[2]).max(1e-3),
    ];
    let max_span = span[0].max(span[1]).max(span[2]);
    let approx_spacing = (max_span / (n as f64).sqrt()).max(1e-3);
    let cell_size = (approx_spacing * 2.5).max(0.02);
    let grid = SpatialHashGrid::build(points, cell_size);

    let mut normals = Vec::with_capacity(n);
    let mut neighbors: Vec<(f64, usize)> = Vec::with_capacity(k * 4);

    for &p in points {
        neighbors.clear();
        let (cx, cy, cz) = SpatialHashGrid::cell_key(p, grid.inv_cell);
        let mut found_enough = false;
        for r in 0..=4i64 {
            for dx in -r..=r {
                for dy in -r..=r {
                    for dz in -r..=r {
                        if r > 0 && dx.abs() != r && dy.abs() != r && dz.abs() != r {
                            continue;
                        }
                        if let Some(bucket) = grid.cells.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &j in bucket {
                                neighbors.push((dist_sq3(p, points[j]), j));
                            }
                        }
                    }
                }
            }
            if neighbors.len() >= k {
                neighbors.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
                neighbors.truncate(k);
                let kth_d2 = neighbors[k - 1].0;
                let min_next = (r as f64) * grid.cell_size;
                if min_next * min_next >= kth_d2 {
                    found_enough = true;
                    break;
                }
            }
        }
        if !found_enough {
            neighbors.clear();
            for (j, &q) in points.iter().enumerate() {
                neighbors.push((dist_sq3(p, q), j));
            }
        }
        if neighbors.len() > k {
            neighbors.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
            neighbors.truncate(k);
        }

        let count = neighbors.len() as f64;
        let mut mean = [0.0; 3];
        for &(_, idx) in &neighbors {
            mean[0] += points[idx][0];
            mean[1] += points[idx][1];
            mean[2] += points[idx][2];
        }
        mean[0] /= count;
        mean[1] /= count;
        mean[2] /= count;

        let mut cov = [[0.0; 3]; 3];
        for &(_, idx) in &neighbors {
            let d = [
                points[idx][0] - mean[0],
                points[idx][1] - mean[1],
                points[idx][2] - mean[2],
            ];
            for row in 0..3 {
                for col in row..3 {
                    cov[row][col] += d[row] * d[col];
                }
            }
        }
        cov[1][0] = cov[0][1];
        cov[2][0] = cov[0][2];
        cov[2][1] = cov[1][2];

        let normal = smallest_eigenvector_sym3(cov);
        normals.push(normal);
    }

    normals
}

/// Computes the unit eigenvector corresponding to the smallest eigenvalue of a `3x3`
/// symmetric matrix using exact cyclic Jacobi rotations.
pub(super) fn smallest_eigenvector_sym3(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let negligible = 1e-15 * (a[0][0].abs() + a[1][1].abs() + a[2][2].abs());

    for _ in 0..32 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        if a[0][2].abs() > max_off {
            max_off = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > max_off {
            max_off = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if max_off <= negligible {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vrp = row[p];
            let vrq = row[q];
            row[p] = c * vrp - s * vrq;
            row[q] = s * vrp + c * vrq;
        }
    }

    let mut min_col = 0usize;
    if a[1][1] < a[min_col][min_col] {
        min_col = 1;
    }
    if a[2][2] < a[min_col][min_col] {
        min_col = 2;
    }
    let vec = [v[0][min_col], v[1][min_col], v[2][min_col]];
    normalize3(vec).unwrap_or([0.0, 0.0, 1.0])
}

/// Solves a `6x6` linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_linear_6x6(mut a: [[f64; 6]; 6], mut b: [f64; 6]) -> Option<[f64; 6]> {
    for col in 0..6 {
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
        for row in (col + 1)..6 {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..6 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0f64; 6];
    for row in (0..6).rev() {
        let mut sum = b[row];
        for k in (row + 1)..6 {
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

#[inline]
pub(super) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
pub(super) fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-15 && len.is_finite() {
        Some([v[0] / len, v[1] / len, v[2] / len])
    } else {
        None
    }
}
