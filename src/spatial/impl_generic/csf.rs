//! Generic Cloth Simulation Filter (CSF) ground point classification.
//!
//! Inverts point elevations (`-z`), drapes a rigid spring-mass cloth grid under gravity
//! over the inverted terrain height map with Verlet integration and iterative spring
//! relaxation, and classifies points within `config.class_threshold` of the bilinearly
//! sampled cloth surface as bare-earth ground.

use crate::DType;
use crate::spatial::traits::csf::{CsfConfig, CsfResult};
use crate::spatial::validate_points_dtype;
use numr::error::{Error, Result};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use super::icp::{extract_points_3d, validate_points_3d};

const MAX_CLOTH_NODES: usize = 4_000_000;
const DAMPING: f64 = 0.01;
const CONVERGENCE_TOL: f64 = 1e-4;

/// Classifies `points` `[N, 3]` into bare-earth ground and off-ground points using CSF.
pub fn classify_ground_csf_impl<R, C>(
    _client: &C,
    points: &Tensor<R>,
    config: &CsfConfig,
) -> Result<CsfResult>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    const OP: &str = "classify_ground_csf";
    config.validate()?;
    validate_points_dtype(points.dtype(), OP)?;
    validate_points_3d(points.shape(), OP)?;

    let pts = extract_points_3d(points, OP)?;
    if pts.is_empty() {
        return Err(Error::InvalidArgument {
            arg: "points",
            reason: "classify_ground_csf requires at least 1 input point".to_string(),
        });
    }

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_inv_z = f64::NEG_INFINITY;

    for &[x, y, z] in &pts {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        max_inv_z = max_inv_z.max(-z);
    }

    let res = config.cloth_resolution;
    let origin_x = min_x - res;
    let origin_y = min_y - res;
    let nx_f = ((max_x - min_x) / res).ceil();
    let ny_f = ((max_y - min_y) / res).ceil();
    if !nx_f.is_finite() || !ny_f.is_finite() || nx_f < 0.0 || ny_f < 0.0 {
        return Err(Error::InvalidArgument {
            arg: "cloth_resolution",
            reason: "CSF cloth grid dimensions are not finite; increase cloth_resolution"
                .to_string(),
        });
    }

    let nx = (nx_f as usize).saturating_add(3);
    let ny = (ny_f as usize).saturating_add(3);
    let total_nodes = nx.checked_mul(ny).ok_or_else(|| Error::InvalidArgument {
        arg: "cloth_resolution",
        reason: "CSF cloth grid dimensions overflow usize".to_string(),
    })?;
    if total_nodes > MAX_CLOTH_NODES {
        return Err(Error::InvalidArgument {
            arg: "cloth_resolution",
            reason: format!(
                "CSF cloth grid ({nx}x{ny} = {total_nodes} nodes) exceeds 4M node safety cap; increase cloth_resolution"
            ),
        });
    }

    // Build inverted-terrain height map: ground has the largest (-z) value per cloth node.
    let mut terrain_inv_z = vec![f64::NEG_INFINITY; total_nodes];
    for &[x, y, z] in &pts {
        let ix = (((x - origin_x) / res).round() as isize).clamp(0, (nx - 1) as isize) as usize;
        let iy = (((y - origin_y) / res).round() as isize).clamp(0, (ny - 1) as isize) as usize;
        let idx = iy * nx + ix;
        let inv_z = -z;
        if inv_z > terrain_inv_z[idx] {
            terrain_inv_z[idx] = inv_z;
        }
    }

    let init_z = max_inv_z + 2.0;
    let mut z = vec![init_z; total_nodes];
    let mut z_prev = vec![init_z; total_nodes];
    let mut movable = vec![true; total_nodes];

    let gravity_step = config.gravity * config.time_step * config.time_step;
    // The first step of the fall is one gravity step, which must not count as settled.
    let settled = CONVERGENCE_TOL.min(0.5 * gravity_step);
    let mut iterations = 0usize;

    for iter in 0..config.max_iterations {
        iterations = iter + 1;
        let mut max_delta = 0.0f64;

        // 1. Gravity displacement (Verlet step) in -inv_z direction.
        for idx in 0..total_nodes {
            if !movable[idx] {
                continue;
            }
            let cur = z[idx];
            let vel = (cur - z_prev[idx]) * (1.0 - DAMPING);
            let next = cur + vel - gravity_step;
            z_prev[idx] = cur;
            z[idx] = next;
        }

        // 2. Internal spring-relaxation stiffness passes.
        for _ in 0..config.rigidness {
            // Horizontal springs.
            for iy in 0..ny {
                let row = iy * nx;
                for ix in 0..(nx - 1) {
                    relax_spring(&mut z, &movable, row + ix, row + ix + 1);
                }
            }
            // Vertical springs.
            for iy in 0..(ny - 1) {
                let row = iy * nx;
                let next_row = (iy + 1) * nx;
                for ix in 0..nx {
                    relax_spring(&mut z, &movable, row + ix, next_row + ix);
                }
            }
        }

        // 3. Clamp against local inverted terrain height map.
        for idx in 0..total_nodes {
            if !movable[idx] {
                continue;
            }
            let floor_z = terrain_inv_z[idx];
            if floor_z.is_finite() && z[idx] <= floor_z {
                z[idx] = floor_z;
                z_prev[idx] = floor_z;
                movable[idx] = false;
            }
            let delta = (z[idx] - z_prev[idx]).abs();
            if delta > max_delta {
                max_delta = delta;
            }
        }

        if max_delta < settled {
            break;
        }
    }

    let grid = ClothGrid {
        z: &z,
        nx,
        ny,
        origin_x,
        origin_y,
        res,
    };

    // Classify input points by vertical distance to bilinearly interpolated cloth surface.
    let mut ground_indices = Vec::new();
    let mut off_ground_indices = Vec::new();
    let mut ground_mask = Vec::with_capacity(pts.len());

    for (idx, &[x, y, pz]) in pts.iter().enumerate() {
        let cloth_inv_z = grid.sample_bilinear(x, y);
        let cloth_z = -cloth_inv_z;
        let dz = (pz - cloth_z).abs();
        if dz <= config.class_threshold {
            ground_indices.push(idx);
            ground_mask.push(true);
        } else {
            off_ground_indices.push(idx);
            ground_mask.push(false);
        }
    }

    Ok(CsfResult {
        ground_indices,
        off_ground_indices,
        ground_mask,
        iterations,
    })
}

#[inline]
fn relax_spring(z: &mut [f64], movable: &[bool], a: usize, b: usize) {
    let ma = movable[a];
    let mb = movable[b];
    if !ma && !mb {
        return;
    }
    let diff = z[b] - z[a];
    if ma && mb {
        let half = 0.5 * diff;
        z[a] += half;
        z[b] -= half;
    } else if ma {
        z[a] += 0.875 * diff;
    } else {
        z[b] -= 0.875 * diff;
    }
}

struct ClothGrid<'a> {
    z: &'a [f64],
    nx: usize,
    ny: usize,
    origin_x: f64,
    origin_y: f64,
    res: f64,
}

impl ClothGrid<'_> {
    #[inline]
    fn sample_bilinear(&self, x: f64, y: f64) -> f64 {
        let fx = ((x - self.origin_x) / self.res).clamp(0.0, (self.nx - 1) as f64);
        let fy = ((y - self.origin_y) / self.res).clamp(0.0, (self.ny - 1) as f64);
        let ix0 = (fx.floor() as usize).min(self.nx - 1);
        let iy0 = (fy.floor() as usize).min(self.ny - 1);
        let ix1 = (ix0 + 1).min(self.nx - 1);
        let iy1 = (iy0 + 1).min(self.ny - 1);
        let tx = fx - (ix0 as f64);
        let ty = fy - (iy0 as f64);

        let z00 = self.z[iy0 * self.nx + ix0];
        let z10 = self.z[iy0 * self.nx + ix1];
        let z01 = self.z[iy1 * self.nx + ix0];
        let z11 = self.z[iy1 * self.nx + ix1];

        let z0 = z00 + (z10 - z00) * tx;
        let z1 = z01 + (z11 - z01) * tx;
        z0 + (z1 - z0) * ty
    }
}
