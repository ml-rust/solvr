//! Generic spherical Voronoi diagram implementation.
//!
//! Algorithm: 3D convex hull → outward unit normals of its faces.
use crate::DType;
use crate::common::host_vec;

use crate::spatial::impl_generic::convex_hull::convex_hull_impl;
use crate::spatial::traits::spherical_voronoi::SphericalVoronoi;
use crate::spatial::{validate_points_2d, validate_points_dtype};
use numr::error::{Error, Result};
use numr::ops::{
    CompareOps, IndexingOps, ReduceOps, ScalarOps, SortingOps, TensorOps, TypeConversionOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use std::collections::HashMap;

/// Compute spherical Voronoi diagram.
pub fn spherical_voronoi_impl<R, C>(
    client: &C,
    points: &Tensor<R>,
    radius: f64,
    center: Option<&Tensor<R>>,
) -> Result<SphericalVoronoi<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R>
        + ScalarOps<R>
        + ReduceOps<R>
        + CompareOps<R>
        + IndexingOps<R>
        + SortingOps<R>
        + TypeConversionOps<R>
        + RuntimeClient<R>,
{
    validate_points_dtype(points.dtype(), "spherical_voronoi")?;
    validate_points_2d(points.shape(), "spherical_voronoi")?;

    let n = points.shape()[0];
    let d = points.shape()[1];
    let device = points.device();
    let dtype = points.dtype();

    if d != 3 {
        return Err(Error::InvalidArgument {
            arg: "points",
            reason: format!("Spherical Voronoi requires 3D points, got {}D", d),
        });
    }
    if n < 3 {
        return Err(Error::InvalidArgument {
            arg: "points",
            reason: format!("Need at least 3 points, got {}", n),
        });
    }
    if radius <= 0.0 {
        return Err(Error::InvalidArgument {
            arg: "radius",
            reason: "Radius must be positive".to_string(),
        });
    }

    let center_tensor = match center {
        Some(c) => c.clone(),
        None => Tensor::<R>::zeros(&[3], dtype, device)?,
    };

    // Compute convex hull of the points (they lie on a sphere, hull = all points)
    let hull = convex_hull_impl(client, points)?;

    // Hull simplices are triangular faces [n_faces, 3] with vertex indices
    let simplices_data: Vec<i64> = host_vec(&hull.simplices)?;
    let n_faces = hull.simplices.shape()[0];

    // Get all point coordinates (API boundary transfer)
    let points_data: Vec<f64> = host_vec(points)?;
    let center_data: Vec<f64> = host_vec(&center_tensor)?;

    // A point inside the hull, which tells the outside of each face
    let inside: [f64; 3] =
        std::array::from_fn(|k| points_data.iter().skip(k).step_by(3).sum::<f64>() / n as f64);

    // For each face, the point of the sphere nearest to its corners
    let mut vertices: Vec<f64> = Vec::with_capacity(n_faces * 3);
    // Map: point_index -> list of voronoi vertex indices
    let mut point_to_verts: HashMap<i64, Vec<usize>> = HashMap::new();

    for f in 0..n_faces {
        let i0 = simplices_data[f * 3] as usize;
        let i1 = simplices_data[f * 3 + 1] as usize;
        let i2 = simplices_data[f * 3 + 2] as usize;

        let corner = |i: usize| {
            [
                points_data[i * 3],
                points_data[i * 3 + 1],
                points_data[i * 3 + 2],
            ]
        };
        let normal = outward_normal(corner(i0), corner(i1), corner(i2), inside);

        let vert_idx = f;
        vertices.extend((0..3).map(|k| center_data[k] + radius * normal[k]));

        // Each face contributes this vertex to the regions of its 3 generator points
        for &pi in &[
            simplices_data[f * 3],
            simplices_data[f * 3 + 1],
            simplices_data[f * 3 + 2],
        ] {
            point_to_verts.entry(pi).or_default().push(vert_idx);
        }
    }

    // Build CSR regions
    let mut regions_indices: Vec<i64> = Vec::new();
    let mut regions_indptr: Vec<i64> = vec![0];

    for i in 0..n {
        if let Some(verts) = point_to_verts.get(&(i as i64)) {
            for &v in verts {
                regions_indices.push(v as i64);
            }
        }
        regions_indptr.push(regions_indices.len() as i64);
    }

    let regions_indices_final = if regions_indices.is_empty() {
        vec![-1i64]
    } else {
        regions_indices
    };

    Ok(SphericalVoronoi {
        points: points.clone(),
        center: center_tensor,
        radius,
        vertices: Tensor::<R>::from_slice(&vertices, &[n_faces, 3], device)?,
        regions_indices: Tensor::<R>::from_slice(
            &regions_indices_final,
            &[regions_indices_final.len()],
            device,
        )?,
        regions_indptr: Tensor::<R>::from_slice(&regions_indptr, &[regions_indptr.len()], device)?,
    })
}

/// Sort region vertices in counter-clockwise order.
///
/// For each region, sorts vertices by angle around the generator point
/// when projected onto the tangent plane.
pub fn spherical_voronoi_sort_regions_impl<R, C>(
    _client: &C,
    sv: &SphericalVoronoi<R>,
) -> Result<SphericalVoronoi<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let n = sv.points.shape()[0];
    let device = sv.points.device();

    let points_data: Vec<f64> = host_vec(&sv.points)?;
    let vertices_data: Vec<f64> = host_vec(&sv.vertices)?;
    let indices_data: Vec<i64> = host_vec(&sv.regions_indices)?;
    let indptr_data: Vec<i64> = host_vec(&sv.regions_indptr)?;
    let center_data: Vec<f64> = host_vec(&sv.center)?;

    let mut new_indices: Vec<i64> = Vec::with_capacity(indices_data.len());
    let mut new_indptr: Vec<i64> = vec![0];

    for i in 0..n {
        let start = indptr_data[i] as usize;
        let end = indptr_data[i + 1] as usize;

        if start >= end || (end - start == 1 && indices_data[start] == -1) {
            new_indptr.push(new_indices.len() as i64);
            continue;
        }

        let region_verts: Vec<i64> = indices_data[start..end].to_vec();

        // Generator point (shifted to origin-centered)
        let gx = points_data[i * 3] - center_data[0];
        let gy = points_data[i * 3 + 1] - center_data[1];
        let gz = points_data[i * 3 + 2] - center_data[2];
        let glen = (gx * gx + gy * gy + gz * gz).sqrt();
        let (gnx, gny, gnz) = (gx / glen, gy / glen, gz / glen);

        // Build orthonormal basis on tangent plane
        // Pick a reference vector not parallel to generator normal
        let (refx, refy, refz) = if gnx.abs() < 0.9 {
            (1.0, 0.0, 0.0)
        } else {
            (0.0, 1.0, 0.0)
        };
        // e1 = ref - (ref·gn)*gn, normalized
        let dot = refx * gnx + refy * gny + refz * gnz;
        let e1x = refx - dot * gnx;
        let e1y = refy - dot * gny;
        let e1z = refz - dot * gnz;
        let e1len = (e1x * e1x + e1y * e1y + e1z * e1z).sqrt();
        let (e1x, e1y, e1z) = (e1x / e1len, e1y / e1len, e1z / e1len);

        // e2 = gn × e1
        let e2x = gny * e1z - gnz * e1y;
        let e2y = gnz * e1x - gnx * e1z;
        let e2z = gnx * e1y - gny * e1x;

        // Compute angles for each vertex
        let mut vert_angles: Vec<(i64, f64)> = region_verts
            .iter()
            .map(|&vi| {
                let vi_usize = vi as usize;
                let vx = vertices_data[vi_usize * 3] - center_data[0];
                let vy = vertices_data[vi_usize * 3 + 1] - center_data[1];
                let vz = vertices_data[vi_usize * 3 + 2] - center_data[2];
                // Project onto tangent plane
                let proj1 = vx * e1x + vy * e1y + vz * e1z;
                let proj2 = vx * e2x + vy * e2y + vz * e2z;
                let angle = proj2.atan2(proj1);
                (vi, angle)
            })
            .collect();

        // NaN angles are treated as greater (pushed to end)
        vert_angles.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Greater));

        for (vi, _) in &vert_angles {
            new_indices.push(*vi);
        }
        new_indptr.push(new_indices.len() as i64);
    }

    let new_indices_final = if new_indices.is_empty() {
        vec![-1i64]
    } else {
        new_indices
    };

    Ok(SphericalVoronoi {
        points: sv.points.clone(),
        center: sv.center.clone(),
        radius: sv.radius,
        vertices: sv.vertices.clone(),
        regions_indices: Tensor::<R>::from_slice(
            &new_indices_final,
            &[new_indices_final.len()],
            device,
        )?,
        regions_indptr: Tensor::<R>::from_slice(&new_indptr, &[new_indptr.len()], device)?,
    })
}

/// Compute region areas on the sphere using spherical excess formula.
pub fn spherical_voronoi_region_areas_impl<R, C>(
    client: &C,
    sv: &SphericalVoronoi<R>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let n = sv.points.shape()[0];
    let device = sv.points.device();
    // The triangles below need neighboring corners.
    let sv = &spherical_voronoi_sort_regions_impl(client, sv)?;

    let points_data: Vec<f64> = host_vec(&sv.points)?;

    let vertices_data: Vec<f64> = host_vec(&sv.vertices)?;
    let indices_data: Vec<i64> = host_vec(&sv.regions_indices)?;
    let indptr_data: Vec<i64> = host_vec(&sv.regions_indptr)?;
    let center_data: Vec<f64> = host_vec(&sv.center)?;
    let r = sv.radius;

    let mut areas: Vec<f64> = Vec::with_capacity(n);

    for i in 0..n {
        let start = indptr_data[i] as usize;
        let end = indptr_data[i + 1] as usize;

        if start >= end || (end - start == 1 && indices_data[start] == -1) {
            areas.push(0.0);
            continue;
        }

        let region_verts: Vec<usize> = indices_data[start..end]
            .iter()
            .map(|&v| v as usize)
            .collect();
        let nv = region_verts.len();

        if nv < 3 {
            areas.push(0.0);
            continue;
        }

        // The region is convex around its generator, so the triangles from there
        // to each pair of neighboring corners fill it without overlap.
        let apex = unit_from_center(&points_data, i, &center_data);
        let corners: Vec<[f64; 3]> = region_verts
            .iter()
            .map(|&v| unit_from_center(&vertices_data, v, &center_data))
            .collect();
        let total_excess: f64 = (0..nv)
            .map(|j| spherical_excess(apex, corners[j], corners[(j + 1) % nv]))
            .sum();

        areas.push(total_excess * r * r);
    }

    Tensor::<R>::from_slice(&areas, &[n], device)
}

/// The unit normal of the triangle `a`, `b`, `c` that points away from `inside`.
///
/// The sphere's point there is as far from all three corners, and nearer to them
/// than to any other point of the hull.
fn outward_normal(a: [f64; 3], b: [f64; 3], c: [f64; 3], inside: [f64; 3]) -> [f64; 3] {
    let sub = |p: [f64; 3], q: [f64; 3]| [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
    let normal = cross(sub(b, a), sub(c, a));
    let len = dot(normal, normal).sqrt();
    let sign = if dot(normal, sub(a, inside)) < 0.0 {
        -1.0
    } else {
        1.0
    };
    normal.map(|v| sign * v / len)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Get unit vector from center to vertex.
fn unit_from_center(vertices: &[f64], vi: usize, center: &[f64]) -> [f64; 3] {
    let x = vertices[vi * 3] - center[0];
    let y = vertices[vi * 3 + 1] - center[1];
    let z = vertices[vi * 3 + 2] - center[2];
    let len = (x * x + y * y + z * z).sqrt();
    if len < 1e-30 {
        [0.0, 0.0, 1.0]
    } else {
        [x / len, y / len, z / len]
    }
}

/// The area of the triangle between three points of the unit sphere, positive
/// when they run counter-clockwise seen from outside.
///
/// Unlike the sum of the angles this stays exact when two corners coincide.
fn spherical_excess(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> f64 {
    2.0 * dot(a, cross(b, c)).atan2(1.0 + dot(a, b) + dot(b, c) + dot(c, a))
}
