//! Clough-Tocher 2D interpolation generic implementation.
//!
//! C1-continuous piecewise cubic interpolation on Delaunay triangulation.
//! Uses the Clough-Tocher split: each triangle is divided into 3 sub-triangles
//! at the centroid, and cubic polynomials are fitted with C1 continuity.
//!
//! The gradient estimation uses a least-squares fit over each vertex's
//! neighboring triangles, similar to SciPy's approach.
//!
//! Fully on-device — zero GPU↔CPU transfers in both fit and evaluate.

use crate::interpolate::error::{InterpolateError, InterpolateResult};
use crate::interpolate::traits::clough_tocher::CloughTocher2D;
use crate::spatial::traits::delaunay::{Delaunay, DelaunayAlgorithms};
use numr::ops::{CompareOps, ConditionalOps, IndexingOps, ScalarOps, ScatterReduceOp};
use numr::prelude::DType;
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Fit a Clough-Tocher interpolant.
///
/// 1. Compute Delaunay triangulation
/// 2. Estimate gradients at each vertex via least-squares
pub fn clough_tocher_fit_impl<R, C>(
    client: &C,
    points: &Tensor<R>,
    values: &Tensor<R>,
    fill_value: f64,
) -> InterpolateResult<CloughTocher2D<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R>
        + CompareOps<R>
        + ConditionalOps<R>
        + IndexingOps<R>
        + DelaunayAlgorithms<R>
        + RuntimeClient<R>,
{
    if points.shape().len() != 2 || points.shape()[1] != 2 {
        return Err(InterpolateError::InvalidParameter {
            parameter: "points".to_string(),
            message: "points must be [n, 2]".to_string(),
        });
    }
    let n = points.shape()[0];
    if values.shape() != [n] {
        return Err(InterpolateError::ShapeMismatch {
            expected: n,
            actual: values.numel(),
            context: "clough_tocher_fit: points vs values".to_string(),
        });
    }
    if n < 3 {
        return Err(InterpolateError::InsufficientData {
            required: 3,
            actual: n,
            context: "clough_tocher_fit: need at least 3 points".to_string(),
        });
    }

    // Compute Delaunay triangulation
    let tri = client
        .delaunay(points)
        .map_err(|e| InterpolateError::NumericalError {
            message: format!("Delaunay triangulation failed: {}", e),
        })?;

    // Estimate gradients at each vertex
    let gradients = estimate_gradients(client, &tri, values)?;

    Ok(CloughTocher2D {
        triangulation: tri,
        values: values.clone(),
        gradients,
        fill_value,
    })
}

/// Evaluate the Clough-Tocher interpolant at query points.
///
/// Fully vectorized on-device: uses gather to look up triangle vertices,
/// values, and gradients, then computes barycentric coordinates and
/// Bernstein-Bézier evaluation in batched tensor ops. Zero GPU↔CPU transfers.
pub fn clough_tocher_evaluate_impl<R, C>(
    client: &C,
    ct: &CloughTocher2D<R>,
    xi: &Tensor<R>,
) -> InterpolateResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R>
        + CompareOps<R>
        + ConditionalOps<R>
        + IndexingOps<R>
        + DelaunayAlgorithms<R>
        + RuntimeClient<R>,
{
    if xi.shape().len() != 2 || xi.shape()[1] != 2 {
        return Err(InterpolateError::InvalidParameter {
            parameter: "xi".to_string(),
            message: "xi must be [m, 2]".to_string(),
        });
    }
    let m = xi.shape()[0];

    let device = client.device();
    let at = locate(client, &ct.triangulation, xi)?;
    let value = |i: usize| client.index_select(&ct.values, 0, &at.vertices[i]);
    let position = |i: usize| client.index_select(&ct.triangulation.points, 0, &at.vertices[i]);
    let gradient = |i: usize| client.index_select(&ct.gradients, 0, &at.vertices[i]);
    let f = [value(0)?, value(1)?, value(2)?];
    let p = [position(0)?, position(1)?, position(2)?];
    let g = [gradient(0)?, gradient(1)?, gradient(2)?];
    let b = &at.weights;

    // Control points of the three cubics that meet at the centroid.
    // A third of the way from vertex i to vertex j.
    let slope = |i: usize, towards: &Tensor<R>| -> InterpolateResult<Tensor<R>> {
        let along = client.mul(&g[i], &client.sub(towards, &p[i])?)?;
        let rise = client.mul_scalar(&client.sum(&along, &[1], false)?, 1.0 / 3.0)?;
        Ok(client.add(&f[i], &rise)?)
    };
    let centre = client.mul_scalar(&client.add(&client.add(&p[0], &p[1])?, &p[2])?, 1.0 / 3.0)?;
    let inward = [slope(0, &centre)?, slope(1, &centre)?, slope(2, &centre)?];
    // For the cubic opposite vertex i: the points on its edge j-k, and the one
    // inside it, which makes the slope across that edge vary linearly along it.
    // The triangle beyond the edge does the same, so the slopes agree.
    let mut edges = Vec::with_capacity(3);
    for i in 0..3 {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        let (near_j, near_k) = (slope(j, &p[k])?, slope(k, &p[j])?);
        let edge = client.sub(&p[k], &p[j])?;
        let to_centre = client.sub(&centre, &p[j])?;
        // Where the centroid projects onto the edge, as a fraction of it.
        let foot = client.div(
            &client.sum(&client.mul(&to_centre, &edge)?, &[1], false)?,
            &client.sum(&client.mul(&edge, &edge)?, &[1], false)?,
        )?;
        let across = |inner: &Tensor<R>, from: &Tensor<R>, to: &Tensor<R>| {
            let along = client.mul(&foot, &client.sub(to, from)?)?;
            client.sub(&client.sub(inner, from)?, &along)
        };
        let ends = client.add(
            &across(&inward[j], &f[j], &near_j)?,
            &across(&inward[k], &near_k, &f[k])?,
        )?;
        let along = client.mul(&foot, &client.sub(&near_k, &near_j)?)?;
        let inside = client.add(
            &client.add(&near_j, &along)?,
            &client.mul_scalar(&ends, 0.5)?,
        )?;
        edges.push((near_j, near_k, inside));
    }
    // Two thirds of the way from each vertex to the centroid, and the centroid.
    let mut nearer = Vec::with_capacity(3);
    for j in 0..3 {
        let sum = client.add(&edges[(j + 1) % 3].2, &edges[(j + 2) % 3].2)?;
        nearer.push(client.mul_scalar(&client.add(&inward[j], &sum)?, 1.0 / 3.0)?);
    }
    let middle = client.add(&client.add(&nearer[0], &nearer[1])?, &nearer[2])?;
    let middle = client.mul_scalar(&middle, 1.0 / 3.0)?;

    // Each query lies in the cubic opposite the vertex of its smallest weight.
    let mut result = Tensor::full_scalar(&[m], DType::F64, ct.fill_value, device)?;
    for i in 0..3 {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        let u = client.sub(&b[j], &b[i])?;
        let v = client.sub(&b[k], &b[i])?;
        let w = client.mul_scalar(&b[i], 3.0)?;
        let (near_j, near_k, inside) = &edges[i];
        let mut value = Tensor::zeros(&[m], DType::F64, device)?;
        for (count, control, powers) in [
            (1.0, &f[j], [&u, &u, &u]),
            (3.0, near_j, [&u, &u, &v]),
            (3.0, near_k, [&u, &v, &v]),
            (1.0, &f[k], [&v, &v, &v]),
            (3.0, &inward[j], [&u, &u, &w]),
            (6.0, inside, [&u, &v, &w]),
            (3.0, &inward[k], [&v, &v, &w]),
            (3.0, &nearer[j], [&u, &w, &w]),
            (3.0, &nearer[k], [&v, &w, &w]),
            (1.0, &middle, [&w, &w, &w]),
        ] {
            let term = client.mul(&client.mul(powers[0], powers[1])?, powers[2])?;
            let term = client.mul(&client.mul_scalar(&term, count)?, control)?;
            value = client.add(&value, &term)?;
        }
        let here = client.mul(&client.le(&b[i], &b[j])?, &client.le(&b[i], &b[k])?)?;
        result = client.where_cond(&client.mul(&here, &at.inside)?, &value, &result)?;
    }
    Ok(result)
}

/// Where query points lie in a triangulation of the plane.
pub(super) struct Located<R: Runtime<DType = DType>> {
    /// Whether each query lies in a triangle.
    pub inside: Tensor<R>,
    /// The vertices of its triangle, or of any triangle if it lies in none.
    pub vertices: [Tensor<R>; 3],
    /// The weight of each vertex: barycentric coordinates.
    pub weights: [Tensor<R>; 3],
}

/// Find the triangle around each of the `[m, 2]` points `xi`.
pub(super) fn locate<R, C>(
    client: &C,
    tri: &Delaunay<R>,
    xi: &Tensor<R>,
) -> InterpolateResult<Located<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + CompareOps<R> + IndexingOps<R> + DelaunayAlgorithms<R> + RuntimeClient<R>,
{
    let m = xi.shape()[0];
    let simplex =
        client
            .delaunay_find_simplex(tri, xi)
            .map_err(|e| InterpolateError::NumericalError {
                message: format!("Find simplex failed: {}", e),
            })?;
    let zero = Tensor::zeros(&[m], DType::I64, client.device())?;
    let inside = client.cast(&client.ge(&simplex, &zero)?, DType::F64)?;
    let corners = client.index_select(&tri.simplices, 0, &client.maximum(&simplex, &zero)?)?;
    let column = |t: &Tensor<R>, i: usize| t.narrow(1, i, 1)?.contiguous()?.reshape(&[m]);
    let vertices = [
        column(&corners, 0)?,
        column(&corners, 1)?,
        column(&corners, 2)?,
    ];

    // Twice the area of the triangles that the query makes with each edge.
    let origin = client.index_select(&tri.points, 0, &vertices[0])?;
    let from_origin = |p: &Tensor<R>| -> InterpolateResult<[Tensor<R>; 2]> {
        let d = client.sub(p, &origin)?;
        Ok([column(&d, 0)?, column(&d, 1)?])
    };
    let d = from_origin(&client.index_select(&tri.points, 0, &vertices[1])?)?;
    let e = from_origin(&client.index_select(&tri.points, 0, &vertices[2])?)?;
    let q = from_origin(xi)?;
    let cross = |a: &[Tensor<R>; 2], b: &[Tensor<R>; 2]| {
        client.sub(&client.mul(&a[0], &b[1])?, &client.mul(&a[1], &b[0])?)
    };
    let area = cross(&d, &e)?;
    let second = client.div(&cross(&q, &e)?, &area)?;
    let third = client.div(&cross(&d, &q)?, &area)?;
    let first = client.add_scalar(&client.neg(&client.add(&second, &third)?)?, 1.0)?;
    Ok(Located {
        inside,
        vertices,
        weights: [first, second, third],
    })
}

// ============ Gradient estimation ============

/// Estimate gradients at each vertex using least-squares over neighboring data.
///
/// Fully vectorized on-device using triangle edges + scatter_reduce.
///
/// For each vertex i, solves: f(pj) - f(pi) ≈ grad_i · (pj - pi)
/// via normal equations A^T A @ grad = A^T b, accumulated with scatter_reduce.
fn estimate_gradients<R, C>(
    client: &C,
    tri: &Delaunay<R>,
    values: &Tensor<R>,
) -> InterpolateResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + CompareOps<R> + ConditionalOps<R> + IndexingOps<R> + RuntimeClient<R>,
{
    let device = client.device();
    let n = tri.points.shape()[0];
    let n_tri = tri.simplices.shape()[0];

    // Build directed edge list from simplices [n_tri, 3].
    // Each triangle (a,b,c) contributes 6 directed edges:
    //   a→b, a→c, b→a, b→c, c→a, c→b
    let col_a = tri
        .simplices
        .narrow(1, 0, 1)?
        .contiguous()?
        .reshape(&[n_tri])?;
    let col_b = tri
        .simplices
        .narrow(1, 1, 1)?
        .contiguous()?
        .reshape(&[n_tri])?;
    let col_c = tri
        .simplices
        .narrow(1, 2, 1)?
        .contiguous()?
        .reshape(&[n_tri])?;

    // src[e] = vertex whose gradient we're estimating
    // dst[e] = the neighbor vertex
    let src = client.cat(&[&col_a, &col_a, &col_b, &col_b, &col_c, &col_c], 0)?; // [6*n_tri]
    let dst = client.cat(&[&col_b, &col_c, &col_a, &col_c, &col_a, &col_b], 0)?; // [6*n_tri]
    let n_edges = 6 * n_tri;

    // Gather coordinates and values for src and dst vertices
    let src_pts = client.index_select(&tri.points, 0, &src)?; // [n_edges, 2]
    let dst_pts = client.index_select(&tri.points, 0, &dst)?; // [n_edges, 2]
    let src_vals = client.index_select(values, 0, &src)?; // [n_edges]
    let dst_vals = client.index_select(values, 0, &dst)?; // [n_edges]

    // Compute deltas: delta_pos = dst - src, delta_val = dst_val - src_val
    let delta = client.sub(&dst_pts, &src_pts)?; // [n_edges, 2]
    let dx = delta.narrow(1, 0, 1)?.contiguous()?.reshape(&[n_edges])?; // [n_edges]
    let dy = delta.narrow(1, 1, 1)?.contiguous()?.reshape(&[n_edges])?;
    let df = client.sub(&dst_vals, &src_vals)?; // [n_edges]

    // Compute the 5 products for A^T A and A^T b per edge
    let dxdx = client.mul(&dx, &dx)?; // [n_edges]
    let dxdy = client.mul(&dx, &dy)?;
    let dydy = client.mul(&dy, &dy)?;
    let dxdf = client.mul(&dx, &df)?;
    let dydf = client.mul(&dy, &df)?;

    // Scatter-reduce into per-vertex accumulators using src vertex indices
    let zeros_n = Tensor::zeros(&[n], DType::F64, device)?;
    let ata_00 = client.scatter_reduce(&zeros_n, 0, &src, &dxdx, ScatterReduceOp::Sum, true)?;
    let ata_01 = client.scatter_reduce(&zeros_n, 0, &src, &dxdy, ScatterReduceOp::Sum, true)?;
    let ata_11 = client.scatter_reduce(&zeros_n, 0, &src, &dydy, ScatterReduceOp::Sum, true)?;
    let atb_0 = client.scatter_reduce(&zeros_n, 0, &src, &dxdf, ScatterReduceOp::Sum, true)?;
    let atb_1 = client.scatter_reduce(&zeros_n, 0, &src, &dydf, ScatterReduceOp::Sum, true)?;

    // Solve 2x2 normal equations per vertex: det = a00*a11 - a01²
    let det = client.sub(
        &client.mul(&ata_00, &ata_11)?,
        &client.mul(&ata_01, &ata_01)?,
    )?;

    // A vertex without triangles, a repeated point, gets no gradient.
    let one = Tensor::full_scalar(&[n], DType::F64, 1.0, device)?;
    let lonely = client.eq(&det, &Tensor::zeros(&[n], DType::F64, device)?)?;
    let inv_det = client.div(&one, &client.where_cond(&lonely, &one, &det)?)?;

    // Cramer's rule: gx = inv_det * (a11*b0 - a01*b1)
    //                gy = inv_det * (a00*b1 - a01*b0)
    let gx = client.mul(
        &inv_det,
        &client.sub(&client.mul(&ata_11, &atb_0)?, &client.mul(&ata_01, &atb_1)?)?,
    )?;
    let gy = client.mul(
        &inv_det,
        &client.sub(&client.mul(&ata_00, &atb_1)?, &client.mul(&ata_01, &atb_0)?)?,
    )?;

    // Stack into [n, 2]
    let gx_col = gx.reshape(&[n, 1])?;
    let gy_col = gy.reshape(&[n, 1])?;
    Ok(client.cat(&[&gx_col, &gy_col], 1)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    fn setup() -> (CpuDevice, CpuClient) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (device, client)
    }

    #[test]
    fn test_linear_function_exact() {
        // f(x,y) = 2x + 3y + 1 should be reproduced exactly by cubic interpolant
        let (device, client) = setup();

        let points_data = vec![
            0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.25, 0.75, 0.75, 0.25,
        ];
        let n = points_data.len() / 2;
        let points = Tensor::<CpuRuntime>::from_slice(&points_data, &[n, 2], &device).unwrap();

        let values_data: Vec<f64> = (0..n)
            .map(|i| 2.0 * points_data[i * 2] + 3.0 * points_data[i * 2 + 1] + 1.0)
            .collect();
        let values = Tensor::<CpuRuntime>::from_slice(&values_data, &[n], &device).unwrap();

        let ct = clough_tocher_fit_impl(&client, &points, &values, f64::NAN).unwrap();

        // Query at interior points
        let xi_data = vec![0.3, 0.3, 0.6, 0.2, 0.2, 0.6];
        let xi = Tensor::<CpuRuntime>::from_slice(&xi_data, &[3, 2], &device).unwrap();

        let result = clough_tocher_evaluate_impl(&client, &ct, &xi).unwrap();
        let vals: Vec<f64> = result.to_vec();

        for i in 0..3 {
            let expected = 2.0 * xi_data[i * 2] + 3.0 * xi_data[i * 2 + 1] + 1.0;
            assert!(
                (vals[i] - expected).abs() < 0.1,
                "point {}: got {} expected {}",
                i,
                vals[i],
                expected
            );
        }
    }

    #[test]
    fn test_quadratic_surface() {
        // f(x,y) = x^2 + y^2 - cubic should approximate well
        let (device, client) = setup();

        let mut points_data = Vec::new();
        let mut values_data = Vec::new();

        // Create a grid of points
        for i in 0..5 {
            for j in 0..5 {
                let x = i as f64 * 0.25;
                let y = j as f64 * 0.25;
                points_data.push(x);
                points_data.push(y);
                values_data.push(x * x + y * y);
            }
        }
        let n = values_data.len();
        let points = Tensor::<CpuRuntime>::from_slice(&points_data, &[n, 2], &device).unwrap();
        let values = Tensor::<CpuRuntime>::from_slice(&values_data, &[n], &device).unwrap();

        let ct = clough_tocher_fit_impl(&client, &points, &values, f64::NAN).unwrap();

        // Query at center-ish point
        let xi = Tensor::<CpuRuntime>::from_slice(&[0.5, 0.5], &[1, 2], &device).unwrap();
        let result = clough_tocher_evaluate_impl(&client, &ct, &xi).unwrap();
        let vals: Vec<f64> = result.to_vec();

        let expected = 0.5;
        assert!(
            (vals[0] - expected).abs() < 0.15,
            "at (0.5,0.5): got {} expected {}",
            vals[0],
            expected
        );
    }

    #[test]
    fn test_outside_hull_fill_value() {
        let (device, client) = setup();

        let points =
            Tensor::<CpuRuntime>::from_slice(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], &[3, 2], &device)
                .unwrap();
        let values = Tensor::<CpuRuntime>::from_slice(&[1.0, 2.0, 3.0], &[3], &device).unwrap();

        let ct = clough_tocher_fit_impl(&client, &points, &values, -999.0).unwrap();

        // Query outside the triangle
        let xi = Tensor::<CpuRuntime>::from_slice(&[5.0, 5.0], &[1, 2], &device).unwrap();
        let result = clough_tocher_evaluate_impl(&client, &ct, &xi).unwrap();
        let vals: Vec<f64> = result.to_vec();

        assert_eq!(vals[0], -999.0, "outside hull should be fill_value");
    }
}
