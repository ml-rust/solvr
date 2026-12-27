//! Mesh processing generic implementation (fully on-device where possible).
//!
//! Provides ear clipping triangulation, QEM mesh simplification,
//! and Laplacian/Taubin mesh smoothing.
use crate::DType;
use crate::common::{host_vec, tensor_of};

use crate::spatial::impl_generic::icp::{cross3, dot3, normalize3};
use crate::spatial::traits::mesh::{Mesh, SimplificationMethod, SmoothingMethod};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::error::{Error, Result};
use numr::ops::{CompareOps, IndexingOps, ScalarOps, ScatterReduceOp};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

// ============ Triangulation (Ear Clipping) ============

/// Triangulate a simple polygon using ear clipping.
///
/// Works on 2D vertices (or uses first 2 coords of 3D).
/// The algorithm is inherently sequential (ears depend on remaining polygon),
/// but individual ear tests use tensor ops.
pub fn triangulate_polygon_impl<R, C>(client: &C, vertices: &Tensor<R>) -> Result<Mesh<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + CompareOps<R> + RuntimeClient<R>,
{
    let shape = vertices.shape();
    if shape.len() != 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![0, 0],
            got: shape.to_vec(),
        });
    }
    let n = shape[0];
    let n_dims = shape[1];
    if n < 3 || n_dims < 2 {
        return Err(Error::ShapeMismatch {
            expected: vec![3, n_dims.max(2)],
            got: shape.to_vec(),
        });
    }

    // Extract vertex data for the sequential ear-clipping algorithm.
    // This is an API boundary transfer — the algorithm is inherently sequential.
    let verts: Vec<f64> = host_vec(vertices)?;

    let mut indices: Vec<usize> = (0..n).collect();
    let mut triangles: Vec<[usize; 3]> = Vec::with_capacity(n - 2);

    // Use first 2 coordinates for ear testing
    let x = |i: usize| verts[i * n_dims];
    let y = |i: usize| verts[i * n_dims + 1];

    // Determine polygon winding
    let mut area2 = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        area2 += x(i) * y(j) - x(j) * y(i);
    }
    let ccw = area2 > 0.0;

    while indices.len() > 3 {
        let len = indices.len();
        let mut found_ear = false;

        for i in 0..len {
            let prev = indices[(i + len - 1) % len];
            let curr = indices[i];
            let next = indices[(i + 1) % len];

            // Check convexity
            let cross = (x(curr) - x(prev)) * (y(next) - y(prev))
                - (y(curr) - y(prev)) * (x(next) - x(prev));
            let is_convex = if ccw { cross > 0.0 } else { cross < 0.0 };
            if !is_convex {
                continue;
            }

            // Check no other vertex inside this triangle
            let mut is_ear = true;
            for &idx in &indices {
                // A cut to a hole names its ends twice: such a twin of a corner
                // does not lie inside.
                if [prev, curr, next]
                    .iter()
                    .any(|&k| x(k) == x(idx) && y(k) == y(idx))
                {
                    continue;
                }
                if point_in_triangle(
                    x(idx),
                    y(idx),
                    x(prev),
                    y(prev),
                    x(curr),
                    y(curr),
                    x(next),
                    y(next),
                ) {
                    is_ear = false;
                    break;
                }
            }

            if is_ear {
                triangles.push([prev, curr, next]);
                indices.remove(i);
                found_ear = true;
                break;
            }
        }

        if !found_ear {
            // What is left has no area, or the check below refuses it
            break;
        }
    }

    if indices.len() == 3 {
        triangles.push([indices[0], indices[1], indices[2]]);
    }

    let covered: f64 = triangles
        .iter()
        .map(|&[a, b, c]| ((x(b) - x(a)) * (y(c) - y(a)) - (y(b) - y(a)) * (x(c) - x(a))).abs())
        .sum();
    if (covered - area2.abs()).abs() > 1e-9 * covered.max(area2.abs()) {
        return Err(Error::InvalidArgument {
            arg: "vertices",
            reason: "The polygon crosses itself, so it has no triangulation".to_string(),
        });
    }

    // Convert triangles to tensor
    let n_tris = triangles.len();
    let tri_data: Vec<f64> = triangles
        .iter()
        .flat_map(|t| t.iter().map(|&i| i as f64))
        .collect();
    let device = client.device();
    let tri_tensor = Tensor::from_slice(&tri_data, &[n_tris, 3], device)?;

    Ok(Mesh {
        vertices: vertices.clone(),
        triangles: tri_tensor,
        normals: None,
    })
}

/// Point-in-triangle test using barycentric coordinates.
#[allow(clippy::too_many_arguments)]
fn point_in_triangle(
    px: f64,
    py: f64,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    cx: f64,
    cy: f64,
) -> bool {
    let d1 = sign(px, py, ax, ay, bx, by);
    let d2 = sign(px, py, bx, by, cx, cy);
    let d3 = sign(px, py, cx, cy, ax, ay);

    let has_neg = (d1 < 0.0) || (d2 < 0.0) || (d3 < 0.0);
    let has_pos = (d1 > 0.0) || (d2 > 0.0) || (d3 > 0.0);

    !(has_neg && has_pos)
}

fn sign(px: f64, py: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    (px - x2) * (y1 - y2) - (x1 - x2) * (py - y2)
}

// ============ Mesh Simplification (QEM) ============

/// Simplify a mesh using Quadric Error Metrics.
///
/// Greedy edge collapse, cheapest first, is inherently sequential.
pub fn mesh_simplify_impl<R, C>(
    client: &C,
    mesh: &Mesh<R>,
    target_faces: usize,
    _method: SimplificationMethod,
) -> Result<Mesh<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + CompareOps<R> + LinearAlgebraAlgorithms<R> + RuntimeClient<R>,
{
    let (&[n_verts, n_dims @ (2 | 3)], &[n_tris, 3]) =
        (mesh.vertices.shape(), mesh.triangles.shape())
    else {
        return Err(Error::InvalidArgument {
            arg: "mesh",
            reason: format!(
                "Expected vertices [n, 2] or [n, 3] and triangles [m, 3], got {:?} and {:?}",
                mesh.vertices.shape(),
                mesh.triangles.shape()
            ),
        });
    };

    if target_faces >= n_tris {
        return Ok(mesh.clone());
    }

    let verts: Vec<f64> = host_vec(&mesh.vertices)?;
    let vertices: Vec<[f64; 3]> = verts
        .chunks(n_dims)
        .map(|v| [v[0], v[1], v.get(2).copied().unwrap_or(0.0)])
        .collect();
    let tris: Vec<f64> = host_vec(&mesh.triangles)?;
    if let Some(bad) = tris.iter().find(|&&i| !(0.0..n_verts as f64).contains(&i)) {
        return Err(Error::InvalidArgument {
            arg: "mesh",
            reason: format!("Triangle corner {bad} is not one of the {n_verts} vertices"),
        });
    }
    let faces: Vec<[usize; 3]> = tris
        .as_chunks::<3>()
        .0
        .iter()
        .map(|t| t.map(|i| i as usize))
        .collect();

    let mut collapse = EdgeCollapse::new(vertices, faces);
    collapse.run(target_faces);

    // Rebuild mesh
    let mut place = vec![0.0; n_verts];
    let mut new_verts: Vec<f64> = Vec::new();
    for (i, vertex) in collapse.vertices.iter().enumerate() {
        if collapse.alive[i] {
            place[i] = (new_verts.len() / n_dims) as f64;
            new_verts.extend_from_slice(&vertex[..n_dims]);
        }
    }
    let new_tris: Vec<f64> = collapse
        .faces
        .iter()
        .flatten()
        .flat_map(|face| face.map(|i| place[i]))
        .collect();

    let device = client.device();
    Ok(Mesh {
        vertices: Tensor::from_slice(&new_verts, &[new_verts.len() / n_dims, n_dims], device)?,
        triangles: Tensor::from_slice(&new_tris, &[new_tris.len() / 3, 3], device)?,
        normals: None,
    })
}

/// How much more a step off the border costs than one off the surface.
const BORDER_WEIGHT: f64 = 1000.0;

/// A mesh whose edges are being collapsed, cheapest first.
struct EdgeCollapse {
    vertices: Vec<[f64; 3]>,
    alive: Vec<bool>,
    /// The corners of each face, or none once it collapsed.
    faces: Vec<Option<[usize; 3]>>,
    /// The faces around each vertex.
    around: Vec<Vec<usize>>,
    /// Per vertex, the squared distances to its planes as a symmetric 4x4 matrix
    /// stored as 10 values.
    quadrics: Vec<[f64; 10]>,
    /// How often each vertex changed, which outdates the costs of its edges.
    changes: Vec<usize>,
}

/// An edge and the cost of collapsing it, the cheapest of which is the greatest.
struct Candidate {
    cost: f64,
    edge: (usize, usize),
    changes: (usize, usize),
    position: [f64; 3],
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // The edge settles ties, so that every run collapses alike.
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.edge.cmp(&self.edge))
    }
}

impl EdgeCollapse {
    fn new(vertices: Vec<[f64; 3]>, faces: Vec<[usize; 3]>) -> Self {
        let n = vertices.len();
        let mut mesh = Self {
            vertices,
            alive: vec![true; n],
            faces: Vec::with_capacity(faces.len()),
            around: vec![Vec::new(); n],
            quadrics: vec![[0.0; 10]; n],
            changes: vec![0; n],
        };
        for face in faces {
            let [a, b, c] = face;
            if a == b || b == c || a == c {
                continue;
            }
            for corner in face {
                mesh.around[corner].push(mesh.faces.len());
            }
            mesh.faces.push(Some(face));
        }
        for face in mesh.faces.clone().into_iter().flatten() {
            let normal = mesh.normal(face);
            let len = dot3(normal, normal).sqrt();
            let Some(unit) = normalize3(normal) else {
                continue;
            };
            let [a, b, c] = face;
            mesh.add_plane(unit, len / 2.0, &face);
            // Along the border a plane across the face keeps the outline.
            for (i, j) in [(a, b), (b, c), (c, a)] {
                if mesh.shared(i, j).count() == 1 {
                    let edge = sub(mesh.vertices[j], mesh.vertices[i]);
                    if let Some(across) = normalize3(cross3(edge, unit)) {
                        mesh.add_plane(across, BORDER_WEIGHT * dot3(edge, edge), &[i, j]);
                    }
                }
            }
        }
        mesh
    }

    /// Twice the area of a face along its normal.
    fn normal(&self, face: [usize; 3]) -> [f64; 3] {
        let [a, b, c] = face.map(|i| self.vertices[i]);
        cross3(sub(b, a), sub(c, a))
    }

    /// Adds the plane through `at[0]` with the unit normal `n` to the vertices `at`.
    fn add_plane(&mut self, n: [f64; 3], weight: f64, at: &[usize]) {
        let p = [n[0], n[1], n[2], -dot3(n, self.vertices[at[0]])];
        for &i in at {
            let mut k = 0;
            for r in 0..4 {
                for c in r..4 {
                    self.quadrics[i][k] += weight * p[r] * p[c];
                    k += 1;
                }
            }
        }
    }

    /// The faces on both `i` and `j`.
    fn shared(&self, i: usize, j: usize) -> impl Iterator<Item = usize> + '_ {
        self.around[i]
            .iter()
            .copied()
            .filter(move |&f| self.faces[f].is_some_and(|face| face.contains(&j)))
    }

    /// The vertices joined to `i`, each once.
    fn neighbors(&self, i: usize) -> Vec<usize> {
        let mut all: Vec<usize> = self.around[i]
            .iter()
            .filter_map(|&f| self.faces[f])
            .flatten()
            .filter(|&v| v != i)
            .collect();
        all.sort_unstable();
        all.dedup();
        all
    }

    fn candidate(&self, i: usize, j: usize) -> Candidate {
        let (i, j) = (i.min(j), i.max(j));
        let q: [f64; 10] = std::array::from_fn(|k| self.quadrics[i][k] + self.quadrics[j][k]);
        let (a, b) = (self.vertices[i], self.vertices[j]);
        let middle = std::array::from_fn(|k| (a[k] + b[k]) / 2.0);
        let edge = sub(b, a);
        let square = dot3(edge, edge);
        // Where the quadric is flat its lowest point can lie anywhere.
        let lowest = lowest_point(&q).filter(|&p| {
            let off = sub(p, middle);
            dot3(off, off) <= square
        });
        let mut best = (f64::INFINITY, middle);
        for p in [Some(a), Some(b), Some(middle), lowest]
            .into_iter()
            .flatten()
        {
            let cost = eval_quadric(&q, &p);
            if cost < best.0 {
                best = (cost, p);
            }
        }
        Candidate {
            // Among edges that cost nothing the short ones go first.
            cost: best.0.max(0.0) + 1e-9 * square * square,
            edge: (i, j),
            changes: (self.changes[i], self.changes[j]),
            position: best.1,
        }
    }

    /// Whether the collapse keeps the surface a surface and turns no face over.
    fn is_sound(&self, candidate: &Candidate) -> bool {
        let (i, j) = candidate.edge;
        let sides = self.shared(i, j).count();
        let others = self.neighbors(j);
        let common = self
            .neighbors(i)
            .into_iter()
            .filter(|v| others.binary_search(v).is_ok())
            .count();
        // Any other common neighbor would leave two faces back to back, and an
        // inner edge from border to border would pinch the surface in two.
        if common != sides || (sides == 2 && self.on_border(i) && self.on_border(j)) {
            return false;
        }
        // The last faces of a closed piece have nowhere to go.
        if sides == 2 && self.around[i].len() == 3 && self.around[j].len() == 3 {
            return false;
        }
        [(i, j), (j, i)].into_iter().all(|(moved, other)| {
            self.around[moved]
                .iter()
                .filter_map(|&f| self.faces[f])
                .filter(|face| !face.contains(&other))
                .all(|face| {
                    let before = self.normal(face);
                    let [a, b, c] = face.map(|v| {
                        if v == moved {
                            candidate.position
                        } else {
                            self.vertices[v]
                        }
                    });
                    let after = cross3(sub(b, a), sub(c, a));
                    let sizes = (dot3(before, before) * dot3(after, after)).sqrt();
                    // A face without an area has no side to turn over.
                    dot3(before, before) == 0.0
                        || (dot3(after, after) > 1e-20 * dot3(before, before)
                            && dot3(before, after) > 0.2 * sizes)
                })
        })
    }

    fn on_border(&self, i: usize) -> bool {
        self.neighbors(i)
            .into_iter()
            .any(|j| self.shared(i, j).count() == 1)
    }

    /// Moves `i` to the candidate's position and gives it all that `j` had.
    /// Returns how many faces went.
    fn apply(&mut self, candidate: &Candidate) -> usize {
        let (i, j) = candidate.edge;
        let gone: Vec<usize> = self.shared(i, j).collect();
        for &f in &gone {
            for corner in self.faces[f].take().into_iter().flatten() {
                self.around[corner].retain(|&g| g != f);
            }
        }
        for f in std::mem::take(&mut self.around[j]) {
            if let Some(face) = &mut self.faces[f] {
                *face = face.map(|v| if v == j { i } else { v });
            }
            self.around[i].push(f);
        }
        self.vertices[i] = candidate.position;
        self.alive[j] = false;
        for k in 0..10 {
            self.quadrics[i][k] += self.quadrics[j][k];
        }
        self.changes[i] += 1;
        self.changes[j] += 1;
        gone.len()
    }

    /// Collapses edges until `target` faces are left or no sound one remains.
    fn run(&mut self, target: usize) {
        let mut left = self.faces.len();
        loop {
            // An edge refused earlier may do after its surroundings changed.
            let mut queue: BinaryHeap<Candidate> = (0..self.vertices.len())
                .flat_map(|i| {
                    let onward = self.neighbors(i).into_iter().filter(move |&j| j > i);
                    onward.map(move |j| (i, j))
                })
                .map(|(i, j)| self.candidate(i, j))
                .collect();
            let before = left;
            while left > target {
                let Some(next) = queue.pop() else { break };
                let (i, j) = next.edge;
                if next.changes != (self.changes[i], self.changes[j]) || !self.is_sound(&next) {
                    continue;
                }
                left -= self.apply(&next);
                for k in self.neighbors(i) {
                    queue.push(self.candidate(i, k));
                }
            }
            if left <= target || left == before {
                return;
            }
        }
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Where a quadric is least, unless that is a whole line or plane.
fn lowest_point(q: &[f64; 10]) -> Option<[f64; 3]> {
    let rows = [[q[0], q[1], q[2]], [q[1], q[4], q[5]], [q[2], q[5], q[7]]];
    let minors = [
        cross3(rows[1], rows[2]),
        cross3(rows[2], rows[0]),
        cross3(rows[0], rows[1]),
    ];
    let det = dot3(rows[0], minors[0]);
    let size = (q[0] + q[4] + q[7]) / 3.0;
    if det <= 1e-6 * size.powi(3) {
        return None;
    }
    let rhs = [-q[3], -q[6], -q[8]];
    Some(std::array::from_fn(|r| {
        (0..3).map(|c| minors[c][r] * rhs[c]).sum::<f64>() / det
    }))
}

fn eval_quadric(q: &[f64; 10], v: &[f64; 3]) -> f64 {
    // q stores upper triangle of 4x4 symmetric matrix:
    // [q0 q1 q2 q3]   indices: 0  1  2  3
    // [   q4 q5 q6]              4  5  6
    // [      q7 q8]                 7  8
    // [         q9]                    9
    let x = v[0];
    let y = v[1];
    let z = v[2];
    q[0] * x * x
        + 2.0 * q[1] * x * y
        + 2.0 * q[2] * x * z
        + 2.0 * q[3] * x
        + q[4] * y * y
        + 2.0 * q[5] * y * z
        + 2.0 * q[6] * y
        + q[7] * z * z
        + 2.0 * q[8] * z
        + q[9]
}

// ============ Mesh Smoothing (Laplacian/Taubin) ============

/// The two ends of every edge of `triangles`, once in each direction, sorted by the first.
fn directed_edges(triangles: &[f64], n_verts: usize) -> Result<Vec<(usize, usize)>> {
    let mut edges = Vec::with_capacity(triangles.len() * 2);
    for corners in triangles.as_chunks::<3>().0 {
        if let Some(bad) = corners.iter().find(|&&v| !(v >= 0.0 && v < n_verts as f64)) {
            return Err(Error::InvalidArgument {
                arg: "mesh",
                reason: format!("a triangle names vertex {bad}, but there are {n_verts} vertices"),
            });
        }
        let [a, b, c] = corners.map(|v| v as usize);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u != v {
                edges.extend([(u, v), (v, u)]);
            }
        }
    }
    edges.sort_unstable();
    edges.dedup();
    Ok(edges)
}

/// Smooth a mesh using Laplacian or Taubin smoothing.
///
/// Builds the edge list from the triangles, then iteratively applies on the device:
/// - Laplacian: v_new = v + lambda * (avg_neighbors - v)
/// - Taubin: alternate Laplacian with lambda (smooth) and mu (inflate)
///
/// A vertex in no triangle stays where it is.
pub fn mesh_smooth_impl<R, C>(
    client: &C,
    mesh: &Mesh<R>,
    iterations: usize,
    method: SmoothingMethod,
) -> Result<Mesh<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + CompareOps<R> + IndexingOps<R> + RuntimeClient<R>,
{
    let &[n_verts, n_dims] = mesh.vertices.shape() else {
        return Err(Error::ShapeMismatch {
            expected: vec![0, 0],
            got: mesh.vertices.shape().to_vec(),
        });
    };

    // The edges come from the triangle indices on the host (API boundary).
    let edges = directed_edges(&host_vec::<f64, R>(&mesh.triangles)?, n_verts)?;
    if iterations == 0 || edges.is_empty() {
        return Ok(mesh.clone());
    }

    let device = client.device();
    let dtype = mesh.vertices.dtype();
    let n_edges = edges.len();
    let mut degree = vec![0usize; n_verts];
    for &(u, _) in &edges {
        degree[u] += 1;
    }
    let weights: Vec<f64> = edges.iter().map(|&(u, _)| 1.0 / degree[u] as f64).collect();
    let from: Vec<i64> = edges.iter().map(|&(u, _)| u as i64).collect();
    let to: Vec<i64> = edges.iter().map(|&(_, v)| v as i64).collect();
    let rows: Vec<i64> = from
        .iter()
        .flat_map(|&u| std::iter::repeat_n(u, n_dims))
        .collect();

    let weights = tensor_of::<R>(&weights, &[n_edges, 1], dtype, device)?;
    let from = Tensor::from_slice(&from, &[n_edges], device)?;
    let to = Tensor::from_slice(&to, &[n_edges], device)?;
    let rows = Tensor::from_slice(&rows, &[n_edges, n_dims], device)?;
    let zeros = Tensor::zeros(&[n_verts, n_dims], dtype, device)?;

    let mut verts = mesh.vertices.contiguous()?;

    for iter in 0..iterations {
        // delta = avg_neighbors - verts, summed over the weighted edges of each vertex.
        let starts = client.index_select(&verts, 0, &from)?;
        let ends = client.index_select(&verts, 0, &to)?;
        let steps = client.mul(&client.sub(&ends, &starts)?, &weights)?;
        let delta = client.scatter_reduce(&zeros, 0, &rows, &steps, ScatterReduceOp::Sum, true)?;

        let factor = match method {
            SmoothingMethod::Laplacian { lambda } => lambda,
            SmoothingMethod::Taubin { lambda, .. } if iter % 2 == 0 => lambda,
            SmoothingMethod::Taubin { mu, .. } => mu,
        };
        let update = client.mul_scalar(&delta, factor)?;
        verts = client.add(&verts, &update)?;
    }

    Ok(Mesh {
        vertices: verts,
        triangles: mesh.triangles.clone(),
        normals: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    fn setup() -> (CpuClient, CpuDevice) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (client, device)
    }

    #[test]
    fn test_triangulate_square() {
        let (client, device) = setup();
        let vertices = Tensor::<CpuRuntime>::from_slice(
            &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            &[4, 2],
            &device,
        )
        .unwrap();
        let mesh = triangulate_polygon_impl(&client, &vertices).unwrap();
        assert_eq!(mesh.triangles.shape()[0], 2); // Square → 2 triangles
        assert_eq!(mesh.triangles.shape()[1], 3);
    }

    #[test]
    fn test_triangulate_triangle() {
        let (client, device) = setup();
        let vertices =
            Tensor::<CpuRuntime>::from_slice(&[0.0, 0.0, 1.0, 0.0, 0.5, 1.0], &[3, 2], &device)
                .unwrap();
        let mesh = triangulate_polygon_impl(&client, &vertices).unwrap();
        assert_eq!(mesh.triangles.shape()[0], 1); // Triangle → 1 triangle
    }

    #[test]
    fn test_triangulate_pentagon() {
        let (client, device) = setup();
        // Regular pentagon
        let vertices = Tensor::<CpuRuntime>::from_slice(
            &[
                1.0, 0.0, 0.309, 0.951, -0.809, 0.588, -0.809, -0.588, 0.309, -0.951,
            ],
            &[5, 2],
            &device,
        )
        .unwrap();
        let mesh = triangulate_polygon_impl(&client, &vertices).unwrap();
        assert_eq!(mesh.triangles.shape()[0], 3); // Pentagon → 3 triangles
    }

    #[test]
    fn test_mesh_smooth_laplacian() {
        let (client, device) = setup();
        // Simple mesh: triangle with one perturbed vertex
        let vertices = Tensor::<CpuRuntime>::from_slice(
            &[0.0, 0.0, 1.0, 0.0, 0.5, 1.5], // Third vertex slightly off
            &[3, 2],
            &device,
        )
        .unwrap();
        let triangles =
            Tensor::<CpuRuntime>::from_slice(&[0.0, 1.0, 2.0], &[1, 3], &device).unwrap();
        let mesh = Mesh {
            vertices,
            triangles,
            normals: None,
        };

        let smoothed = mesh_smooth_impl(
            &client,
            &mesh,
            5,
            SmoothingMethod::Laplacian { lambda: 0.5 },
        )
        .unwrap();

        // Smoothed vertices should be closer together
        assert_eq!(smoothed.vertices.shape(), mesh.vertices.shape());
    }

    #[test]
    fn smoothing_moves_vertices_to_the_mean_of_their_neighbours() {
        let (client, device) = setup();
        // Two triangles that share the edge 1-2, and vertex 4 in no triangle.
        let vertices = [0.0f32, 0.0, 4.0, 0.0, 0.0, 4.0, 4.0, 4.0, 9.0, 7.0];
        let mesh = Mesh {
            vertices: Tensor::<CpuRuntime>::from_slice(&vertices, &[5, 2], &device).unwrap(),
            triangles: Tensor::from_slice(&[0.0, 1.0, 2.0, 1.0, 3.0, 2.0], &[2, 3], &device)
                .unwrap(),
            normals: None,
        };
        let method = SmoothingMethod::Laplacian { lambda: 0.5 };
        let smoothed = mesh_smooth_impl(&client, &mesh, 1, method).unwrap();
        let got: Vec<f32> = smoothed.vertices.to_vec();
        let third = 4.0 / 3.0;
        let expected = [
            1.0,
            1.0,
            2.0 + third / 2.0,
            2.0 * third / 2.0,
            2.0 * third / 2.0,
            2.0 + third / 2.0,
            3.0,
            3.0,
            9.0,
            7.0,
        ];
        for (g, e) in got.iter().zip(expected) {
            assert!((g - e).abs() < 1e-5, "{got:?} vs {expected:?}");
        }
    }

    #[test]
    fn smoothing_a_large_mesh_needs_memory_for_its_edges_only() {
        let (client, device) = setup();
        // A strip of 200 000 vertices. A dense matrix of them would take 320 GB.
        let n = 200_000;
        let vertices: Vec<f64> = (0..n).flat_map(|i| [i as f64, (i % 2) as f64]).collect();
        let triangles: Vec<f64> = (0..n - 2)
            .flat_map(|i| [i as f64, (i + 1) as f64, (i + 2) as f64])
            .collect();
        let mesh = Mesh {
            vertices: Tensor::<CpuRuntime>::from_slice(&vertices, &[n, 2], &device).unwrap(),
            triangles: Tensor::from_slice(&triangles, &[n - 2, 3], &device).unwrap(),
            normals: None,
        };
        let method = SmoothingMethod::Taubin {
            lambda: 0.5,
            mu: -0.53,
        };
        let smoothed = mesh_smooth_impl(&client, &mesh, 2, method).unwrap();
        let got: Vec<f64> = smoothed.vertices.to_vec();
        // The strip is symmetric around an inner vertex, so it stays at its x.
        assert!((got[200_000] - 100_000.0).abs() < 1e-6, "{}", got[200_000]);
    }

    #[test]
    fn smoothing_refuses_a_triangle_of_unknown_vertices() {
        let (client, device) = setup();
        let mesh = Mesh {
            vertices: Tensor::<CpuRuntime>::from_slice(&[0.0; 6], &[3, 2], &device).unwrap(),
            triangles: Tensor::from_slice(&[0.0, 1.0, 3.0], &[1, 3], &device).unwrap(),
            normals: None,
        };
        let method = SmoothingMethod::Laplacian { lambda: 0.5 };
        assert!(mesh_smooth_impl(&client, &mesh, 1, method).is_err());
    }

    #[test]
    fn test_mesh_simplify_basic() {
        let (client, device) = setup();
        // Two triangles sharing an edge
        let vertices = Tensor::<CpuRuntime>::from_slice(
            &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.5, -1.0, 0.0],
            &[4, 3],
            &device,
        )
        .unwrap();
        let triangles =
            Tensor::<CpuRuntime>::from_slice(&[0.0, 1.0, 2.0, 0.0, 3.0, 1.0], &[2, 3], &device)
                .unwrap();
        let mesh = Mesh {
            vertices,
            triangles,
            normals: None,
        };

        let simplified =
            mesh_simplify_impl(&client, &mesh, 1, SimplificationMethod::QuadricError).unwrap();
        assert!(simplified.triangles.shape()[0] <= 2);
    }
}
