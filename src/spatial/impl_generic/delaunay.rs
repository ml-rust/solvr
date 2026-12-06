//! Generic 2D Delaunay triangulation implementation.
//!
//! Spatial-Hilbert + deterministic BRIO walking Bowyer-Watson algorithm with
//! adaptive-precision Shewchuk `orient2d` / `incircle` predicates and
//! adjacency-backed triangle storage.

mod hilbert;
mod predicates;

use self::hilbert::{build_spatial_schedule, hilbert_sort_queries};
pub(crate) use self::predicates::{incircle, orient2d};
use crate::spatial::traits::delaunay::Delaunay;
use crate::spatial::{validate_points_2d, validate_points_dtype};
use numr::dtype::DType;
use numr::error::{Error, Result};
use numr::ops::{
    CompareOps, IndexingOps, LogicalOps, ReduceOps, ScalarOps, TensorOps, TypeConversionOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

const INF_VERTEX: usize = usize::MAX;
const NO_NBR: usize = usize::MAX;

#[derive(Clone, Copy)]
struct Tri {
    verts: [usize; 3],
    nbrs: [usize; 3],
    alive: bool,
}

#[derive(Clone, Copy)]
struct BoundaryEdge {
    u: usize,
    v: usize,
    outer_tri: usize,
    outer_slot: usize,
}

/// Read an `F32` or `F64` tensor to a contiguous `Vec<f64>` on host.
fn tensor_to_f64_vec<R: Runtime<DType = DType>>(
    tensor: &Tensor<R>,
    op: &'static str,
) -> Result<Vec<f64>> {
    let contig = tensor.contiguous()?;
    match tensor.dtype() {
        DType::F64 => contig.try_to_vec::<f64>(),
        DType::F32 => Ok(contig
            .try_to_vec::<f32>()?
            .into_iter()
            .map(f64::from)
            .collect()),
        dtype => Err(Error::UnsupportedDType { dtype, op }),
    }
}

#[inline]
fn point_strictly_between(a: [f64; 2], b: [f64; 2], q: [f64; 2]) -> bool {
    if a[0] != b[0] {
        (a[0] < q[0] && q[0] < b[0]) || (b[0] < q[0] && q[0] < a[0])
    } else {
        (a[1] < q[1] && q[1] < b[1]) || (b[1] < q[1] && q[1] < a[1])
    }
}

#[inline]
fn infinite_slot(verts: [usize; 3]) -> Option<usize> {
    if verts[0] == INF_VERTEX {
        Some(0)
    } else if verts[1] == INF_VERTEX {
        Some(1)
    } else if verts[2] == INF_VERTEX {
        Some(2)
    } else {
        None
    }
}

struct DelaunayBuilder<'a> {
    pts: &'a [f64],
    tris: Vec<Tri>,
    free_tris: Vec<usize>,
    cavity_stamp: Vec<u32>,
    visited_stamp: Vec<u32>,
    stamp: u32,
    dfs_stack: Vec<usize>,
    cavity_tris: Vec<usize>,
    boundary: Vec<BoundaryEdge>,
    new_tris: Vec<usize>,
    last_finite: usize,
}

impl<'a> DelaunayBuilder<'a> {
    fn new(pts: &'a [f64], seed: [usize; 3], capacity_hint: usize) -> Self {
        let cap = (2 * capacity_hint + 8).max(8);
        let mut tris = Vec::with_capacity(cap);
        let mut cavity_stamp = Vec::with_capacity(cap);
        let mut visited_stamp = Vec::with_capacity(cap);

        let [a, b, c] = seed;
        // Closed S^2 triangulation: tri 0 is finite CCW [a, b, c],
        // tris 1..=3 are infinite triangles across its 3 edges.
        tris.push(Tri {
            verts: [a, b, c],
            nbrs: [1, 2, 3],
            alive: true,
        });
        tris.push(Tri {
            verts: [c, b, INF_VERTEX],
            nbrs: [3, 2, 0],
            alive: true,
        });
        tris.push(Tri {
            verts: [a, c, INF_VERTEX],
            nbrs: [1, 3, 0],
            alive: true,
        });
        tris.push(Tri {
            verts: [b, a, INF_VERTEX],
            nbrs: [2, 1, 0],
            alive: true,
        });

        cavity_stamp.resize(4, 0);
        visited_stamp.resize(4, 0);

        Self {
            pts,
            tris,
            free_tris: Vec::new(),
            cavity_stamp,
            visited_stamp,
            stamp: 0,
            dfs_stack: Vec::with_capacity(32),
            cavity_tris: Vec::with_capacity(32),
            boundary: Vec::with_capacity(32),
            new_tris: Vec::with_capacity(32),
            last_finite: 0,
        }
    }

    #[inline]
    fn point(&self, idx: usize) -> [f64; 2] {
        [self.pts[idx * 2], self.pts[idx * 2 + 1]]
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        if self.stamp == u32::MAX {
            self.cavity_stamp.fill(0);
            self.visited_stamp.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
        self.stamp
    }

    #[inline]
    fn alloc_tri(&mut self, tri: Tri) -> usize {
        if let Some(idx) = self.free_tris.pop() {
            self.tris[idx] = tri;
            idx
        } else {
            let idx = self.tris.len();
            self.tris.push(tri);
            self.cavity_stamp.push(0);
            self.visited_stamp.push(0);
            idx
        }
    }

    #[inline]
    fn in_infinite_edge(&self, a_idx: usize, b_idx: usize, q: [f64; 2]) -> bool {
        let a = self.point(a_idx);
        let b = self.point(b_idx);
        let o = orient2d(a, b, q);
        if o < 0.0 {
            true
        } else if o > 0.0 {
            false
        } else {
            point_strictly_between(a, b, q)
        }
    }

    #[inline]
    fn is_in_cavity(&self, tri_idx: usize, q: [f64; 2]) -> bool {
        let verts = self.tris[tri_idx].verts;
        if verts[0] == INF_VERTEX {
            self.in_infinite_edge(verts[2], verts[1], q)
        } else if verts[1] == INF_VERTEX {
            self.in_infinite_edge(verts[0], verts[2], q)
        } else if verts[2] == INF_VERTEX {
            self.in_infinite_edge(verts[1], verts[0], q)
        } else {
            incircle(
                self.point(verts[0]),
                self.point(verts[1]),
                self.point(verts[2]),
                q,
            ) > 0.0
        }
    }

    /// Visibility walk from `last_finite` to find a triangle in `cavity(q)`.
    fn locate_triangle(&self, q: [f64; 2]) -> usize {
        let mut curr = self.last_finite;
        let mut incoming_nbr = NO_NBR;
        let max_steps = self.tris.len().saturating_mul(2).saturating_add(16);

        for step in 0..max_steps {
            let verts = self.tris[curr].verts;
            if infinite_slot(verts).is_some() {
                return curr;
            }

            let start_k = step % 3;
            let mut stepped = false;
            for offset in 0..3 {
                let k = (start_k + offset) % 3;
                let nbr = self.tris[curr].nbrs[k];
                if nbr == incoming_nbr {
                    continue;
                }
                let a = self.point(verts[(k + 1) % 3]);
                let b = self.point(verts[(k + 2) % 3]);
                if orient2d(a, b, q) < 0.0 {
                    incoming_nbr = curr;
                    curr = nbr;
                    stepped = true;
                    break;
                }
            }
            if !stepped {
                return curr;
            }
        }

        // Safeguard linear scan fallback (only if step cap exceeded)
        for (ti, tri) in self.tris.iter().enumerate() {
            if tri.alive && self.is_in_cavity(ti, q) {
                return ti;
            }
        }
        self.last_finite
    }

    fn insert_point(&mut self, q_idx: usize) -> Result<()> {
        let q = self.point(q_idx);
        let mut start = self.locate_triangle(q);

        // Guard in case locate_triangle stopped on a non-cavity triangle
        if !self.is_in_cavity(start, q) {
            let mut found = None;
            for (ti, tri) in self.tris.iter().enumerate() {
                if tri.alive && self.is_in_cavity(ti, q) {
                    found = Some(ti);
                    break;
                }
            }
            start = found.ok_or_else(|| {
                Error::Internal(format!(
                    "Delaunay locate_triangle failed to find cavity for point index {q_idx}"
                ))
            })?;
        }

        let stamp = self.next_stamp();
        self.cavity_stamp[start] = stamp;
        self.visited_stamp[start] = stamp;

        self.dfs_stack.clear();
        self.cavity_tris.clear();
        self.dfs_stack.push(start);
        self.cavity_tris.push(start);

        let mut first_boundary: Option<(usize, usize)> = None;

        while let Some(t) = self.dfs_stack.pop() {
            let nbrs = self.tris[t].nbrs;
            for (k, &nbr) in nbrs.iter().enumerate() {
                if self.cavity_stamp[nbr] == stamp {
                    continue;
                }
                if self.visited_stamp[nbr] != stamp {
                    self.visited_stamp[nbr] = stamp;
                    if self.is_in_cavity(nbr, q) {
                        self.cavity_stamp[nbr] = stamp;
                        self.dfs_stack.push(nbr);
                        self.cavity_tris.push(nbr);
                        continue;
                    }
                }
                if first_boundary.is_none() {
                    first_boundary = Some((t, k));
                }
            }
        }

        let (start_bt, start_bk) = first_boundary.ok_or_else(|| {
            Error::Internal("Delaunay cavity has no boundary edge on closed sphere".to_string())
        })?;

        // Walk the cavity boundary in exact CCW cycle order
        self.boundary.clear();
        let max_boundary = self.cavity_tris.len().saturating_add(4);
        let mut cur_t = start_bt;
        let mut cur_k = start_bk;

        loop {
            let cur = self.tris[cur_t];
            let u = cur.verts[(cur_k + 1) % 3];
            let v = cur.verts[(cur_k + 2) % 3];
            let outer_tri = cur.nbrs[cur_k];
            let outer = self.tris[outer_tri];

            let mut outer_slot = None;
            for s in 0..3 {
                if outer.nbrs[s] == cur_t
                    && outer.verts[(s + 1) % 3] == v
                    && outer.verts[(s + 2) % 3] == u
                {
                    outer_slot = Some(s);
                    break;
                }
            }
            let outer_slot = outer_slot.ok_or_else(|| {
                Error::Internal("Delaunay neighbor back-pointer mismatch".to_string())
            })?;

            self.boundary.push(BoundaryEdge {
                u,
                v,
                outer_tri,
                outer_slot,
            });

            if self.boundary.len() > max_boundary {
                return Err(Error::Internal(
                    "Delaunay cavity boundary walk exceeded expected edge bound".to_string(),
                ));
            }

            // Advance CCW around vertex `v` inside the cavity to locate the next boundary edge.
            let mut scan_t = cur_t;
            let mut scan_k = (cur_k + 1) % 3;
            let mut fan_steps = 0usize;
            loop {
                fan_steps += 1;
                if fan_steps > max_boundary {
                    return Err(Error::Internal(
                        "Delaunay vertex fan walk exceeded expected degree".to_string(),
                    ));
                }

                let next_t = self.tris[scan_t].nbrs[scan_k];
                if self.cavity_stamp[next_t] != stamp {
                    cur_t = scan_t;
                    cur_k = scan_k;
                    break;
                }

                let w = self.tris[scan_t].verts[(scan_k + 2) % 3];
                let next = self.tris[next_t];
                let mut back_s = None;
                for s in 0..3 {
                    if next.nbrs[s] == scan_t
                        && next.verts[(s + 1) % 3] == w
                        && next.verts[(s + 2) % 3] == v
                    {
                        back_s = Some(s);
                        break;
                    }
                }
                let back_s = back_s.ok_or_else(|| {
                    Error::Internal("Delaunay internal cavity adjacency mismatch".to_string())
                })?;
                scan_t = next_t;
                scan_k = (back_s + 1) % 3;
            }

            if cur_t == start_bt && cur_k == start_bk {
                break;
            }
        }

        let b_len = self.boundary.len();
        if b_len < 3 {
            return Err(Error::Internal(
                "Delaunay cavity boundary has fewer than 3 edges".to_string(),
            ));
        }

        // Release cavity triangles before allocating replacement star triangles
        for i in 0..self.cavity_tris.len() {
            let ct = self.cavity_tris[i];
            self.tris[ct].alive = false;
            self.free_tris.push(ct);
        }

        self.new_tris.clear();
        let placeholder = Tri {
            verts: [0, 0, 0],
            nbrs: [NO_NBR, NO_NBR, NO_NBR],
            alive: true,
        };
        for _ in 0..b_len {
            let idx = self.alloc_tri(placeholder);
            self.new_tris.push(idx);
        }

        for i in 0..b_len {
            let edge = self.boundary[i];
            let ti = self.new_tris[i];
            let next_ti = self.new_tris[(i + 1) % b_len];
            let prev_ti = self.new_tris[(i + b_len - 1) % b_len];

            self.tris[ti] = Tri {
                verts: [edge.u, edge.v, q_idx],
                nbrs: [next_ti, prev_ti, edge.outer_tri],
                alive: true,
            };
            self.tris[edge.outer_tri].nbrs[edge.outer_slot] = ti;

            if edge.u != INF_VERTEX && edge.v != INF_VERTEX {
                self.last_finite = ti;
            }
        }

        Ok(())
    }
}

/// Compute Delaunay triangulation using Spatial-Hilbert + BRIO walking Bowyer-Watson
/// with adaptive-precision Shewchuk predicates.
pub fn delaunay_impl<R, C>(_client: &C, points: &Tensor<R>) -> Result<Delaunay<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + ReduceOps<R> + RuntimeClient<R>,
{
    validate_points_dtype(points.dtype(), "delaunay")?;
    validate_points_2d(points.shape(), "delaunay")?;

    let n = points.shape()[0];
    let d = points.shape()[1];

    if d != 2 {
        return Err(Error::InvalidArgument {
            arg: "points",
            reason: format!("Delaunay currently only supports 2D, got {}D", d),
        });
    }

    if n < 3 {
        return Err(Error::InvalidArgument {
            arg: "points",
            reason: "Need at least 3 points for 2D Delaunay".to_string(),
        });
    }

    let device = points.device();
    let mut points_data = tensor_to_f64_vec(points, "delaunay")?;

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for i in 0..n {
        let mut x = points_data[i * 2];
        let mut y = points_data[i * 2 + 1];
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::InvalidArgument {
                arg: "points",
                reason: "Delaunay points must contain finite coordinates".to_string(),
            });
        }
        if x == 0.0 {
            x = 0.0;
        }
        if y == 0.0 {
            y = 0.0;
        }
        points_data[i * 2] = x;
        points_data[i * 2 + 1] = y;
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }

    let schedule =
        build_spatial_schedule(&points_data, min_x, max_x, min_y, max_y).ok_or_else(|| {
            Error::InvalidArgument {
                arg: "points",
                reason: "Delaunay triangulation produced no triangles (points may be collinear)"
                    .to_string(),
            }
        })?;

    let mut builder = DelaunayBuilder::new(&points_data, schedule.seed, n);
    for &q_idx in &schedule.order {
        builder.insert_point(q_idx)?;
    }

    // Remap surviving finite triangles to dense indices 0..n_triangles
    let mut tri_remap: Vec<i64> = vec![-1; builder.tris.len()];
    let mut n_triangles = 0usize;
    for (ti, tri) in builder.tris.iter().enumerate() {
        if tri.alive && infinite_slot(tri.verts).is_none() {
            tri_remap[ti] = n_triangles as i64;
            n_triangles += 1;
        }
    }

    if n_triangles == 0 {
        return Err(Error::InvalidArgument {
            arg: "points",
            reason: "Delaunay triangulation produced no triangles (points may be collinear)"
                .to_string(),
        });
    }

    let mut simplices_data: Vec<i64> = Vec::with_capacity(n_triangles * 3);
    let mut neighbors_data: Vec<i64> = Vec::with_capacity(n_triangles * 3);
    let mut vertex_to_simplex: Vec<i64> = vec![-1; n];
    let mut hull_next: Vec<usize> = vec![usize::MAX; n];
    let mut on_hull: Vec<bool> = vec![false; n];
    let mut hull_start = usize::MAX;

    for (ti, tri) in builder.tris.iter().enumerate() {
        let out_ti = tri_remap[ti];
        if out_ti < 0 {
            continue;
        }
        for &v in &tri.verts {
            simplices_data.push(v as i64);
            if vertex_to_simplex[v] == -1 {
                vertex_to_simplex[v] = out_ti;
            }
        }
        for (k, &nbr) in tri.nbrs.iter().enumerate() {
            let mapped = if nbr != NO_NBR { tri_remap[nbr] } else { -1 };
            neighbors_data.push(mapped);
            if mapped == -1 {
                let a = tri.verts[(k + 1) % 3];
                let b = tri.verts[(k + 2) % 3];
                hull_next[a] = b;
                on_hull[a] = true;
                on_hull[b] = true;
                if a < hull_start {
                    hull_start = a;
                }
            }
        }
    }

    // Extract CCW-ordered convex hull vertices
    let mut hull: Vec<i64> = Vec::new();
    if hull_start < n {
        let mut cur = hull_start;
        for _ in 0..n {
            hull.push(cur as i64);
            let next = hull_next[cur];
            if next == hull_start || next >= n {
                break;
            }
            cur = next;
        }
    }
    let expected_hull_count = on_hull.iter().filter(|&&flag| flag).count();
    if hull.len() != expected_hull_count {
        hull.clear();
        for (v, &is_h) in on_hull.iter().enumerate() {
            if is_h {
                hull.push(v as i64);
            }
        }
    }

    Ok(Delaunay {
        points: points.clone(),
        simplices: Tensor::<R>::from_slice(&simplices_data, &[n_triangles, 3], device)?,
        neighbors: Tensor::<R>::from_slice(&neighbors_data, &[n_triangles, 3], device)?,
        vertex_to_simplex: Tensor::<R>::from_slice(&vertex_to_simplex, &[n], device)?,
        convex_hull: Tensor::<R>::from_slice(&hull, &[hull.len()], device)?,
    })
}

#[inline]
fn dist_sq_to_tri_v0(pts: &[f64], simplices: &[i64], tri_idx: usize, q: [f64; 2]) -> f64 {
    let v0 = simplices[tri_idx * 3] as usize;
    let dx = pts[v0 * 2] - q[0];
    let dy = pts[v0 * 2 + 1] - q[1];
    dx * dx + dy * dy
}

fn pick_strided_seed(
    pts: &[f64],
    simplices: &[i64],
    n_simplices: usize,
    n_samples: usize,
    q: [f64; 2],
    hint: Option<usize>,
) -> usize {
    let mut best_t = hint.unwrap_or(0);
    let mut best_d2 = dist_sq_to_tri_v0(pts, simplices, best_t, q);

    let step = (n_simplices / n_samples.max(1)).max(1);
    let mut t = 0usize;
    while t < n_simplices {
        let d2 = dist_sq_to_tri_v0(pts, simplices, t, q);
        if d2 < best_d2 {
            best_d2 = d2;
            best_t = t;
        }
        t += step;
    }
    best_t
}

/// Walk triangle adjacency from `start_tri` using exact `orient2d`.
fn walk_find_simplex(
    pts: &[f64],
    simplices: &[i64],
    neighbors: &[i64],
    n_simplices: usize,
    start_tri: usize,
    q: [f64; 2],
) -> i64 {
    let mut curr = start_tri;
    let mut incoming = usize::MAX;
    let max_steps = n_simplices.saturating_add(16);

    for step in 0..max_steps {
        let base = curr * 3;
        let v0 = simplices[base] as usize;
        let v1 = simplices[base + 1] as usize;
        let v2 = simplices[base + 2] as usize;
        let p = [
            [pts[v0 * 2], pts[v0 * 2 + 1]],
            [pts[v1 * 2], pts[v1 * 2 + 1]],
            [pts[v2 * 2], pts[v2 * 2 + 1]],
        ];

        let start_k = step % 3;
        let mut crossed = false;
        for offset in 0..3 {
            let k = (start_k + offset) % 3;
            let nbr = neighbors[base + k];
            if nbr >= 0 && nbr as usize == incoming {
                continue;
            }
            let a = p[(k + 1) % 3];
            let b = p[(k + 2) % 3];
            if orient2d(a, b, q) < 0.0 {
                if nbr < 0 {
                    return -1;
                }
                incoming = curr;
                curr = nbr as usize;
                crossed = true;
                break;
            }
        }
        if !crossed {
            return curr as i64;
        }
    }

    linear_find_simplex(pts, simplices, n_simplices, q)
}

fn linear_find_simplex(pts: &[f64], simplices: &[i64], n_simplices: usize, q: [f64; 2]) -> i64 {
    for ti in 0..n_simplices {
        let base = ti * 3;
        let v0 = simplices[base] as usize;
        let v1 = simplices[base + 1] as usize;
        let v2 = simplices[base + 2] as usize;
        let p0 = [pts[v0 * 2], pts[v0 * 2 + 1]];
        let p1 = [pts[v1 * 2], pts[v1 * 2 + 1]];
        let p2 = [pts[v2 * 2], pts[v2 * 2 + 1]];
        if orient2d(p0, p1, p2) >= 0.0 {
            if orient2d(p1, p2, q) >= 0.0
                && orient2d(p2, p0, q) >= 0.0
                && orient2d(p0, p1, q) >= 0.0
            {
                return ti as i64;
            }
        } else if orient2d(p1, p2, q) <= 0.0
            && orient2d(p2, p0, q) <= 0.0
            && orient2d(p0, p1, q) <= 0.0
        {
            return ti as i64;
        }
    }
    -1
}

/// Find the simplex containing each query point using Jump-and-Walk adjacency traversal.
pub fn delaunay_find_simplex_impl<R, C>(
    _client: &C,
    tri: &Delaunay<R>,
    query: &Tensor<R>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R>
        + ScalarOps<R>
        + ReduceOps<R>
        + CompareOps<R>
        + IndexingOps<R>
        + LogicalOps<R>
        + TypeConversionOps<R>
        + RuntimeClient<R>,
{
    validate_points_dtype(tri.points.dtype(), "delaunay_find_simplex")?;
    validate_points_2d(tri.points.shape(), "delaunay_find_simplex")?;
    validate_points_dtype(query.dtype(), "delaunay_find_simplex")?;
    validate_points_2d(query.shape(), "delaunay_find_simplex")?;

    if tri.points.shape()[1] != 2 || query.shape()[1] != 2 {
        return Err(Error::InvalidArgument {
            arg: "query",
            reason: format!(
                "delaunay_find_simplex requires 2D points, got tri={}D and query={}D",
                tri.points.shape()[1],
                query.shape()[1]
            ),
        });
    }

    let n_queries = query.shape()[0];
    let n_simplices = tri.simplices.shape()[0];
    let device = query.device();

    if n_queries == 0 {
        return Tensor::<R>::zeros(&[0], DType::I64, device);
    }
    if n_simplices == 0 {
        let out = vec![-1i64; n_queries];
        return Tensor::<R>::from_slice(&out, &[n_queries], device);
    }

    let pts = tensor_to_f64_vec(&tri.points, "delaunay_find_simplex")?;
    let q_pts = tensor_to_f64_vec(query, "delaunay_find_simplex")?;
    let simplices = tri.simplices.contiguous()?.try_to_vec::<i64>()?;
    let neighbors = tri.neighbors.contiguous()?.try_to_vec::<i64>()?;

    if simplices.len() != n_simplices * 3 || neighbors.len() != n_simplices * 3 {
        return Err(Error::ShapeMismatch {
            expected: vec![n_simplices, 3],
            got: tri.simplices.shape().to_vec(),
        });
    }

    // Check first simplex orientation so manually constructed CW meshes still degrade safely.
    let v0 = simplices[0] as usize;
    let v1 = simplices[1] as usize;
    let v2 = simplices[2] as usize;
    let first_is_ccw = orient2d(
        [pts[v0 * 2], pts[v0 * 2 + 1]],
        [pts[v1 * 2], pts[v1 * 2 + 1]],
        [pts[v2 * 2], pts[v2 * 2 + 1]],
    ) >= 0.0;

    let mut out = vec![-1i64; n_queries];
    if !first_is_ccw {
        for (qi, slot) in out.iter_mut().enumerate() {
            let q = [q_pts[qi * 2], q_pts[qi * 2 + 1]];
            if q[0].is_finite() && q[1].is_finite() {
                *slot = linear_find_simplex(&pts, &simplices, n_simplices, q);
            }
        }
        return Tensor::<R>::from_slice(&out, &[n_queries], device);
    }

    let cbrt_samples = (n_simplices as f64).cbrt().ceil().clamp(1.0, 128.0) as usize;
    let mut last_tri: Option<usize> = None;

    if n_queries >= 64 {
        let order = hilbert_sort_queries(&q_pts);
        for &qi in &order {
            let q = [q_pts[qi * 2], q_pts[qi * 2 + 1]];
            if !q[0].is_finite() || !q[1].is_finite() {
                out[qi] = -1;
                continue;
            }
            let n_samples = if last_tri.is_some() {
                16.min(n_simplices)
            } else {
                cbrt_samples
            };
            let seed = pick_strided_seed(&pts, &simplices, n_simplices, n_samples, q, last_tri);
            let res = walk_find_simplex(&pts, &simplices, &neighbors, n_simplices, seed, q);
            if res >= 0 {
                last_tri = Some(res as usize);
            }
            out[qi] = res;
        }
    } else {
        for (qi, slot) in out.iter_mut().enumerate() {
            let q = [q_pts[qi * 2], q_pts[qi * 2 + 1]];
            if !q[0].is_finite() || !q[1].is_finite() {
                *slot = -1;
                continue;
            }
            let seed = pick_strided_seed(&pts, &simplices, n_simplices, cbrt_samples, q, last_tri);
            let res = walk_find_simplex(&pts, &simplices, &neighbors, n_simplices, seed, q);
            if res >= 0 {
                last_tri = Some(res as usize);
            }
            *slot = res;
        }
    }

    Tensor::<R>::from_slice(&out, &[n_queries], device)
}

/// Get vertex neighbors in CSR format `(indices, indptr)`.
pub fn delaunay_vertex_neighbors_impl<R, C>(
    _client: &C,
    tri: &Delaunay<R>,
) -> Result<(Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let n = tri.points.shape()[0];
    let n_simplices = tri.simplices.shape()[0];
    let device = tri.points.device();

    if n_simplices == 0 {
        let indptr = vec![0i64; n + 1];
        return Ok((
            Tensor::<R>::zeros(&[0], DType::I64, device)?,
            Tensor::<R>::from_slice(&indptr, &[n + 1], device)?,
        ));
    }

    let simplices_data = tri.simplices.contiguous()?.try_to_vec::<i64>()?;

    // Two-pass flat CSR build (avoids n per-vertex HashSet heap allocations)
    let mut counts = vec![0usize; n];
    for s in 0..n_simplices {
        let v0 = simplices_data[s * 3] as usize;
        let v1 = simplices_data[s * 3 + 1] as usize;
        let v2 = simplices_data[s * 3 + 2] as usize;
        counts[v0] += 2;
        counts[v1] += 2;
        counts[v2] += 2;
    }

    let mut raw_offsets = vec![0usize; n + 1];
    for i in 0..n {
        raw_offsets[i + 1] = raw_offsets[i] + counts[i];
    }

    let mut raw_adj = vec![0i64; raw_offsets[n]];
    let mut cursor = raw_offsets[..n].to_vec();
    for s in 0..n_simplices {
        let v0 = simplices_data[s * 3] as usize;
        let v1 = simplices_data[s * 3 + 1] as usize;
        let v2 = simplices_data[s * 3 + 2] as usize;

        raw_adj[cursor[v0]] = v1 as i64;
        raw_adj[cursor[v0] + 1] = v2 as i64;
        cursor[v0] += 2;

        raw_adj[cursor[v1]] = v0 as i64;
        raw_adj[cursor[v1] + 1] = v2 as i64;
        cursor[v1] += 2;

        raw_adj[cursor[v2]] = v0 as i64;
        raw_adj[cursor[v2] + 1] = v1 as i64;
        cursor[v2] += 2;
    }

    let mut indices = Vec::with_capacity(raw_adj.len() / 2);
    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0i64);

    for i in 0..n {
        let slice = &mut raw_adj[raw_offsets[i]..raw_offsets[i + 1]];
        slice.sort_unstable();
        let mut prev = i64::MIN;
        for &val in slice.iter() {
            if val != prev {
                indices.push(val);
                prev = val;
            }
        }
        indptr.push(indices.len() as i64);
    }

    Ok((
        Tensor::<R>::from_slice(&indices, &[indices.len()], device)?,
        Tensor::<R>::from_slice(&indptr, &[indptr.len()], device)?,
    ))
}
