//! Delaunay triangulation trait.
//!
//! Computes the Delaunay triangulation of a point set. The Delaunay triangulation
//! maximizes the minimum angle of all triangles and has important properties
//! for interpolation and mesh generation.
use crate::DType;

use numr::error::Result;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Delaunay triangulation result.
#[derive(Debug, Clone)]
pub struct Delaunay<R: Runtime<DType = DType>> {
    /// Original points `[n, d]`.
    pub points: Tensor<R>,

    /// Simplices of the triangulation `[n_simplices, d+1]` (I64 dtype).
    /// For 2D: triangles as triples of vertex indices.
    /// For 3D: tetrahedra as 4-tuples of vertex indices.
    pub simplices: Tensor<R>,

    /// Neighboring simplex indices `[n_simplices, d+1]` (I64 dtype).
    /// `neighbors[i, j]` is the simplex sharing the facet opposite vertex j.
    /// -1 indicates no neighbor (boundary).
    pub neighbors: Tensor<R>,

    /// For each point, index of one simplex containing it `[n]` (I64 dtype).
    /// Used for efficient point location queries.
    pub vertex_to_simplex: Tensor<R>,

    /// Vertex indices of the convex hull `[n_hull]` (I64 dtype).
    pub convex_hull: Tensor<R>,
}

/// Algorithmic contract for Delaunay triangulation operations.
///
/// All backends implementing Delaunay algorithms MUST implement this trait.
pub trait DelaunayAlgorithms<R: Runtime<DType = DType>> {
    /// Compute the Delaunay triangulation of a point set.
    ///
    /// # Arguments
    ///
    /// * `points` - Point set with shape (n, d) where n >= d+1
    ///
    /// # Returns
    ///
    /// Delaunay structure containing simplices and neighbor information.
    ///
    /// # Algorithm
    ///
    /// Uses Spatial-Hilbert + BRIO ordered Bowyer-Watson incremental algorithm
    /// with exact adaptive-precision Shewchuk `orient2d` and `incircle` predicates:
    /// 1. Sort and deduplicate points along a 2D Hilbert curve and schedule BRIO rounds
    /// 2. Initialize a closed triangulation with a symbolic vertex at infinity
    /// 3. Locate containing simplex via adjacency visibility walk from last inserted triangle
    /// 4. Expand Delaunay cavity via DFS using exact `incircle` and re-triangulate
    /// 5. Drop infinite triangles and emit dense `simplices`, `neighbors`, and `convex_hull`
    ///
    /// Complexity: O(n log n) expected/typical.
    ///
    /// # Examples
    ///
    /// ```
    /// # use numr::runtime::cpu::{CpuClient, CpuDevice};
    /// # use numr::tensor::Tensor;
    /// use solvr::spatial::DelaunayAlgorithms;
    /// # let device = CpuDevice::new();
    /// # let client = CpuClient::new(device.clone());
    /// // 2D points
    /// # let points = Tensor::from_slice(&[
    /// #     0.0, 0.0,
    /// #     1.0, 0.0,
    /// #     0.5, 1.0,
    /// #     0.5, 0.3,
    /// # ], &[4, 2], &device)?;
    /// let tri = client.delaunay(&points)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn delaunay(&self, points: &Tensor<R>) -> Result<Delaunay<R>>;

    /// Find the simplex containing each query point.
    ///
    /// # Arguments
    ///
    /// * `tri` - The Delaunay triangulation
    /// * `query` - Query points with shape (m, d)
    ///
    /// # Returns
    ///
    /// Tensor `[m]` (I64 dtype) with simplex indices. -1 for points outside the hull.
    fn delaunay_find_simplex(&self, tri: &Delaunay<R>, query: &Tensor<R>) -> Result<Tensor<R>>;

    /// Get the vertex neighbors of each point.
    ///
    /// # Arguments
    ///
    /// * `tri` - The Delaunay triangulation
    ///
    /// # Returns
    ///
    /// For each vertex, the indices of neighboring vertices.
    /// Returns (indices, indptr) in CSR-like format:
    /// - indices: concatenated neighbor indices
    /// - indptr: start/end positions for each vertex [n+1]
    fn delaunay_vertex_neighbors(&self, tri: &Delaunay<R>) -> Result<(Tensor<R>, Tensor<R>)>;
}

#[cfg(test)]
mod tests {
    // Tests will be in the implementation files
}
