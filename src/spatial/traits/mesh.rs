//! Mesh processing trait definitions.
use crate::DType;

use numr::error::Result;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// A triangle mesh.
#[derive(Debug, Clone)]
pub struct Mesh<R: Runtime<DType = DType>> {
    /// Vertex positions, shape [n_vertices, n_dims].
    pub vertices: Tensor<R>,
    /// Triangle indices as whole `F64` numbers, shape [n_triangles, 3].
    pub triangles: Tensor<R>,
    /// Optional per-vertex normals, shape [n_vertices, n_dims].
    pub normals: Option<Tensor<R>>,
}

/// Mesh simplification method.
#[derive(Debug, Clone, Copy)]
pub enum SimplificationMethod {
    /// Quadric Error Metrics (Garland & Heckbert).
    QuadricError,
}

/// Mesh smoothing method.
#[derive(Debug, Clone, Copy)]
pub enum SmoothingMethod {
    /// Simple Laplacian smoothing.
    Laplacian {
        /// Smoothing factor in (0, 1).
        lambda: f64,
    },
    /// Taubin smoothing (shrink-free).
    Taubin {
        /// Smoothing factor (positive).
        lambda: f64,
        /// Inflation factor (negative, |mu| > lambda).
        mu: f64,
    },
}

/// Mesh processing algorithms.
pub trait MeshAlgorithms<R: Runtime<DType = DType>> {
    /// Triangulate a simple polygon (ear clipping algorithm).
    ///
    /// # Arguments
    /// * `vertices` - Ordered polygon vertices, shape [n_vertices, 2] or [n_vertices, 3]
    ///
    /// # Returns
    /// A Mesh with the input vertices and computed triangle indices.
    ///
    /// # Errors
    /// When the polygon crosses itself. It may touch itself, as one does whose
    /// hole is joined to the outline by a cut.
    fn triangulate_polygon(&self, vertices: &Tensor<R>) -> Result<Mesh<R>>;

    /// Simplify a mesh by reducing the number of faces.
    ///
    /// Keeps the outline of an open mesh and turns no face over, so it can end
    /// with more faces than asked for.
    ///
    /// # Arguments
    /// * `mesh` - Input triangle mesh
    /// * `target_faces` - Target number of faces after simplification
    /// * `method` - Simplification algorithm to use
    fn mesh_simplify(
        &self,
        mesh: &Mesh<R>,
        target_faces: usize,
        method: SimplificationMethod,
    ) -> Result<Mesh<R>>;

    /// Smooth a mesh by iteratively adjusting vertex positions.
    ///
    /// # Arguments
    /// * `mesh` - Input triangle mesh
    /// * `iterations` - Number of smoothing iterations
    /// * `method` - Smoothing algorithm to use
    fn mesh_smooth(
        &self,
        mesh: &Mesh<R>,
        iterations: usize,
        method: SmoothingMethod,
    ) -> Result<Mesh<R>>;
}
