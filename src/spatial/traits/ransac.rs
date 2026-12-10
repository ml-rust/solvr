//! RANSAC 3D geometric primitive fitting trait and types.
//!
//! Provides deterministic seeded RANSAC fitting for planes, cylinders, and spheres
//! over `numr` `[N, 3]` point cloud tensors.

use crate::DType;
use numr::error::{Error, Result};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Configuration for RANSAC 3D shape fitting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RansacConfig {
    /// Maximum orthogonal/radial inlier distance threshold (`> 0.0`).
    pub distance_threshold: f64,
    /// Maximum angle in degrees between point normal and candidate primitive normal (`(0, 90)`).
    pub normal_angle_threshold_deg: f64,
    /// Minimum number of supporting inliers required to accept a hypothesis (`>= 3`).
    pub min_inliers: usize,
    /// Maximum number of RANSAC sampling iterations (`>= 1`).
    pub max_iterations: usize,
    /// Minimum accepted radius for cylinder and sphere fits (`> 0.0`).
    pub min_radius: f64,
    /// Maximum accepted radius for cylinder and sphere fits (`> min_radius`).
    pub max_radius: f64,
    /// Number of nearest neighbors used for internal PCA normal estimation (`>= 3`).
    pub normal_k_neighbors: usize,
    /// Deterministic PRNG seed for reproducible RANSAC sampling.
    pub seed: u64,
}

impl Default for RansacConfig {
    fn default() -> Self {
        Self {
            distance_threshold: 0.015,
            normal_angle_threshold_deg: 15.0,
            min_inliers: 20,
            max_iterations: 500,
            min_radius: 0.01,
            max_radius: 10.0,
            normal_k_neighbors: 12,
            seed: 0x501F_2026,
        }
    }
}

impl RansacConfig {
    /// Validates RANSAC configuration parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.distance_threshold.is_finite() || self.distance_threshold <= 0.0 {
            return Err(Error::InvalidArgument {
                arg: "distance_threshold",
                reason: format!(
                    "RANSAC distance_threshold must be finite and > 0, got {}",
                    self.distance_threshold
                ),
            });
        }
        if !self.normal_angle_threshold_deg.is_finite()
            || self.normal_angle_threshold_deg <= 0.0
            || self.normal_angle_threshold_deg >= 90.0
        {
            return Err(Error::InvalidArgument {
                arg: "normal_angle_threshold_deg",
                reason: format!(
                    "RANSAC normal_angle_threshold_deg must be finite and in (0, 90), got {}",
                    self.normal_angle_threshold_deg
                ),
            });
        }
        if self.min_inliers < 3 {
            return Err(Error::InvalidArgument {
                arg: "min_inliers",
                reason: format!("RANSAC min_inliers must be >= 3, got {}", self.min_inliers),
            });
        }
        if self.max_iterations == 0 {
            return Err(Error::InvalidArgument {
                arg: "max_iterations",
                reason: "RANSAC max_iterations must be >= 1".to_string(),
            });
        }
        if !self.min_radius.is_finite() || self.min_radius <= 0.0 {
            return Err(Error::InvalidArgument {
                arg: "min_radius",
                reason: format!(
                    "RANSAC min_radius must be finite and > 0, got {}",
                    self.min_radius
                ),
            });
        }
        if !self.max_radius.is_finite() || self.max_radius <= self.min_radius {
            return Err(Error::InvalidArgument {
                arg: "max_radius",
                reason: format!(
                    "RANSAC max_radius must be finite and > min_radius ({}), got {}",
                    self.min_radius, self.max_radius
                ),
            });
        }
        if self.normal_k_neighbors < 3 {
            return Err(Error::InvalidArgument {
                arg: "normal_k_neighbors",
                reason: format!(
                    "RANSAC normal_k_neighbors must be >= 3, got {}",
                    self.normal_k_neighbors
                ),
            });
        }
        Ok(())
    }
}

/// Fitted 3D plane returned by [`RansacAlgorithms::fit_plane_ransac`].
#[derive(Debug, Clone, PartialEq)]
pub struct RansacPlane {
    /// Canonicalized unit plane normal `[nx, ny, nz]`.
    pub normal: [f64; 3],
    /// Signed plane offset `d = dot(normal, centroid)`.
    pub offset: f64,
    /// Mean coordinate of supporting inlier points.
    pub centroid: [f64; 3],
    /// Sorted indices of supporting inliers in the input point cloud.
    pub inlier_indices: Vec<usize>,
    /// Root-mean-square orthogonal point-to-plane residual over inliers.
    pub rms_residual: f64,
}

/// Fitted 3D cylinder returned by [`RansacAlgorithms::fit_cylinder_ransac`].
#[derive(Debug, Clone, PartialEq)]
pub struct RansacCylinder {
    /// Point on the cylinder axis closest to the world origin (`dot(axis_point, axis_dir) == 0`).
    pub axis_point: [f64; 3],
    /// Canonicalized unit cylinder axis direction `[ax, ay, az]`.
    pub axis_dir: [f64; 3],
    /// Fitted cylinder radius.
    pub radius: f64,
    /// Minimum axial projection `dot(p - axis_point, axis_dir)` among inliers.
    pub height_min: f64,
    /// Maximum axial projection `dot(p - axis_point, axis_dir)` among inliers.
    pub height_max: f64,
    /// Sorted indices of supporting inliers in the input point cloud.
    pub inlier_indices: Vec<usize>,
    /// Root-mean-square radial residual `|dist_to_axis - radius|` over inliers.
    pub rms_residual: f64,
}

/// Fitted 3D sphere returned by [`RansacAlgorithms::fit_sphere_ransac`].
#[derive(Debug, Clone, PartialEq)]
pub struct RansacSphere {
    /// Fitted sphere center `[cx, cy, cz]`.
    pub center: [f64; 3],
    /// Fitted sphere radius.
    pub radius: f64,
    /// Sorted indices of supporting inliers in the input point cloud.
    pub inlier_indices: Vec<usize>,
    /// Root-mean-square radial residual `|dist_to_center - radius|` over inliers.
    pub rms_residual: f64,
}

/// Algorithmic contract for RANSAC 3D geometric primitive fitting.
///
/// All backends implementing RANSAC shape fitting MUST implement this trait.
pub trait RansacAlgorithms<R: Runtime<DType = DType>> {
    /// Fits a 3D plane to a point cloud `[N, 3]` via seeded RANSAC with PCA inlier refit.
    ///
    /// When `normals` (`[N, 3]`) is `Some`, both sample triplets and inliers are additionally
    /// filtered by `config.normal_angle_threshold_deg`. Returns `Ok(None)` when no plane
    /// hypothesis achieves at least `config.min_inliers` supporting points.
    fn fit_plane_ransac(
        &self,
        points: &Tensor<R>,
        normals: Option<&Tensor<R>>,
        config: &RansacConfig,
    ) -> Result<Option<RansacPlane>>;

    /// Fits a 3D cylinder to a point cloud `[N, 3]` via normal-guided seeded RANSAC.
    ///
    /// Uses `normals` (`[N, 3]`) when provided, or estimates local PCA normals internally using
    /// `config.normal_k_neighbors`. Returns `Ok(None)` when no cylinder hypothesis within
    /// `[config.min_radius, config.max_radius]` achieves at least `config.min_inliers` points.
    fn fit_cylinder_ransac(
        &self,
        points: &Tensor<R>,
        normals: Option<&Tensor<R>>,
        config: &RansacConfig,
    ) -> Result<Option<RansacCylinder>>;

    /// Fits a 3D sphere to a point cloud `[N, 3]` via 4-point seeded RANSAC with algebraic refit.
    ///
    /// Returns `Ok(None)` when no sphere hypothesis within `[config.min_radius, config.max_radius]`
    /// achieves at least `config.min_inliers` supporting points.
    fn fit_sphere_ransac(
        &self,
        points: &Tensor<R>,
        config: &RansacConfig,
    ) -> Result<Option<RansacSphere>>;
}
