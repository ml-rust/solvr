//! Point-to-plane Iterative Closest Point (ICP) registration trait and types.
//!
//! Provides PCA surface normal estimation and 3D rigid-body (`SE(3)`) point-to-plane
//! ICP registration over `numr` tensors.

use crate::DType;
use numr::error::{Error, Result};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Configuration for point-to-plane ICP registration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IcpConfig {
    /// Maximum number of Gauss-Newton ICP iterations (`>= 1`).
    pub max_iterations: usize,
    /// Convergence tolerance for step norm and RMS delta (`> 0.0`).
    pub tolerance: f64,
    /// Maximum Euclidean correspondence distance (`> 0.0`).
    pub max_correspondence_dist: f64,
    /// Number of nearest target neighbors used for PCA normal estimation (`>= 3`).
    pub normal_k_neighbors: usize,
}

impl Default for IcpConfig {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            tolerance: 1e-5,
            max_correspondence_dist: 1.0,
            normal_k_neighbors: 10,
        }
    }
}

impl IcpConfig {
    /// Validates ICP solver parameters.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0 {
            return Err(Error::InvalidArgument {
                arg: "max_iterations",
                reason: "ICP max_iterations must be >= 1".to_string(),
            });
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(Error::InvalidArgument {
                arg: "tolerance",
                reason: format!(
                    "ICP tolerance must be finite and > 0, got {}",
                    self.tolerance
                ),
            });
        }
        if !self.max_correspondence_dist.is_finite() || self.max_correspondence_dist <= 0.0 {
            return Err(Error::InvalidArgument {
                arg: "max_correspondence_dist",
                reason: format!(
                    "ICP max_correspondence_dist must be finite and > 0, got {}",
                    self.max_correspondence_dist
                ),
            });
        }
        if self.normal_k_neighbors < 3 {
            return Err(Error::InvalidArgument {
                arg: "normal_k_neighbors",
                reason: format!(
                    "ICP normal_k_neighbors must be >= 3, got {}",
                    self.normal_k_neighbors
                ),
            });
        }
        Ok(())
    }
}

/// 3D rigid-body `SE(3)` transformation (`p' = rotation * p + translation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidTransform3D {
    /// `3x3` proper orthogonal rotation matrix (row-major).
    pub rotation: [[f64; 3]; 3],
    /// 3D translation vector `[tx, ty, tz]`.
    pub translation: [f64; 3],
}

impl Default for RigidTransform3D {
    fn default() -> Self {
        Self::identity()
    }
}

impl RigidTransform3D {
    /// Returns the identity rigid transformation.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation: [0.0, 0.0, 0.0],
        }
    }

    /// Constructs a rigid transformation from a rotation vector `omega` (axis * angle_rad)
    /// using the Rodrigues exponential map and a translation vector `translation`.
    #[must_use]
    pub fn from_rodrigues(omega: [f64; 3], translation: [f64; 3]) -> Self {
        Self {
            rotation: rodrigues_exp(omega),
            translation,
        }
    }

    /// Applies `self` to point `p` (`R * p + t`).
    #[must_use]
    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        let r = &self.rotation;
        let t = &self.translation;
        [
            r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + t[0],
            r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + t[1],
            r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + t[2],
        ]
    }

    /// Composes `self` after `other`: `(self * other)(p) = self.apply(other.apply(p))`.
    #[must_use]
    pub fn compose(&self, other: &Self) -> Self {
        let a = &self.rotation;
        let b = &other.rotation;
        let mut rot = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                rot[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        let trans = self.apply(other.translation);
        Self {
            rotation: rot,
            translation: trans,
        }
    }

    /// Returns the inverse rigid transformation (`R^T`, `-R^T * t`).
    #[must_use]
    pub fn inverse(&self) -> Self {
        let r = &self.rotation;
        let rt = [
            [r[0][0], r[1][0], r[2][0]],
            [r[0][1], r[1][1], r[2][1]],
            [r[0][2], r[1][2], r[2][2]],
        ];
        let t = self.translation;
        let inv_t = [
            -(rt[0][0] * t[0] + rt[0][1] * t[1] + rt[0][2] * t[2]),
            -(rt[1][0] * t[0] + rt[1][1] * t[1] + rt[1][2] * t[2]),
            -(rt[2][0] * t[0] + rt[2][1] * t[1] + rt[2][2] * t[2]),
        ];
        Self {
            rotation: rt,
            translation: inv_t,
        }
    }
}

/// Result returned by point-to-plane ICP registration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IcpResult {
    /// Estimated rigid transform aligning `source` onto `target`.
    pub transform: RigidTransform3D,
    /// Root-mean-square point-to-plane residual across inlier correspondences.
    pub rms_residual: f64,
    /// Number of Gauss-Newton iterations executed.
    pub iterations: usize,
    /// Whether the solver met the convergence criterion within `max_iterations`.
    pub converged: bool,
    /// Number of matched inlier correspondences at the final iteration.
    pub inlier_count: usize,
}

/// Algorithmic contract for PCA normal estimation and point-to-plane ICP registration.
///
/// All backends implementing ICP algorithms MUST implement this trait.
pub trait IcpAlgorithms<R: Runtime<DType = DType>> {
    /// Estimates unit surface normals for a 3D point cloud `[N, 3]` via local k-NN PCA.
    ///
    /// # Arguments
    ///
    /// * `points` - Input 3D point cloud with shape `[N, 3]` (`F32` or `F64`), `N >= 3`.
    /// * `k_neighbors` - Number of nearest neighbors per point (`>= 3`).
    ///
    /// # Returns
    ///
    /// Unit surface normals tensor with shape `[N, 3]` in the same dtype and device as `points`.
    fn estimate_normals(&self, points: &Tensor<R>, k_neighbors: usize) -> Result<Tensor<R>>;

    /// Registers `source` `[N, 3]` onto `target` `[M, 3]` using point-to-plane ICP.
    ///
    /// # Arguments
    ///
    /// * `source` - Source 3D point cloud with shape `[N, 3]` (`F32` or `F64`), `N >= 6`.
    /// * `target` - Target 3D point cloud with shape `[M, 3]` (`F32` or `F64`), `M >= 6`.
    /// * `config` - ICP solver configuration.
    ///
    /// # Returns
    ///
    /// [`IcpResult`] containing the estimated `SE(3)` rigid transform and convergence metrics.
    fn register_icp_point_to_plane(
        &self,
        source: &Tensor<R>,
        target: &Tensor<R>,
        config: &IcpConfig,
    ) -> Result<IcpResult>;
}

/// Rodrigues exponential map `exp([omega]_x)` from `so(3)` to `SO(3)`.
fn rodrigues_exp(omega: [f64; 3]) -> [[f64; 3]; 3] {
    let theta_sq = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
    let (a, b) = if theta_sq < 1e-12 {
        (1.0 - theta_sq / 6.0, 0.5 - theta_sq / 24.0)
    } else {
        let theta = theta_sq.sqrt();
        (theta.sin() / theta, (1.0 - theta.cos()) / theta_sq)
    };

    let [wx, wy, wz] = omega;
    let k = [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]];
    let mut k2 = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            k2[i][j] = k[i][0] * k[0][j] + k[i][1] * k[1][j] + k[i][2] * k[2][j];
        }
    }

    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let eye = if i == j { 1.0 } else { 0.0 };
            r[i][j] = eye + a * k[i][j] + b * k2[i][j];
        }
    }
    r
}
