//! Cloth Simulation Filter (CSF) ground point classification trait and types.
//!
//! Implements the inverted-surface cloth simulation algorithm over `numr` `[N, 3]`
//! point cloud tensors to separate bare-earth ground points from off-ground objects.

use crate::DType;
use numr::error::{Error, Result};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Configuration parameters for the Cloth Simulation Filter ([`CsfAlgorithms::classify_ground_csf`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsfConfig {
    /// Horizontal spacing between adjacent cloth particles (`> 0.0`).
    pub cloth_resolution: f64,
    /// Number of internal spring-relaxation stiffness passes per iteration (`1..=3`).
    pub rigidness: usize,
    /// Integration time step `dt` (`> 0.0`).
    pub time_step: f64,
    /// Gravity acceleration scale applied per step (`> 0.0`).
    pub gravity: f64,
    /// Maximum cloth settling iterations (`>= 1`).
    pub max_iterations: usize,
    /// Maximum vertical distance from the cloth surface to classify as ground (`> 0.0`).
    pub class_threshold: f64,
}

impl Default for CsfConfig {
    fn default() -> Self {
        Self {
            cloth_resolution: 1.0,
            rigidness: 2,
            time_step: 0.65,
            gravity: 0.2,
            max_iterations: 500,
            class_threshold: 0.5,
        }
    }
}

impl CsfConfig {
    /// Validates CSF simulation parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.cloth_resolution.is_finite() || self.cloth_resolution <= 0.0 {
            return Err(Error::InvalidArgument {
                arg: "cloth_resolution",
                reason: format!(
                    "CSF cloth_resolution must be finite and > 0, got {}",
                    self.cloth_resolution
                ),
            });
        }
        if !(1..=3).contains(&self.rigidness) {
            return Err(Error::InvalidArgument {
                arg: "rigidness",
                reason: format!("CSF rigidness must be in 1..=3, got {}", self.rigidness),
            });
        }
        if !self.time_step.is_finite() || self.time_step <= 0.0 {
            return Err(Error::InvalidArgument {
                arg: "time_step",
                reason: format!(
                    "CSF time_step must be finite and > 0, got {}",
                    self.time_step
                ),
            });
        }
        if !self.gravity.is_finite() || self.gravity <= 0.0 {
            return Err(Error::InvalidArgument {
                arg: "gravity",
                reason: format!("CSF gravity must be finite and > 0, got {}", self.gravity),
            });
        }
        if self.max_iterations == 0 {
            return Err(Error::InvalidArgument {
                arg: "max_iterations",
                reason: "CSF max_iterations must be >= 1".to_string(),
            });
        }
        if !self.class_threshold.is_finite() || self.class_threshold <= 0.0 {
            return Err(Error::InvalidArgument {
                arg: "class_threshold",
                reason: format!(
                    "CSF class_threshold must be finite and > 0, got {}",
                    self.class_threshold
                ),
            });
        }
        Ok(())
    }
}

/// Output of bare-earth ground classification via [`CsfAlgorithms::classify_ground_csf`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsfResult {
    /// Sorted indices into the input point cloud classified as bare-earth ground.
    pub ground_indices: Vec<usize>,
    /// Sorted indices into the input point cloud classified as off-ground.
    pub off_ground_indices: Vec<usize>,
    /// Per-point boolean mask (`true` = ground, `false` = off-ground).
    pub ground_mask: Vec<bool>,
    /// Number of cloth simulation iterations executed before convergence or cap.
    pub iterations: usize,
}

/// Algorithmic contract for Cloth Simulation Filter (CSF) ground point classification.
///
/// All backends implementing CSF ground classification MUST implement this trait.
pub trait CsfAlgorithms<R: Runtime<DType = DType>> {
    /// Classifies a 3D point cloud `[N, 3]` into bare-earth ground and off-ground points
    /// using the inverted-surface Cloth Simulation Filter.
    fn classify_ground_csf(&self, points: &Tensor<R>, config: &CsfConfig) -> Result<CsfResult>;
}
