//! WebGPU implementation of Cloth Simulation Filter (CSF) ground classification.

use crate::spatial::impl_generic::classify_ground_csf_impl;
use crate::spatial::traits::csf::{CsfAlgorithms, CsfConfig, CsfResult};
use numr::error::Result;
use numr::runtime::wgpu::{WgpuClient, WgpuRuntime};
use numr::tensor::Tensor;

impl CsfAlgorithms<WgpuRuntime> for WgpuClient {
    fn classify_ground_csf(
        &self,
        points: &Tensor<WgpuRuntime>,
        config: &CsfConfig,
    ) -> Result<CsfResult> {
        classify_ground_csf_impl(self, points, config)
    }
}
