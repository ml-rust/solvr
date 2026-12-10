//! CUDA implementation of Cloth Simulation Filter (CSF) ground classification.

use crate::spatial::impl_generic::classify_ground_csf_impl;
use crate::spatial::traits::csf::{CsfAlgorithms, CsfConfig, CsfResult};
use numr::error::Result;
use numr::runtime::cuda::{CudaClient, CudaRuntime};
use numr::tensor::Tensor;

impl CsfAlgorithms<CudaRuntime> for CudaClient {
    fn classify_ground_csf(
        &self,
        points: &Tensor<CudaRuntime>,
        config: &CsfConfig,
    ) -> Result<CsfResult> {
        classify_ground_csf_impl(self, points, config)
    }
}
