//! WebGPU implementation of PCA normal estimation and point-to-plane ICP.

use crate::spatial::impl_generic::{estimate_normals_impl, register_icp_point_to_plane_impl};
use crate::spatial::traits::icp::{IcpAlgorithms, IcpConfig, IcpResult};
use numr::error::Result;
use numr::runtime::wgpu::{WgpuClient, WgpuRuntime};
use numr::tensor::Tensor;

impl IcpAlgorithms<WgpuRuntime> for WgpuClient {
    fn estimate_normals(
        &self,
        points: &Tensor<WgpuRuntime>,
        k_neighbors: usize,
    ) -> Result<Tensor<WgpuRuntime>> {
        estimate_normals_impl(self, points, k_neighbors)
    }

    fn register_icp_point_to_plane(
        &self,
        source: &Tensor<WgpuRuntime>,
        target: &Tensor<WgpuRuntime>,
        config: &IcpConfig,
    ) -> Result<IcpResult> {
        register_icp_point_to_plane_impl(self, source, target, config)
    }
}
