//! WebGPU implementation of RANSAC 3D shape fitting.

use crate::spatial::impl_generic::{
    fit_cylinder_ransac_impl, fit_plane_ransac_impl, fit_sphere_ransac_impl,
};
use crate::spatial::traits::ransac::{
    RansacAlgorithms, RansacConfig, RansacCylinder, RansacPlane, RansacSphere,
};
use numr::error::Result;
use numr::runtime::wgpu::{WgpuClient, WgpuRuntime};
use numr::tensor::Tensor;

impl RansacAlgorithms<WgpuRuntime> for WgpuClient {
    fn fit_plane_ransac(
        &self,
        points: &Tensor<WgpuRuntime>,
        normals: Option<&Tensor<WgpuRuntime>>,
        config: &RansacConfig,
    ) -> Result<Option<RansacPlane>> {
        fit_plane_ransac_impl(self, points, normals, config)
    }

    fn fit_cylinder_ransac(
        &self,
        points: &Tensor<WgpuRuntime>,
        normals: Option<&Tensor<WgpuRuntime>>,
        config: &RansacConfig,
    ) -> Result<Option<RansacCylinder>> {
        fit_cylinder_ransac_impl(self, points, normals, config)
    }

    fn fit_sphere_ransac(
        &self,
        points: &Tensor<WgpuRuntime>,
        config: &RansacConfig,
    ) -> Result<Option<RansacSphere>> {
        fit_sphere_ransac_impl(self, points, config)
    }
}
