//! WebGPU implementation of spectral analysis algorithms.

use crate::signal::impl_generic::{coherence_impl, csd_impl, periodogram_impl, welch_impl};
use crate::signal::traits::spectral::{
    CoherenceResult, CsdResult, PeriodogramParams, PeriodogramResult, SpectralAnalysisAlgorithms,
    WelchParams, WelchResult,
};
use numr::error::{Error, Result};
use numr::runtime::wgpu::{WgpuClient, WgpuRuntime};
use numr::tensor::Tensor;

impl SpectralAnalysisAlgorithms<WgpuRuntime> for WgpuClient {
    fn welch(
        &self,
        x: &Tensor<WgpuRuntime>,
        params: WelchParams<WgpuRuntime>,
    ) -> Result<WelchResult<WgpuRuntime>> {
        welch_impl(self, x, params)
    }

    fn periodogram(
        &self,
        x: &Tensor<WgpuRuntime>,
        params: PeriodogramParams<WgpuRuntime>,
    ) -> Result<PeriodogramResult<WgpuRuntime>> {
        periodogram_impl(self, x, params)
    }

    fn csd(
        &self,
        x: &Tensor<WgpuRuntime>,
        y: &Tensor<WgpuRuntime>,
        params: WelchParams<WgpuRuntime>,
    ) -> Result<CsdResult<WgpuRuntime>> {
        csd_impl(self, x, y, params)
    }

    fn coherence(
        &self,
        x: &Tensor<WgpuRuntime>,
        y: &Tensor<WgpuRuntime>,
        params: WelchParams<WgpuRuntime>,
    ) -> Result<CoherenceResult<WgpuRuntime>> {
        coherence_impl(self, x, y, params)
    }

    fn lombscargle(
        &self,
        _t: &Tensor<WgpuRuntime>,
        _x: &Tensor<WgpuRuntime>,
        _freqs: &Tensor<WgpuRuntime>,
        _normalize: bool,
    ) -> Result<Tensor<WgpuRuntime>> {
        Err(Error::backend_limitation(
            "wgpu",
            "lombscargle",
            "The Lomb-Scargle periodogram is CPU-only. Transfer data to CPU first.",
        ))
    }
}
