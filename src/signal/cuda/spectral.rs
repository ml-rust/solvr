//! CUDA implementation of spectral analysis algorithms.

use crate::signal::impl_generic::{coherence_impl, csd_impl, periodogram_impl, welch_impl};
use crate::signal::traits::spectral::{
    CoherenceResult, CsdResult, PeriodogramParams, PeriodogramResult, SpectralAnalysisAlgorithms,
    WelchParams, WelchResult,
};
use numr::error::{Error, Result};
use numr::runtime::cuda::{CudaClient, CudaRuntime};
use numr::tensor::Tensor;

impl SpectralAnalysisAlgorithms<CudaRuntime> for CudaClient {
    fn welch(
        &self,
        x: &Tensor<CudaRuntime>,
        params: WelchParams<CudaRuntime>,
    ) -> Result<WelchResult<CudaRuntime>> {
        welch_impl(self, x, params)
    }

    fn periodogram(
        &self,
        x: &Tensor<CudaRuntime>,
        params: PeriodogramParams<CudaRuntime>,
    ) -> Result<PeriodogramResult<CudaRuntime>> {
        periodogram_impl(self, x, params)
    }

    fn csd(
        &self,
        x: &Tensor<CudaRuntime>,
        y: &Tensor<CudaRuntime>,
        params: WelchParams<CudaRuntime>,
    ) -> Result<CsdResult<CudaRuntime>> {
        csd_impl(self, x, y, params)
    }

    fn coherence(
        &self,
        x: &Tensor<CudaRuntime>,
        y: &Tensor<CudaRuntime>,
        params: WelchParams<CudaRuntime>,
    ) -> Result<CoherenceResult<CudaRuntime>> {
        coherence_impl(self, x, y, params)
    }

    fn lombscargle(
        &self,
        _t: &Tensor<CudaRuntime>,
        _x: &Tensor<CudaRuntime>,
        _freqs: &Tensor<CudaRuntime>,
        _normalize: bool,
    ) -> Result<Tensor<CudaRuntime>> {
        Err(Error::backend_limitation(
            "cuda",
            "lombscargle",
            "The Lomb-Scargle periodogram is CPU-only. Transfer data to CPU first.",
        ))
    }
}
