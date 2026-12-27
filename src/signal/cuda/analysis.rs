//! CUDA implementation of signal analysis algorithms.
//!
//! The Hilbert transform and resampling run on the device. The others read their signal in
//! order and are CPU-only.

use crate::signal::impl_generic::{hilbert_impl, resample_impl};
use crate::signal::traits::analysis::{
    DecimateParams, HilbertResult, PeakParams, PeakResult, SignalAnalysisAlgorithms,
};
use numr::error::{Error, Result};
use numr::runtime::cuda::{CudaClient, CudaRuntime};
use numr::tensor::Tensor;

impl SignalAnalysisAlgorithms<CudaRuntime> for CudaClient {
    fn hilbert(&self, x: &Tensor<CudaRuntime>) -> Result<HilbertResult<CudaRuntime>> {
        hilbert_impl(self, x)
    }

    fn resample(
        &self,
        x: &Tensor<CudaRuntime>,
        num: usize,
        den: usize,
    ) -> Result<Tensor<CudaRuntime>> {
        resample_impl(self, x, num, den)
    }

    fn decimate(
        &self,
        _x: &Tensor<CudaRuntime>,
        _q: usize,
        _params: DecimateParams,
    ) -> Result<Tensor<CudaRuntime>> {
        Err(Error::backend_limitation(
            "cuda",
            "decimate",
            "Decimation is CPU-only. Transfer data to CPU first.",
        ))
    }

    fn find_peaks(
        &self,
        _x: &Tensor<CudaRuntime>,
        _params: PeakParams,
    ) -> Result<PeakResult<CudaRuntime>> {
        Err(Error::backend_limitation(
            "cuda",
            "find_peaks",
            "Peak finding is CPU-only. Transfer data to CPU first.",
        ))
    }

    fn savgol_filter(
        &self,
        _x: &Tensor<CudaRuntime>,
        _window_length: usize,
        _polyorder: usize,
        _deriv: usize,
    ) -> Result<Tensor<CudaRuntime>> {
        Err(Error::backend_limitation(
            "cuda",
            "savgol_filter",
            "The Savitzky-Golay filter is CPU-only. Transfer data to CPU first.",
        ))
    }
}
