//! WebGPU implementation of signal analysis algorithms.
//!
//! The Hilbert transform and resampling run on the device. The others read their signal in
//! order and are CPU-only.

use crate::signal::impl_generic::{hilbert_impl, resample_impl};
use crate::signal::traits::analysis::{
    DecimateParams, HilbertResult, PeakParams, PeakResult, SignalAnalysisAlgorithms,
};
use numr::error::{Error, Result};
use numr::runtime::wgpu::{WgpuClient, WgpuRuntime};
use numr::tensor::Tensor;

impl SignalAnalysisAlgorithms<WgpuRuntime> for WgpuClient {
    fn hilbert(&self, x: &Tensor<WgpuRuntime>) -> Result<HilbertResult<WgpuRuntime>> {
        hilbert_impl(self, x)
    }

    fn resample(
        &self,
        x: &Tensor<WgpuRuntime>,
        num: usize,
        den: usize,
    ) -> Result<Tensor<WgpuRuntime>> {
        resample_impl(self, x, num, den)
    }

    fn decimate(
        &self,
        _x: &Tensor<WgpuRuntime>,
        _q: usize,
        _params: DecimateParams,
    ) -> Result<Tensor<WgpuRuntime>> {
        Err(Error::backend_limitation(
            "wgpu",
            "decimate",
            "Decimation is CPU-only. Transfer data to CPU first.",
        ))
    }

    fn find_peaks(
        &self,
        _x: &Tensor<WgpuRuntime>,
        _params: PeakParams,
    ) -> Result<PeakResult<WgpuRuntime>> {
        Err(Error::backend_limitation(
            "wgpu",
            "find_peaks",
            "Peak finding is CPU-only. Transfer data to CPU first.",
        ))
    }

    fn savgol_filter(
        &self,
        _x: &Tensor<WgpuRuntime>,
        _window_length: usize,
        _polyorder: usize,
        _deriv: usize,
    ) -> Result<Tensor<WgpuRuntime>> {
        Err(Error::backend_limitation(
            "wgpu",
            "savgol_filter",
            "The Savitzky-Golay filter is CPU-only. Transfer data to CPU first.",
        ))
    }
}
