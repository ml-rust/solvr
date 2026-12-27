//! Helper functions for spectral analysis algorithms.
//!
//! Window generation for spectral analysis. Uses Tensor operations where possible.
use crate::DType;

use crate::signal::traits::spectral::SpectralWindow;
use crate::window::{
    generate_blackman_f64, generate_hamming_f64, generate_hann_f64, generate_kaiser_f64,
};
use numr::error::Result;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Generate window coefficients as a tensor.
///
/// Window generation is a setup operation (not hot path) and happens once per
/// spectral computation. The coefficients are computed analytically and placed
/// directly on the target device. The windows are periodic, as SciPy's spectral
/// functions use them.
pub fn generate_window<R: Runtime<DType = DType>>(
    window: &SpectralWindow<R>,
    length: usize,
    device: &R::Device,
) -> Result<Tensor<R>> {
    let values = |w: Vec<f64>| Tensor::from_slice(&w, &[w.len()], device);
    match window {
        SpectralWindow::Rectangular => values(vec![1.0; length]),
        SpectralWindow::Hann => values(generate_hann_f64(length)),
        SpectralWindow::Hamming => values(generate_hamming_f64(length)),
        SpectralWindow::Blackman => values(generate_blackman_f64(length)),
        SpectralWindow::Kaiser(beta) => {
            // The symmetric window one sample longer, less its last sample.
            let mut w = generate_kaiser_f64(length + 1, *beta);
            w.truncate(length);
            values(if length == 1 { vec![1.0] } else { w })
        }
        SpectralWindow::Custom(w) => Ok(w.clone()),
    }
}
