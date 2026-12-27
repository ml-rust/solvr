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

/// Per-bin factors that fold a two-sided power spectrum of length `nfft`
/// onto its `nfft / 2 + 1` one-sided bins.
///
/// Every bin but DC doubles, since its negative-frequency twin folds onto
/// it. An even `nfft` keeps the Nyquist bin single, as it has no twin. An
/// odd `nfft` has no Nyquist bin, so its last bin doubles too.
pub fn onesided_factors(nfft: usize) -> Vec<f64> {
    let n_freqs = nfft / 2 + 1;
    let mut factors = vec![2.0; n_freqs];
    factors[0] = 1.0;
    if nfft.is_multiple_of(2) {
        factors[n_freqs - 1] = 1.0;
    }
    factors
}

/// For each bin of a two-sided spectrum of length `nfft`, in `fftfreq`
/// order, the one-sided bin that holds its value. Bin `k` past the
/// one-sided half mirrors bin `nfft - k`.
pub fn two_sided_source_bins(nfft: usize) -> Vec<i64> {
    let n_freqs = nfft / 2 + 1;
    (0..nfft)
        .map(|k| if k < n_freqs { k } else { nfft - k } as i64)
        .collect()
}

/// For each bin of a two-sided spectrum of length `nfft`, `-1` on a
/// mirrored negative-frequency bin and `1` elsewhere. The cross spectrum of
/// real signals is conjugate there, so its imaginary part flips sign.
pub fn two_sided_imag_signs(nfft: usize) -> Vec<f64> {
    let n_freqs = nfft / 2 + 1;
    (0..nfft)
        .map(|k| if k < n_freqs { 1.0 } else { -1.0 })
        .collect()
}

#[cfg(test)]
mod side_tests {
    use super::*;

    #[test]
    fn odd_lengths_double_the_last_bin() {
        assert_eq!(onesided_factors(8), [1.0, 2.0, 2.0, 2.0, 1.0]);
        assert_eq!(onesided_factors(7), [1.0, 2.0, 2.0, 2.0]);
        assert_eq!(onesided_factors(3), [1.0, 2.0]);
        assert_eq!(onesided_factors(2), [1.0, 1.0]);
        assert_eq!(onesided_factors(1), [1.0]);
    }

    #[test]
    fn two_sided_bins_mirror_the_half_spectrum() {
        assert_eq!(two_sided_source_bins(6), [0, 1, 2, 3, 2, 1]);
        assert_eq!(two_sided_source_bins(5), [0, 1, 2, 2, 1]);
        assert_eq!(two_sided_imag_signs(5), [1.0, 1.0, 1.0, -1.0, -1.0]);
    }
}
