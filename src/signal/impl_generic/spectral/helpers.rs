//! Helper functions for spectral analysis algorithms.
//!
//! Window generation for spectral analysis. Uses Tensor operations where possible.
use crate::DType;
use crate::common::{host_f64, tensor_of};

use crate::signal::traits::spectral::{PsdScaling, SpectralWindow};
use crate::window::{
    generate_blackman_f64, generate_hamming_f64, generate_hann_f64, generate_kaiser_f64,
};
use numr::error::{Error, Result};
use numr::ops::{ComplexOps, ReduceOps, ScalarOps, TensorOps};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// Generate window coefficients as a tensor.
///
/// Window generation is a setup operation (not hot path) and happens once per
/// spectral computation. The coefficients are computed analytically and placed
/// directly on the target device. The windows are periodic, as SciPy's spectral
/// functions use them. The window has the type `dtype` of the signal.
pub fn generate_window<R: Runtime<DType = DType>>(
    window: &SpectralWindow<R>,
    length: usize,
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>> {
    let values = |w: Vec<f64>| tensor_of(&w, &[w.len()], dtype, device);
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
        SpectralWindow::Custom(w) => {
            if w.shape() != [length] {
                return Err(Error::InvalidArgument {
                    arg: "window",
                    reason: format!(
                        "custom window must have shape [{length}], got {:?}",
                        w.shape()
                    ),
                });
            }
            if w.dtype() == dtype {
                Ok(w.clone())
            } else {
                tensor_of(&host_f64(w)?, w.shape(), dtype, device)
            }
        }
    }
}

/// Turns the power `|FFT|^2` of a signal windowed by `window` into `scaling`.
pub fn scale_power<R, C>(
    client: &C,
    power: &Tensor<R>,
    window: &Tensor<R>,
    fs: f64,
    scaling: PsdScaling,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + ReduceOps<R>,
{
    let divisor = match scaling {
        PsdScaling::Density => {
            let squares = client.sum(&client.mul(window, window)?, &[0], true)?;
            client.mul_scalar(&squares, fs)?
        }
        PsdScaling::Spectrum => {
            // A sine's peak reads its power, whatever the window.
            let sum = client.sum(window, &[0], true)?;
            client.mul(&sum, &sum)?
        }
    };
    client.div(power, &divisor)
}

/// The real and imaginary parts of `conj(x) y`, from complex `x` and `y`.
///
/// They are real tensors, as WebGPU does not sum complex ones.
pub fn cross_power<R, C>(client: &C, x: &Tensor<R>, y: &Tensor<R>) -> Result<[Tensor<R>; 2]>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ComplexOps<R>,
{
    let [x_re, x_im] = [client.real(x)?, client.imag(x)?];
    let [y_re, y_im] = [client.real(y)?, client.imag(y)?];
    Ok([
        client.add(&client.mul(&x_re, &y_re)?, &client.mul(&x_im, &y_im)?)?,
        client.sub(&client.mul(&x_re, &y_im)?, &client.mul(&x_im, &y_re)?)?,
    ])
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

    #[test]
    fn custom_window_wrong_length_errors() {
        let device = <numr::runtime::cpu::CpuRuntime as Runtime>::Device::default();
        let bad_win =
            Tensor::<numr::runtime::cpu::CpuRuntime>::ones(&[8], DType::F64, &device).unwrap();
        let window = SpectralWindow::Custom(bad_win);
        let err = generate_window(&window, 16, DType::F64, &device).unwrap_err();
        assert!(
            err.to_string().contains("custom window must have shape"),
            "{err}"
        );
    }
}
