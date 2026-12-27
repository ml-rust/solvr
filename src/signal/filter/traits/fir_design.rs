//! FIR filter design traits.
//!
//! Provides design functions for Finite Impulse Response (FIR) digital filters
//! using windowed sinc and frequency sampling methods.
use crate::DType;

use crate::signal::filter::types::FilterType;
use numr::error::Result;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// FIR filter design algorithms.
///
/// All backends implementing FIR design MUST implement this trait
/// using the EXACT SAME ALGORITHMS to ensure numerical parity.
pub trait FirDesignAlgorithms<R: Runtime<DType = DType>> {
    /// Design an FIR filter using the window method.
    ///
    /// # Algorithm
    ///
    /// 1. Design ideal (brick-wall) lowpass filter via sinc function
    /// 2. Apply frequency transformation for filter type
    /// 3. Apply window function to truncated impulse response
    ///
    /// # Arguments
    ///
    /// * `numtaps` - Number of filter coefficients (filter length)
    /// * `cutoff` - Cutoff frequency (0 < f < 1, 1 being Nyquist), where the gain is 1/2
    ///   - For lowpass/highpass: single frequency
    ///   - For bandpass/bandstop: [low, high] frequencies
    /// * `filter_type` - Type of filter
    /// * `window` - Window function name or custom window
    /// * `scale` - If true, scale so gain at center of passband is 1 (default: true)
    ///
    /// # Returns
    ///
    /// Symmetric F64 filter coefficients `[numtaps]`.
    ///
    /// # Errors
    ///
    /// A highpass or bandstop filter with an even `numtaps`, whose symmetry
    /// forces a zero at Nyquist.
    fn firwin(
        &self,
        numtaps: usize,
        cutoff: &[f64],
        filter_type: FilterType,
        window: FirWindow,
        scale: bool,
        device: &R::Device,
    ) -> Result<Tensor<R>>;

    /// Design an FIR filter using frequency sampling method.
    ///
    /// # Algorithm
    ///
    /// 1. Specify desired frequency response at sample points
    /// 2. Apply inverse FFT to get impulse response
    /// 3. Apply window function
    ///
    /// # Arguments
    ///
    /// * `numtaps` - Number of filter coefficients
    /// * `freq` - Frequency points (0 to 1, 1 being Nyquist), increasing
    /// * `gain` - Desired gain at each frequency point
    /// * `antisymmetric` - If true, design Type III/IV filter (default: false)
    ///
    /// # Returns
    ///
    /// F64 filter coefficients `[numtaps]`.
    ///
    /// # Errors
    ///
    /// A nonzero gain where the filter's symmetry forces a zero: at 0 when
    /// antisymmetric, at 1 when symmetric with an even `numtaps` or
    /// antisymmetric with an odd one.
    fn firwin2(
        &self,
        numtaps: usize,
        freq: &[f64],
        gain: &[f64],
        antisymmetric: bool,
        window: FirWindow,
        device: &R::Device,
    ) -> Result<Tensor<R>>;

    /// Design a minimum-phase FIR filter from linear-phase prototype.
    ///
    /// # Algorithm
    ///
    /// 1. Start with linear-phase FIR (symmetric)
    /// 2. Compute cepstrum via log-FFT
    /// 3. Apply minimum-phase reconstruction
    ///
    /// # Arguments
    ///
    /// * `h` - Linear-phase FIR filter coefficients
    ///
    /// # Returns
    ///
    /// Minimum-phase F64 filter of half the length, rounded up. Its magnitude
    /// response is the square root of the one of `h`, as from SciPy's
    /// `minimum_phase` with its defaults.
    fn minimum_phase(&self, h: &Tensor<R>) -> Result<Tensor<R>>;
}

/// Window specification for FIR filter design.
#[derive(Debug, Clone)]
pub enum FirWindow {
    /// Rectangular window (no windowing).
    Rectangular,
    /// Hann window.
    Hann,
    /// Hamming window.
    Hamming,
    /// Blackman window.
    Blackman,
    /// Kaiser window with specified beta parameter.
    Kaiser(f64),
    /// Custom window coefficients.
    Custom(Vec<f64>),
}

#[allow(clippy::derivable_impls)]
impl Default for FirWindow {
    fn default() -> Self {
        FirWindow::Hamming
    }
}

impl FirWindow {
    /// Estimate Kaiser window beta for given attenuation.
    ///
    /// # Arguments
    ///
    /// * `atten` - Desired stopband attenuation in dB
    ///
    /// # Returns
    ///
    /// Beta parameter for Kaiser window.
    pub fn kaiser_beta(atten: f64) -> f64 {
        if atten > 50.0 {
            0.1102 * (atten - 8.7)
        } else if atten > 21.0 {
            0.5842 * (atten - 21.0).powf(0.4) + 0.07886 * (atten - 21.0)
        } else {
            0.0
        }
    }

    /// Estimate filter order for Kaiser window.
    ///
    /// # Arguments
    ///
    /// * `ripple` - Passband ripple in dB
    /// * `atten` - Stopband attenuation in dB
    /// * `transition_width` - Width of the transition, 1 being Nyquist
    ///
    /// # Returns
    ///
    /// Estimated filter order.
    pub fn kaiser_order(ripple: f64, atten: f64, transition_width: f64) -> usize {
        // The passband ripple as a deviation from 1: one window sets both.
        let gain = 10f64.powf(ripple / 20.0);
        let a = if ripple > 0.0 {
            atten.max(-20.0 * ((gain - 1.0) / (gain + 1.0)).log10())
        } else {
            atten
        };
        let n = (a - 7.95) / (2.285 * std::f64::consts::PI * transition_width);
        (n.ceil() as usize).max(1)
    }
}
