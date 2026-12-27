//! Wavelet types and families.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Wavelet family enumeration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WaveletFamily {
    /// Haar wavelet (simplest orthogonal wavelet).
    #[default]
    Haar,
    /// Daubechies wavelets (dbN where N is the order).
    Daubechies(usize),
    /// Symlet wavelets (symN, near-symmetric Daubechies).
    Symlet(usize),
    /// Coiflet wavelets (coifN).
    Coiflet(usize),
    /// Morlet wavelet (for CWT).
    Morlet,
    /// Mexican Hat wavelet (Ricker, for CWT).
    MexicanHat,
}

/// Wavelet with filter coefficients.
#[derive(Debug, Clone)]
pub struct Wavelet {
    /// Wavelet family.
    pub family: WaveletFamily,
    /// Low-pass decomposition filter.
    pub dec_lo: Vec<f64>,
    /// High-pass decomposition filter.
    pub dec_hi: Vec<f64>,
    /// Low-pass reconstruction filter.
    pub rec_lo: Vec<f64>,
    /// High-pass reconstruction filter.
    pub rec_hi: Vec<f64>,
}

impl Wavelet {
    /// Create a wavelet from a family specification.
    ///
    /// Filters exist for Haar, Daubechies 1 to 4, Symlet 2 to 4 and Coiflet 1
    /// to 2. Any other wavelet gets empty filters, which the discrete
    /// transforms refuse.
    pub fn new(family: WaveletFamily) -> Self {
        let (dec_lo, dec_hi, rec_lo, rec_hi) = orthogonal_filter_bank(scaling_filter(family));

        Self {
            family,
            dec_lo,
            dec_hi,
            rec_lo,
            rec_hi,
        }
    }

    /// Get filter length.
    pub fn filter_length(&self) -> usize {
        self.dec_lo.len()
    }

    /// Check if this is a CWT wavelet.
    pub fn is_cwt_wavelet(&self) -> bool {
        matches!(
            self.family,
            WaveletFamily::Morlet | WaveletFamily::MexicanHat
        )
    }

    /// Evaluate the real part of a CWT wavelet at given points.
    /// For discrete wavelets, returns None.
    pub fn evaluate(&self, t: &[f64], scale: f64) -> Option<Vec<f64>> {
        match self.family {
            WaveletFamily::Morlet => {
                // Morlet wavelet: exp(-t^2/2) * exp(5it)
                Some(morlet(t, scale, f64::cos))
            }
            WaveletFamily::MexicanHat => {
                // Mexican Hat (Ricker): (1 - t^2) * exp(-t^2/2)
                // Normalized: 2/(sqrt(3)*pi^(1/4)) * (1 - t^2) * exp(-t^2/2)
                let norm = 2.0 / (3.0_f64.sqrt() * PI.powf(0.25));
                Some(
                    t.iter()
                        .map(|&ti| {
                            let x = ti / scale;
                            let x2 = x * x;
                            norm * (1.0 - x2) * (-x2 / 2.0).exp() / scale.sqrt()
                        })
                        .collect(),
                )
            }
            _ => None,
        }
    }

    /// The real and imaginary parts of a CWT wavelet at given points. The
    /// Mexican hat has no imaginary part. For discrete wavelets, returns None.
    pub fn evaluate_complex(&self, t: &[f64], scale: f64) -> Option<(Vec<f64>, Vec<f64>)> {
        let real = self.evaluate(t, scale)?;
        let imaginary = match self.family {
            WaveletFamily::Morlet => morlet(t, scale, f64::sin),
            _ => vec![0.0; t.len()],
        };
        Some((real, imaginary))
    }
}

/// A Morlet wavelet's envelope times a wave of 5 rad per unit of scale.
fn morlet(t: &[f64], scale: f64, wave: fn(f64) -> f64) -> Vec<f64> {
    t.iter()
        .map(|&ti| {
            let x = ti / scale;
            (-x * x / 2.0).exp() * wave(5.0 * x) / scale.sqrt()
        })
        .collect()
}

/// The low-pass reconstruction filter of a discrete wavelet, or none for an
/// order not listed.
fn scaling_filter(family: WaveletFamily) -> Vec<f64> {
    let mirrored = |taps: &[f64]| taps.iter().rev().copied().collect();
    match family {
        WaveletFamily::Haar | WaveletFamily::Daubechies(1) => vec![FRAC_1_SQRT_2; 2],
        // Of orders 2 and 3 the symlets are the Daubechies wavelets.
        WaveletFamily::Daubechies(2) | WaveletFamily::Symlet(2) => vec![
            0.48296291314453416,
            0.8365163037378079,
            0.2241438680420134,
            -0.12940952255126037,
        ],
        WaveletFamily::Daubechies(3) | WaveletFamily::Symlet(3) => vec![
            0.3326705529500826,
            0.8068915093110928,
            0.4598775021184915,
            -0.1350110200102546,
            -0.0854412738820267,
            0.0352262918857095,
        ],
        WaveletFamily::Daubechies(4) => vec![
            0.2303778133088965,
            0.7148465705529157,
            0.6308807679298589,
            -0.0279837694168599,
            -0.1870348117190931,
            0.0308413818355607,
            0.0328830116668852,
            -0.0105974017850690,
        ],
        WaveletFamily::Symlet(4) => mirrored(&[
            -0.07576571478927333,
            -0.02963552764599851,
            0.49761866763201545,
            0.8037387518059161,
            0.29785779560527736,
            -0.09921954357684722,
            -0.012603967262037833,
            0.0322231006040427,
        ]),
        WaveletFamily::Coiflet(1) => mirrored(&[
            -0.01565572813546454,
            -0.0727326195128539,
            0.38486484686420286,
            0.8525720202122554,
            0.3378976624578092,
            -0.0727326195128539,
        ]),
        WaveletFamily::Coiflet(2) => mirrored(&[
            -0.0007205494453645122,
            -0.0018232088707029932,
            0.0056114348193944995,
            0.023680171946334084,
            -0.0594344186464569,
            -0.0764885990783064,
            0.41700518442169254,
            0.8127236354455423,
            0.3861100668211622,
            -0.06737255472196302,
            -0.04146493678175915,
            0.016387336463522112,
        ]),
        _ => vec![],
    }
}

/// The orthogonal filter bank of a low-pass reconstruction filter, laid out as
/// PyWavelets lays it out.
fn orthogonal_filter_bank(rec_lo: Vec<f64>) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let dec_lo: Vec<f64> = rec_lo.iter().rev().copied().collect();
    let rec_hi: Vec<f64> = dec_lo
        .iter()
        .enumerate()
        .map(|(i, &c)| if i % 2 == 0 { c } else { -c })
        .collect();
    let dec_hi: Vec<f64> = rec_hi.iter().rev().copied().collect();
    (dec_lo, dec_hi, rec_lo, rec_hi)
}
