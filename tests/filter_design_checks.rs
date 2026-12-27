//! Filter designs checked by the response they produce, not by their shape.

use numr::error::Result;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use solvr::signal::filter::{
    BesselNorm, FilterConversions, FilterOutput, FilterType, FirDesignAlgorithms, FirWindow,
    IirDesignAlgorithms, IirDesignResult, SosFilter, SosPairing, StateSpace, StateSpaceConversions,
    TransferFunction, ZpkFilter,
};
use std::f64::consts::PI;

type C = (f64, f64);

fn mul(a: C, b: C) -> C {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn div(a: C, b: C) -> C {
    let d = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
}

fn abs(a: C) -> f64 {
    a.0.hypot(a.1)
}

fn db(x: f64) -> f64 {
    20.0 * x.log10()
}

fn setup() -> (CpuClient, CpuDevice) {
    let device = CpuDevice::new();
    (CpuClient::new(device.clone()), device)
}

fn tensor(v: &[f64], shape: &[usize], device: &CpuDevice) -> Result<Tensor<CpuRuntime>> {
    Tensor::from_slice(v, shape, device)
}

fn points(re: &Tensor<CpuRuntime>, im: &Tensor<CpuRuntime>) -> Vec<C> {
    re.to_vec::<f64>()
        .into_iter()
        .zip(im.to_vec::<f64>())
        .collect()
}

/// `c[0] + c[1] z^-1 + ...` at `z = exp(j pi w)`, `w = 1` being Nyquist.
fn delays(c: &[f64], w: f64) -> C {
    c.iter().enumerate().fold((0.0, 0.0), |s, (i, &v)| {
        let a = -PI * w * i as f64;
        (s.0 + v * a.cos(), s.1 + v * a.sin())
    })
}

fn zpk_at(f: &ZpkFilter<CpuRuntime>, w: f64) -> C {
    let z = ((PI * w).cos(), (PI * w).sin());
    let mut h = (f.gain, 0.0);
    for r in points(&f.zeros_real, &f.zeros_imag) {
        h = mul(h, (z.0 - r.0, z.1 - r.1));
    }
    for r in points(&f.poles_real, &f.poles_imag) {
        h = div(h, (z.0 - r.0, z.1 - r.1));
    }
    h
}

fn sos_at(f: &SosFilter<CpuRuntime>, w: f64) -> C {
    f.sections
        .to_vec::<f64>()
        .chunks(6)
        .fold((1.0, 0.0), |h, s| {
            mul(h, div(delays(&s[..3], w), delays(&s[3..], w)))
        })
}

fn response(f: &IirDesignResult<CpuRuntime>, w: f64) -> C {
    match f {
        IirDesignResult::Zpk(f) => zpk_at(f, w),
        IirDesignResult::Sos(f) => sos_at(f, w),
        IirDesignResult::Ba(f) => div(
            delays(&f.b.to_vec::<f64>(), w),
            delays(&f.a.to_vec::<f64>(), w),
        ),
    }
}

fn stable(f: &ZpkFilter<CpuRuntime>) -> bool {
    points(&f.poles_real, &f.poles_imag)
        .iter()
        .all(|&p| abs(p) < 1.0)
}

const KINDS: [(FilterType, &[f64]); 4] = [
    (FilterType::Lowpass, &[0.3]),
    (FilterType::Highpass, &[0.3]),
    (FilterType::Bandpass, &[0.2, 0.45]),
    (FilterType::Bandstop, &[0.2, 0.45]),
];

fn in_band(kind: FilterType, wn: &[f64], w: f64) -> bool {
    match kind {
        FilterType::Lowpass => w <= wn[0],
        FilterType::Highpass => w >= wn[0],
        FilterType::Bandpass => w >= wn[0] && w <= wn[1],
        FilterType::Bandstop => w <= wn[0] || w >= wn[1],
    }
}

/// A fine sweep of the frequencies strictly between 0 and Nyquist.
fn sweep() -> impl Iterator<Item = f64> {
    (1..4000).map(|i| i as f64 / 4000.0)
}

#[test]
fn passband_ripple_filters_stay_in_their_ripple_and_touch_it_at_the_edge() -> Result<()> {
    let (c, d) = setup();
    for order in 1..=8 {
        for (kind, wn) in KINDS {
            for elliptic in [false, true] {
                let f = if elliptic {
                    c.ellip(order, 0.5, 50.0, wn, kind, FilterOutput::Zpk, &d)?
                } else {
                    c.cheby1(order, 0.5, wn, kind, FilterOutput::Zpk, &d)?
                };
                let name = format!("order {order} {kind:?} elliptic {elliptic}");
                assert!(stable(f.as_zpk().expect("zpk")), "{name}");
                let (mut top, mut low) = (f64::MIN, f64::MAX);
                for w in sweep().filter(|&w| in_band(kind, wn, w)) {
                    let g = db(abs(response(&f, w)));
                    top = top.max(g);
                    low = low.min(g);
                }
                assert!(top < 1e-6 && top > -1e-2, "{name}: top {top} dB");
                assert!(low > -0.5 - 1e-6, "{name}: low {low} dB");
                for &e in wn {
                    let g = db(abs(response(&f, e)));
                    assert!((g + 0.5).abs() < 1e-6, "{name}: edge {g} dB");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn stopband_ripple_filters_reach_the_asked_attenuation() -> Result<()> {
    let (c, d) = setup();
    for order in 2..=8 {
        for (kind, wn) in KINDS {
            let f = c.cheby2(order, 40.0, wn, kind, FilterOutput::Zpk, &d)?;
            let name = format!("order {order} {kind:?}");
            assert!(stable(f.as_zpk().expect("zpk")), "{name}");
            let mut pass = f64::MIN;
            let mut stop = f64::MIN;
            for w in sweep() {
                let g = db(abs(response(&f, w)));
                if in_band(kind, wn, w) {
                    pass = pass.max(g);
                } else {
                    stop = stop.max(g);
                }
            }
            assert!(pass.abs() < 1e-3, "{name}: passband {pass} dB");
            assert!((stop + 40.0).abs() < 1e-2, "{name}: stopband {stop} dB");
            for &e in wn {
                let g = db(abs(response(&f, e)));
                assert!((g + 40.0).abs() < 1e-6, "{name}: edge {g} dB");
            }
        }
    }
    Ok(())
}

#[test]
fn elliptic_stopband_is_flat_at_the_asked_attenuation() -> Result<()> {
    let (c, d) = setup();
    for order in 2..=8 {
        for (rp, rs) in [(0.1, 30.0), (1.0, 60.0), (3.0, 100.0)] {
            let f = c.ellip(
                order,
                rp,
                rs,
                &[0.3],
                FilterType::Lowpass,
                FilterOutput::Zpk,
                &d,
            )?;
            // Every ripple past the first crossing of -rs peaks at -rs.
            let g: Vec<f64> = (0..200_000)
                .map(|i| 0.3 + 0.7 * i as f64 / 200_000.0)
                .map(|w| db(abs(response(&f, w))))
                .collect();
            let first = g.iter().position(|&g| g <= -rs).expect("reaches -rs");
            let peaks: Vec<f64> = (first + 2..g.len() - 1)
                .filter(|&i| g[i] > g[i - 1] && g[i] >= g[i + 1])
                .map(|i| g[i])
                .collect();
            let name = format!("order {order} rp {rp} rs {rs}");
            // Zeros on (0, inf): floor(order / 2), a peak after each but the
            // last; an even order also ends at -rs, at Nyquist.
            assert_eq!(
                peaks.len(),
                order / 2 - usize::from(order % 2 == 0),
                "{name}"
            );
            for p in peaks {
                assert!((p + rs).abs() < 1e-4, "{name}: peak {p} dB");
            }
        }
    }
    Ok(())
}

/// Reference poles from SciPy's documentation of `besselap`.
#[test]
fn bessel_prototypes_match_their_normalizations() -> Result<()> {
    let (c, d) = setup();
    let sorted = |order, norm| -> Result<Vec<C>> {
        let f = c.besselap(order, norm, &d)?;
        let mut p = points(&f.poles_real, &f.poles_imag);
        p.sort_by(|a, b| a.1.total_cmp(&b.1));
        Ok(p)
    };
    let p = sorted(2, BesselNorm::Phase)?;
    assert!((p[1].0 + 0.75f64.sqrt()).abs() < 1e-14 && (p[1].1 - 0.5).abs() < 1e-14);
    let p = sorted(3, BesselNorm::Phase)?;
    assert!((p[1].0 + 0.941_600_026_533_206_7).abs() < 1e-12);
    assert!((p[2].0 + 0.745_640_385_848_076_6).abs() < 1e-12);
    assert!((p[2].1 - 0.711_366_624_972_835_2).abs() < 1e-12);
    for order in 1..=25 {
        // -3 dB at 1 rad/s.
        let p = sorted(order, BesselNorm::Mag)?;
        assert_eq!(p.len(), order);
        let h: f64 = p
            .iter()
            .map(|p| abs(*p) / (-p.0).hypot(1.0 - p.1))
            .product();
        assert!((h - 0.5f64.sqrt()).abs() < 1e-13, "order {order}: {h}");
        // A group delay of 1 s at 0, flat up to the order's half.
        let p = sorted(order, BesselNorm::Delay)?;
        let delay = |w: f64| -> f64 {
            p.iter()
                .map(|p| -p.0 / (p.0 * p.0 + (w - p.1) * (w - p.1)))
                .sum()
        };
        assert!(
            (delay(0.0) - 1.0).abs() < 1e-13,
            "order {order}: {}",
            delay(0.0)
        );
        if order > 4 {
            let half = delay(order as f64 / 4.0);
            assert!((half - 1.0).abs() < 1e-3, "order {order}: {half}");
        }
        // The same asymptote as a Butterworth filter.
        let p = sorted(order, BesselNorm::Phase)?;
        let g: f64 = p.iter().map(|&p| abs(p)).product();
        assert!((g - 1.0).abs() < 1e-13, "order {order}: {g}");
    }
    Ok(())
}

#[test]
fn every_output_form_has_the_same_response() -> Result<()> {
    let (c, d) = setup();
    for order in 1..=7 {
        for (kind, wn) in KINDS {
            type Design<'a> = Box<dyn Fn(FilterOutput) -> Result<IirDesignResult<CpuRuntime>> + 'a>;
            let designs: [(&str, Design); 5] = [
                ("butter", Box::new(|o| c.butter(order, wn, kind, o, &d))),
                (
                    "cheby1",
                    Box::new(|o| c.cheby1(order, 1.0, wn, kind, o, &d)),
                ),
                (
                    "cheby2",
                    Box::new(|o| c.cheby2(order, 40.0, wn, kind, o, &d)),
                ),
                (
                    "ellip",
                    Box::new(|o| c.ellip(order, 1.0, 40.0, wn, kind, o, &d)),
                ),
                (
                    "bessel",
                    Box::new(|o| c.bessel(order, wn, kind, o, None, &d)),
                ),
            ];
            for (name, design) in designs {
                let zpk = design(FilterOutput::Zpk)?;
                let sos = design(FilterOutput::Sos)?;
                let ba = design(FilterOutput::Ba)?;
                let direct = c.zpk2sos(zpk.as_zpk().expect("zpk"), Some(SosPairing::KeepOdd))?;
                let back = c.sos2zpk(sos.as_sos().expect("sos"))?;
                assert!(stable(&back), "{name} {order} {kind:?}: sos2zpk poles");
                for w in [0.01, 0.1, 0.25, 0.33, 0.5, 0.8, 0.97] {
                    let want = response(&zpk, w);
                    for (form, got, tol) in [
                        ("sos", response(&sos, w), 1e-9),
                        ("ba", response(&ba, w), 1e-6),
                        ("keep odd", sos_at(&direct, w), 1e-9),
                        ("sos2zpk", zpk_at(&back, w), 1e-6),
                    ] {
                        let e = abs((got.0 - want.0, got.1 - want.1));
                        assert!(e < tol, "{name} {order} {kind:?} {form} at {w}: off {e}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_high_order_design_survives_as_sections() -> Result<()> {
    let (c, d) = setup();
    let f = c.butter(20, &[0.05], FilterType::Lowpass, FilterOutput::Sos, &d)?;
    for w in [0.001, 0.01, 0.03, 0.05, 0.08] {
        let warp = (PI * w / 2.0).tan() / (PI * 0.05 / 2.0).tan();
        let want = 1.0 / (1.0 + warp.powi(40)).sqrt();
        let got = abs(response(&f, w));
        assert!((got - want).abs() < 1e-9, "{w}: {got} vs {want}");
    }
    Ok(())
}

#[test]
fn more_zeros_than_poles_keep_every_zero() -> Result<()> {
    let (c, d) = setup();
    let zpk = ZpkFilter::new(
        tensor(&[0.5, -0.3, 0.2, 0.2], &[4], &d)?,
        tensor(&[0.0, 0.0, 0.7, -0.7], &[4], &d)?,
        tensor(&[0.4], &[1], &d)?,
        tensor(&[0.0], &[1], &d)?,
        2.0,
    );
    let sos = c.zpk2sos(&zpk, None)?;
    for w in [0.0, 0.2, 0.7, 1.0] {
        let (a, b) = (abs(zpk_at(&zpk, w)), abs(sos_at(&sos, w)));
        assert!((a - b).abs() < 1e-12, "{w}: {a} vs {b}");
    }
    Ok(())
}

#[test]
fn state_space_round_trip_keeps_every_coefficient() -> Result<()> {
    let (c, d) = setup();
    let (b, a) = ([0.7, 0.1, -0.4, 0.25], [1.0, -0.9, 0.5, -0.1]);
    let tf = TransferFunction::new(tensor(&b, &[4], &d)?, tensor(&a, &[4], &d)?);
    let back = c.ss2tf(&c.tf2ss(&tf)?)?;
    for (got, want) in [(back.b.to_vec::<f64>(), b), (back.a.to_vec::<f64>(), a)] {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-12, "{got:?} vs {want:?}");
        }
    }
    // A system in no canonical form: H(s) = (s - 5) / (s^2 - 5 s - 2) + 0.
    let ss = StateSpace::new(
        tensor(&[1.0, 2.0, 3.0, 4.0], &[2, 2], &d)?,
        tensor(&[1.0, 0.0], &[2, 1], &d)?,
        tensor(&[1.0, 0.0], &[1, 2], &d)?,
        tensor(&[0.0], &[1, 1], &d)?,
    );
    let tf = c.ss2tf(&ss)?;
    let num = tf.b.to_vec::<f64>();
    assert!(num[0].abs() < 1e-12 && (num[1] - 1.0).abs() < 1e-12 && (num[2] + 4.0).abs() < 1e-12);
    Ok(())
}

/// The windowed-sinc filter's half-power point sits at the cutoff, with 1
/// being Nyquist as in every IIR design here.
#[test]
fn fir_window_designs_are_symmetric_and_cut_at_the_cutoff() -> Result<()> {
    let (c, d) = setup();
    for window in [
        FirWindow::Rectangular,
        FirWindow::Hann,
        FirWindow::Hamming,
        FirWindow::Blackman,
        FirWindow::Kaiser(6.0),
    ] {
        for (kind, wn) in KINDS {
            let h: Vec<f64> = c.firwin(201, wn, kind, window.clone(), true, &d)?.to_vec();
            let name = format!("{window:?} {kind:?}");
            for i in 0..100 {
                assert!((h[i] - h[200 - i]).abs() < 1e-15, "{name}: tap {i}");
            }
            for &e in wn {
                let g = abs(delays(&h, e));
                assert!((g - 0.5).abs() < 0.03, "{name}: {g} at {e}");
            }
            let ripple = if matches!(window, FirWindow::Rectangular) {
                0.1
            } else {
                0.01
            };
            for w in sweep().filter(|w| wn.iter().all(|e| (w - e).abs() > 0.05)) {
                let want = f64::from(u8::from(in_band(kind, wn, w)));
                let g = abs(delays(&h, w));
                assert!((g - want).abs() < ripple, "{name}: {g} at {w}");
            }
        }
    }
    // An even length forces a zero at Nyquist.
    for (kind, wn) in [KINDS[1], KINDS[3]] {
        assert!(
            c.firwin(50, wn, kind, FirWindow::Hamming, true, &d)
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn frequency_sampling_follows_the_asked_gain() -> Result<()> {
    let (c, d) = setup();
    let freq = [0.0, 0.3, 0.6, 1.0];
    let gain = [1.0, 1.0, 0.2, 0.2];
    let h: Vec<f64> = c
        .firwin2(151, &freq, &gain, false, FirWindow::Hamming, &d)?
        .to_vec();
    for i in 0..75 {
        assert!((h[i] - h[150 - i]).abs() < 1e-14, "tap {i}");
    }
    for (w, want) in [(0.0, 1.0), (0.15, 1.0), (0.45, 0.6), (0.8, 0.2), (1.0, 0.2)] {
        let g = abs(delays(&h, w));
        assert!((g - want).abs() < 0.005, "{g} at {w}, not {want}");
    }
    let h: Vec<f64> = c
        .firwin2(
            151,
            &[0.0, 0.5, 1.0],
            &[0.0, 1.0, 0.0],
            true,
            FirWindow::Hann,
            &d,
        )?
        .to_vec();
    for i in 0..=75 {
        assert!((h[i] + h[150 - i]).abs() < 1e-14, "tap {i}");
    }
    assert!((abs(delays(&h, 0.25)) - 0.5).abs() < 0.005);
    Ok(())
}

#[test]
fn a_minimum_phase_filter_keeps_the_response_with_half_the_delay() -> Result<()> {
    let (c, d) = setup();
    let h = c.firwin(
        101,
        &[0.3],
        FilterType::Lowpass,
        FirWindow::Hamming,
        true,
        &d,
    )?;
    let long: Vec<f64> = h.to_vec();
    let short: Vec<f64> = c.minimum_phase(&h)?.to_vec();
    assert_eq!(short.len(), 51);
    // Its magnitude is the square root of the linear-phase filter's.
    for w in [0.0, 0.05, 0.1, 0.2, 0.25, 0.3] {
        let (a, b) = (abs(delays(&long, w)).sqrt(), abs(delays(&short, w)));
        assert!((a - b).abs() < 0.01, "{w}: {a} vs {b}");
    }
    // Minimum phase holds the most energy in its first taps.
    let energy = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
    assert!(energy(&short[..15]) > 0.95 * energy(&short));
    Ok(())
}

/// Reference values of I0 from Abramowitz and Stegun, table 9.8 and 9.11.
#[test]
fn kaiser_windows_are_accurate_to_full_precision() -> Result<()> {
    use numr::dtype::DType;
    use solvr::window::WindowFunctions;
    let (c, d) = setup();
    let w: Vec<f64> = c.kaiser_window(3, 5.0, DType::F64, &d)?.to_vec();
    assert!(
        (w[0] * 27.239_871_823_604_44 - 1.0).abs() < 1e-13,
        "{}",
        w[0]
    );
    assert!((w[1] - 1.0).abs() < 1e-15);
    let w: Vec<f64> = c.kaiser_window(3, 1.0, DType::F64, &d)?.to_vec();
    assert!(
        (w[0] * 1.266_065_877_752_008_4 - 1.0).abs() < 1e-13,
        "{}",
        w[0]
    );
    Ok(())
}

#[test]
fn kaiser_order_meets_the_tighter_of_ripple_and_attenuation() {
    // 0.01 dB of ripple asks for 64.8 dB, more than the 40 dB asked for.
    let tight = FirWindow::kaiser_order(0.01, 40.0, 0.1);
    assert_eq!(tight, FirWindow::kaiser_order(3.0, 64.807, 0.1));
    assert!(tight > FirWindow::kaiser_order(3.0, 40.0, 0.1));
}

/// A sine in the middle of a frequency bin reads its power, and its density
/// integrates to it, for every window.
#[test]
fn spectrum_scaling_reads_a_sine_at_its_power() -> Result<()> {
    use solvr::signal::{
        PeriodogramParams, PsdScaling, SpectralAnalysisAlgorithms, SpectralWindow, WelchParams,
    };
    let (c, d) = setup();
    let x: Vec<f64> = (0..1024)
        .map(|i| 3.0 * (2.0 * PI * 20.0 * i as f64 / 256.0).sin())
        .collect();
    let x = tensor(&x, &[1024], &d)?;
    for window in [
        SpectralWindow::Rectangular,
        SpectralWindow::Hann,
        SpectralWindow::Hamming,
        SpectralWindow::Blackman,
        SpectralWindow::Kaiser(6.0),
    ] {
        let params = |scaling| {
            let mut p = WelchParams::new(d.clone()).with_window(window.clone());
            p.nperseg = Some(256);
            p.fs = 8000.0;
            p.scaling = scaling;
            p
        };
        let peak = c
            .welch(&x, params(PsdScaling::Spectrum))?
            .psd
            .to_vec::<f64>()[20];
        assert!((peak - 4.5).abs() < 1e-3, "{window:?}: {peak}");
        let cross = c.csd(&x, &x, params(PsdScaling::Spectrum))?;
        let peak = cross.pxy_real.to_vec::<f64>()[20];
        assert!((peak - 4.5).abs() < 1e-3, "{window:?}: {peak}");
        let density = c
            .welch(&x, params(PsdScaling::Density))?
            .psd
            .to_vec::<f64>();
        let power = density.iter().sum::<f64>() * 8000.0 / 256.0;
        assert!((power - 4.5).abs() < 1e-3, "{window:?}: {power}");

        let mut p = PeriodogramParams::new(d.clone());
        p.window = window.clone();
        p.scaling = PsdScaling::Spectrum;
        let peak = c.periodogram(&x, p)?.psd.to_vec::<f64>()[80];
        assert!((peak - 4.5).abs() < 1e-3, "{window:?}: {peak}");
    }
    // One sample is a whole segment.
    let mut p = WelchParams::new(d.clone());
    p.nperseg = Some(1);
    p.noverlap = Some(0);
    let one = c.welch(&x, p)?.psd.to_vec::<f64>();
    assert!(one.iter().all(|v| v.is_finite()), "{one:?}");
    Ok(())
}
