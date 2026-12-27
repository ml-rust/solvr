//! Every signal function takes 32-bit signals on the CPU and agrees with its 64-bit result.
use numr::prelude::*;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use solvr::signal::filter::*;
use solvr::signal::traits::{extrema::*, medfilt::*, wiener::*};
use solvr::signal::*;
type T = Tensor<CpuRuntime>;
fn flat(t: &T) -> Vec<f64> {
    let t = t.contiguous().unwrap();
    match t.dtype() {
        DType::F32 => t.to_vec::<f32>().into_iter().map(f64::from).collect(),
        DType::F64 => t.to_vec::<f64>(),
        dtype => panic!("a real result, got {dtype:?}"),
    }
}
type Case = (
    &'static str,
    Box<dyn Fn(&CpuClient, DType) -> numr::error::Result<Vec<T>>>,
);
#[test]
fn signal_functions_agree_in_both_precisions() {
    let dev = CpuDevice::new();
    let c = CpuRuntime::default_client(&dev);
    let mk = |v: Vec<f64>, s: &[usize], d: DType| -> T {
        let dev = CpuDevice::new();
        if d == DType::F32 {
            T::from_slice(&v.iter().map(|x| *x as f32).collect::<Vec<_>>(), s, &dev).unwrap()
        } else {
            T::from_slice(&v, s, &dev).unwrap()
        }
    };
    let sig = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|i| (i as f64 * 0.37).sin() + 0.3 * (i as f64 * 1.1).cos())
            .collect()
    };
    let x = move |d| mk(sig(256), &[256], d);
    let img = move |d| mk(sig(256), &[16, 16], d);
    let b = move |d| mk(vec![0.2, 0.3, 0.2], &[3], d);
    let a = move |d| mk(vec![1.0, -0.4, 0.1], &[3], d);
    let sos = move |d| {
        SosFilter::new(mk(
            vec![0.2, 0.3, 0.2, 1.0, -0.4, 0.1, 1.0, 0.5, 0.1, 1.0, 0.2, 0.05],
            &[2, 6],
            d,
        ))
    };
    let db4 = || Wavelet::new(WaveletFamily::Daubechies(4));
    // The custom window stays 64-bit, whatever the signal is.
    let other_params = move || WelchParams {
        nperseg: Some(64),
        window: SpectralWindow::Custom(mk(
            (0..64).map(|i| 1.0 + 0.01 * f64::from(i)).collect(),
            &[64],
            DType::F64,
        )),
        detrend: Detrend::Linear,
        scaling: PsdScaling::Spectrum,
        onesided: false,
        ..WelchParams::new(CpuDevice::new())
    };
    let b_long = move |d| {
        mk(
            (0..256).map(|i| (i as f64 * 0.7).cos()).collect(),
            &[256],
            d,
        )
    };
    // Two signals with a common part, at a billionth of full scale.
    let quiet = move |own: f64, d| {
        mk(
            (0..256_u64)
                .map(|i| {
                    let noise = |k: u64| (i * i * k % 251) as f64 / 251.0 - 0.5;
                    1e-9 * (noise(7) + own * noise(31))
                })
                .collect(),
            &[256],
            d,
        )
    };
    let cases: Vec<Case> = vec![
        (
            "convolve",
            Box::new(move |c, d| Ok(vec![c.convolve(&x(d), &b(d), ConvMode::Same)?])),
        ),
        (
            "convolve2d",
            Box::new(move |c, d| {
                Ok(vec![c.convolve2d(
                    &img(d),
                    &mk(vec![1., 2., 3., 4.], &[2, 2], d),
                    ConvMode::Same,
                )?])
            }),
        ),
        (
            "correlate",
            Box::new(move |c, d| Ok(vec![c.correlate(&x(d), &b(d), ConvMode::Full)?])),
        ),
        (
            "resample",
            Box::new(move |c, d| Ok(vec![c.resample(&x(d), 128, 256)?])),
        ),
        (
            "savgol",
            Box::new(move |c, d| Ok(vec![c.savgol_filter(&x(d), 7, 2, 0)?])),
        ),
        (
            "decimate",
            Box::new(move |c, d| Ok(vec![c.decimate(&x(d), 2, Default::default())?])),
        ),
        (
            "hilbert",
            Box::new(move |c, d| {
                let h = c.hilbert(&x(d))?;
                Ok(vec![
                    h.envelope()?,
                    h.instantaneous_phase()?,
                    h.instantaneous_frequency()?,
                    h.real,
                    h.imag,
                ])
            }),
        ),
        (
            "lfilter",
            Box::new(move |c, d| Ok(vec![c.lfilter(&b(d), &a(d), &x(d), None)?.y])),
        ),
        (
            "filtfilt",
            Box::new(move |c, d| Ok(vec![c.filtfilt(&b(d), &a(d), &x(d), None, None)?])),
        ),
        (
            "medfilt",
            Box::new(move |c, d| Ok(vec![c.medfilt(&x(d), 5)?])),
        ),
        (
            "medfilt2d",
            Box::new(move |c, d| Ok(vec![c.medfilt2d(&img(d), (3, 3))?])),
        ),
        (
            "wiener",
            Box::new(move |c, d| Ok(vec![c.wiener(&x(d), Some(5), None)?])),
        ),
        (
            "wiener2d",
            Box::new(move |c, d| Ok(vec![c.wiener2d(&img(d), Some((3, 3)), None)?])),
        ),
        (
            "sobel",
            Box::new(move |c, d| Ok(vec![c.sobel(&img(d), 0)?])),
        ),
        (
            "prewitt",
            Box::new(move |c, d| Ok(vec![c.prewitt(&img(d), 1)?])),
        ),
        (
            "laplace",
            Box::new(move |c, d| Ok(vec![EdgeDetectionAlgorithms::laplace(c, &img(d))?])),
        ),
        (
            "gaussian_laplace",
            Box::new(move |c, d| Ok(vec![c.gaussian_laplace(&img(d), 1.0)?])),
        ),
        (
            "gradient_magnitude",
            Box::new(move |c, d| Ok(vec![c.gaussian_gradient_magnitude(&img(d), 1.0)?])),
        ),
        (
            "gaussian_filter",
            Box::new(move |c, d| {
                Ok(vec![c.gaussian_filter(
                    &img(d),
                    &[1.0],
                    &[0],
                    BoundaryMode::Reflect,
                    4.0,
                )?])
            }),
        ),
        (
            "uniform_filter",
            Box::new(move |c, d| {
                Ok(vec![c.uniform_filter(
                    &img(d),
                    &[3],
                    BoundaryMode::Reflect,
                )?])
            }),
        ),
        (
            "minimum_filter",
            Box::new(move |c, d| {
                Ok(vec![c.minimum_filter(
                    &img(d),
                    &[3],
                    BoundaryMode::Reflect,
                )?])
            }),
        ),
        (
            "maximum_filter",
            Box::new(move |c, d| {
                Ok(vec![c.maximum_filter(
                    &img(d),
                    &[3],
                    BoundaryMode::Reflect,
                )?])
            }),
        ),
        (
            "percentile_filter",
            Box::new(move |c, d| {
                Ok(vec![c.percentile_filter(
                    &img(d),
                    30.0,
                    &[3],
                    BoundaryMode::Reflect,
                )?])
            }),
        ),
        (
            "welch",
            Box::new(move |c, d| {
                let r = c.welch(&x(d), WelchParams::new(CpuDevice::new()))?;
                Ok(vec![r.freqs, r.psd])
            }),
        ),
        (
            "periodogram",
            Box::new(move |c, d| {
                let r = c.periodogram(&x(d), PeriodogramParams::new(CpuDevice::new()))?;
                Ok(vec![r.freqs, r.psd])
            }),
        ),
        (
            "csd",
            Box::new(move |c, d| {
                let r = c.csd(&x(d), &x(d), WelchParams::new(CpuDevice::new()))?;
                Ok(vec![r.magnitude()?, r.pxy_real])
            }),
        ),
        (
            "coherence",
            Box::new(move |c, d| {
                Ok(vec![
                    c.coherence(&x(d), &x(d), WelchParams::new(CpuDevice::new()))?
                        .cxy,
                ])
            }),
        ),
        (
            "lombscargle",
            Box::new(move |c, d| {
                Ok(vec![c.lombscargle(
                    &mk((0..256).map(f64::from).collect(), &[256], d),
                    &x(d),
                    &mk(vec![0.2, 0.37, 1.1], &[3], d),
                    true,
                )?])
            }),
        ),
        (
            "freqz",
            Box::new(move |c, d| {
                let r = c.freqz(
                    &b(d),
                    &a(d),
                    FreqzSpec::NumPoints(64),
                    false,
                    &CpuDevice::new(),
                )?;
                Ok(vec![
                    r.magnitude()?,
                    r.magnitude_db()?,
                    r.phase()?,
                    r.w,
                    r.h_real,
                    r.h_imag,
                ])
            }),
        ),
        (
            "group_delay",
            Box::new(move |c, d| {
                Ok(vec![c.group_delay(
                    &b(d),
                    &a(d),
                    &mk(vec![0.1, 0.5, 1.0], &[3], d),
                )?])
            }),
        ),
        (
            "argrelmax",
            Box::new(move |c, d| {
                let r = c.argrelmax(&x(d), 1, ExtremumMode::Clip)?;
                Ok(vec![r.values])
            }),
        ),
        (
            "dwt",
            Box::new(move |c, d| {
                let r = c.dwt(
                    &x(d),
                    &Wavelet::new(WaveletFamily::Daubechies(4)),
                    ExtensionMode::Symmetric,
                )?;
                Ok(vec![r.approx, r.detail])
            }),
        ),
        (
            "sosfilt",
            Box::new(move |c, d| {
                let r = c.sosfilt(&sos(d), &x(d), None)?;
                Ok(vec![r.y, r.zf])
            }),
        ),
        (
            "sosfiltfilt",
            Box::new(move |c, d| Ok(vec![c.sosfiltfilt(&sos(d), &x(d), None, None)?])),
        ),
        (
            "sosfreqz",
            Box::new(move |c, d| {
                let r = c.sosfreqz(&sos(d), FreqzSpec::NumPoints(16), false, &CpuDevice::new())?;
                Ok(vec![r.w, r.h_real, r.h_imag])
            }),
        ),
        (
            "find_peaks",
            Box::new(move |c, d| {
                let r = c.find_peaks(
                    &x(d),
                    PeakParams {
                        prominence: Some(0.1),
                        ..Default::default()
                    },
                )?;
                Ok(vec![r.heights].into_iter().chain(r.prominences).collect())
            }),
        ),
        (
            "idwt",
            Box::new(move |c, d| {
                let r = c.dwt(&x(d), &db4(), ExtensionMode::Symmetric)?;
                Ok(vec![c.idwt(&r, &db4(), ExtensionMode::Symmetric)?])
            }),
        ),
        (
            "waverec",
            Box::new(move |c, d| {
                let r = c.wavedec(&x(d), &db4(), ExtensionMode::Periodic, 3)?;
                Ok(vec![c.waverec(&r, &db4(), ExtensionMode::Periodic)?])
            }),
        ),
        (
            "idwt2",
            Box::new(move |c, d| {
                let r = c.dwt2(&img(d), &db4(), ExtensionMode::Zero)?;
                let back = c.idwt2(&r, &db4(), ExtensionMode::Zero)?;
                Ok(vec![r.ll, r.lh, r.hl, r.hh, back])
            }),
        ),
        (
            "cwt",
            Box::new(move |c, d| {
                let r = c.cwt(
                    &x(d),
                    &mk(vec![2.0, 4.0], &[2], d),
                    &Wavelet::new(WaveletFamily::Morlet),
                )?;
                Ok(vec![r.coeffs_real, r.coeffs_imag])
            }),
        ),
        (
            "welch, two-sided",
            Box::new(move |c, d| {
                let r = c.welch(&x(d), other_params())?;
                Ok(vec![r.freqs, r.psd])
            }),
        ),
        (
            "csd, two-sided",
            Box::new(move |c, d| {
                let r = c.csd(&x(d), &b_long(d), other_params())?;
                Ok(vec![r.freqs, r.pxy_real, r.pxy_imag])
            }),
        ),
        (
            "transfer function conversions",
            Box::new(move |c, d| {
                let tf = || TransferFunction::new(b(d), a(d));
                let zpk = c.tf2zpk(&tf())?;
                let back = c.zpk2tf(&zpk)?;
                let sections = c.tf2sos(&tf(), None)?.sections;
                Ok(vec![
                    zpk.zeros_real,
                    zpk.zeros_imag,
                    zpk.poles_real,
                    zpk.poles_imag,
                    back.b,
                    back.a,
                    sections,
                ])
            }),
        ),
        (
            "section conversions",
            Box::new(move |c, d| {
                let tf = c.sos2tf(&sos(d))?;
                let zpk = c.sos2zpk(&sos(d))?;
                let sections = c.zpk2sos(&zpk, None)?.sections;
                Ok(vec![tf.b, tf.a, zpk.poles_real, zpk.poles_imag, sections])
            }),
        ),
        (
            "state space",
            Box::new(move |c, d| {
                let ss = c.tf2ss(&TransferFunction::new(b(d), a(d)))?;
                let tf = c.ss2tf(&ss)?;
                let run = c.dlsim_ss(&ss, &x(d), None, &CpuDevice::new())?;
                Ok(vec![
                    ss.a, ss.b, ss.c, ss.d, tf.b, tf.a, run.t, run.y, run.x,
                ])
            }),
        ),
        (
            "impulse and step",
            Box::new(move |c, d| {
                let tf = TransferFunction::new(b(d), a(d));
                let impulse = c.impulse(&tf, 20, &CpuDevice::new())?;
                let step = c.step(&tf, 20, &CpuDevice::new())?;
                Ok(vec![impulse.t, impulse.y, step.t, step.y])
            }),
        ),
        (
            "freqs",
            Box::new(move |c, d| {
                let w = mk(vec![0.1, 0.5, 1.0, 3.0], &[4], d);
                let r = c.freqs(&b(d), &a(d), &w, &CpuDevice::new())?;
                Ok(vec![
                    r.magnitude()?,
                    r.phase()?,
                    r.magnitude_db()?,
                    r.h_real,
                    r.h_imag,
                ])
            }),
        ),
        (
            "minimum_phase",
            Box::new(move |c, d| {
                let h = mk(vec![0.1, 0.25, 0.4, 0.25, 0.1], &[5], d);
                Ok(vec![c.minimum_phase(&h)?])
            }),
        ),
        (
            "coherence, quiet",
            Box::new(move |c, d| {
                Ok(vec![
                    c.coherence(
                        &quiet(0.0, d),
                        &quiet(1.0, d),
                        WelchParams {
                            nperseg: Some(64),
                            ..WelchParams::new(CpuDevice::new())
                        },
                    )?
                    .cxy,
                ])
            }),
        ),
    ];
    let mut wrong = Vec::new();
    for (name, run) in &cases {
        let want = run(&c, DType::F64).unwrap_or_else(|e| panic!("{name} in 64 bits: {e}"));
        let got = match run(&c, DType::F32) {
            Ok(got) => got,
            Err(e) => {
                wrong.push(format!("{name}: {e}"));
                continue;
            }
        };
        if let Some(t) = got.iter().find(|t| t.dtype() != DType::F32) {
            wrong.push(format!("{name}: gave {:?}", t.dtype()));
        }
        let want: Vec<f64> = want.iter().flat_map(flat).collect();
        let got: Vec<f64> = got.iter().flat_map(flat).collect();
        let error = want
            .iter()
            .zip(&got)
            .map(|(w, g)| (w - g).abs() / (1.0 + w.abs()))
            .fold(0.0, f64::max);
        if want.is_empty() || want.len() != got.len() || error.is_nan() || error >= 2e-4 {
            wrong.push(format!(
                "{name}: {} and {} values, off by {error:.1e}",
                want.len(),
                got.len()
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {}:\n{}",
        wrong.len(),
        cases.len(),
        wrong.join("\n")
    );
}

/// A signal and itself are fully coherent however quiet it is.
#[test]
fn coherence_does_not_depend_on_the_level() {
    let dev = CpuDevice::new();
    let c = CpuRuntime::default_client(&dev);
    for level in [1.0, 1e-10] {
        let x: Vec<f64> = (0..512)
            .map(|i| level * ((i * i % 97) as f64 / 97.0 - 0.5))
            .collect();
        let x = T::from_slice(&x, &[512], &dev).unwrap();
        let params = WelchParams {
            nperseg: Some(64),
            ..WelchParams::new(CpuDevice::new())
        };
        let cxy: Vec<f64> = c.coherence(&x, &x, params).unwrap().cxy.to_vec();
        assert!(
            cxy[1..].iter().all(|v| (v - 1.0).abs() < 1e-9),
            "{level}: {cxy:?}"
        );
    }
}
