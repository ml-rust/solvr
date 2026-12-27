//! Wavelet transforms checked against their inverses and PyWavelets' values.

use numr::error::Result;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use solvr::signal::wavelet::{CwtAlgorithms, DwtAlgorithms, ExtensionMode, Wavelet, WaveletFamily};

const MODES: [ExtensionMode; 5] = [
    ExtensionMode::Zero,
    ExtensionMode::Constant,
    ExtensionMode::Symmetric,
    ExtensionMode::Periodic,
    ExtensionMode::Smooth,
];

const FAMILIES: [WaveletFamily; 10] = [
    WaveletFamily::Haar,
    WaveletFamily::Daubechies(1),
    WaveletFamily::Daubechies(2),
    WaveletFamily::Daubechies(3),
    WaveletFamily::Daubechies(4),
    WaveletFamily::Symlet(2),
    WaveletFamily::Symlet(3),
    WaveletFamily::Symlet(4),
    WaveletFamily::Coiflet(1),
    WaveletFamily::Coiflet(2),
];

fn setup() -> (CpuClient, CpuDevice) {
    let device = CpuDevice::new();
    (CpuClient::new(device.clone()), device)
}

fn signal(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (i as f64 * 0.7).sin() + 0.1 * (i * i % 7) as f64)
        .collect()
}

fn line(v: &[f64], d: &CpuDevice) -> Result<Tensor<CpuRuntime>> {
    Tensor::from_slice(v, &[v.len()], d)
}

#[track_caller]
fn close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() < tol, "{what}: element {i} is {g}, not {w}");
    }
}

#[test]
fn the_inverse_gives_the_signal_back() -> Result<()> {
    let (c, d) = setup();
    for family in FAMILIES {
        let w = Wavelet::new(family);
        for mode in MODES {
            for n in [1, 2, 3, 7, 16, 33] {
                let x = signal(n);
                let what = format!("{family:?} {mode:?} {n}");
                let parts = c.dwt(&line(&x, &d)?, &w, mode)?;
                let len = (n + w.filter_length() - 1) / 2;
                assert_eq!(parts.approx.shape(), &[len], "{what}");
                let back = c.idwt(&parts, &w, mode)?.to_vec::<f64>();
                // An odd length comes back with one sample more.
                assert_eq!(back.len(), n + n % 2, "{what}");
                close(&back[..n], &x, 1e-9, &what);

                let deep = c.wavedec(&line(&x, &d)?, &w, mode, 3)?;
                let back = c.waverec(&deep, &w, mode)?.to_vec::<f64>();
                close(&back[..n], &x, 1e-9, &format!("{what} three levels"));
            }
        }
    }
    Ok(())
}

#[test]
fn the_inverse_gives_an_image_back() -> Result<()> {
    let (c, d) = setup();
    let (rows, cols) = (10, 14);
    let x = signal(rows * cols);
    let image = Tensor::from_slice(&x, &[rows, cols], &d)?;
    for family in FAMILIES {
        let w = Wavelet::new(family);
        for mode in MODES {
            let back = c.idwt2(&c.dwt2(&image, &w, mode)?, &w, mode)?;
            assert_eq!(back.shape(), &[rows, cols], "{family:?} {mode:?}");
            close(
                &back.to_vec::<f64>(),
                &x,
                1e-9,
                &format!("{family:?} {mode:?}"),
            );
        }
    }
    Ok(())
}

/// Values worked out by hand from the definition.
#[test]
fn coefficients_match_the_definition() -> Result<()> {
    let (c, d) = setup();
    let r = 0.5f64.sqrt();
    let haar = Wavelet::new(WaveletFamily::Haar);
    let parts = c.dwt(
        &line(&[1.0, 3.0, 4.0, 9.0], &d)?,
        &haar,
        ExtensionMode::Zero,
    )?;
    close(
        &parts.approx.to_vec::<f64>(),
        &[4.0 * r, 13.0 * r],
        1e-14,
        "haar approx",
    );
    close(
        &parts.detail.to_vec::<f64>(),
        &[-2.0 * r, -5.0 * r],
        1e-14,
        "haar detail",
    );

    // A constant has no detail and a straight line none under db2, whose
    // wavelet has two vanishing moments.
    for family in FAMILIES {
        let w = Wavelet::new(family);
        let flat = c.dwt(&line(&[2.0; 12], &d)?, &w, ExtensionMode::Constant)?;
        close(
            &flat.detail.to_vec::<f64>(),
            &vec![0.0; flat.detail.numel()],
            1e-9,
            &format!("{family:?} constant"),
        );
    }
    let ramp: Vec<f64> = (0..12).map(f64::from).collect();
    let w = Wavelet::new(WaveletFamily::Daubechies(2));
    let parts = c.dwt(&line(&ramp, &d)?, &w, ExtensionMode::Smooth)?;
    close(&parts.detail.to_vec::<f64>(), &[0.0; 7], 1e-9, "db2 ramp");
    // The low-pass filters, in PyWavelets' order.
    close(
        &w.dec_lo,
        &[
            -0.12940952255126037,
            0.2241438680420134,
            0.8365163037378079,
            0.48296291314453416,
        ],
        1e-9,
        "db2 dec_lo",
    );
    Ok(())
}

#[test]
fn an_order_without_coefficients_is_refused() -> Result<()> {
    let (c, d) = setup();
    for family in [
        WaveletFamily::Daubechies(0),
        WaveletFamily::Daubechies(9),
        WaveletFamily::Symlet(7),
        WaveletFamily::Coiflet(3),
    ] {
        let got = c.dwt(
            &line(&signal(16), &d)?,
            &Wavelet::new(family),
            ExtensionMode::Zero,
        );
        assert!(got.is_err(), "{family:?}");
    }
    Ok(())
}

#[test]
fn a_morlet_transform_has_a_phase_and_a_steady_magnitude() -> Result<()> {
    let (c, d) = setup();
    let omega = 0.5;
    let x: Vec<f64> = (0..400).map(|i| (omega * f64::from(i)).cos()).collect();
    let scale = 5.0 / omega;
    let got = c.cwt(
        &line(&x, &d)?,
        &line(&[scale], &d)?,
        &Wavelet::new(WaveletFamily::Morlet),
    )?;
    let magnitude = got.magnitude()?.to_vec::<f64>();
    let phase = got.phase()?.to_vec::<f64>();
    // A steady tone: the same magnitude everywhere away from the ends, and a
    // phase that turns with it.
    for i in 150..250 {
        assert!(
            (magnitude[i] / magnitude[200] - 1.0).abs() < 1e-3,
            "{i}: {}",
            magnitude[i]
        );
        let turn = (phase[i + 1] - phase[i]).rem_euclid(2.0 * std::f64::consts::PI);
        assert!((turn - omega).abs() < 1e-3, "{i}: {turn}");
    }
    Ok(())
}
