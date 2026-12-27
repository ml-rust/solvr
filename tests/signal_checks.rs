//! Signal analysis checked against what the maths says it must return.

use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use solvr::signal::{
    DecimateFilterImpl, DecimateParams, FilterApplicationAlgorithms, FilterOutput, FilterType,
    IirDesignAlgorithms, PadType, PeakParams, SignalAnalysisAlgorithms, SpectralAnalysisAlgorithms,
};
use std::f64::consts::PI;

fn client() -> CpuClient {
    CpuClient::new(CpuDevice::new())
}

fn tensor(data: &[f64]) -> Tensor<CpuRuntime> {
    Tensor::from_slice(data, &[data.len()], &CpuDevice::new()).unwrap()
}

/// `n` samples of a sine of `f` cycles per sample.
fn sine(f: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| (2.0 * PI * f * i as f64).sin()).collect()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, v| m.max(v.abs()))
}

#[test]
fn decimation_keeps_the_band_and_stops_aliases() {
    let c = client();
    for ftype in [DecimateFilterImpl::Iir, DecimateFilterImpl::Fir] {
        for q in [2, 4, 5] {
            let run = |x: &[f64]| -> Vec<f64> {
                let params = DecimateParams {
                    ftype,
                    ..Default::default()
                };
                c.decimate(&tensor(x), q, params).unwrap().to_vec()
            };
            let half = 0.5 / q as f64;
            // Half way up the new band: kept, in phase.
            let x = sine(0.5 * half, 2000);
            let y = run(&x);
            assert_eq!(y.len(), 2000usize.div_ceil(q));
            for i in y.len() / 4..3 * y.len() / 4 {
                assert!((y[i] - x[i * q]).abs() < 0.02, "{ftype:?} q {q} at {i}");
            }
            // Above it: gone.
            let y = run(&sine(1.4 * half, 2000));
            let middle = largest(&y[y.len() / 4..3 * y.len() / 4]);
            assert!(middle < 0.01, "{ftype:?} q {q} leaves {middle}");
        }
    }
}

#[test]
fn resampling_a_periodic_signal_is_exact() {
    let c = client();
    for n in [20usize, 60, 64, 100, 45] {
        for (num, den) in [(2, 1), (3, 2), (1, 2), (3, 5), (5, 4)] {
            if n * num % den != 0 {
                continue;
            }
            // Three whole cycles, which every length here can hold.
            let wave =
                |i: usize, len: usize| 0.5 + (2.0 * PI * 3.0 * i as f64 / len as f64 + 0.4).cos();
            let x: Vec<f64> = (0..n).map(|i| wave(i, n)).collect();
            let out = n * num / den;
            let y: Vec<f64> = c.resample(&tensor(&x), num, den).unwrap().to_vec();
            assert_eq!(y.len(), out);
            for (i, v) in y.iter().enumerate() {
                let want = wave(i, out);
                assert!(
                    (v - want).abs() < 1e-9,
                    "{n} x {num}/{den} at {i}: {v} {want}"
                );
            }
        }
    }
}

#[test]
fn resampling_keeps_the_sample_spacing_when_lengths_do_not_divide() {
    let c = client();
    let f = 0.02;
    let x = sine(f, 1000);
    // 1000 * 147 / 160 is not whole.
    let y: Vec<f64> = c.resample(&tensor(&x), 147, 160).unwrap().to_vec();
    assert_eq!(y.len(), 919);
    for (i, got) in y.iter().enumerate().take(800).skip(100) {
        let want = (2.0 * PI * f * i as f64 * 160.0 / 147.0).sin();
        assert!((got - want).abs() < 0.01, "at {i}: {got} {want}");
    }
}

#[test]
fn zero_phase_filters_leave_a_constant_and_a_ramp_alone() {
    let c = client();
    let device = CpuDevice::new();
    let design = |out| {
        c.butter(3, &[0.05], FilterType::Lowpass, out, &device)
            .unwrap()
    };
    let (ba, sos) = (design(FilterOutput::Ba), design(FilterOutput::Sos));
    let (ba, sos) = (ba.as_ba().unwrap(), sos.as_sos().unwrap());
    let ramp: Vec<f64> = (0..200).map(|i| 3.0 + 0.1 * i as f64).collect();
    for (x, pad) in [
        (vec![5.0; 200], Some(PadType::None)),
        (vec![5.0; 200], None),
        (ramp, None),
    ] {
        let x_t = tensor(&x);
        // Long enough for the slowest pole to settle.
        let padlen = pad.is_none().then_some(150);
        let a: Vec<f64> = c
            .filtfilt(&ba.b, &ba.a, &x_t, pad, padlen)
            .unwrap()
            .to_vec();
        let b: Vec<f64> = c.sosfiltfilt(sos, &x_t, pad, padlen).unwrap().to_vec();
        for i in 0..200 {
            assert!((a[i] - x[i]).abs() < 1e-3, "ba at {i}: {} {}", a[i], x[i]);
            assert!((b[i] - x[i]).abs() < 1e-3, "sos at {i}: {} {}", b[i], x[i]);
        }
    }
}

#[test]
fn a_flat_topped_peak_is_found_at_its_middle() {
    let x = [0.0, 1.0, 3.0, 3.0, 3.0, 1.0, 0.0, 2.0, 0.0, 4.0, 4.0];
    let found = client().find_peaks(&tensor(&x), PeakParams::new()).unwrap();
    // The last plateau runs off the end, so it is no peak.
    assert_eq!(found.indices, vec![3, 7]);
}

#[test]
fn peaks_are_filtered_by_width() {
    // Triangles of half-height width 1 and 5.
    let x = [
        0.0, 1.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0,
    ];
    let wide = PeakParams {
        width: Some(4.9),
        ..Default::default()
    };
    assert_eq!(
        client().find_peaks(&tensor(&x), wide).unwrap().indices,
        vec![8]
    );
    let too_wide = PeakParams {
        width: Some(5.1),
        ..Default::default()
    };
    let none = client().find_peaks(&tensor(&x), too_wide).unwrap();
    assert!(none.indices.is_empty());
}

#[test]
fn lomb_scargle_is_finite_at_zero_and_at_half_the_sample_rate() {
    let n = 64;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    // Alternating samples: all the power at half the sample rate.
    let x: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let p: Vec<f64> = client()
        .lombscargle(&tensor(&t), &tensor(&x), &tensor(&[0.0, 0.25, 0.5]), false)
        .unwrap()
        .to_vec();
    assert!(p[0].abs() < 1e-9 && p[1].abs() < 1e-9, "{p:?}");
    // (sum x cos)^2 / sum cos^2 / 2 = n / 2
    assert!((p[2] - n as f64 / 2.0).abs() < 1e-6, "{p:?}");
}

#[test]
fn hilbert_matches_analytic_signal_for_short_lengths() {
    let c = client();
    let device = CpuDevice::new();
    let cases: &[(&[f64], &[f64])] = &[
        (&[5.0], &[0.0]),
        (&[1.0, 2.0], &[0.0, 0.0]),
        (
            &[1.0, 0.0, 0.0],
            &[0.0, 3.0_f64.sqrt() / 3.0, -3.0_f64.sqrt() / 3.0],
        ),
        (&[1.0, 0.0, 0.0, 0.0], &[0.0, 0.5, 0.0, -0.5]),
    ];

    for &(input, expected_im) in cases {
        let n = input.len();
        let x64 = Tensor::<CpuRuntime>::from_slice(input, &[n], &device).unwrap();
        let h64 = c.hilbert(&x64).unwrap();
        let re64: Vec<f64> = h64.real.to_vec();
        let im64: Vec<f64> = h64.imag.to_vec();
        for i in 0..n {
            assert!(
                (re64[i] - input[i]).abs() < 1e-12,
                "f64 n={n} re[{i}]: got {}, want {}",
                re64[i],
                input[i]
            );
            assert!(
                (im64[i] - expected_im[i]).abs() < 1e-12,
                "f64 n={n} im[{i}]: got {}, want {}",
                im64[i],
                expected_im[i]
            );
        }

        let input_f32: Vec<f32> = input.iter().map(|&v| v as f32).collect();
        let x32 = Tensor::<CpuRuntime>::from_slice(&input_f32, &[n], &device).unwrap();
        let h32 = c.hilbert(&x32).unwrap();
        let re32: Vec<f32> = h32.real.to_vec();
        let im32: Vec<f32> = h32.imag.to_vec();
        for i in 0..n {
            assert!(
                (re32[i] - input_f32[i]).abs() < 1e-5,
                "f32 n={n} re[{i}]: got {}, want {}",
                re32[i],
                input_f32[i]
            );
            assert!(
                (im32[i] - expected_im[i] as f32).abs() < 1e-5,
                "f32 n={n} im[{i}]: got {}, want {}",
                im32[i],
                expected_im[i]
            );
        }
    }
}
