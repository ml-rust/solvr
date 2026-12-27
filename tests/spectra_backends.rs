//! The spectral functions on CUDA and WebGPU against the CPU, in 32 bits.
#![cfg(any(feature = "cuda", feature = "wgpu"))]

use numr::prelude::*;
use numr::runtime::cpu::{CpuClient, CpuDevice};
use solvr::signal::*;

type Outcome<T> = std::result::Result<T, Box<dyn std::error::Error>>;

trait Spectra<R: Runtime<DType = DType>>:
    SpectralAnalysisAlgorithms<R>
    + SignalAnalysisAlgorithms<R>
    + SpectrogramAlgorithms<R>
    + StftAlgorithms<R>
    + ConvolutionAlgorithms<R>
{
}

impl<R, C> Spectra<R> for C
where
    R: Runtime<DType = DType>,
    C: SpectralAnalysisAlgorithms<R>
        + SignalAnalysisAlgorithms<R>
        + SpectrogramAlgorithms<R>
        + StftAlgorithms<R>
        + ConvolutionAlgorithms<R>,
{
}

const SAMPLES: u64 = 600;

/// Two signals that share a part, without quiet bins.
fn signals<R: Runtime<DType = DType>>(device: &R::Device) -> Outcome<[Tensor<R>; 2]> {
    let noise = |i: u64, k: u64| (i * i * k % 251) as f32 / 251.0 - 0.5;
    let x: Vec<f32> = (0..SAMPLES).map(|i| noise(i, 7)).collect();
    let y: Vec<f32> = (0..SAMPLES).map(|i| noise(i, 7) + noise(i, 31)).collect();
    let shape = [x.len()];
    Ok([
        Tensor::from_slice(&x, &shape, device)?,
        Tensor::from_slice(&y, &shape, device)?,
    ])
}

fn observations<R, C>(client: &C, device: &R::Device) -> Outcome<Vec<(&'static str, Vec<f32>)>>
where
    R: Runtime<DType = DType>,
    C: Spectra<R>,
{
    let [x, y] = signals::<R>(device)?;
    let two_sided = || WelchParams {
        nperseg: Some(100),
        window: SpectralWindow::Kaiser(5.0),
        detrend: Detrend::Linear,
        scaling: PsdScaling::Spectrum,
        onesided: false,
        ..WelchParams::new(device.clone())
    };
    let default = || WelchParams::new(device.clone());
    let welch = client.welch(&x, default())?;
    let cross = client.csd(&x, &y, two_sided())?;
    let frames = client.stft(&x, 64, None, None, true, false)?;
    let batch = client.stft(&x.reshape(&[2, 300])?, 64, Some(24), None, true, true)?;
    let kernel = y.narrow(0, 0, 9)?.contiguous()?;
    let analytic = client.hilbert(&x)?;
    let results = [
        ("welch frequencies", welch.freqs),
        ("welch", welch.psd),
        ("welch, two-sided", client.welch(&x, two_sided())?.psd),
        (
            "periodogram",
            client
                .periodogram(&x, PeriodogramParams::new(device.clone()))?
                .psd,
        ),
        ("cross spectrum, real", cross.pxy_real),
        ("cross spectrum, imaginary", cross.pxy_imag),
        ("coherence", client.coherence(&x, &y, default())?.cxy),
        ("analytic signal, real", analytic.real),
        ("analytic signal, imaginary", analytic.imag),
        ("longer", client.resample(&x, 3, 2)?),
        ("shorter", client.resample(&x, 2, 3)?),
        ("spectrogram", client.spectrogram(&x, 64, None, None, 2.0)?),
        ("magnitudes", client.spectrogram(&x, 64, None, None, 1.0)?),
        (
            "inverse",
            client.istft(&frames, None, None, true, None, false)?,
        ),
        (
            "inverse of a batch",
            client.istft(&batch, Some(24), None, true, Some(320), true)?,
        ),
        ("convolution", client.convolve(&x, &kernel, ConvMode::Same)?),
        (
            "correlation",
            client.correlate(&x, &kernel, ConvMode::Full)?,
        ),
    ];
    let read = |(name, t): (_, Tensor<R>)| Ok((name, t.contiguous()?.try_to_vec::<f32>()?));
    results.into_iter().map(read).collect()
}

fn check<R, C>(client: &C, device: &R::Device) -> Outcome<()>
where
    R: Runtime<DType = DType>,
    C: Spectra<R>,
{
    let cpu_device = CpuDevice::new();
    let cpu = CpuClient::new(cpu_device.clone());
    let expected = observations::<CpuRuntime, _>(&cpu, &cpu_device)?;
    let actual = observations(client, device)?;
    for ((name, want), (_, got)) in expected.iter().zip(&actual) {
        assert_eq!(want.len(), got.len(), "{name}");
        let peak = want.iter().fold(0.0_f32, |peak, v| peak.max(v.abs()));
        let error = want.iter().zip(got).map(|(w, g)| (w - g).abs());
        let error = error.fold(
            0.0_f32,
            |worst, e| if e > worst || e.is_nan() { e } else { worst },
        );
        assert!(error <= 1e-4 * peak, "{name}: off by {error} of {peak}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_matches_the_cpu() -> Outcome<()> {
    let device = CudaDevice::new(0);
    check::<CudaRuntime, _>(&CudaClient::new(device.clone())?, &device)
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_matches_the_cpu() -> Outcome<()> {
    let device = WgpuDevice::new(0);
    check::<WgpuRuntime, _>(&WgpuClient::new(device.clone())?, &device)
}
