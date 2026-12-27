//! Shapes, batches and overlap-add of the short-time Fourier transform.

use numr::dtype::Complex128;
use numr::prelude::*;
use numr::runtime::cpu::{CpuClient, CpuDevice};
use solvr::signal::StftAlgorithms;

type Outcome = std::result::Result<(), Box<dyn std::error::Error>>;

fn samples(count: usize) -> Vec<f64> {
    (0..count as u64)
        .map(|i| (i * i * 7 % 251) as f64 / 251.0 - 0.5)
        .collect()
}

/// Each frame against the sum that defines it, for hops below, at, above and not
/// dividing the frame.
#[test]
fn frames_are_the_transforms_of_the_windowed_signal() -> Outcome {
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    let (n_fft, x) = (16, samples(100));
    let window: Vec<f64> = (0..n_fft).map(|i| 1.0 + (i as f64).sin()).collect();
    let signal = Tensor::<CpuRuntime>::from_slice(&x, &[100], &device)?;
    let window_tensor = Tensor::<CpuRuntime>::from_slice(&window, &[n_fft], &device)?;
    for hop in [1, 4, 5, 16, 23, 84, 90] {
        let window_tensor = Some(&window_tensor);
        let frames = client.stft(&signal, n_fft, Some(hop), window_tensor, false, false)?;
        let count = (100 - n_fft) / hop + 1;
        assert_eq!(frames.shape(), [count, 9], "hop {hop}");
        let frames = frames.try_to_vec::<Complex128>()?;
        for (at, value) in frames.iter().enumerate() {
            let (frame, bin) = (at / 9, at % 9);
            let (mut re, mut im) = (0.0, 0.0);
            for (i, w) in window.iter().enumerate() {
                let angle = -std::f64::consts::TAU * (i * bin) as f64 / n_fft as f64;
                re += x[frame * hop + i] * w * angle.cos();
                im += x[frame * hop + i] * w * angle.sin();
            }
            let error = (value.re - re).hypot(value.im - im);
            assert!(
                error < 1e-12,
                "hop {hop}, frame {frame}, bin {bin}: {error}"
            );
        }
    }
    Ok(())
}

/// A batch keeps its dimensions, also when it holds one signal, and each signal
/// has the frames it has alone.
#[test]
fn batches_keep_their_shape() -> Outcome {
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    let x = samples(1200);
    for batch in [vec![], vec![1], vec![4], vec![2, 2], vec![1, 3]] {
        let rows: usize = batch.iter().product();
        let signal = &x[..rows * 300];
        let shape = |tail: &[usize]| [&batch[..], tail].concat();
        let tensor = Tensor::<CpuRuntime>::from_slice(signal, &shape(&[300]), &device)?;
        for hop in [16, 24] {
            let frames = client.stft(&tensor, 64, Some(hop), None, true, true)?;
            let per_signal = 300 / hop + 1;
            assert_eq!(frames.shape(), shape(&[per_signal, 33]));
            let all = frames.try_to_vec::<Complex128>()?;
            for (row, one) in signal.chunks(300).enumerate() {
                let one = Tensor::<CpuRuntime>::from_slice(one, &[300], &device)?;
                let one = client.stft(&one, 64, Some(hop), None, true, true)?;
                let one = one.try_to_vec::<Complex128>()?;
                for (a, b) in all[row * one.len()..].iter().zip(&one) {
                    assert!((a.re - b.re).hypot(a.im - b.im) < 1e-13);
                }
            }
            let back = client.istft(&frames, Some(hop), None, true, Some(280), true)?;
            assert_eq!(back.shape(), shape(&[280]));
            let back = back.try_to_vec::<f64>()?;
            for (want, got) in signal.chunks(300).zip(back.chunks(280)) {
                for (w, g) in want.iter().zip(got) {
                    assert!((w - g).abs() < 1e-12, "batch {batch:?}: {w} and {g}");
                }
            }
        }
    }
    Ok(())
}

/// The inverse has the length asked for, with zeros after the last frame.
#[test]
fn the_inverse_has_the_length_asked_for() -> Outcome {
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    let signal = Tensor::<CpuRuntime>::from_slice(&samples(300), &[300], &device)?;
    for center in [false, true] {
        let frames = client.stft(&signal, 64, Some(16), None, center, false)?;
        let count = frames.shape()[0];
        let end = 64 + (count - 1) * 16 - if center { 32 } else { 0 };
        for length in [1, 100, end, end + 1, 1000] {
            let back = client.istft(&frames, Some(16), None, center, Some(length), false)?;
            assert_eq!(back.shape(), [length], "centered: {center}");
            let back = back.try_to_vec::<f64>()?;
            assert!(back.iter().skip(end).all(|v| *v == 0.0));
        }
    }
    Ok(())
}
