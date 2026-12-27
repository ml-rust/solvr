//! Window function generation algorithms.
//!
//! Pure Rust implementations of window functions as f64 vectors.

use std::f64::consts::PI;

/// Generate Hann window values as f64.
pub fn generate_hann_f64(size: usize) -> Vec<f64> {
    if size == 0 {
        return vec![];
    }
    if size == 1 {
        return vec![1.0];
    }
    let n = size as f64;
    (0..size)
        .map(|i| {
            let x = 2.0 * PI * (i as f64) / n;
            0.5 - 0.5 * x.cos()
        })
        .collect()
}

/// Generate Hamming window values as f64.
pub fn generate_hamming_f64(size: usize) -> Vec<f64> {
    if size == 0 {
        return vec![];
    }
    if size == 1 {
        return vec![1.0];
    }
    let n = size as f64;
    (0..size)
        .map(|i| {
            let x = 2.0 * PI * (i as f64) / n;
            0.54 - 0.46 * x.cos()
        })
        .collect()
}

/// Generate Blackman window values as f64.
pub fn generate_blackman_f64(size: usize) -> Vec<f64> {
    if size == 0 {
        return vec![];
    }
    if size == 1 {
        return vec![1.0];
    }
    let n = size as f64;
    (0..size)
        .map(|i| {
            let x = 2.0 * PI * (i as f64) / n;
            0.42 - 0.5 * x.cos() + 0.08 * (2.0 * x).cos()
        })
        .collect()
}

/// Generate Kaiser window values as f64.
pub fn generate_kaiser_f64(size: usize, beta: f64) -> Vec<f64> {
    if size == 0 {
        return vec![];
    }
    if size == 1 {
        return vec![1.0];
    }

    let n = size as f64;
    let half_n = (n - 1.0) / 2.0;
    let i0_beta = bessel_i0(beta);

    (0..size)
        .map(|i| {
            let x = (i as f64 - half_n) / half_n;
            let arg = beta * (1.0 - x * x).sqrt();
            bessel_i0(arg) / i0_beta
        })
        .collect()
}

/// Modified Bessel function of the first kind, order 0.
///
/// Sums its power series. Every term is positive, so nothing cancels and the
/// result is accurate to rounding. Above about 713 it overflows to infinity.
pub fn bessel_i0(x: f64) -> f64 {
    let square = 0.25 * x * x;
    let (mut term, mut sum) = (1.0, 1.0);
    let mut k = 1.0;
    while term > 1e-17 * sum && sum < f64::INFINITY {
        term *= square / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hann_window() {
        let window = generate_hann_f64(8);
        assert_eq!(window.len(), 8);
        assert!(window[0].abs() < 1e-10);
        assert!((window[1] - window[7]).abs() < 1e-10);
    }

    #[test]
    fn test_hamming_window() {
        let window = generate_hamming_f64(8);
        assert_eq!(window.len(), 8);
        assert!(window[0] > 0.05);
    }

    #[test]
    fn test_blackman_window() {
        let window = generate_blackman_f64(8);
        assert_eq!(window.len(), 8);
        assert!(window[0].abs() < 1e-10);
    }

    #[test]
    fn test_kaiser_window() {
        let window = generate_kaiser_f64(8, 5.0);
        assert_eq!(window.len(), 8);
        for &w in &window {
            assert!((0.0..=1.0).contains(&w));
        }
    }

    #[test]
    fn test_window_size_edge_cases() {
        assert!(generate_hann_f64(0).is_empty());
        assert_eq!(generate_hann_f64(1), vec![1.0]);
    }
}
