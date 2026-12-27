//! Discrete probability distributions.

mod binomial;
mod discrete_uniform;
mod geometric;
mod hypergeometric;
mod multinomial;
mod negative_binomial;
mod poisson;

pub use binomial::Binomial;
pub use discrete_uniform::DiscreteUniform;
pub use geometric::Geometric;
pub use hypergeometric::Hypergeometric;
pub use multinomial::Multinomial;
pub use negative_binomial::NegativeBinomial;
pub use poisson::Poisson;

/// The entropy of a distribution with one mode, summed outwards from it until
/// the terms no longer count. `last` is the largest value with any probability.
pub(crate) fn entropy_by_sum(mode: u64, last: u64, log_pmf: impl Fn(u64) -> f64) -> f64 {
    let term = |k: u64| {
        let log_p = log_pmf(k);
        if log_p == f64::NEG_INFINITY {
            0.0
        } else {
            -log_p * log_p.exp()
        }
    };
    let mut sum = 0.0;
    for k in (0..=mode).rev() {
        let t = term(k);
        sum += t;
        // A probability near 1 has a term near 0 without being in the tail.
        if t < 1e-18 && log_pmf(k) < -1.0 {
            break;
        }
    }
    for k in mode.saturating_add(1)..=last {
        let t = term(k);
        sum += t;
        if t < 1e-18 && log_pmf(k) < -1.0 {
            break;
        }
    }
    sum
}

/// Variances from which the normal approximation of the entropy is exact to
/// about 10 digits.
pub(crate) const NORMAL_ENTROPY_VARIANCE: f64 = 1e10;

/// Helper for computing log-binomial coefficients.
pub(crate) fn log_binom(n: u64, k: u64) -> f64 {
    use super::continuous::special::lgamma;

    if k > n {
        return f64::NEG_INFINITY;
    }
    if k == 0 || k == n {
        return 0.0;
    }

    let n_f = n as f64;
    let k_f = k as f64;

    lgamma(n_f + 1.0) - lgamma(k_f + 1.0) - lgamma(n_f - k_f + 1.0)
}

/// Compute binomial coefficient C(n, k).
#[allow(dead_code)]
pub(crate) fn binom(n: u64, k: u64) -> f64 {
    log_binom(n, k).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_log_binom() {
        // C(5, 2) = 10
        assert!((log_binom(5, 2).exp() - 10.0).abs() < 1e-10);

        // C(10, 5) = 252
        assert!((log_binom(10, 5).exp() - 252.0).abs() < 1e-6);

        // Edge cases
        assert!((log_binom(5, 0) - 0.0).abs() < 1e-10); // C(n,0) = 1
        assert!((log_binom(5, 5) - 0.0).abs() < 1e-10); // C(n,n) = 1
        assert!(log_binom(3, 5).is_infinite()); // k > n
    }
}
