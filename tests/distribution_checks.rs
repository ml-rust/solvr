//! Each distribution's closed forms compared with integrals and sums of its own
//! density.

use solvr::stats::*;

#[track_caller]
fn near(got: f64, want: f64, tol: f64, what: &str) {
    if got == want {
        return;
    }
    assert!(
        (got - want).abs() <= tol * (1.0 + want.abs()),
        "{what}: {got}, expected {want}"
    );
}

/// The integral of `f` between two quantiles, by Simpson's rule on pieces that
/// follow the quantiles in between.
fn integrate(d: &impl ContinuousDistribution, tail: f64, f: impl Fn(f64) -> f64) -> f64 {
    let mut cuts: Vec<f64> = vec![];
    let mut p = tail;
    while p < 0.05 {
        cuts.push(p);
        p *= 3.0;
    }
    cuts.extend((1..20).map(|i| f64::from(i) * 0.05));
    let mirrored: Vec<f64> = cuts.iter().rev().map(|&p| 1.0 - p).collect();
    cuts.retain(|&p| p < 0.5);
    cuts.extend(mirrored.into_iter().filter(|&p| p >= 0.5));
    let x: Vec<f64> = cuts.iter().map(|&p| d.ppf(p).unwrap()).collect();
    let mut total = 0.0;
    for w in x.windows(2) {
        let n = 64;
        let h = (w[1] - w[0]) / f64::from(n);
        for i in 0..=n {
            let weight = match i {
                0 => 1.0,
                i if i == n => 1.0,
                i if i % 2 == 1 => 4.0,
                _ => 2.0,
            };
            total += weight * f(w[0] + h * f64::from(i)) * h / 3.0;
        }
    }
    total
}

fn check(name: &str, d: &impl ContinuousDistribution, moments: usize) {
    for i in 1..40 {
        let p = f64::from(i) / 40.0;
        let x = d.ppf(p).unwrap();
        near(
            d.cdf(x),
            p,
            1e-7,
            &format!("{name}: cdf of the {p} quantile"),
        );
        near(d.sf(x), 1.0 - p, 1e-7, &format!("{name}: sf at {x}"));
        near(
            d.isf(p).unwrap(),
            d.ppf(1.0 - p).unwrap(),
            1e-6,
            &format!("{name}: isf({p})"),
        );
        near(
            d.log_pdf(x),
            d.pdf(x).ln(),
            1e-7,
            &format!("{name}: log pdf at {x}"),
        );
        near(
            d.log_cdf(x),
            p.ln(),
            1e-6,
            &format!("{name}: log cdf at {x}"),
        );
        let h = 1e-5 * (d.ppf(0.9).unwrap() - d.ppf(0.1).unwrap());
        let slope = (d.cdf(x + h) - d.cdf(x - h)) / (2.0 * h);
        near(
            slope,
            d.pdf(x),
            1e-3,
            &format!("{name}: slope of the cdf at {x}"),
        );
        assert!(
            d.pdf(x) <= d.pdf(d.mode()) * (1.0 + 1e-9),
            "{name}: mode {}",
            d.mode()
        );
    }
    near(
        d.median(),
        d.ppf(0.5).unwrap(),
        1e-6,
        &format!("{name}: median"),
    );
    let mean = d.mean();
    let entropy = integrate(d, 1e-9, |x| {
        let p = d.pdf(x);
        if p > 0.0 { -p * p.ln() } else { 0.0 }
    });
    near(d.entropy(), entropy, 1e-3, &format!("{name}: entropy"));
    let moment = |k: i32, about: f64| integrate(d, 1e-12, |x| (x - about).powi(k) * d.pdf(x));
    if moments >= 1 {
        near(mean, moment(1, 0.0), 2e-3, &format!("{name}: mean"));
    }
    if moments >= 2 {
        near(d.var(), moment(2, mean), 5e-3, &format!("{name}: variance"));
        near(d.std(), d.var().sqrt(), 1e-9, &format!("{name}: deviation"));
    }
    if moments >= 3 {
        near(
            d.skewness(),
            moment(3, mean) / d.var().powf(1.5),
            1e-2,
            &format!("{name}: skewness"),
        );
    }
    if moments >= 4 {
        let excess = moment(4, mean) / d.var().powi(2) - 3.0;
        near(d.kurtosis(), excess, 2e-2, &format!("{name}: kurtosis"));
    }
}

macro_rules! continuous {
    ($($test:ident: $moments:expr, [$($d:expr),+];)+) => {$(
        #[test]
        fn $test() {
            $(check(stringify!($d), &$d.unwrap(), $moments);)+
        }
    )+};
}

continuous! {
    normal: 4, [Normal::new(0.0, 1.0), Normal::new(-3.0, 0.2)];
    lognormal: 4, [LogNormal::new(0.0, 0.3), LogNormal::new(1.0, 0.2)];
    student_t: 4, [StudentT::new(12.0), StudentT::new(30.5)];
    student_t_heavy: 0, [StudentT::new(1.0), StudentT::new(2.5)];
    gumbel: 4, [Gumbel::new(1.0, 2.0)];
    gumbel_min: 4, [GumbelMin::new(1.0, 2.0)];
    uniform: 4, [Uniform::new(-1.0, 3.0)];
    f_distribution: 2, [FDistribution::new(5.0, 40.0), FDistribution::new(3.5, 30.0)];
    inverse_gamma: 2, [InverseGamma::new(9.0, 2.0)];
    truncated_normal: 4, [TruncatedNormal::new(0.0, 1.0, -1.0, 2.0), TruncatedNormal::new(0.0, 1.0, 1.0, 3.0)];
    pareto: 2, [Pareto::new(8.0, 2.0)];
    laplace: 4, [Laplace::new(1.0, 0.5)];
    cauchy: 0, [Cauchy::new(1.0, 0.5)];
    chi_squared: 4, [ChiSquared::new(3), ChiSquared::new_f64(7.5)];
    beta: 4, [Beta::new(2.0, 3.0), Beta::new(5.0, 1.5)];
    gamma: 4, [Gamma::new(2.0, 3.0), Gamma::new(20.0, 0.5)];
    weibull: 4, [Weibull::new(1.5, 2.0), Weibull::new(4.0, 1.0)];
    exponential: 4, [Exponential::new(2.5)];
}

fn check_discrete(name: &str, d: &impl DiscreteDistribution) {
    let mut cdf = 0.0;
    let (mut mean, mut entropy) = (0.0, 0.0);
    let last = 600u64;
    for k in 0..last {
        let p = d.pmf(k);
        cdf += p;
        near(d.cdf(k), cdf, 1e-8, &format!("{name}: cdf({k})"));
        near(d.sf(k), 1.0 - cdf, 1e-8, &format!("{name}: sf({k})"));
        mean += k as f64 * p;
        if p > 0.0 {
            entropy -= p * p.ln();
            near(
                d.log_pmf(k),
                if p > 1e-300 { p.ln() } else { d.log_pmf(k) },
                1e-7,
                &format!("{name}: log pmf({k})"),
            );
            if p > 1e-6 && cdf < 1.0 - 1e-6 {
                assert_eq!(d.ppf(cdf - p / 2.0).unwrap(), k, "{name}: ppf inside {k}");
            }
        }
    }
    near(cdf, 1.0, 1e-8, &format!("{name}: total"));
    let about = |n: i32| -> f64 {
        (0..last)
            .map(|k| (k as f64 - mean).powi(n) * d.pmf(k))
            .sum()
    };
    near(d.mean(), mean, 1e-7, &format!("{name}: mean"));
    near(d.var(), about(2), 1e-6, &format!("{name}: variance"));
    near(
        d.skewness(),
        about(3) / about(2).powf(1.5),
        1e-5,
        &format!("{name}: skewness"),
    );
    near(
        d.kurtosis(),
        about(4) / about(2).powi(2) - 3.0,
        1e-5,
        &format!("{name}: kurtosis"),
    );
    near(d.entropy(), entropy, 1e-5, &format!("{name}: entropy"));
    let top = (0..last).map(|k| d.pmf(k)).fold(0.0, f64::max);
    near(d.pmf(d.mode() as u64), top, 1e-9, &format!("{name}: mode"));
    // Any number from one middle value to the other is a median.
    let middle = d.ppf(0.5).unwrap() as f64;
    let median = d.median();
    assert!(
        median == middle || (d.cdf(middle as u64) - 0.5).abs() < 1e-9 && median < middle + 1.0,
        "{name}: median {median}, ppf {middle}"
    );
}

macro_rules! discrete {
    ($($test:ident: [$($d:expr),+];)+) => {$(
        #[test]
        fn $test() {
            $(check_discrete(stringify!($d), &$d.unwrap());)+
        }
    )+};
}

discrete! {
    binomial: [Binomial::new(10, 0.3), Binomial::new(41, 0.5)];
    poisson: [Poisson::new(3.2), Poisson::new(40.0)];
    geometric: [Geometric::new(0.3)];
    negative_binomial: [NegativeBinomial::new(4, 0.4)];
    hypergeometric: [Hypergeometric::new(50, 12, 10)];
    discrete_uniform: [DiscreteUniform::new(2, 9)];
}
