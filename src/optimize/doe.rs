//! Design of Experiments (DOE) sampling algorithms.
//!
//! Provides deterministic Latin Hypercube Sampling (LHS) with optional
//! Morris-Mitchell maximin distance optimization.

use crate::common::host_vec;
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

use crate::optimize::error::{OptimizeError, OptimizeResult};

/// SplitMix64 state used to seed [`Xoshiro256PlusPlus`].
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Deterministic Xoshiro256++ pseudo-random number generator.
#[derive(Debug, Clone)]
pub(crate) struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    pub(crate) fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Uniform `f64` in `[0.0, 1.0)`.
    pub(crate) fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Unbiased uniform `usize` in `0..upper` (requires `upper > 0`).
    pub(crate) fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        let upper_u64 = upper as u64;
        let threshold = upper_u64.wrapping_neg() % upper_u64;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % upper_u64) as usize;
            }
        }
    }

    /// Fisher-Yates in-place shuffle.
    pub(crate) fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Configuration options for Latin Hypercube Sampling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatinHypercubeOptions {
    /// Number of sample points to generate (must be `>= 1`).
    pub n_samples: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// When `true`, place each sample at its stratum midpoint `(k + 0.5) / n_samples`.
    pub centered: bool,
    /// Number of Morris-Mitchell pairwise column-swap iterations to maximize minimum
    /// pairwise Euclidean distance in normalized `[0, 1]^d` space.
    pub maximin_iters: usize,
}

impl Default for LatinHypercubeOptions {
    fn default() -> Self {
        Self {
            n_samples: 10,
            seed: 42,
            centered: false,
            maximin_iters: 50,
        }
    }
}

/// Validate box bounds shared by DOE and multi-objective routines.
pub(crate) fn validate_box_bounds(
    lower: &[f64],
    upper: &[f64],
    context: &str,
) -> OptimizeResult<()> {
    if lower.is_empty() {
        return Err(OptimizeError::InvalidParameter {
            parameter: "lower".to_string(),
            message: format!("{context}: bounds must be non-empty"),
        });
    }
    if lower.len() != upper.len() {
        return Err(OptimizeError::InvalidParameter {
            parameter: "upper".to_string(),
            message: format!(
                "{context}: upper length {} does not match lower length {}",
                upper.len(),
                lower.len()
            ),
        });
    }
    for (i, (&l, &u)) in lower.iter().zip(upper.iter()).enumerate() {
        if !l.is_finite() || !u.is_finite() {
            return Err(OptimizeError::InvalidParameter {
                parameter: format!("bounds[{i}]"),
                message: format!("{context}: bounds must be finite"),
            });
        }
        if l > u {
            return Err(OptimizeError::InvalidInterval {
                a: l,
                b: u,
                context: format!("{context} dimension {i}"),
            });
        }
    }
    Ok(())
}

/// Flat row-major `[n, dim]` workspace for normalized LHS points during maximin optimization.
struct LhsGrid {
    data: Vec<f64>,
    n: usize,
    dim: usize,
}

impl LhsGrid {
    /// Compute pairwise squared Euclidean distances for `n` points in `[0, 1]^d`.
    fn compute_dist_sq_matrix(&self) -> Vec<f64> {
        let n = self.n;
        let dim = self.dim;
        let mut dist_sq = vec![0.0; n * n];
        for i in 0..n {
            let pi = &self.data[i * dim..(i + 1) * dim];
            for j in (i + 1)..n {
                let pj = &self.data[j * dim..(j + 1) * dim];
                let d2: f64 = pi
                    .iter()
                    .zip(pj.iter())
                    .map(|(a, b)| {
                        let diff = a - b;
                        diff * diff
                    })
                    .sum();
                dist_sq[i * n + j] = d2;
                dist_sq[j * n + i] = d2;
            }
        }
        dist_sq
    }

    /// Compute the minimum pairwise squared distance after swapping `points[a][col]` and `points[b][col]`.
    fn eval_swap_min_dist_sq(
        &self,
        dist_sq: &[f64],
        a: usize,
        b: usize,
        col: usize,
        threshold: f64,
    ) -> f64 {
        let n = self.n;
        let dim = self.dim;
        let xa = self.data[a * dim + col];
        let xb = self.data[b * dim + col];

        // Check pairs touching a or b first (O(n)); abort early if below threshold.
        let mut min_touching = dist_sq[a * n + b];
        if min_touching <= threshold {
            return min_touching;
        }

        for k in 0..n {
            if k == a || k == b {
                continue;
            }
            let xk = self.data[k * dim + col];
            let old_ak = xa - xk;
            let old_bk = xb - xk;
            let d_ak = (dist_sq[a * n + k] - old_ak * old_ak + old_bk * old_bk).max(0.0);
            if d_ak < min_touching {
                min_touching = d_ak;
                if min_touching <= threshold {
                    return min_touching;
                }
            }
            let d_bk = (dist_sq[b * n + k] - old_bk * old_bk + old_ak * old_ak).max(0.0);
            if d_bk < min_touching {
                min_touching = d_bk;
                if min_touching <= threshold {
                    return min_touching;
                }
            }
        }

        // Check unaffected pairs only when touching pairs beat the threshold.
        let mut global_min = min_touching;
        for i in 0..n {
            if i == a || i == b {
                continue;
            }
            let row = i * n;
            for j in (i + 1)..n {
                if j == a || j == b {
                    continue;
                }
                let d2 = dist_sq[row + j];
                if d2 < global_min {
                    global_min = d2;
                    if global_min <= threshold {
                        return global_min;
                    }
                }
            }
        }

        global_min
    }

    /// Apply the accepted column swap `(a, b, col)` and update `dist_sq` in O(n).
    fn apply_swap(&mut self, dist_sq: &mut [f64], a: usize, b: usize, col: usize) {
        let n = self.n;
        let dim = self.dim;
        let xa = self.data[a * dim + col];
        let xb = self.data[b * dim + col];

        for k in 0..n {
            if k == a || k == b {
                continue;
            }
            let xk = self.data[k * dim + col];
            let old_ak = xa - xk;
            let old_bk = xb - xk;
            let d_ak = (dist_sq[a * n + k] - old_ak * old_ak + old_bk * old_bk).max(0.0);
            let d_bk = (dist_sq[b * n + k] - old_bk * old_bk + old_ak * old_ak).max(0.0);
            dist_sq[a * n + k] = d_ak;
            dist_sq[k * n + a] = d_ak;
            dist_sq[b * n + k] = d_bk;
            dist_sq[k * n + b] = d_bk;
        }

        self.data[a * dim + col] = xb;
        self.data[b * dim + col] = xa;
    }
}

/// Find the closest distinct pair `(p, q)` and its squared distance.
fn find_min_pair(dist_sq: &[f64], n: usize) -> (usize, usize, f64) {
    let mut min_d2 = f64::INFINITY;
    let mut best_p = 0;
    let mut best_q = 1;
    for i in 0..n {
        let row = i * n;
        for j in (i + 1)..n {
            let d2 = dist_sq[row + j];
            if d2 < min_d2 {
                min_d2 = d2;
                best_p = i;
                best_q = j;
            }
        }
    }
    (best_p, best_q, min_d2)
}

/// Generate a row-major flat Latin Hypercube design in `[lower, upper]`.
fn latin_hypercube_flat(
    lower: &[f64],
    upper: &[f64],
    options: &LatinHypercubeOptions,
) -> OptimizeResult<Vec<f64>> {
    if options.n_samples == 0 {
        return Err(OptimizeError::InvalidParameter {
            parameter: "n_samples".to_string(),
            message: "latin_hypercube: n_samples must be at least 1".to_string(),
        });
    }
    validate_box_bounds(lower, upper, "latin_hypercube")?;

    let n = options.n_samples;
    let dim = lower.len();
    let mut rng = Xoshiro256PlusPlus::from_seed(options.seed);

    let mut grid = LhsGrid {
        data: vec![0.0; n * dim],
        n,
        dim,
    };
    let mut perm: Vec<usize> = (0..n).collect();
    let inv_n = 1.0 / (n as f64);

    for j in 0..dim {
        rng.shuffle(&mut perm);
        for (i, &p) in perm.iter().enumerate() {
            let offset = if options.centered {
                0.5
            } else {
                rng.next_f64()
            };
            grid.data[i * dim + j] = (p as f64 + offset) * inv_n;
        }
    }

    // Morris-Mitchell maximin column-swap optimization in normalized [0, 1]^d space.
    if options.maximin_iters > 0 && n >= 3 && dim >= 2 {
        let mut dist_sq = grid.compute_dist_sq_matrix();
        let row_trials = (n - 2).min(16);
        let col_trials = dim.min(16);

        for _ in 0..options.maximin_iters {
            let (p, q, current_min) = find_min_pair(&dist_sq, n);
            let a = if (rng.next_u64() & 1) == 0 { p } else { q };

            let mut best_swap: Option<(usize, usize)> = None;
            let mut best_min = current_min;

            for _ in 0..row_trials {
                let mut b = rng.gen_range(n);
                if b == p || b == q {
                    b = (b + 1) % n;
                    if b == p || b == q {
                        b = (b + 1) % n;
                    }
                }
                if b == p || b == q {
                    continue;
                }

                for col_idx in 0..col_trials {
                    let col = if col_trials == dim {
                        col_idx
                    } else {
                        rng.gen_range(dim)
                    };
                    let cand_min = grid.eval_swap_min_dist_sq(&dist_sq, a, b, col, best_min);
                    if cand_min > best_min {
                        best_min = cand_min;
                        best_swap = Some((b, col));
                    }
                }
            }

            if let Some((b, col)) = best_swap {
                grid.apply_swap(&mut dist_sq, a, b, col);
            }
        }
    }

    // Scale from [0, 1]^d to [lower, upper] in place.
    for row in grid.data.chunks_exact_mut(dim) {
        for (val, (&lo, &hi)) in row.iter_mut().zip(lower.iter().zip(upper.iter())) {
            *val = (lo + *val * (hi - lo)).clamp(lo, hi);
        }
    }

    Ok(grid.data)
}

/// Generate a Latin Hypercube design in `[lower, upper]`.
///
/// Each dimension is partitioned into `options.n_samples` equal-width strata with
/// exactly one sample per stratum. When `options.maximin_iters > 0`, Morris-Mitchell
/// pairwise column swaps maximize the minimum pairwise Euclidean distance in
/// normalized `[0, 1]^d` space while preserving exact stratification.
pub fn latin_hypercube(
    lower: &[f64],
    upper: &[f64],
    options: &LatinHypercubeOptions,
) -> OptimizeResult<Vec<Vec<f64>>> {
    let flat = latin_hypercube_flat(lower, upper, options)?;
    let dim = lower.len();
    Ok(flat.chunks_exact(dim).map(|row| row.to_vec()).collect())
}

/// Generate a Latin Hypercube design as a 2D `DType::F64` tensor of shape `[n_samples, dim]`.
pub fn latin_hypercube_tensor<R: Runtime<DType = DType>>(
    lower: &Tensor<R>,
    upper: &Tensor<R>,
    options: &LatinHypercubeOptions,
    device: &R::Device,
) -> OptimizeResult<Tensor<R>> {
    if lower.shape().len() != 1 || upper.shape().len() != 1 {
        return Err(OptimizeError::InvalidInput {
            context: "latin_hypercube_tensor: lower and upper must be 1D tensors".to_string(),
        });
    }
    if lower.dtype() != DType::F64 || upper.dtype() != DType::F64 {
        return Err(OptimizeError::InvalidInput {
            context: "latin_hypercube_tensor: lower and upper must have DType::F64".to_string(),
        });
    }

    let lower_vec: Vec<f64> = host_vec(lower)?;
    let upper_vec: Vec<f64> = host_vec(upper)?;
    let flat = latin_hypercube_flat(&lower_vec, &upper_vec, options)?;
    let dim = lower_vec.len();

    Ok(Tensor::<R>::from_slice(
        &flat,
        &[options.n_samples, dim],
        device,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuDevice, CpuRuntime};

    fn min_euclidean_dist(samples: &[Vec<f64>]) -> f64 {
        let mut best = f64::INFINITY;
        for i in 0..samples.len() {
            for j in (i + 1)..samples.len() {
                let d = samples[i]
                    .iter()
                    .zip(samples[j].iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                if d < best {
                    best = d;
                }
            }
        }
        best
    }

    #[test]
    fn test_lhs_exact_stratification_and_maximin() {
        let n = 25;
        let dim = 4;
        let lower = vec![-2.0, 0.0, 10.0, 5.0];
        let upper = vec![3.0, 1.0, 20.0, 5.0];

        let opts_raw = LatinHypercubeOptions {
            n_samples: n,
            seed: 123,
            centered: false,
            maximin_iters: 0,
        };
        let opts_opt = LatinHypercubeOptions {
            n_samples: n,
            seed: 123,
            centered: false,
            maximin_iters: 50,
        };

        let raw = latin_hypercube(&lower, &upper, &opts_raw).unwrap();
        let opt = latin_hypercube(&lower, &upper, &opts_opt).unwrap();

        assert_eq!(opt.len(), n);
        for j in 0..dim {
            let mut strata = vec![0usize; n];
            let span = upper[j] - lower[j];
            for row in &opt {
                assert!(row[j] >= lower[j] && row[j] <= upper[j]);
                if span > 0.0 {
                    let u = (row[j] - lower[j]) / span;
                    let idx = ((u * (n as f64)).floor() as usize).min(n - 1);
                    strata[idx] += 1;
                }
            }
            if span > 0.0 {
                assert!(
                    strata.iter().all(|&c| c == 1),
                    "dimension {j} violated exact LHS stratification: {strata:?}"
                );
            }
        }

        // Compare maximin distance on [0, 1]^4
        let unit_lo = vec![0.0; 4];
        let unit_hi = vec![1.0; 4];
        let raw_unit = latin_hypercube(&unit_lo, &unit_hi, &opts_raw).unwrap();
        let opt_unit = latin_hypercube(&unit_lo, &unit_hi, &opts_opt).unwrap();
        let d_raw = min_euclidean_dist(&raw_unit);
        let d_opt = min_euclidean_dist(&opt_unit);
        assert!(
            d_opt > d_raw,
            "maximin LHS distance ({d_opt}) must strictly beat unoptimized ({d_raw})"
        );
        assert_eq!(raw.len(), n);
    }

    #[test]
    fn test_lhs_centered_and_tensor() {
        let device = CpuDevice::new();
        let lower = Tensor::<CpuRuntime>::from_slice(&[0.0, 10.0], &[2], &device).unwrap();
        let upper = Tensor::<CpuRuntime>::from_slice(&[1.0, 20.0], &[2], &device).unwrap();

        let opts = LatinHypercubeOptions {
            n_samples: 5,
            seed: 7,
            centered: true,
            maximin_iters: 10,
        };

        let tensor = latin_hypercube_tensor(&lower, &upper, &opts, &device).unwrap();
        assert_eq!(tensor.shape(), &[5, 2]);
        assert_eq!(tensor.dtype(), DType::F64);

        let flat: Vec<f64> = tensor.to_vec();
        let mut col0: Vec<f64> = (0..5).map(|i| flat[2 * i]).collect();
        col0.sort_by(f64::total_cmp);
        for (k, &v) in col0.iter().enumerate() {
            let expected = (k as f64 + 0.5) / 5.0;
            assert!((v - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn test_lhs_validation_errors() {
        assert!(
            latin_hypercube(
                &[0.0],
                &[1.0],
                &LatinHypercubeOptions {
                    n_samples: 0,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(latin_hypercube(&[], &[], &LatinHypercubeOptions::default()).is_err());
        assert!(latin_hypercube(&[0.0, 1.0], &[1.0], &LatinHypercubeOptions::default()).is_err());
        assert!(latin_hypercube(&[2.0], &[1.0], &LatinHypercubeOptions::default()).is_err());
        assert!(latin_hypercube(&[f64::NAN], &[1.0], &LatinHypercubeOptions::default()).is_err());
    }
}
