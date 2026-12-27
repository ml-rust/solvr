//! Generic distance transform implementations.
//!
//! EDT uses the Felzenszwalb & Huttenlocher separable parabola envelope algorithm.
//! CDT uses iterative pad+narrow+minimum propagation (fully on-device).
use crate::DType;
use crate::common::grid::{earlier_neighbors, neighbor, unravel};
use crate::common::{host_f64, tensor_of};

use crate::spatial::traits::distance_transform::DistanceTransformMetric;
use numr::error::{Error, Result};
use numr::ops::{
    BinaryOps, CompareOps, ConditionalOps, ReduceOps, ScalarOps, ShapeOps, UnaryOps, UtilityOps,
};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Generic distance transform implementation.
pub fn distance_transform_impl<R, C>(
    client: &C,
    input: &Tensor<R>,
    metric: DistanceTransformMetric,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R>
        + BinaryOps<R>
        + UnaryOps<R>
        + CompareOps<R>
        + ConditionalOps<R>
        + ShapeOps<R>
        + ReduceOps<R>
        + UtilityOps<R>
        + RuntimeClient<R>,
{
    match metric {
        DistanceTransformMetric::Euclidean => distance_transform_edt_impl(client, input),
        DistanceTransformMetric::CityBlock => step_distance_impl(input, false),
        DistanceTransformMetric::Chessboard => step_distance_impl(input, true),
    }
}

/// Exact Euclidean Distance Transform using Felzenszwalb & Huttenlocher.
///
/// NOTE: This algorithm is inherently sequential per-row (parabola envelope construction).
/// There is no equivalent tensor-op formulation. GPU alternatives (Jump Flooding Algorithm)
/// require complex coordinate tracking and would be a separate implementation. The `to_vec()`
/// and `from_slice()` here are at the API boundary (input → sequential transform → output),
/// which is acceptable per solvr's transfer policy.
pub fn distance_transform_edt_impl<R, C>(_client: &C, input: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R>
        + UnaryOps<R>
        + CompareOps<R>
        + ConditionalOps<R>
        + UtilityOps<R>
        + RuntimeClient<R>,
{
    let ndim = input.ndim();
    if ndim == 0 {
        return Err(Error::InvalidArgument {
            arg: "input",
            reason: "distance_transform_edt requires at least 1D input".to_string(),
        });
    }

    let shape = input.shape().to_vec();
    let device = input.device();

    // NOTE: CPU transfer required — Felzenszwalb parabola envelope is inherently sequential.
    let data = host_f64(input)?;
    let inf = 1e18;
    let mut dist_sq: Vec<f64> = data
        .iter()
        .map(|&v| if v != 0.0 { 0.0 } else { inf })
        .collect();

    // Apply 1D EDT along each dimension
    for dim in 0..ndim {
        let n = shape[dim];
        let stride: usize = shape[dim + 1..].iter().product();
        let outer: usize = shape[..dim].iter().product();

        for outer_idx in 0..outer {
            for inner_idx in 0..stride {
                // Extract 1D slice
                let mut f = vec![0.0f64; n];
                for (i, f_val) in f.iter_mut().enumerate() {
                    let flat = outer_idx * (n * stride) + i * stride + inner_idx;
                    *f_val = dist_sq[flat];
                }

                // 1D EDT (squared distances)
                let dt = edt_1d_squared(&f);

                // Write back
                for (i, &dt_val) in dt.iter().enumerate() {
                    let flat = outer_idx * (n * stride) + i * stride + inner_idx;
                    dist_sq[flat] = dt_val;
                }
            }
        }
    }

    // Take square root
    let result: Vec<f64> = dist_sq
        .iter()
        .map(|&d| {
            if d < inf / 2.0 {
                d.sqrt()
            } else {
                f64::INFINITY
            }
        })
        .collect();
    tensor_of(&result, &shape, input.dtype(), device)
}

/// 1D squared distance transform using parabola envelope (Felzenszwalb & Huttenlocher).
fn edt_1d_squared(f: &[f64]) -> Vec<f64> {
    let n = f.len();
    if n == 0 {
        return vec![];
    }

    let mut d = vec![0.0f64; n];
    let mut v = vec![0usize; n]; // locations of parabolas
    let mut z = vec![0.0f64; n + 1]; // boundaries between parabolas
    let mut k = 0usize; // number of parabolas in lower envelope

    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        loop {
            let vk = v[k] as f64;
            let qq = q as f64;
            let s = ((f[q] + qq * qq) - (f[v[k]] + vk * vk)) / (2.0 * qq - 2.0 * vk);

            if s > z[k] {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
            if k == 0 {
                v[0] = q;
                z[0] = f64::NEG_INFINITY;
                z[1] = f64::INFINITY;
                break;
            }
            k -= 1;
        }
    }

    k = 0;
    for (q, d_val) in d.iter_mut().enumerate() {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let diff = q as f64 - v[k] as f64;
        *d_val = diff * diff + f[v[k]];
    }

    d
}

/// Steps to the nearest foreground element, moving across faces or, for
/// `chessboard`, also across corners.
///
/// A forward and a backward sweep over a host copy settle it; the loop ends with
/// the first pair of sweeps that changes nothing.
fn step_distance_impl<R: Runtime<DType = DType>>(
    input: &Tensor<R>,
    chessboard: bool,
) -> Result<Tensor<R>> {
    let shape = input.shape();
    if shape.is_empty() {
        return Err(Error::InvalidArgument {
            arg: "input",
            reason: "distance_transform requires at least 1D input".to_string(),
        });
    }
    let mut dist: Vec<f64> = host_f64(input)?
        .into_iter()
        .map(|v| if v != 0.0 { 0.0 } else { f64::INFINITY })
        .collect();
    let offsets = earlier_neighbors(shape.len(), chessboard);
    let mut position = vec![0usize; shape.len()];
    let mut relax = |flat: usize, sign: isize, dist: &mut [f64]| {
        unravel(flat, shape, &mut position);
        let nearest = offsets
            .iter()
            .filter_map(|o| neighbor(&position, o, sign, shape))
            .map(|other| dist[other] + 1.0)
            .fold(dist[flat], f64::min);
        std::mem::replace(&mut dist[flat], nearest) != nearest
    };
    loop {
        let mut changed = false;
        for flat in 0..dist.len() {
            changed |= relax(flat, 1, &mut dist);
        }
        for flat in (0..dist.len()).rev() {
            changed |= relax(flat, -1, &mut dist);
        }
        if !changed {
            return tensor_of(&dist, shape, input.dtype(), input.device());
        }
    }
}
