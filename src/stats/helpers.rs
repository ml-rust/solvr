//! Generic helper functions for statistics implementations.
//!
//! These helpers work with any numr Runtime (CPU, CUDA, WebGPU).

use crate::common::host_vec;
use numr::dtype::DType;
use numr::error::{Error, Result};
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Extract a scalar f64 from a 0-D or 1-element tensor.
///
/// Works with any Runtime backend.
pub fn extract_scalar<R: Runtime<DType = DType>>(t: &Tensor<R>) -> Result<f64> {
    if t.numel() != 1 {
        return Err(Error::InvalidArgument {
            arg: "tensor",
            reason: format!("expected scalar (1 element), got {} elements", t.numel()),
        });
    }

    let t = t.contiguous()?;
    match t.dtype() {
        DType::F32 => {
            let data: Vec<f32> = host_vec(&t)?;
            Ok(data[0] as f64)
        }
        DType::F64 => {
            let data: Vec<f64> = host_vec(&t)?;
            Ok(data[0])
        }
        dtype => Err(Error::UnsupportedDType {
            dtype,
            op: "extract_scalar",
        }),
    }
}

/// The ranks of the elements of `x`, from 1, on the device. Equal elements
/// share the mean of the ranks they take up.
///
/// Also returns the sum of `t³ - t` over the groups of `t` equal elements, which
/// corrects the statistics that ranks go into.
pub fn compute_ranks<R, C>(client: &C, x: &Tensor<R>) -> Result<(Tensor<R>, f64)>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let x = x.contiguous()?;
    let x = x.reshape(&[x.numel()])?;
    let sorted = client.sort(&x, 0, false)?;
    // An element equal to t - 1 others stands after `below` and up to `upto`.
    let below = client.cast(&client.searchsorted(&sorted, &x, false)?, x.dtype())?;
    let upto = client.cast(&client.searchsorted(&sorted, &x, true)?, x.dtype())?;
    let ranks = client.mul_scalar(&client.add_scalar(&client.add(&below, &upto)?, 1.0)?, 0.5)?;
    // Σ over the groups of t³ - t is Σ over their elements of t² - 1.
    let t = client.sub(&upto, &below)?;
    let squares = client.sum(&client.mul(&t, &t)?, &[0], false)?;
    let ties = extract_scalar(&squares)? - x.numel() as f64;
    Ok((ranks, ties))
}

/// Compute median of a 1-D tensor on-device (single scalar transfer at end).
pub fn tensor_median_scalar<R, C>(client: &C, x: &Tensor<R>) -> Result<f64>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + RuntimeClient<R>,
{
    let sorted = client.sort(x, 0, false)?;
    let n = sorted.numel();
    if n % 2 == 1 {
        extract_scalar(&sorted.narrow(0, n / 2, 1)?)
    } else {
        let pair = sorted.narrow(0, n / 2 - 1, 2)?;
        let all_dims: Vec<usize> = (0..pair.ndim()).collect();
        extract_scalar(&client.mean(&pair, &all_dims, false)?)
    }
}
