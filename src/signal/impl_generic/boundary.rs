//! Boundary mode padding for N-D filters.
//!
//! Implements padding strategies for different boundary modes used by
//! scipy.ndimage-equivalent filters. All operations stay on device - no GPU->CPU transfers.
use crate::DType;

use crate::signal::traits::nd_filters::BoundaryMode;
use numr::error::{Error, Result};
use numr::ops::{ScalarOps, ShapeOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Pad a tensor along a single axis according to the boundary mode.
///
/// # Arguments
///
/// * `client` - Runtime client
/// * `input` - Input tensor
/// * `axis` - Axis to pad (supports negative indexing)
/// * `pad_before` - Number of elements to pad before
/// * `pad_after` - Number of elements to pad after
/// * `mode` - Boundary handling mode
///
/// # Returns
///
/// Padded tensor with same ndim as input, but expanded along axis
pub fn pad_axis_impl<R, C>(
    client: &C,
    input: &Tensor<R>,
    axis: isize,
    pad_before: usize,
    pad_after: usize,
    mode: BoundaryMode,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ScalarOps<R> + ShapeOps<R> + TensorOps<R> + RuntimeClient<R>,
{
    if pad_before == 0 && pad_after == 0 {
        return input.contiguous();
    }

    let ndim = input.ndim() as isize;
    // Normalize axis to positive index
    let axis_normalized = if axis < 0 {
        (ndim + axis) as usize
    } else {
        axis as usize
    };

    if axis_normalized >= input.ndim() {
        return Err(Error::InvalidArgument {
            arg: "axis",
            reason: format!(
                "axis {} out of range for tensor with ndim {}",
                axis,
                input.ndim()
            ),
        });
    }

    let axis_len = input.shape()[axis_normalized];
    if axis_len == 0 {
        return Err(Error::InvalidArgument {
            arg: "input",
            reason: format!("axis {axis} is empty"),
        });
    }

    match mode {
        BoundaryMode::Constant(value) => {
            // Use numr's pad op with all-zero padding except for the target axis
            // padding format: [last_before, last_after, second_last_before, second_last_after, ...]
            let mut padding = vec![0usize; input.ndim() * 2];
            // Convert axis to dimension index from the right (numr's pad uses right-to-left order)
            let dim_idx = input.ndim() - axis_normalized - 1;
            padding[dim_idx * 2] = pad_before;
            padding[dim_idx * 2 + 1] = pad_after;

            client.pad(input, &padding, value)
        }
        _ => {
            // The source index of every padded element, folded back into the axis
            // as often as the padding needs.
            let total = pad_before
                .checked_add(axis_len)
                .and_then(|t| t.checked_add(pad_after))
                .filter(|&t| t <= isize::MAX as usize)
                .ok_or_else(|| Error::InvalidArgument {
                    arg: "size",
                    reason: format!("padding by {pad_before} and {pad_after} is too long"),
                })?;
            let mut source: Vec<i64> = Vec::new();
            source
                .try_reserve_exact(total)
                .map_err(|_| Error::InvalidArgument {
                    arg: "size",
                    reason: format!(
                        "padding by {pad_before} and {pad_after} does not fit in memory"
                    ),
                })?;
            source.extend(
                (0..total as isize).map(|i| source_index(i - pad_before as isize, axis_len, mode)),
            );
            let index = Tensor::from_slice(&source, &[total], input.device())?;
            client.index_select(input, axis_normalized, &index)
        }
    }
}

/// The element of an axis of length `len` that stands at position `i`, which may
/// lie outside it.
fn source_index(i: isize, len: usize, mode: BoundaryMode) -> i64 {
    let n = len as isize;
    let at = match mode {
        BoundaryMode::Wrap => i.rem_euclid(n),
        BoundaryMode::Reflect => {
            let p = i.rem_euclid(2 * n);
            p.min(2 * n - 1 - p)
        }
        BoundaryMode::Mirror if n > 1 => {
            let p = i.rem_euclid(2 * n - 2);
            p.min(2 * n - 2 - p)
        }
        // Constant padding never asks for a source element.
        BoundaryMode::Mirror | BoundaryMode::Nearest | BoundaryMode::Constant(_) => {
            i.clamp(0, n - 1)
        }
    };
    at as i64
}
