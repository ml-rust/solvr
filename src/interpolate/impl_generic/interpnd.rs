//! N-dimensional grid interpolation generic implementation.
//!
//! Uses vectorized operations for batch evaluation on device.
use crate::DType;

use crate::common::host_vec;
use crate::interpolate::error::InterpolateResult;
use crate::interpolate::traits::interpnd::{ExtrapolateMode, InterpNdMethod};
use numr::error::Result;
use numr::ops::{CompareOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Evaluate N-dimensional interpolation at query points.
///
/// # Arguments
///
/// * `points` - Slice of 1D tensors (coordinate arrays for each dimension)
/// * `values` - N-dimensional tensor of grid values
/// * `xi` - Query points as 2D tensor of shape [n_points, ndim]
/// * `method` - Interpolation method (Nearest or Linear)
/// * `extrapolate` - How to handle out-of-bounds queries
///
/// # Returns
///
/// 1D tensor of interpolated values at query points.
pub fn interpnd_evaluate<R, C>(
    client: &C,
    points: &[&Tensor<R>],
    values: &Tensor<R>,
    xi: &Tensor<R>,
    method: InterpNdMethod,
    extrapolate: ExtrapolateMode,
) -> InterpolateResult<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + CompareOps<R> + RuntimeClient<R>,
{
    let xi_shape = xi.shape();
    if xi_shape.len() != 2 {
        return Err(
            crate::interpolate::error::InterpolateError::InvalidParameter {
                parameter: "xi".to_string(),
                message: format!(
                    "Query points must be 2D [n_points, ndim], got {:?}",
                    xi_shape
                ),
            },
        );
    }

    let n_points = xi_shape[0];
    let query_ndim = xi_shape[1];
    let n_dims = points.len();

    if query_ndim != n_dims {
        return Err(
            crate::interpolate::error::InterpolateError::DimensionMismatch {
                expected: n_dims,
                actual: query_ndim,
                context: "interpnd_evaluate (query dimensions)".to_string(),
            },
        );
    }

    let values_shape = values.shape();
    if values_shape.len() != n_dims {
        return Err(
            crate::interpolate::error::InterpolateError::DimensionMismatch {
                expected: n_dims,
                actual: values_shape.len(),
                context: "interpnd_evaluate (values dimensions)".to_string(),
            },
        );
    }

    // Get shape information
    let mut shape = Vec::with_capacity(n_dims);
    for (d, &pts) in points.iter().enumerate() {
        let pts_shape = pts.shape();
        if pts_shape.len() != 1 {
            return Err(
                crate::interpolate::error::InterpolateError::InvalidParameter {
                    parameter: format!("points[{}]", d),
                    message: "Coordinate arrays must be 1D".to_string(),
                },
            );
        }
        let n = pts_shape[0];
        if n != values_shape[d] {
            return Err(crate::interpolate::error::InterpolateError::ShapeMismatch {
                expected: n,
                actual: values_shape[d],
                context: format!("interpnd_evaluate dimension {} (points vs values)", d),
            });
        }
        shape.push(n);
    }

    let device = client.device();
    let flag = |mask: &Tensor<R>| client.cast(mask, DType::F64);
    let whole = |value: i64| Tensor::<R>::from_slice(&vec![value; n_points], &[n_points], device);

    // Per dimension: the grid point below each query, and how far on it lies as
    // a fraction of the step to the next one.
    let mut below = Vec::with_capacity(n_dims);
    let mut fractions = Vec::with_capacity(n_dims);
    let mut outside: Option<Tensor<R>> = None;
    for (d, &grid) in points.iter().enumerate() {
        let query = extract_column(xi, d, n_points)?;
        let last = shape[d] - 1;
        let out = client.maximum(
            &flag(&client.lt(&query, &grid.narrow(0, 0, 1)?)?)?,
            &flag(&client.gt(&query, &grid.narrow(0, last, 1)?)?)?,
        )?;
        outside = Some(match outside {
            Some(before) => client.maximum(&before, &out)?,
            None => out,
        });
        if last == 0 {
            below.push(whole(0)?);
            fractions.push(Tensor::zeros(&[n_points], DType::F64, device)?);
            continue;
        }
        let above = client.searchsorted(grid, &query, false)?;
        let above = client.maximum(&client.minimum(&above, &whole(last as i64)?)?, &whole(1)?)?;
        let low = client.sub(&above, &whole(1)?)?;
        let x_low = client.index_select(grid, 0, &low)?;
        let step = client.sub(&client.index_select(grid, 0, &above)?, &x_low)?;
        fractions.push(client.div(&client.sub(&query, &x_low)?, &step)?);
        below.push(low);
    }

    let outside = match (extrapolate, outside) {
        (ExtrapolateMode::Extrapolate, _) | (_, None) => None,
        (_, outside) => outside,
    };
    if let (ExtrapolateMode::Error, Some(outside)) = (extrapolate, &outside)
        && n_points > 0
        && host_vec::<f64, R>(outside)?.iter().any(|&o| o > 0.0)
    {
        return Err(
            crate::interpolate::error::InterpolateError::InvalidParameter {
                parameter: "xi".to_string(),
                message: "a query point lies outside the grid".to_string(),
            },
        );
    }

    // The weighted sum over the corners of the cell around each query, or the
    // one corner nearest to it.
    let values = values
        .contiguous()?
        .reshape(&[shape.iter().product::<usize>()])?;
    let nearest = matches!(method, InterpNdMethod::Nearest);
    let mut result: Option<Tensor<R>> = None;
    for corner in 0..if nearest { 1 } else { 1usize << n_dims } {
        let mut at = whole(0)?;
        let mut weight: Option<Tensor<R>> = None;
        for d in 0..n_dims {
            let up = (corner >> d) & 1 == 1;
            // A dimension of one point has no next one; its fraction is zero.
            let index = if nearest {
                let half = Tensor::full_scalar(&[1], DType::F64, 0.5, device)?;
                let next = client.cast(&client.gt(&fractions[d], &half)?, DType::I64)?;
                client.add(&below[d], &next)?
            } else if up && shape[d] > 1 {
                client.add(&below[d], &whole(1)?)?
            } else {
                below[d].clone()
            };
            continue_dimension(client, &mut at, shape[d], &index, &whole)?;
            if !nearest {
                let part = if up {
                    fractions[d].clone()
                } else {
                    client.add_scalar(&client.neg(&fractions[d])?, 1.0)?
                };
                weight = Some(match weight {
                    Some(before) => client.mul(&before, &part)?,
                    None => part,
                });
            }
        }
        let mut value = client.index_select(&values, 0, &at)?;
        if let Some(weight) = &weight {
            value = client.mul(&value, weight)?;
        }
        result = Some(match result {
            Some(before) => client.add(&before, &value)?,
            None => value,
        });
    }
    let result = result.expect("a cell has at least one corner");

    match (extrapolate, outside) {
        (ExtrapolateMode::Nan, Some(outside)) => {
            let nan = Tensor::full_scalar(&[n_points], DType::F64, f64::NAN, device)?;
            Ok(client.where_cond(&client.cast(&outside, DType::U8)?, &nan, &result)?)
        }
        _ => Ok(result),
    }
}

/// Row-major indexing, one dimension at a time: `at = at * size + index`.
fn continue_dimension<R, C>(
    client: &C,
    at: &mut Tensor<R>,
    size: usize,
    index: &Tensor<R>,
    whole: &impl Fn(i64) -> Result<Tensor<R>>,
) -> Result<()>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R>,
{
    *at = client.add(&client.mul(at, &whole(size as i64)?)?, index)?;
    Ok(())
}

fn extract_column<R: Runtime<DType = DType>>(
    xi: &Tensor<R>,
    d: usize,
    n_points: usize,
) -> InterpolateResult<Tensor<R>> {
    // Use narrow to get column, then make contiguous before reshape
    let col = xi.narrow(1, d, 1)?;
    let col_contig = col.contiguous()?;
    Ok(col_contig.reshape(&[n_points])?)
}
