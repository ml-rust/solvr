//! Simpson's rule integration using tensor operations.
//!
//! All implementations use numr tensor ops - no scalar loops.
use crate::DType;

use numr::error::{Error, Result};
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Simpson's rule integration.
///
/// Uses Simpson's 1/3 rule for even intervals, with trapezoidal for odd.
/// All operations use tensor ops for GPU acceleration.
pub fn simpson_impl<R, C>(
    client: &C,
    y: &Tensor<R>,
    x: Option<&Tensor<R>>,
    dx: f64,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let y_shape = y.shape();

    if y_shape.is_empty() {
        return Err(Error::InvalidArgument {
            arg: "y",
            reason: "simpson: tensor must be at least 1D".to_string(),
        });
    }

    let n = y_shape[y_shape.len() - 1];

    if n < 2 {
        return Err(Error::InvalidArgument {
            arg: "y",
            reason: "simpson: need at least 2 points".to_string(),
        });
    }

    if let Some(x_val) = x {
        simpson_variable_spacing(client, y, x_val, n)
    } else {
        simpson_constant_spacing(client, y, dx, n)
    }
}

/// Simpson's rule with constant spacing using tensor operations.
fn simpson_constant_spacing<R, C>(client: &C, y: &Tensor<R>, dx: f64, n: usize) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let y_shape = y.shape();
    let last_dim = y_shape.len() - 1;

    // For 2 points, just use trapezoidal
    if n == 2 {
        let sum_y = client.sum(y, &[last_dim], false)?;
        return client.mul_scalar(&sum_y, 0.5 * dx);
    }

    // Number of intervals
    let intervals = n - 1;

    // Create Simpson's weights: [1, 4, 2, 4, 2, ..., 4, 1] for even intervals
    // or combined Simpson + trapezoidal for odd
    let weights = create_simpson_weights(n, intervals);

    // Create weight tensor with appropriate shape for broadcasting
    let weight_shape = if y_shape.len() == 1 {
        vec![n]
    } else {
        vec![1, n]
    };
    let weight_tensor = Tensor::<R>::from_slice(&weights, &weight_shape, client.device())?;

    // Multiply y by weights
    let weighted = client.mul(y, &weight_tensor)?;

    // Sum along last dimension
    let sum = client.sum(&weighted, &[last_dim], false)?;

    // Multiply by dx/3
    client.mul_scalar(&sum, dx / 3.0)
}

/// Create Simpson's weights for n points.
fn create_simpson_weights(n: usize, intervals: usize) -> Vec<f64> {
    let mut weights = vec![0.0; n];

    if intervals.is_multiple_of(2) {
        // Even intervals: pure Simpson's 1/3 rule
        // Pattern: 1, 4, 2, 4, 2, ..., 4, 1
        weights[0] = 1.0;
        weights[n - 1] = 1.0;
        for (i, w) in weights.iter_mut().enumerate().take(n - 1).skip(1) {
            *w = if i % 2 == 1 { 4.0 } else { 2.0 };
        }
    } else {
        // Odd intervals: Simpson for the first n-1 points, and for the last
        // interval the parabola through the last three.
        weights[0] = 1.0;
        for (i, w) in weights.iter_mut().enumerate().take(n - 2).skip(1) {
            *w = if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        weights[n - 2] = 1.0;
        weights[n - 1] += 1.25;
        weights[n - 2] += 2.0;
        weights[n - 3] -= 0.25;
    }

    weights
}

/// Simpson's rule with variable spacing using tensor operations.
///
/// Uses index_select for strided access to implement pure tensor computation.
fn simpson_variable_spacing<R, C>(
    client: &C,
    y: &Tensor<R>,
    x: &Tensor<R>,
    n: usize,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let y_shape = y.shape();
    let last_dim = y_shape.len() - 1;
    let x_last_dim = x.shape().len() - 1;

    // For 2 points, use trapezoidal
    if n == 2 {
        let x_left = x.narrow(x_last_dim as isize, 0, 1)?.contiguous()?;
        let x_right = x.narrow(x_last_dim as isize, 1, 1)?.contiguous()?;
        let dx = client.sub(&x_right, &x_left)?;

        let y_left = y.narrow(last_dim as isize, 0, 1)?.contiguous()?;
        let y_right = y.narrow(last_dim as isize, 1, 1)?.contiguous()?;
        let y_sum = client.add(&y_left, &y_right)?;

        let area = client.mul(&dx, &y_sum)?;
        let scaled = client.mul_scalar(&area, 0.5)?;
        return client.sum(&scaled, &[last_dim], false);
    }

    // The parabola through each three points, over both of their intervals.
    let pairs = (n - 1) / 2;
    let pick = |from: i64| -> Result<[Tensor<R>; 2]> {
        let at: Vec<i64> = (0..pairs as i64).map(|j| 2 * j + from).collect();
        let at = Tensor::<R>::from_slice(&at, &[pairs], client.device())?;
        Ok([
            client.index_select(x, x_last_dim, &at)?,
            client.index_select(y, last_dim, &at)?,
        ])
    };
    let ([x0, y0], [x1, y1], [x2, y2]) = (pick(0)?, pick(1)?, pick(2)?);
    let (h0, h1) = (client.sub(&x1, &x0)?, client.sub(&x2, &x1)?);
    let sum = client.add(&h0, &h1)?;
    // sum / 6 * ((2 - h1/h0) y0 + sum^2/(h0 h1) y1 + (2 - h0/h1) y2)
    let outer = |a: &Tensor<R>, b: &Tensor<R>| -> Result<Tensor<R>> {
        client.add_scalar(&client.neg(&client.div(a, b)?)?, 2.0)
    };
    let middle = client.div(&client.mul(&sum, &sum)?, &client.mul(&h0, &h1)?)?;
    let total = client.add(
        &client.add(
            &client.mul(&outer(&h1, &h0)?, &y0)?,
            &client.mul(&middle, &y1)?,
        )?,
        &client.mul(&outer(&h0, &h1)?, &y2)?,
    )?;
    let area = client.mul(&client.mul_scalar(&sum, 1.0 / 6.0)?, &total)?;
    let area = client.sum(&area, &[last_dim], false)?;
    if (n - 1).is_multiple_of(2) {
        return Ok(area);
    }

    // One interval is left over: the parabola through the last three points.
    let last = |t: &Tensor<R>, dim: usize, from_end: usize| {
        t.narrow(dim as isize, n - from_end, 1)?.contiguous()
    };
    let h0 = client.sub(&last(x, x_last_dim, 2)?, &last(x, x_last_dim, 3)?)?;
    let h1 = client.sub(&last(x, x_last_dim, 1)?, &last(x, x_last_dim, 2)?)?;
    let sum = client.add(&h0, &h1)?;
    let square = client.mul(&h1, &h1)?;
    let cross = client.mul_scalar(&client.mul(&h0, &h1)?, 3.0)?;
    let end = client.div(
        &client.add(&client.mul_scalar(&square, 2.0)?, &cross)?,
        &client.mul_scalar(&sum, 6.0)?,
    )?;
    let middle = client.div(&client.add(&square, &cross)?, &client.mul_scalar(&h0, 6.0)?)?;
    let start = client.div(
        &client.mul(&square, &h1)?,
        &client.mul_scalar(&client.mul(&h0, &sum)?, 6.0)?,
    )?;
    let rest = client.sub(
        &client.add(
            &client.mul(&end, &last(y, last_dim, 1)?)?,
            &client.mul(&middle, &last(y, last_dim, 2)?)?,
        )?,
        &client.mul(&start, &last(y, last_dim, 3)?)?,
    )?;
    client.add(&area, &client.sum(&rest, &[last_dim], false)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuClient, CpuDevice};

    fn get_client() -> CpuClient {
        let device = CpuDevice::new();
        CpuClient::new(device)
    }

    #[test]
    fn test_simpson_constant_spacing() {
        let client = get_client();

        // Integrate y = x^2 from 0 to 2 with 5 points (4 intervals)
        // Points: [0, 0.5, 1.0, 1.5, 2.0]
        // y values: [0, 0.25, 1.0, 2.25, 4.0]
        // Exact integral = 8/3 ≈ 2.6667
        let y = Tensor::from_slice(&[0.0, 0.25, 1.0, 2.25, 4.0], &[5], client.device()).unwrap();
        let result = simpson_impl(&client, &y, None, 0.5).unwrap();

        let values: Vec<f64> = result.to_vec();
        assert!((values[0] - 8.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_simpson_variable_spacing_even() {
        let client = get_client();

        // Integrate y = x^2 from 0 to 2 with 5 points (4 intervals = even)
        let x = Tensor::from_slice(&[0.0, 0.5, 1.0, 1.5, 2.0], &[5], client.device()).unwrap();
        let y = Tensor::from_slice(&[0.0, 0.25, 1.0, 2.25, 4.0], &[5], client.device()).unwrap();
        let result = simpson_impl(&client, &y, Some(&x), 0.5).unwrap();

        let values: Vec<f64> = result.to_vec();
        assert!((values[0] - 8.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_simpson_variable_spacing_odd() {
        let client = get_client();

        // Integrate y = x from 0 to 3 with 4 points (3 intervals = odd)
        // Points: [0, 1, 2, 3]
        // y values: [0, 1, 2, 3]
        // Exact integral = 4.5
        let x = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0], &[4], client.device()).unwrap();
        let y = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0], &[4], client.device()).unwrap();
        let result = simpson_impl(&client, &y, Some(&x), 1.0).unwrap();

        let values: Vec<f64> = result.to_vec();
        assert!((values[0] - 4.5).abs() < 1e-10);
    }

    #[test]
    fn test_simpson_batch() {
        let client = get_client();

        // Batch integration
        // Row 0: y = x, integral over [0,2] = 2
        // Row 1: y = x^2, integral over [0,2] = 8/3
        let x = Tensor::from_slice(&[0.0, 0.5, 1.0, 1.5, 2.0], &[5], client.device()).unwrap();
        let y = Tensor::from_slice(
            &[
                0.0, 0.5, 1.0, 1.5, 2.0, // Row 0: y = x
                0.0, 0.25, 1.0, 2.25, 4.0, // Row 1: y = x^2
            ],
            &[2, 5],
            client.device(),
        )
        .unwrap();
        let result = simpson_impl(&client, &y, Some(&x), 0.5).unwrap();

        let values: Vec<f64> = result.to_vec();
        assert!((values[0] - 2.0).abs() < 1e-10);
        assert!((values[1] - 8.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_simpson_two_points() {
        let client = get_client();

        // Two points should use trapezoidal
        let x = Tensor::from_slice(&[0.0, 1.0], &[2], client.device()).unwrap();
        let y = Tensor::from_slice(&[0.0, 1.0], &[2], client.device()).unwrap();
        let result = simpson_impl(&client, &y, Some(&x), 1.0).unwrap();

        let values: Vec<f64> = result.to_vec();
        assert!((values[0] - 0.5).abs() < 1e-10);
    }
}
