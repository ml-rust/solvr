//! Reading tensors on the host.

use crate::DType;
use numr::error::Result;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// The elements of `t` in row-major order, whatever its strides.
///
/// `Tensor::to_vec` panics on a transposed or sliced view, and on a dtype of
/// another size than `T`.
///
/// # Errors
///
/// An error when `T` does not match the dtype of `t`, or when the copy fails.
pub(crate) fn host_vec<T: numr::dtype::Element, R: Runtime<DType = DType>>(
    t: &Tensor<R>,
) -> Result<Vec<T>> {
    t.contiguous()?.try_to_vec()
}

/// The elements of `t` as `f64`, whichever real dtype it holds.
///
/// # Errors
///
/// An error when `t` is not `F32`, `F64`, `I32`, `I64` or `U8`.
pub(crate) fn host_f64<R: Runtime<DType = DType>>(t: &Tensor<R>) -> Result<Vec<f64>> {
    Ok(match t.dtype() {
        DType::F64 => host_vec(t)?,
        DType::F32 => host_vec::<f32, R>(t)?.into_iter().map(f64::from).collect(),
        DType::I32 => host_vec::<i32, R>(t)?.into_iter().map(f64::from).collect(),
        DType::I64 => host_vec::<i64, R>(t)?
            .into_iter()
            .map(|v| v as f64)
            .collect(),
        DType::U8 => host_vec::<u8, R>(t)?.into_iter().map(f64::from).collect(),
        dtype => {
            return Err(numr::error::Error::UnsupportedDType {
                dtype,
                op: "read as f64",
            });
        }
    })
}

/// A tensor of `dtype` holding `values`.
///
/// # Errors
///
/// An error when `dtype` is neither `F32` nor `F64`, or the upload fails.
pub(crate) fn tensor_of<R: Runtime<DType = DType>>(
    values: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>> {
    match dtype {
        DType::F64 => Tensor::from_slice(values, shape, device),
        DType::F32 => {
            let values: Vec<f32> = values.iter().map(|&v| v as f32).collect();
            Tensor::from_slice(&values, shape, device)
        }
        dtype => Err(numr::error::Error::UnsupportedDType {
            dtype,
            op: "build from f64",
        }),
    }
}

/// `t` in the real `dtype`, or a cheap clone when it has it already.
///
/// # Errors
///
/// The errors of [`host_f64`] and [`tensor_of`].
pub(crate) fn in_dtype<R: Runtime<DType = DType>>(
    t: &Tensor<R>,
    dtype: DType,
) -> Result<Tensor<R>> {
    if t.dtype() == dtype {
        return Ok(t.clone());
    }
    tensor_of(&host_f64(t)?, t.shape(), dtype, t.device())
}

/// The length of a non-empty 1-D tensor.
///
/// # Errors
///
/// An error naming `arg` when `t` is not 1-D or holds nothing.
pub(crate) fn len_1d<R: Runtime<DType = DType>>(t: &Tensor<R>, arg: &'static str) -> Result<usize> {
    match *t.shape() {
        [n] if n > 0 => Ok(n),
        _ => Err(numr::error::Error::InvalidArgument {
            arg,
            reason: format!("expected a non-empty 1-D tensor, got shape {:?}", t.shape()),
        }),
    }
}

/// The value of a tensor of one element as `f64`.
///
/// # Errors
///
/// As [`host_f64`], and when `t` holds nothing.
pub(crate) fn scalar_f64<R: Runtime<DType = DType>>(t: &Tensor<R>) -> Result<f64> {
    host_f64(t)?
        .first()
        .copied()
        .ok_or_else(|| numr::error::Error::Internal("a scalar tensor holds no element".into()))
}
