//! Generic rotation implementation.
//!
//! Quaternion-based rotations with conversions to/from matrices and Euler angles.
//! All operations use tensor ops for GPU acceleration.

use crate::common::{host_f64, tensor_of};
use crate::spatial::traits::rotation::{EulerOrder, Rotation};
use numr::dtype::DType;
use numr::error::{Error, Result};
use numr::ops::{RandomOps, ReduceOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Create rotation from quaternion.
pub fn rotation_from_quat_impl<R, C>(client: &C, quaternion: &Tensor<R>) -> Result<Rotation<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + ReduceOps<R> + RuntimeClient<R>,
{
    let shape = quaternion.shape();
    let is_batch = shape.len() == 2;

    if (is_batch && shape[1] != 4) || (!is_batch && shape != [4]) {
        return Err(Error::InvalidArgument {
            arg: "quaternion",
            reason: format!("Expected shape [4] or [n, 4], got {:?}", shape),
        });
    }

    // Normalize quaternion
    let norm_sq = if is_batch {
        client.sum(&client.mul(quaternion, quaternion)?, &[1], true)?
    } else {
        client.sum(&client.mul(quaternion, quaternion)?, &[0], true)?
    };
    let norm = client.sqrt(&norm_sq)?;
    let quaternions = client.div(quaternion, &norm.broadcast_to(quaternion.shape())?)?;

    Ok(Rotation {
        quaternions,
        is_batch,
    })
}

/// Create rotation from 2x2 or 3x3 rotation matrix using Shepperd's method.
/// 2x2 matrices are treated as rotations in the XY plane (around Z axis).
pub fn rotation_from_matrix_impl<R, C>(_client: &C, matrix: &Tensor<R>) -> Result<Rotation<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + ReduceOps<R> + RuntimeClient<R>,
{
    let shape = matrix.shape();
    let is_batch = shape.len() == 3;

    // Determine matrix dimension
    let mat_dim = if is_batch { shape[1] } else { shape[0] };
    let is_2d = mat_dim == 2;
    let is_3d = mat_dim == 3;

    if !is_2d && !is_3d {
        return Err(Error::InvalidArgument {
            arg: "matrix",
            reason: format!(
                "Expected shape [2, 2], [3, 3], [n, 2, 2], or [n, 3, 3], got {:?}",
                shape
            ),
        });
    }

    if is_batch && (shape[1] != shape[2]) {
        return Err(Error::InvalidArgument {
            arg: "matrix",
            reason: format!("Expected square matrix, got {:?}", shape),
        });
    }

    if !is_batch && shape[0] != shape[1] {
        return Err(Error::InvalidArgument {
            arg: "matrix",
            reason: format!("Expected square matrix, got {:?}", shape),
        });
    }

    // Extract matrix elements
    let mat_data: Vec<f64> = host_f64(matrix)?;
    let (dtype, device) = (matrix.dtype(), matrix.device());

    let n = if is_batch { shape[0] } else { 1 };
    let mut quats = Vec::with_capacity(n * 4);

    for i in 0..n {
        // Extract elements based on matrix dimension
        let (m00, m01, m02, m10, m11, m12, m20, m21, m22) = if is_2d {
            let offset = i * 4;
            // 2D rotation matrix embedded in 3D as rotation around Z axis
            let m00 = mat_data[offset];
            let m01 = mat_data[offset + 1];
            let m10 = mat_data[offset + 2];
            let m11 = mat_data[offset + 3];
            // Embed as 3D rotation around Z axis
            (m00, m01, 0.0, m10, m11, 0.0, 0.0, 0.0, 1.0)
        } else {
            let offset = i * 9;
            (
                mat_data[offset],
                mat_data[offset + 1],
                mat_data[offset + 2],
                mat_data[offset + 3],
                mat_data[offset + 4],
                mat_data[offset + 5],
                mat_data[offset + 6],
                mat_data[offset + 7],
                mat_data[offset + 8],
            )
        };

        // Shepperd's method
        let trace = m00 + m11 + m22;

        let (w, x, y, z) = if trace > 0.0 {
            let s = 0.5 / (trace + 1.0).sqrt();
            (0.25 / s, (m21 - m12) * s, (m02 - m20) * s, (m10 - m01) * s)
        } else if m00 > m11 && m00 > m22 {
            let s = 2.0 * (1.0 + m00 - m11 - m22).sqrt();
            ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
        } else if m11 > m22 {
            let s = 2.0 * (1.0 + m11 - m00 - m22).sqrt();
            ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
        } else {
            let s = 2.0 * (1.0 + m22 - m00 - m11).sqrt();
            ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
        };

        // Normalize
        let len = (w * w + x * x + y * y + z * z).sqrt();
        quats.push(w / len);
        quats.push(x / len);
        quats.push(y / len);
        quats.push(z / len);
    }

    let quat_shape = if is_batch { vec![n, 4] } else { vec![4] };
    let quaternions = tensor_of(&quats, &quat_shape, dtype, device)?;

    Ok(Rotation {
        quaternions,
        is_batch,
    })
}

/// Create rotation from Euler angles.
pub fn rotation_from_euler_impl<R, C>(
    _client: &C,
    angles: &Tensor<R>,
    order: EulerOrder,
) -> Result<Rotation<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + ReduceOps<R> + RuntimeClient<R>,
{
    let shape = angles.shape();
    let is_batch = shape.len() == 2;

    if (is_batch && shape[1] != 3) || (!is_batch && shape != [3]) {
        return Err(Error::InvalidArgument {
            arg: "angles",
            reason: format!("Expected shape [3] or [n, 3], got {:?}", shape),
        });
    }

    let angles_data: Vec<f64> = host_f64(angles)?;
    let (dtype, device) = (angles.dtype(), angles.device());
    let n = if is_batch { shape[0] } else { 1 };

    let mut quats = Vec::with_capacity(n * 4);

    for i in 0..n {
        let offset = i * 3;
        let (a, b, c) = (
            angles_data[offset] / 2.0,
            angles_data[offset + 1] / 2.0,
            angles_data[offset + 2] / 2.0,
        );

        let (ca, sa) = (a.cos(), a.sin());
        let (cb, sb) = (b.cos(), b.sin());
        let (cc, sc) = (c.cos(), c.sin());

        // Compute quaternion based on order
        let (w, x, y, z) = match order {
            EulerOrder::XYZ => (
                ca * cb * cc - sa * sb * sc,
                sa * cb * cc + ca * sb * sc,
                ca * sb * cc - sa * cb * sc,
                ca * cb * sc + sa * sb * cc,
            ),
            EulerOrder::XZY => (
                ca * cb * cc + sa * sb * sc,
                sa * cb * cc - ca * sb * sc,
                ca * sb * cc - sa * cb * sc,
                ca * cb * sc + sa * sb * cc,
            ),
            EulerOrder::YXZ => (
                ca * cb * cc + sa * sb * sc,
                sa * cb * cc + ca * sb * sc,
                ca * sb * cc - sa * cb * sc,
                ca * cb * sc - sa * sb * cc,
            ),
            EulerOrder::YZX => (
                ca * cb * cc - sa * sb * sc,
                sa * cb * cc + ca * sb * sc,
                ca * sb * cc + sa * cb * sc,
                ca * cb * sc - sa * sb * cc,
            ),
            EulerOrder::ZXY => (
                ca * cb * cc - sa * sb * sc,
                sa * cb * cc - ca * sb * sc,
                ca * sb * cc + sa * cb * sc,
                ca * cb * sc + sa * sb * cc,
            ),
            EulerOrder::ZYX => (
                ca * cb * cc + sa * sb * sc,
                sa * cb * cc - ca * sb * sc,
                ca * sb * cc + sa * cb * sc,
                ca * cb * sc - sa * sb * cc,
            ),
        };

        quats.push(w);
        quats.push(x);
        quats.push(y);
        quats.push(z);
    }

    let quat_shape = if is_batch { vec![n, 4] } else { vec![4] };
    let quaternions = tensor_of(&quats, &quat_shape, dtype, device)?;

    Ok(Rotation {
        quaternions,
        is_batch,
    })
}

/// The number of vectors in a shape `[3]` or `[n, 3]`, and whether it has the
/// batch dimension.
fn vectors_of_3(shape: &[usize], arg: &'static str) -> Result<(usize, bool)> {
    match *shape {
        [3] => Ok((1, false)),
        [n, 3] => Ok((n, true)),
        _ => Err(Error::InvalidArgument {
            arg,
            reason: format!("Expected shape [3] or [n, 3], got {shape:?}"),
        }),
    }
}

/// The number of rotations two operands pair up to: as many of each, or one
/// used with all of the other.
fn paired<R: Runtime<DType = DType>>(r1: &Rotation<R>, r2: &Rotation<R>) -> Result<usize> {
    let count = |r: &Rotation<R>| r.quaternions.numel() / 4;
    match (count(r1), count(r2)) {
        (a, b) if a == b => Ok(a),
        (1, n) | (n, 1) => Ok(n),
        (a, b) => Err(Error::InvalidArgument {
            arg: "r2",
            reason: format!("Cannot pair {a} rotations with {b}"),
        }),
    }
}

/// Create rotation from axis-angle.
pub fn rotation_from_axis_angle_impl<R, C>(
    client: &C,
    axis: &Tensor<R>,
    angle: &Tensor<R>,
) -> Result<Rotation<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + ReduceOps<R> + RuntimeClient<R>,
{
    let axis_shape = axis.shape();
    let (n, is_batch) = vectors_of_3(axis_shape, "axis")?;
    if angle.numel() != 1 && angle.numel() != n {
        return Err(Error::InvalidArgument {
            arg: "angle",
            reason: format!("Expected 1 or {n} angles, got {:?}", angle.shape()),
        });
    }

    // Normalize axis
    let axis_norm_sq = if is_batch {
        client.sum(&client.mul(axis, axis)?, &[1], true)?
    } else {
        client.sum(&client.mul(axis, axis)?, &[0], true)?
    };
    let axis_norm = client.sqrt(&axis_norm_sq)?;
    let axis_normalized = client.div(axis, &axis_norm.broadcast_to(axis.shape())?)?;

    let axis_data: Vec<f64> = host_f64(&axis_normalized)?;
    let angle_data: Vec<f64> = host_f64(angle)?;
    let (dtype, device) = (axis.dtype(), axis.device());

    let mut quats = Vec::with_capacity(n * 4);

    for i in 0..n {
        let ax = axis_data[i * 3];
        let ay = axis_data[i * 3 + 1];
        let az = axis_data[i * 3 + 2];
        let half_angle = angle_data[i.min(angle_data.len() - 1)] / 2.0;

        let s = half_angle.sin();
        let c = half_angle.cos();

        quats.push(c);
        quats.push(ax * s);
        quats.push(ay * s);
        quats.push(az * s);
    }

    let quat_shape = if is_batch { vec![n, 4] } else { vec![4] };
    let quaternions = tensor_of(&quats, &quat_shape, dtype, device)?;

    Ok(Rotation {
        quaternions,
        is_batch,
    })
}

/// Create rotation from rotation vector.
pub fn rotation_from_rotvec_impl<R, C>(_client: &C, rotvec: &Tensor<R>) -> Result<Rotation<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + ReduceOps<R> + RuntimeClient<R>,
{
    let (n, is_batch) = vectors_of_3(rotvec.shape(), "rotvec")?;

    let rotvec_data: Vec<f64> = host_f64(rotvec)?;
    let (dtype, device) = (rotvec.dtype(), rotvec.device());

    let mut quats = Vec::with_capacity(n * 4);

    for i in 0..n {
        let offset = i * 3;
        let rx = rotvec_data[offset];
        let ry = rotvec_data[offset + 1];
        let rz = rotvec_data[offset + 2];

        let angle = (rx * rx + ry * ry + rz * rz).sqrt();

        // sin(angle / 2) / angle, which tends to a half.
        let s = if angle < 1e-10 {
            0.5
        } else {
            (angle / 2.0).sin() / angle
        };
        quats.extend([(angle / 2.0).cos(), rx * s, ry * s, rz * s]);
    }

    let quat_shape = if is_batch { vec![n, 4] } else { vec![4] };
    let quaternions = tensor_of(&quats, &quat_shape, dtype, device)?;

    Ok(Rotation {
        quaternions,
        is_batch,
    })
}

/// Convert rotation to quaternion.
pub fn rotation_as_quat_impl<R, C>(_client: &C, rot: &Rotation<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    Ok(rot.quaternions.clone())
}

/// Convert rotation to matrix.
pub fn rotation_as_matrix_impl<R, C>(_client: &C, rot: &Rotation<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let quat_data: Vec<f64> = host_f64(&rot.quaternions)?;
    let (dtype, device) = (rot.quaternions.dtype(), rot.quaternions.device());

    let n = if rot.is_batch {
        rot.quaternions.shape()[0]
    } else {
        1
    };

    let mut matrices = Vec::with_capacity(n * 9);

    for i in 0..n {
        let offset = i * 4;
        let w = quat_data[offset];
        let x = quat_data[offset + 1];
        let y = quat_data[offset + 2];
        let z = quat_data[offset + 3];

        // Rotation matrix from quaternion
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let wx = w * x;
        let wy = w * y;
        let wz = w * z;

        // Row-major order
        matrices.push(1.0 - 2.0 * (yy + zz));
        matrices.push(2.0 * (xy - wz));
        matrices.push(2.0 * (xz + wy));
        matrices.push(2.0 * (xy + wz));
        matrices.push(1.0 - 2.0 * (xx + zz));
        matrices.push(2.0 * (yz - wx));
        matrices.push(2.0 * (xz - wy));
        matrices.push(2.0 * (yz + wx));
        matrices.push(1.0 - 2.0 * (xx + yy));
    }

    let shape = if rot.is_batch {
        vec![n, 3, 3]
    } else {
        vec![3, 3]
    };

    tensor_of(&matrices, &shape, dtype, device)
}

/// The angles around x, y and z of the unit quaternion `[w, x, y, z]`.
///
/// `R = R_i(θ_i) R_j(θ_j) R_k(θ_k)` for the axes in the order given. Where the
/// middle angle is a right angle the other two turn around the same axis: the
/// last one is then 0.
fn euler_angles(q: &[f64], order: EulerOrder) -> [f64; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    let r = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];
    let (i, j, k, sign) = match order {
        EulerOrder::XYZ => (0, 1, 2, 1.0),
        EulerOrder::YZX => (1, 2, 0, 1.0),
        EulerOrder::ZXY => (2, 0, 1, 1.0),
        EulerOrder::XZY => (0, 2, 1, -1.0),
        EulerOrder::YXZ => (1, 0, 2, -1.0),
        EulerOrder::ZYX => (2, 1, 0, -1.0),
    };
    let mut angles = [0.0; 3];
    let cos = r[i][i].hypot(r[i][j]);
    angles[j] = (sign * r[i][k]).atan2(cos);
    if cos > 1e-7 {
        angles[i] = (-sign * r[j][k]).atan2(r[k][k]);
        angles[k] = (-sign * r[i][j]).atan2(r[i][i]);
    } else {
        angles[i] = (sign * r[k][j]).atan2(r[j][j]);
    }
    angles
}

/// Convert rotation to Euler angles.
pub fn rotation_as_euler_impl<R, C>(
    _client: &C,
    rot: &Rotation<R>,
    order: EulerOrder,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let quat_data: Vec<f64> = host_f64(&rot.quaternions)?;
    let (dtype, device) = (rot.quaternions.dtype(), rot.quaternions.device());

    let n = if rot.is_batch {
        rot.quaternions.shape()[0]
    } else {
        1
    };

    let mut angles = Vec::with_capacity(n * 3);

    for i in 0..n {
        angles.extend(euler_angles(&quat_data[i * 4..(i + 1) * 4], order));
    }

    let shape = if rot.is_batch { vec![n, 3] } else { vec![3] };

    tensor_of(&angles, &shape, dtype, device)
}

/// Convert rotation to rotation vector.
pub fn rotation_as_rotvec_impl<R, C>(_client: &C, rot: &Rotation<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let quat_data: Vec<f64> = host_f64(&rot.quaternions)?;
    let (dtype, device) = (rot.quaternions.dtype(), rot.quaternions.device());

    let n = if rot.is_batch {
        rot.quaternions.shape()[0]
    } else {
        1
    };

    let mut rotvecs = Vec::with_capacity(n * 3);

    for i in 0..n {
        let offset = i * 4;
        let w = quat_data[offset];
        let x = quat_data[offset + 1];
        let y = quat_data[offset + 2];
        let z = quat_data[offset + 3];

        // q and -q are one rotation; the one with w >= 0 turns by at most pi.
        let sign = if w < 0.0 { -1.0 } else { 1.0 };
        let sin_half = (x * x + y * y + z * z).sqrt();
        // angle / sin(angle / 2), which tends to 2.
        let scale = if sin_half < 1e-10 {
            2.0 * sign
        } else {
            2.0 * sin_half.atan2(w.abs()) / sin_half * sign
        };
        rotvecs.extend([x * scale, y * scale, z * scale]);
    }

    let shape = if rot.is_batch { vec![n, 3] } else { vec![3] };

    tensor_of(&rotvecs, &shape, dtype, device)
}

/// Apply rotation to vectors.
pub fn rotation_apply_impl<R, C>(
    client: &C,
    rot: &Rotation<R>,
    vectors: &Tensor<R>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    // Convert to matrix and apply
    let matrix = rotation_as_matrix_impl(client, rot)?;

    let vec_shape = vectors.shape();
    let (_, is_vec_batch) = vectors_of_3(vec_shape, "vectors")?;

    if is_vec_batch {
        // vectors: [m, 3], matrix: [3, 3] or [n, 3, 3]
        // result: [m, 3] or [n, m, 3]
        if rot.is_batch {
            // Batch rotation on batch vectors:
            // matrix: [n,3,3], vectors: [m,3] -> result: [n,m,3]
            // Strategy: compute matrix @ vectors.T -> [n,3,m], then transpose -> [n,m,3]
            //
            // Step 1: vectors [m,3] -> transpose -> [3,m] -> unsqueeze -> [1,3,m]
            //         -> broadcast_to [n,3,m]
            let n = matrix.shape()[0];
            let m = vec_shape[0];
            let vt = vectors.transpose(0, 1)?; // [3, m]
            let vt1 = vt.unsqueeze(0)?; // [1, 3, m]
            let vt_b = vt1.broadcast_to(&[n, 3, m])?.contiguous()?; // [n, 3, m]
            // Step 2: [n,3,3] @ [n,3,m] -> [n,3,m]
            let rotated = client.matmul(&matrix, &vt_b)?;
            // Step 3: [n,3,m] -> transpose last two dims -> [n,m,3]
            // Make contiguous so the returned tensor matches the layout of the
            // other rotation-apply paths (which return matmul output directly).
            return rotated.transpose(1, 2)?.contiguous();
        }
        // Single rotation, batch vectors: vectors @ matrix.T
        let matrix_t = matrix.transpose(0, 1)?;
        client.matmul(vectors, &matrix_t)
    } else {
        // Single vector: apply the active rotation R @ v, consistent with the
        // batch-vector path above (which computes `vectors @ R.T` = R @ v).
        // `matrix` is the standard rotation matrix from `rotation_as_matrix_impl`.
        // For a batch of rotations the vector meets their rows all at once.
        let rows = matrix.reshape(&[matrix.numel() / 3, 3])?;
        let v = vectors.contiguous()?.reshape(&[3, 1])?;
        let result = client.matmul(&rows, &v)?;
        if rot.is_batch {
            result.reshape(&[matrix.shape()[0], 3])
        } else {
            result.reshape(&[3])
        }
    }
}

/// Compose two rotations.
pub fn rotation_compose_impl<R, C>(
    _client: &C,
    r1: &Rotation<R>,
    r2: &Rotation<R>,
) -> Result<Rotation<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let q1_data: Vec<f64> = host_f64(&r1.quaternions)?;
    let q2_data: Vec<f64> = host_f64(&r2.quaternions)?;
    let (dtype, device) = (r1.quaternions.dtype(), r1.quaternions.device());

    let is_batch = r1.is_batch || r2.is_batch;
    let n1 = if r1.is_batch {
        r1.quaternions.shape()[0]
    } else {
        1
    };
    let n2 = if r2.is_batch {
        r2.quaternions.shape()[0]
    } else {
        1
    };
    let n = paired(r1, r2)?;

    let mut quats = Vec::with_capacity(n * 4);

    for i in 0..n {
        let i1 = (i % n1) * 4;
        let i2 = (i % n2) * 4;

        let w1 = q1_data[i1];
        let x1 = q1_data[i1 + 1];
        let y1 = q1_data[i1 + 2];
        let z1 = q1_data[i1 + 3];

        let w2 = q2_data[i2];
        let x2 = q2_data[i2 + 1];
        let y2 = q2_data[i2 + 2];
        let z2 = q2_data[i2 + 3];

        // Hamilton product
        quats.push(w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2);
        quats.push(w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2);
        quats.push(w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2);
        quats.push(w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2);
    }

    let quat_shape = if is_batch { vec![n, 4] } else { vec![4] };
    let quaternions = tensor_of(&quats, &quat_shape, dtype, device)?;

    Ok(Rotation {
        quaternions,
        is_batch,
    })
}

/// Compute inverse rotation.
pub fn rotation_inverse_impl<R, C>(_client: &C, rot: &Rotation<R>) -> Result<Rotation<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let quat_data: Vec<f64> = host_f64(&rot.quaternions)?;
    let (dtype, device) = (rot.quaternions.dtype(), rot.quaternions.device());

    let n = if rot.is_batch {
        rot.quaternions.shape()[0]
    } else {
        1
    };

    let mut quats = Vec::with_capacity(n * 4);

    for i in 0..n {
        let offset = i * 4;
        // Conjugate of unit quaternion is its inverse
        quats.push(quat_data[offset]); // w stays same
        quats.push(-quat_data[offset + 1]); // negate x
        quats.push(-quat_data[offset + 2]); // negate y
        quats.push(-quat_data[offset + 3]); // negate z
    }

    let quat_shape = if rot.is_batch { vec![n, 4] } else { vec![4] };
    let quaternions = tensor_of(&quats, &quat_shape, dtype, device)?;

    Ok(Rotation {
        quaternions,
        is_batch: rot.is_batch,
    })
}

/// Spherical linear interpolation.
pub fn rotation_slerp_impl<R, C>(
    _client: &C,
    r1: &Rotation<R>,
    r2: &Rotation<R>,
    t: f64,
) -> Result<Rotation<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let q1_data: Vec<f64> = host_f64(&r1.quaternions)?;
    let q2_data: Vec<f64> = host_f64(&r2.quaternions)?;
    let (dtype, device) = (r1.quaternions.dtype(), r1.quaternions.device());

    let is_batch = r1.is_batch || r2.is_batch;
    let n1 = if r1.is_batch {
        r1.quaternions.shape()[0]
    } else {
        1
    };
    let n2 = if r2.is_batch {
        r2.quaternions.shape()[0]
    } else {
        1
    };
    let n = paired(r1, r2)?;

    let mut quats = Vec::with_capacity(n * 4);

    for i in 0..n {
        let i1 = (i % n1) * 4;
        let i2 = (i % n2) * 4;

        let mut w1 = q1_data[i1];
        let mut x1 = q1_data[i1 + 1];
        let mut y1 = q1_data[i1 + 2];
        let mut z1 = q1_data[i1 + 3];

        let w2 = q2_data[i2];
        let x2 = q2_data[i2 + 1];
        let y2 = q2_data[i2 + 2];
        let z2 = q2_data[i2 + 3];

        // Compute dot product
        let dot = w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2;

        // If negative dot, negate one quaternion to take shorter path
        if dot < 0.0 {
            w1 = -w1;
            x1 = -x1;
            y1 = -y1;
            z1 = -z1;
        }

        // The angle from the chord, which a cosine near 1 cannot resolve.
        let chord =
            ((w2 - w1).powi(2) + (x2 - x1).powi(2) + (y2 - y1).powi(2) + (z2 - z1).powi(2)).sqrt();
        let theta = 2.0 * (chord / 2.0).min(1.0).asin();
        let (scale1, scale2) = if theta < 1e-8 {
            (1.0 - t, t)
        } else {
            let sin_theta = theta.sin();
            (
                ((1.0 - t) * theta).sin() / sin_theta,
                (t * theta).sin() / sin_theta,
            )
        };

        quats.push(scale1 * w1 + scale2 * w2);
        quats.push(scale1 * x1 + scale2 * x2);
        quats.push(scale1 * y1 + scale2 * y2);
        quats.push(scale1 * z1 + scale2 * z2);
    }

    let quat_shape = if is_batch { vec![n, 4] } else { vec![4] };
    let quaternions = tensor_of(&quats, &quat_shape, dtype, device)?;

    Ok(Rotation {
        quaternions,
        is_batch,
    })
}

/// Create identity rotation.
pub fn rotation_identity_impl<R, C>(client: &C, n: Option<usize>) -> Result<Rotation<R>>
where
    R: Runtime<DType = DType>,
    C: RuntimeClient<R>,
{
    let device = client.device();

    match n {
        None => {
            let quaternions = Tensor::<R>::from_slice(&[1.0, 0.0, 0.0, 0.0], &[4], device)?;
            Ok(Rotation {
                quaternions,
                is_batch: false,
            })
        }
        Some(count) => {
            let mut quats = Vec::with_capacity(count * 4);
            for _ in 0..count {
                quats.push(1.0);
                quats.push(0.0);
                quats.push(0.0);
                quats.push(0.0);
            }
            let quaternions = Tensor::<R>::from_slice(&quats, &[count, 4], device)?;
            Ok(Rotation {
                quaternions,
                is_batch: true,
            })
        }
    }
}

/// Create random rotation(s).
pub fn rotation_random_impl<R, C>(client: &C, n: Option<usize>) -> Result<Rotation<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + ReduceOps<R> + RandomOps<R> + RuntimeClient<R>,
{
    let count = n.unwrap_or(1);

    // Sample uniformly from SO(3) using random quaternions
    let shape = if n.is_some() { vec![count, 4] } else { vec![4] };

    // Generate random values
    let rand = client.randn(&shape, DType::F64)?;

    // Normalize to get unit quaternion
    rotation_from_quat_impl(client, &rand)
}

/// Compute rotation magnitude (angle).
pub fn rotation_magnitude_impl<R, C>(_client: &C, rot: &Rotation<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
{
    let quat_data: Vec<f64> = host_f64(&rot.quaternions)?;
    let (dtype, device) = (rot.quaternions.dtype(), rot.quaternions.device());

    let n = if rot.is_batch {
        rot.quaternions.shape()[0]
    } else {
        1
    };

    let mut angles = Vec::with_capacity(n);

    for i in 0..n {
        let offset = i * 4;
        let w = quat_data[offset];
        let x = quat_data[offset + 1];
        let y = quat_data[offset + 2];
        let z = quat_data[offset + 3];

        let axis_len = (x * x + y * y + z * z).sqrt();
        let angle = 2.0 * axis_len.atan2(w.abs());
        angles.push(angle);
    }

    let shape = if rot.is_batch { vec![n] } else { vec![] };

    tensor_of(&angles, &shape, dtype, device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    fn cpu_client() -> CpuClient {
        CpuClient::new(CpuDevice::new())
    }

    /// Asserts two f64 values are approximately equal within tolerance.
    fn assert_approx(a: f64, b: f64, tol: f64, label: &str) {
        assert!(
            (a - b).abs() < tol,
            "{}: expected {}, got {} (diff={})",
            label,
            b,
            a,
            (a - b).abs()
        );
    }

    /// Test batch rotation on batch vectors produces shape [n, m, 3] with correct values.
    ///
    /// Rotation 0: identity (quaternion [1, 0, 0, 0])
    /// Rotation 1: 90° about Z (quaternion [cos45°, 0, 0, sin45°])
    ///
    /// Vectors:
    ///   v0 = [1, 0, 0]
    ///   v1 = [0, 1, 0]
    ///   v2 = [0, 0, 1]
    ///
    /// Expected result[0, j, :] = identity applied to v_j = v_j
    /// Expected result[1, 0, :] = 90°Z applied to [1,0,0] = [0,  1, 0]
    /// Expected result[1, 1, :] = 90°Z applied to [0,1,0] = [-1, 0, 0]
    /// Expected result[1, 2, :] = 90°Z applied to [0,0,1] = [0,  0, 1]
    #[test]
    fn test_batch_rotation_batch_vectors_shape_and_values() {
        let client = cpu_client();

        let s = (std::f64::consts::FRAC_PI_4).cos(); // cos(45°) = sin(45°) for 90° rotation
        // Batch of 2 quaternions: identity, 90° about Z
        let quats = Tensor::<CpuRuntime>::from_slice(
            &[1.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, s],
            &[2, 4],
            client.device(),
        )
        .unwrap();
        let rot = rotation_from_quat_impl(&client, &quats).expect("quat");
        assert!(rot.is_batch);

        // 3 vectors: basis vectors
        let vecs = Tensor::<CpuRuntime>::from_slice(
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            &[3, 3],
            client.device(),
        )
        .unwrap();

        let result = rotation_apply_impl(&client, &rot, &vecs).expect("apply");
        let shape = result.shape();
        assert_eq!(shape, vec![2, 3, 3], "result shape should be [n, m, 3]");

        let data: Vec<f64> = result.to_vec();
        // data layout: [rotation_idx, vector_idx, component]
        // result[i, j, k] = data[i*3*3 + j*3 + k]
        let at = |i: usize, j: usize, k: usize| data[i * 9 + j * 3 + k];

        let tol = 1e-10;

        // Rotation 0 (identity): result[0,j,:] == v_j
        assert_approx(at(0, 0, 0), 1.0, tol, "R0@v0[0]");
        assert_approx(at(0, 0, 1), 0.0, tol, "R0@v0[1]");
        assert_approx(at(0, 0, 2), 0.0, tol, "R0@v0[2]");
        assert_approx(at(0, 1, 0), 0.0, tol, "R0@v1[0]");
        assert_approx(at(0, 1, 1), 1.0, tol, "R0@v1[1]");
        assert_approx(at(0, 1, 2), 0.0, tol, "R0@v1[2]");
        assert_approx(at(0, 2, 0), 0.0, tol, "R0@v2[0]");
        assert_approx(at(0, 2, 1), 0.0, tol, "R0@v2[1]");
        assert_approx(at(0, 2, 2), 1.0, tol, "R0@v2[2]");

        // Rotation 1 (90° about Z): [x,y,z] -> [-y, x, z]
        // R1 @ [1,0,0] = [0, 1, 0]
        assert_approx(at(1, 0, 0), 0.0, tol, "R1@v0[0]");
        assert_approx(at(1, 0, 1), 1.0, tol, "R1@v0[1]");
        assert_approx(at(1, 0, 2), 0.0, tol, "R1@v0[2]");
        // R1 @ [0,1,0] = [-1, 0, 0]
        assert_approx(at(1, 1, 0), -1.0, tol, "R1@v1[0]");
        assert_approx(at(1, 1, 1), 0.0, tol, "R1@v1[1]");
        assert_approx(at(1, 1, 2), 0.0, tol, "R1@v1[2]");
        // R1 @ [0,0,1] = [0, 0, 1]
        assert_approx(at(1, 2, 0), 0.0, tol, "R1@v2[0]");
        assert_approx(at(1, 2, 1), 0.0, tol, "R1@v2[1]");
        assert_approx(at(1, 2, 2), 1.0, tol, "R1@v2[2]");
    }

    /// Consistency test: result[i, j, :] from batch-on-batch must equal applying rotation i
    /// to vector j individually (single rotation, single vector path).
    #[test]
    fn test_batch_rotation_batch_vectors_consistency_with_single() {
        let client = cpu_client();

        let s = (std::f64::consts::FRAC_PI_4).cos();
        // Two rotations: identity and 90° about Z
        let quats = Tensor::<CpuRuntime>::from_slice(
            &[1.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, s],
            &[2, 4],
            client.device(),
        )
        .unwrap();
        let rot_batch = rotation_from_quat_impl(&client, &quats).expect("quat batch");

        // Two vectors
        let vectors_batch = Tensor::<CpuRuntime>::from_slice(
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[2, 3],
            client.device(),
        )
        .unwrap();

        let batch_result =
            rotation_apply_impl(&client, &rot_batch, &vectors_batch).expect("batch apply");
        let batch_data: Vec<f64> = batch_result.to_vec();
        let at = |i: usize, j: usize, k: usize| batch_data[i * 2 * 3 + j * 3 + k];

        let tol = 1e-10;

        // Check each (rotation i, vector j) pair individually
        for rot_idx in 0..2usize {
            let q_offset = rot_idx * 4;
            let quats_vec: Vec<f64> = quats.to_vec();
            let single_quat_data = &[
                quats_vec[q_offset],
                quats_vec[q_offset + 1],
                quats_vec[q_offset + 2],
                quats_vec[q_offset + 3],
            ];
            let single_quat =
                Tensor::<CpuRuntime>::from_slice(single_quat_data, &[4], client.device()).unwrap();
            let rot_single = rotation_from_quat_impl(&client, &single_quat).expect("single quat");

            for vec_idx in 0..2usize {
                let v_offset = vec_idx * 3;
                let vd: Vec<f64> = vectors_batch.to_vec();
                let single_vec = Tensor::<CpuRuntime>::from_slice(
                    &[vd[v_offset], vd[v_offset + 1], vd[v_offset + 2]],
                    &[3],
                    client.device(),
                )
                .unwrap();
                let single_result =
                    rotation_apply_impl(&client, &rot_single, &single_vec).expect("single apply");
                let sr: Vec<f64> = single_result.to_vec();

                for (k, &sr_k) in sr.iter().enumerate().take(3) {
                    assert_approx(
                        at(rot_idx, vec_idx, k),
                        sr_k,
                        tol,
                        &format!("consistency R{rot_idx}@v{vec_idx}[{k}]"),
                    );
                }
            }
        }
    }
}
