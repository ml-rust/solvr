//! Bartels-Stewart algorithm for the Sylvester equation AX + XB = C.
//!
//! 1. Compute real Schur decompositions: A = U T_A U^T, B = V T_B V^T
//! 2. Transform: F = U^T C V
//! 3. Solve column-by-column: (T_A + t_bj I) y_j = f_j - Σ_{k<j} t_bkj y_k
//! 4. Back-transform: X = U Y V^T
//!
//! # Performance note
//!
//! Step 3 extracts the quasi-triangular factors to CPU for sequential
//! column back-substitution — each column depends on all previous columns.
//! Prefer `CpuRuntime` for this solver — GPU transfers add overhead with
//! no computational benefit for inherently sequential back-substitution.

use crate::common::host_vec;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::error::{Error, Result};
use numr::ops::{MatmulOps, ScalarOps, ShapeOps, TensorOps, UnaryOps, UtilityOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Solve the Sylvester equation AX + XB = C using Bartels-Stewart.
///
/// A is n×n, B is m×m, C is n×m. Returns X (n×m).
pub fn sylvester_impl<R, C>(
    client: &C,
    a: &Tensor<R>,
    b: &Tensor<R>,
    c: &Tensor<R>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R>
        + ScalarOps<R>
        + ShapeOps<R>
        + UnaryOps<R>
        + MatmulOps<R>
        + UtilityOps<R>
        + LinearAlgebraAlgorithms<R>
        + RuntimeClient<R>,
{
    let a_shape = a.shape();
    let b_shape = b.shape();
    let c_shape = c.shape();

    // Validate dimensions
    if a_shape.len() != 2 || a_shape[0] != a_shape[1] {
        return Err(Error::InvalidArgument {
            arg: "a",
            reason: "Sylvester: A must be square".into(),
        });
    }
    if b_shape.len() != 2 || b_shape[0] != b_shape[1] {
        return Err(Error::InvalidArgument {
            arg: "b",
            reason: "Sylvester: B must be square".into(),
        });
    }
    let na = a_shape[0];
    let mb = b_shape[0];
    if c_shape != [na, mb] {
        return Err(Error::InvalidArgument {
            arg: "c",
            reason: format!("Sylvester: C must be {}×{}, got {:?}", na, mb, c_shape),
        });
    }

    let dtype = a.dtype();
    if dtype != DType::F32 && dtype != DType::F64 {
        return Err(Error::UnsupportedDType {
            dtype,
            op: "solve_sylvester",
        });
    }

    // Step 1: Schur decompositions
    let schur_a = client.schur_decompose(a)?;
    let schur_b = client.schur_decompose(b)?;

    let u = &schur_a.z; // n×n orthogonal
    let ta = &schur_a.t; // n×n upper quasi-triangular
    let v = &schur_b.z; // m×m orthogonal
    let tb = &schur_b.t; // m×m upper quasi-triangular

    // Step 2: F = U^T C V
    let ut = u.transpose(0, 1)?;
    let f = client.matmul(&client.matmul(&ut, c)?, v)?;

    // Step 3: Solve column by column in the transformed space.
    // (T_A + t_bj·I) y_j = f_j - Σ_{k<j} t_bkj · y_k
    //
    // T_B is upper quasi-triangular, so we process columns left-to-right.
    // For 2×2 blocks on diagonal of T_B, we solve a coupled 2n×2n system.
    //
    // We extract to CPU for this sequential column solve since it's inherently
    // serial and n is typically small for control problems.
    let ta_data = host_vec::<f64, _>(ta)?;
    let tb_data = host_vec::<f64, _>(tb)?;
    let f_data = host_vec::<f64, _>(&f)?;
    let mut y_data = vec![0.0f64; na * mb];

    let mut j = 0;
    while j < mb {
        let width = block_at(&tb_data, mb, j);
        // The columns of this block: F - Σ_{k<j} y_k t_kj
        let mut rhs = vec![0.0f64; na * width];
        for i in 0..na {
            for w in 0..width {
                let mut sum = f_data[i * mb + j + w];
                for k in 0..j {
                    sum -= tb_data[k * mb + j + w] * y_data[i * mb + k];
                }
                rhs[i * width + w] = sum;
            }
        }
        let shift: Vec<f64> = (0..width * width)
            .map(|at| tb_data[(j + at / width) * mb + j + at % width])
            .collect();
        solve_columns(&ta_data, na, &shift, width, &mut rhs)?;
        for i in 0..na {
            y_data[i * mb + j..][..width].copy_from_slice(&rhs[i * width..][..width]);
        }
        j += width;
    }

    // Step 4: X = U Y V^T
    let device = a.device();
    let y = Tensor::from_slice(&y_data, &[na, mb], device)?;
    let vt = v.transpose(0, 1)?;
    client.matmul(&client.matmul(u, &y)?, &vt)
}

/// The size of the diagonal block that starts at `at` in a quasi-triangular matrix.
fn block_at(t: &[f64], n: usize, at: usize) -> usize {
    1 + usize::from(at + 1 < n && t[(at + 1) * n + at] != 0.0)
}

/// Solve `T Y + Y S = F` for the few columns of one block `S` of size `width`,
/// `T` upper quasi-triangular. `y` holds F and becomes Y.
fn solve_columns(t: &[f64], n: usize, s: &[f64], width: usize, y: &mut [f64]) -> Result<()> {
    let size = t.iter().chain(s).fold(0.0f64, |m, v| m.max(v.abs()));
    let mut end = n;
    while end > 0 {
        let height = 1 + usize::from(end > 1 && t[(end - 1) * n + end - 2] != 0.0);
        let top = end - height;
        // The unknowns are the height x width elements of this block row.
        let unknowns = height * width;
        let mut m = [[0.0f64; 5]; 4];
        for (at, row) in m.iter_mut().enumerate().take(unknowns) {
            let (i, w) = (at / width, at % width);
            let mut rhs = y[(top + i) * width + w];
            for k in end..n {
                rhs -= t[(top + i) * n + k] * y[k * width + w];
            }
            for j in 0..height {
                row[j * width + w] += t[(top + i) * n + top + j];
            }
            for v in 0..width {
                row[i * width + v] += s[v * width + w];
            }
            row[4] = rhs;
        }
        let x = solve_small(&mut m, unknowns, size)?;
        y[top * width..end * width].copy_from_slice(&x[..unknowns]);
        end = top;
    }
    Ok(())
}

/// Solve the first `n` equations of `m`, whose last column is the right-hand side.
fn solve_small(m: &mut [[f64; 5]; 4], n: usize, size: f64) -> Result<[f64; 4]> {
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| m[i][k].abs().total_cmp(&m[j][k].abs()))
            .unwrap_or(k);
        m.swap(k, pivot);
        if m[k][k].abs() <= 4.0 * f64::EPSILON * size {
            return Err(Error::InvalidArgument {
                arg: "b",
                reason: "Sylvester: A and -B share an eigenvalue, so no single solution exists"
                    .into(),
            });
        }
        let row = m[k];
        for below in m.iter_mut().take(n).skip(k + 1) {
            let factor = below[k] / row[k];
            below
                .iter_mut()
                .zip(row)
                .for_each(|(b, r)| *b -= factor * r);
        }
    }
    let mut x = [0.0; 4];
    for k in (0..n).rev() {
        let known: f64 = (k + 1..n).map(|j| m[k][j] * x[j]).sum();
        x[k] = (m[k][4] - known) / m[k][k];
    }
    Ok(x)
}
