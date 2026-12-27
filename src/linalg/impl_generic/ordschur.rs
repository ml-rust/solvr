//! Ordered Schur decomposition helper.
//!
//! Reorders a real Schur form so that eigenvalues satisfying a selection
//! criterion appear in the top-left block. Uses orthogonal similarity
//! transformations (Givens rotations / 2×2 block swaps).
//!
//! # Performance note
//!
//! This algorithm extracts the Schur factors to CPU for sequential
//! reordering (bubble-sort of diagonal blocks with Givens rotations).
//! Each swap depends on the previous one, so GPU parallelism cannot help.
//! Prefer `CpuRuntime` for matrix equation solvers — GPU transfers add
//! overhead with no computational benefit at typical problem sizes.
use crate::DType;
use crate::common::host_vec;

use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::error::{Error, Result};
use numr::ops::{MatmulOps, ScalarOps, ShapeOps, TensorOps, UtilityOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

/// Selection criterion for eigenvalue reordering.
#[derive(Debug, Clone, Copy)]
pub enum EigenvalueSelector {
    /// Select eigenvalues with negative real part (for continuous-time stability).
    LeftHalfPlane,
    /// Select eigenvalues inside the unit circle (for discrete-time stability).
    InsideUnitCircle,
}

/// Result of ordered Schur decomposition.
pub struct OrderedSchur<R: Runtime<DType = DType>> {
    /// Orthogonal matrix Z (reordered).
    pub z: Tensor<R>,
    /// Upper quasi-triangular T (reordered).
    pub t: Tensor<R>,
    /// Number of selected eigenvalues in top-left block.
    pub num_selected: usize,
}

/// Reorder a real Schur decomposition so that selected eigenvalues
/// appear in the top-left block.
///
/// Given T = Z^T A Z (Schur form), computes orthogonal Q such that
/// T' = Q^T T Q has selected eigenvalues in positions 0..num_selected.
/// Returns updated Z' = Z Q and T'.
pub fn ordschur_impl<R, C>(
    _client: &C,
    z: &Tensor<R>,
    t: &Tensor<R>,
    selector: EigenvalueSelector,
) -> Result<OrderedSchur<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R>
        + ScalarOps<R>
        + ShapeOps<R>
        + MatmulOps<R>
        + UtilityOps<R>
        + LinearAlgebraAlgorithms<R>
        + RuntimeClient<R>,
{
    let shape = t.shape();
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(Error::InvalidArgument {
            arg: "t",
            reason: "ordschur requires square matrix".into(),
        });
    }
    let n = shape[0];
    if n == 0 {
        return Ok(OrderedSchur {
            z: z.clone(),
            t: t.clone(),
            num_selected: 0,
        });
    }

    // Extract T to CPU for the sequential reordering.
    // This is acceptable: ordschur is O(n^3) sequential Givens rotations
    // on small matrices (typically 2n×2n for ARE, n≤100 in practice).
    let mut t_data = host_vec::<f64, _>(t)?;
    let mut z_data = host_vec::<f64, _>(z)?;

    // Identify block structure and eigenvalues of the quasi-triangular T.
    // Diagonal: 1×1 blocks (real eigenvalues) or 2×2 blocks (complex conjugate pairs).
    let mut block_sizes = Vec::new();
    let mut i = 0;
    while i < n {
        if i + 1 < n && t_data[(i + 1) * n + i] != 0.0 {
            block_sizes.push(2);
            i += 2;
        } else {
            block_sizes.push(1);
            i += 1;
        }
    }

    // For each block, determine if its eigenvalue(s) are "selected".
    let is_selected = |t_data: &[f64], pos: usize, size: usize| -> bool {
        if size == 1 {
            let lambda = t_data[pos * n + pos];
            match selector {
                EigenvalueSelector::LeftHalfPlane => lambda < 0.0,
                EigenvalueSelector::InsideUnitCircle => lambda.abs() < 1.0,
            }
        } else {
            // 2×2 block: eigenvalues are a ± bi
            let a11 = t_data[pos * n + pos];
            let a12 = t_data[pos * n + pos + 1];
            let a21 = t_data[(pos + 1) * n + pos];
            let a22 = t_data[(pos + 1) * n + pos + 1];
            let real_part = (a11 + a22) / 2.0;
            let det = a11 * a22 - a12 * a21;
            match selector {
                EigenvalueSelector::LeftHalfPlane => real_part < 0.0,
                EigenvalueSelector::InsideUnitCircle => det.abs() < 1.0,
            }
        }
    };

    // Bubble sort: move selected blocks to top-left using orthogonal swaps.
    // Build list of (position, block_size, selected).
    let mut blocks: Vec<(usize, usize, bool)> = Vec::new();
    let mut pos = 0;
    for &sz in &block_sizes {
        let sel = is_selected(&t_data, pos, sz);
        blocks.push((pos, sz, sel));
        pos += sz;
    }

    // Repeatedly scan and swap adjacent blocks if an unselected block
    // precedes a selected block.
    let mut swapped = true;
    while swapped {
        swapped = false;
        let mut idx = 0;
        while idx + 1 < blocks.len() {
            if !blocks[idx].2 && blocks[idx + 1].2 {
                // Swap block[idx] (unselected) with block[idx+1] (selected).
                let p = blocks[idx].0;
                let s1 = blocks[idx].1;
                let s2 = blocks[idx + 1].1;
                swap_blocks(&mut t_data, &mut z_data, n, p, s1, s2)?;
                // Update positions after swap.
                blocks[idx] = (p, s2, true);
                blocks[idx + 1] = (p + s2, s1, false);
                swapped = true;
            }
            idx += 1;
        }
    }

    let num_selected_size: usize = blocks.iter().filter(|b| b.2).map(|b| b.1).sum();

    let device = t.device();
    let t_out = Tensor::from_slice(&t_data, &[n, n], device)?;
    let z_out = Tensor::from_slice(&z_data, &[n, n], device)?;

    Ok(OrderedSchur {
        z: z_out,
        t: t_out,
        num_selected: num_selected_size,
    })
}

/// Swap the diagonal block of size `s1` at `p` with the one of size `s2` below it.
///
/// With `T11 X - X T22 = -T12`, the columns of `[X; I]` span the subspace that
/// belongs to `T22`. The orthogonal factor of their QR decomposition moves it
/// first.
fn swap_blocks(
    t: &mut [f64],
    z: &mut [f64],
    n: usize,
    p: usize,
    s1: usize,
    s2: usize,
) -> Result<()> {
    let block = Block { n, p, s1, s2 };
    let mut m = vec![vec![0.0; s1 * s2 + 1]; s1 * s2];
    block.sylvester(t, &mut m, 0, 0);
    let x = solve_dense(m)?;
    for (v, beta) in block.reflections(&x) {
        reflect_rows(t, n, p, &v, beta);
        reflect_columns(t, n, p, &v, beta);
        reflect_columns(z, n, p, &v, beta);
    }
    block.clear(t);
    Ok(())
}

/// [`swap_blocks`] for the pair `(S, T)` of a QZ decomposition.
///
/// With `S11 X - Y S22 = -S12` and `T11 X - Y T22 = -T12`, `[X; I]` gives the
/// transformation of the columns and `[Y; I]` that of the rows.
fn swap_pair_blocks(
    [s, t]: [&mut [f64]; 2],
    [q, z]: [&mut [f64]; 2],
    n: usize,
    (p, s1, s2): (usize, usize, usize),
) -> Result<()> {
    let block = Block { n, p, s1, s2 };
    let size = s1 * s2;
    let mut m = vec![vec![0.0; 2 * size + 1]; 2 * size];
    block.sylvester(s, &mut m[..size], 0, size);
    block.sylvester(t, &mut m[size..], 0, size);
    let xy = solve_dense(m)?;
    for (v, beta) in block.reflections(&xy[..size]) {
        for matrix in [&mut *s, &mut *t, &mut *z] {
            reflect_columns(matrix, n, p, &v, beta);
        }
    }
    for (v, beta) in block.reflections(&xy[size..]) {
        reflect_rows(s, n, p, &v, beta);
        reflect_rows(t, n, p, &v, beta);
        reflect_columns(q, n, p, &v, beta);
    }
    block.clear(s);
    block.clear(t);
    // The diagonal blocks of T are full now. Turn their columns back.
    for (at, size) in [(p, s2), (p + s2, s1)] {
        if size == 2 {
            let (x, y) = (t[(at + 1) * n + at + 1], t[(at + 1) * n + at]);
            let r = x.hypot(y);
            if r > 0.0 {
                let (cs, sn) = (x / r, -y / r);
                for matrix in [&mut *s, &mut *t, &mut *z] {
                    for row in matrix.chunks_exact_mut(n) {
                        let (x, y) = (row[at], row[at + 1]);
                        row[at] = cs * x + sn * y;
                        row[at + 1] = cs * y - sn * x;
                    }
                }
                t[(at + 1) * n + at] = 0.0;
            }
        }
    }
    Ok(())
}

/// Two neighbouring diagonal blocks, of sizes `s1` and `s2` from `p` on, in a
/// matrix of size `n`.
struct Block {
    n: usize,
    p: usize,
    s1: usize,
    s2: usize,
}

impl Block {
    /// Add the equations `A11 X - Y A22 = -A12` to `m`, with the unknowns X from
    /// column `x` on and Y from `y` on, row by row.
    fn sylvester(&self, a: &[f64], m: &mut [Vec<f64>], x: usize, y: usize) {
        let at = |i: usize, j: usize| a[(self.p + i) * self.n + self.p + j];
        for (row, m) in m.iter_mut().enumerate() {
            let (i, j) = (row / self.s2, row % self.s2);
            for k in 0..self.s1 {
                m[x + k * self.s2 + j] += at(i, k);
            }
            for k in 0..self.s2 {
                m[y + i * self.s2 + k] -= at(self.s1 + k, self.s1 + j);
            }
            if let Some(rhs) = m.last_mut() {
                *rhs = -at(i, self.s1 + j);
            }
        }
    }

    /// The reflections `I - beta v vᵀ` of the QR decomposition of `[X; I]`.
    fn reflections(&self, x: &[f64]) -> Vec<(Vec<f64>, f64)> {
        let mut columns: Vec<Vec<f64>> = (0..self.s2)
            .map(|j| {
                let mut column: Vec<f64> = (0..self.s1).map(|i| x[i * self.s2 + j]).collect();
                column.extend((0..self.s2).map(|i| f64::from(i == j)));
                column
            })
            .collect();
        let mut out = Vec::with_capacity(self.s2);
        for j in 0..self.s2 {
            let mut v = columns[j].clone();
            v[..j].fill(0.0);
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt().copysign(v[j]);
            v[j] += norm;
            let beta = 1.0 / (norm * v[j]);
            for column in &mut columns[j + 1..] {
                let dot: f64 = v.iter().zip(column.iter()).map(|(v, c)| v * c).sum();
                column
                    .iter_mut()
                    .zip(&v)
                    .for_each(|(c, v)| *c -= beta * dot * v);
            }
            out.push((v, beta));
        }
        out
    }

    /// Set what the swap made zero, up to rounding, to 0.
    fn clear(&self, a: &mut [f64]) {
        for i in self.s2..self.s1 + self.s2 {
            for j in 0..self.s2 {
                a[(self.p + i) * self.n + self.p + j] = 0.0;
            }
        }
    }
}

fn reflect_rows(a: &mut [f64], n: usize, p: usize, v: &[f64], beta: f64) {
    for col in 0..n {
        let dot: f64 = v
            .iter()
            .enumerate()
            .map(|(i, v)| v * a[(p + i) * n + col])
            .sum();
        for (i, v) in v.iter().enumerate() {
            a[(p + i) * n + col] -= beta * dot * v;
        }
    }
}

fn reflect_columns(a: &mut [f64], n: usize, p: usize, v: &[f64], beta: f64) {
    for row in a.chunks_exact_mut(n) {
        let part = &mut row[p..p + v.len()];
        let dot: f64 = v.iter().zip(part.iter()).map(|(v, x)| v * x).sum();
        part.iter_mut()
            .zip(v)
            .for_each(|(x, v)| *x -= beta * dot * v);
    }
}

/// Solve the equations `m`, whose last column is the right-hand side.
fn solve_dense(mut m: Vec<Vec<f64>>) -> Result<Vec<f64>> {
    let n = m.len();
    let scale = m
        .iter()
        .flat_map(|r| &r[..n])
        .fold(0.0f64, |m, v| m.max(v.abs()));
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| m[i][k].abs().total_cmp(&m[j][k].abs()))
            .unwrap_or(k);
        m.swap(k, pivot);
        if m[k][k].abs() <= f64::EPSILON * scale {
            return Err(Error::InvalidArgument {
                arg: "t",
                reason: "reordering: two blocks to swap share an eigenvalue".into(),
            });
        }
        let row = m[k].clone();
        for (i, other) in m.iter_mut().enumerate() {
            if i != k {
                let factor = other[k] / row[k];
                other
                    .iter_mut()
                    .zip(&row)
                    .for_each(|(o, r)| *o -= factor * r);
            }
        }
    }
    Ok((0..n).map(|k| m[k][n] / m[k][k]).collect())
}

/// A generalized Schur (QZ) decomposition `A = Q S Zᵀ`, `B = Q T Zᵀ` with the
/// selected generalized eigenvalues in the top-left block.
///
/// The generalized eigenvalues are α_i / β_i where α = diag(S) and β = diag(T).
pub struct OrderedQZ<R: Runtime<DType = DType>> {
    pub q: Tensor<R>,
    pub z: Tensor<R>,
    pub s: Tensor<R>,
    pub t: Tensor<R>,
    pub num_selected: usize,
}

/// Reorder generalized Schur form for stable eigenvalues.
pub fn ordqz_impl<R, C>(
    _client: &C,
    q: &Tensor<R>,
    z: &Tensor<R>,
    s: &Tensor<R>,
    t: &Tensor<R>,
    selector: EigenvalueSelector,
) -> Result<OrderedQZ<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R>
        + ScalarOps<R>
        + ShapeOps<R>
        + MatmulOps<R>
        + UtilityOps<R>
        + LinearAlgebraAlgorithms<R>
        + RuntimeClient<R>,
{
    let shape = s.shape();
    if shape.len() != 2 || shape[0] != shape[1] {
        return Err(Error::InvalidArgument {
            arg: "s",
            reason: "ordqz requires square matrix".into(),
        });
    }
    let n = shape[0];
    if n == 0 {
        return Ok(OrderedQZ {
            q: q.clone(),
            z: z.clone(),
            s: s.clone(),
            t: t.clone(),
            num_selected: 0,
        });
    }

    let mut s_data = host_vec::<f64, _>(s)?;
    let mut t_data = host_vec::<f64, _>(t)?;
    let mut q_data = host_vec::<f64, _>(q)?;
    let mut z_data = host_vec::<f64, _>(z)?;

    // Identify blocks and selection
    let mut block_sizes = Vec::new();
    let mut i = 0;
    while i < n {
        if i + 1 < n && s_data[(i + 1) * n + i] != 0.0 {
            block_sizes.push(2);
            i += 2;
        } else {
            block_sizes.push(1);
            i += 1;
        }
    }

    let is_selected = |s_data: &[f64], t_data: &[f64], pos: usize, size: usize| -> bool {
        if size == 1 {
            let alpha = s_data[pos * n + pos];
            let beta = t_data[pos * n + pos];
            if beta == 0.0 {
                return false; // infinite eigenvalue
            }
            let lambda = alpha / beta;
            match selector {
                EigenvalueSelector::LeftHalfPlane => lambda < 0.0,
                EigenvalueSelector::InsideUnitCircle => lambda.abs() < 1.0,
            }
        } else {
            // 2×2 block: generalized eigenvalue from det
            let s11 = s_data[pos * n + pos];
            let s12 = s_data[pos * n + pos + 1];
            let s21 = s_data[(pos + 1) * n + pos];
            let s22 = s_data[(pos + 1) * n + pos + 1];
            let t11 = t_data[pos * n + pos];
            let t12 = t_data[pos * n + pos + 1];
            let t22 = t_data[(pos + 1) * n + pos + 1];
            // The pair is that of S T⁻¹, and T is triangular. A block with a
            // singular T has no complex pair.
            let trace = s11 / t11 + (s22 - s21 * t12 / t11) / t22;
            let det = (s11 * s22 - s12 * s21) / (t11 * t22);
            match selector {
                EigenvalueSelector::LeftHalfPlane => trace < 0.0,
                EigenvalueSelector::InsideUnitCircle => det.abs() < 1.0,
            }
        }
    };

    // Build block list
    let mut blocks: Vec<(usize, usize, bool)> = Vec::new();
    let mut pos = 0;
    for &sz in &block_sizes {
        let sel = is_selected(&s_data, &t_data, pos, sz);
        blocks.push((pos, sz, sel));
        pos += sz;
    }

    // Bubble sort selected blocks to top
    let mut swapped = true;
    while swapped {
        swapped = false;
        let mut idx = 0;
        while idx + 1 < blocks.len() {
            if !blocks[idx].2 && blocks[idx + 1].2 {
                let p = blocks[idx].0;
                let s1 = blocks[idx].1;
                let s2 = blocks[idx + 1].1;
                swap_pair_blocks(
                    [&mut s_data, &mut t_data],
                    [&mut q_data, &mut z_data],
                    n,
                    (p, s1, s2),
                )?;
                blocks[idx] = (p, s2, true);
                blocks[idx + 1] = (p + s2, s1, false);
                swapped = true;
            }
            idx += 1;
        }
    }

    let num_selected: usize = blocks.iter().filter(|b| b.2).map(|b| b.1).sum();
    let device = s.device();

    Ok(OrderedQZ {
        q: Tensor::from_slice(&q_data, &[n, n], device)?,
        z: Tensor::from_slice(&z_data, &[n, n], device)?,
        s: Tensor::from_slice(&s_data, &[n, n], device)?,
        t: Tensor::from_slice(&t_data, &[n, n], device)?,
        num_selected,
    })
}
