//! Sparse stencil assembly for finite difference methods.
//!
//! One assembler covers every dimension and every mix of boundary conditions.
//! Stencil assembly is a one-time setup cost at API boundary.
use crate::DType;

use numr::error::Result;
use numr::runtime::Runtime;
use numr::sparse::CsrData;
use numr::tensor::Tensor;

use super::boundary::{GridBoundary, SideBc};

/// The operator `-nabla^2` on a uniform grid, before boundary values are used.
///
/// A flux `du/dn = g` enters through a ghost node: the boundary row gets
/// `2/h^2` on the diagonal, `-2/h^2` towards its inner neighbour and `2g/h` on
/// the right-hand side.
pub struct Stencil {
    /// Number of nodes.
    pub n: usize,
    /// Value of each node that a Dirichlet side holds.
    pub fixed: Vec<Option<f64>>,
    /// Right-hand side that the fluxes contribute.
    pub flux: Vec<f64>,
    /// Share of a full cell that belongs to each node: half per Neumann side.
    /// Rows scaled with it form a symmetric matrix.
    pub share: Vec<f64>,
    /// `(row, column, value)` of the free nodes, columns of fixed ones included.
    entries: Vec<(usize, usize, f64)>,
}

impl Stencil {
    /// Assemble the operator for `dims` nodes at distances `steps`.
    ///
    /// The node of a grid index is its row-major position. Every axis needs at
    /// least 3 nodes.
    pub fn new(dims: &[usize], steps: &[f64], boundary: &GridBoundary) -> Self {
        let n: usize = dims.iter().product();
        let strides: Vec<usize> = (0..dims.len())
            .map(|a| dims[a + 1..].iter().product())
            .collect();
        let at = |node: usize, axis: usize| node / strides[axis] % dims[axis];
        // Position of a node among the nodes of a side of `axis`.
        let on_side = |node: usize, axis: usize| {
            node / (strides[axis] * dims[axis]) * strides[axis] + node % strides[axis]
        };

        let mut fixed = vec![None; n];
        for &(axis, end) in &boundary.order {
            if let SideBc::Dirichlet(values) = &boundary.sides[axis][end] {
                let edge = end * (dims[axis] - 1);
                for node in (0..n).filter(|&node| at(node, axis) == edge) {
                    fixed[node] = Some(values[on_side(node, axis)]);
                }
            }
        }

        let mut flux = vec![0.0; n];
        let mut share = vec![1.0; n];
        let mut entries = Vec::with_capacity((2 * dims.len() + 1) * n);
        for node in 0..n {
            if fixed[node].is_some() {
                continue;
            }
            let mut centre = 0.0;
            for axis in 0..dims.len() {
                let (h, stride) = (steps[axis], strides[axis]);
                let (i, last) = (at(node, axis), dims[axis] - 1);
                let weight = 1.0 / (h * h);
                centre += 2.0 * weight;
                let inner = [
                    (i > 0).then(|| node.wrapping_sub(stride)),
                    (i < last).then_some(node + stride),
                ];
                for end in 0..2 {
                    match (inner[end], &boundary.sides[axis][end]) {
                        (Some(next), _) => entries.push((node, next, -weight)),
                        (None, SideBc::Neumann(g)) => {
                            // The ghost node mirrors the inner neighbour.
                            if let Some(next) = inner[1 - end] {
                                entries.push((node, next, -weight));
                            }
                            flux[node] += 2.0 * g[on_side(node, axis)] / h;
                            share[node] *= 0.5;
                        }
                        (None, _) => {
                            let next = if end == 0 {
                                node + last * stride
                            } else {
                                node - last * stride
                            };
                            entries.push((node, next, -weight));
                        }
                    }
                }
            }
            entries.push((node, node, centre));
        }
        Self {
            n,
            fixed,
            flux,
            share,
            entries,
        }
    }

    /// Whether some node has a given value. Without one, solutions of the
    /// steady problem are only defined up to a constant.
    pub fn is_anchored(&self) -> bool {
        self.fixed.iter().any(Option::is_some)
    }

    /// The system `A u = b` of `-nabla^2 u = f`, symmetric positive definite.
    ///
    /// Fixed nodes have identity rows and their values move to the right-hand
    /// side. Without fixed nodes, the first one is held at zero after the mean
    /// of the source and the fluxes was removed, since no solution balances it.
    pub fn steady<R: Runtime<DType = DType>>(
        &self,
        f: &[f64],
        device: &R::Device,
    ) -> Result<(CsrData<R>, Tensor<R>)> {
        let mut rhs: Vec<f64> = (0..self.n)
            .map(|i| self.share[i] * (f[i] + self.flux[i]))
            .collect();
        let mut fixed = self.fixed.clone();
        if !self.is_anchored() {
            let mean = rhs.iter().sum::<f64>() / self.share.iter().sum::<f64>();
            for (r, s) in rhs.iter_mut().zip(&self.share) {
                *r -= mean * s;
            }
            fixed[0] = Some(0.0);
        }
        let mut entries = Vec::with_capacity(self.entries.len() + self.n);
        for &(row, column, value) in &self.entries {
            if fixed[row].is_some() {
                continue;
            }
            let value = value * self.share[row];
            match fixed[column] {
                Some(held) => rhs[row] -= value * held,
                None => entries.push((row, column, value)),
            }
        }
        for (i, held) in fixed.iter().enumerate() {
            if let Some(held) = held {
                rhs[i] = *held;
                entries.push((i, i, 1.0));
            }
        }
        Ok((
            to_csr(entries, self.n, device)?,
            Tensor::from_slice(&rhs, &[self.n], device)?,
        ))
    }

    /// `L` and `g` such that `nabla^2 u = L u + g` at the free nodes. Both are
    /// zero at the fixed ones.
    pub fn laplacian<R: Runtime<DType = DType>>(
        &self,
        device: &R::Device,
    ) -> Result<(CsrData<R>, Vec<f64>)> {
        let mut offset = self.flux.clone();
        let mut entries = Vec::with_capacity(self.entries.len());
        for &(row, column, value) in &self.entries {
            match self.fixed[column] {
                Some(held) => offset[row] -= value * held,
                None => entries.push((row, column, -value)),
            }
        }
        Ok((to_csr(entries, self.n, device)?, offset))
    }
}

/// Build a square CSR matrix, adding up repeated entries.
pub(super) fn to_csr<R: Runtime<DType = DType>>(
    mut entries: Vec<(usize, usize, f64)>,
    n: usize,
    device: &R::Device,
) -> Result<CsrData<R>> {
    entries.sort_by_key(|e| (e.0, e.1));
    entries.dedup_by(|next, kept| {
        let same = (next.0, next.1) == (kept.0, kept.1);
        if same {
            kept.2 += next.2;
        }
        same
    });
    let mut row_ptrs = vec![0i64; n + 1];
    for e in &entries {
        row_ptrs[e.0 + 1] += 1;
    }
    for i in 0..n {
        row_ptrs[i + 1] += row_ptrs[i];
    }
    let nnz = entries.len();
    let columns: Vec<i64> = entries.iter().map(|e| e.1 as i64).collect();
    let values: Vec<f64> = entries.iter().map(|e| e.2).collect();
    CsrData::new(
        Tensor::from_slice(&row_ptrs, &[n + 1], device)?,
        Tensor::from_slice(&columns, &[nnz], device)?,
        Tensor::from_slice(&values, &[nnz], device)?,
        [n, n],
    )
}
