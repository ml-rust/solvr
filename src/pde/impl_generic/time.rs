//! Heat and wave equations by the method of lines, shared by every dimension.
use crate::DType;
use crate::common::host_f64;

use numr::error::Result;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::sparse::{SparseOps, SparseTensor};
use numr::tensor::Tensor;

use crate::integrate::{IntegrationAlgorithms, ODEOptions, ODEResultTensor};
use crate::pde::error::{PdeError, PdeResult};
use crate::pde::types::{BoundarySpec, TimeDependentOptions, TimeResult};

use super::boundary::read_boundary;
use super::stencil::Stencil;

/// Refuse grids that the stencils do not fit.
pub(super) fn check_axes(dims: &[usize], steps: &[f64]) -> PdeResult<()> {
    if dims.iter().any(|&d| d < 3) {
        return Err(PdeError::InvalidGrid {
            context: format!("every axis needs at least 3 nodes, got {dims:?}"),
        });
    }
    if steps.iter().any(|h| !(*h > 0.0 && h.is_finite())) {
        return Err(PdeError::InvalidGrid {
            context: format!("the spacings must be positive, got {steps:?}"),
        });
    }
    Ok(())
}

/// The values of a field with one entry per node.
pub(super) fn grid_values<R: Runtime<DType = DType>>(
    t: &Tensor<R>,
    dims: &[usize],
    name: &str,
) -> PdeResult<Vec<f64>> {
    let values = host_f64(t)?;
    if values.len() != dims.iter().product::<usize>() {
        return Err(PdeError::InvalidParameter {
            parameter: name.to_string(),
            message: format!("shape {:?} does not fit the grid {dims:?}", t.shape()),
        });
    }
    Ok(values)
}

/// `d^k u / dt^k = factor * nabla^2 u + source` with `k = 1`, or `k = 2` when
/// the initial rate `v0` is given.
pub(super) struct Evolution<'a, R: Runtime<DType = DType>> {
    pub dims: &'a [usize],
    pub steps: &'a [f64],
    pub u0: &'a Tensor<R>,
    pub v0: Option<&'a Tensor<R>>,
    pub factor: f64,
    pub source: Option<&'a Tensor<R>>,
    pub boundary: &'a [BoundarySpec<R>],
    pub time: &'a TimeDependentOptions,
    pub tolerances: [f64; 2],
}

impl<R: Runtime<DType = DType>> Evolution<'_, R> {
    /// Integrate in time. Nodes on a Dirichlet side hold its values from the
    /// start on, whatever the initial field says there.
    pub fn solve<C>(&self, client: &C) -> PdeResult<TimeResult<R>>
    where
        R::Client: SparseOps<R>,
        C: TensorOps<R> + ScalarOps<R> + IntegrationAlgorithms<R> + RuntimeClient<R>,
    {
        let device = client.device();
        check_axes(self.dims, self.steps)?;
        if let Some(dt) = self.time.dt
            && !(dt > 0.0 && dt.is_finite())
        {
            return Err(PdeError::InvalidParameter {
                parameter: "dt".to_string(),
                message: format!("must be positive, got {dt}"),
            });
        }
        let stencil = Stencil::new(
            self.dims,
            self.steps,
            &read_boundary(self.boundary, self.dims)?,
        );
        let n = stencil.n;
        let (laplacian, offset) = stencil.laplacian::<R>(device)?;
        let laplacian = SparseTensor::Csr(laplacian);

        // What does not depend on u, zero at the fixed nodes.
        let source = match self.source {
            Some(s) => grid_values(s, self.dims, "source")?,
            None => vec![0.0; n],
        };
        let mut u0 = grid_values(self.u0, self.dims, "u0")?;
        let mut constant = vec![0.0; n];
        for i in 0..n {
            match stencil.fixed[i] {
                Some(held) => u0[i] = held,
                None => constant[i] = self.factor * offset[i] + source[i],
            }
        }
        let constant = Tensor::<R>::from_slice(&constant, &[n], device)?;
        let push = |u: &Tensor<R>| -> Result<Tensor<R>> {
            let spread = client.mul_scalar(&laplacian.spmv(u)?, self.factor)?;
            client.add(&spread, &constant)
        };

        let options = ODEOptions {
            rtol: self.tolerances[0],
            atol: self.tolerances[1],
            max_steps: 100_000,
            h0: self.time.dt,
            max_step: self.time.dt,
            ..Default::default()
        };
        let span = self.time.t_span;
        let solved: ODEResultTensor<R> = match self.v0 {
            None => {
                let start = Tensor::<R>::from_slice(&u0, &[n], device)?;
                client.solve_ivp(|_t, u| push(u), span, &start, &options)
            }
            Some(v0) => {
                let mut state = u0;
                state.extend(
                    grid_values(v0, self.dims, "v0")?
                        .iter()
                        .zip(&stencil.fixed)
                        .map(|(v, held)| if held.is_some() { 0.0 } else { *v }),
                );
                let start = Tensor::<R>::from_slice(&state, &[2 * n], device)?;
                let rate = |_t: &Tensor<R>, state: &Tensor<R>| -> Result<Tensor<R>> {
                    let u = state.narrow(0, 0, n)?.contiguous()?;
                    let v = state.narrow(0, n, n)?.contiguous()?;
                    client.cat(&[&v, &push(&u)?], 0)
                };
                client.solve_ivp(rate, span, &start, &options)
            }
        }?;
        if !solved.success {
            return Err(PdeError::DidNotConverge {
                iterations: solved.nfev,
                tolerance: options.rtol,
                context: solved
                    .message
                    .unwrap_or_else(|| "time integration failed".to_string()),
            });
        }

        // Keep the steps that the caller asked for, and always the last one.
        let n_times = solved.t.shape().first().copied().unwrap_or(0);
        let last = n_times.saturating_sub(1);
        let kept: Vec<usize> = (0..n_times)
            .filter(|&k| k == last || (self.time.save_every > 0 && k % self.time.save_every == 0))
            .collect();
        let solutions = kept
            .iter()
            .map(|&k| {
                solved
                    .y
                    .narrow(0, k, 1)?
                    .narrow(1, 0, n)?
                    .reshape(self.dims)?
                    .contiguous()
            })
            .collect::<Result<Vec<_>>>()?;
        let time_slices = kept
            .iter()
            .map(|&k| solved.t.narrow(0, k, 1))
            .collect::<Result<Vec<_>>>()?;
        let time_refs: Vec<&Tensor<R>> = time_slices.iter().collect();
        let times = if time_refs.is_empty() {
            Tensor::<R>::zeros(&[0], solved.t.dtype(), device)?
        } else {
            client.cat(&time_refs, 0)?
        };
        Ok(TimeResult { times, solutions })
    }
}
