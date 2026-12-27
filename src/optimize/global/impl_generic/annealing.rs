//! Generalised simulated annealing, shared by both annealing searches.
//!
//! Steps follow the heavy-tailed visiting distribution of Tsallis and
//! Stariolo: mostly small ones, with long jumps at every temperature.
//! Reference: Y. Xiang et al., Physics Letters A 233, 216 (1997).

use crate::common::host_f64;
use numr::dtype::DType;
use numr::error::Result;
use numr::ops::{CompareOps, RandomOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::error::{OptimizeError, OptimizeResult};
use crate::optimize::global::GlobalOptions;
use crate::optimize::impl_generic::nelder_mead_impl;
use crate::optimize::minimize::MinimizeOptions;

use super::{Draws, validate_bounds};

/// Shape of the visiting distribution.
const VISIT: f64 = 2.62;
/// Shape of the acceptance rule.
const ACCEPT: f64 = -5.0;
/// Scale of the visiting distribution for `VISIT`, a ratio of gamma functions.
const VISIT_SCALE: f64 = 0.680_585_142_325_953_8;
const START_TEMPERATURE: f64 = 5230.0;
/// Below this share of the start temperature the search heats up again.
const REHEAT: f64 = 2e-5;
/// Temperature steps without a better minimum before the search ends.
const PATIENCE: usize = 250;

pub(super) struct Annealed<R: Runtime<DType = DType>> {
    pub x: Tensor<R>,
    pub fun: f64,
    pub iterations: usize,
    pub nfev: usize,
    pub converged: bool,
}

/// Anneal inside the bounds. With `polish`, local searches refine what the
/// walk finds.
pub(super) fn anneal<R, C, F>(
    name: &str,
    client: &C,
    f: F,
    lower_bounds: &Tensor<R>,
    upper_bounds: &Tensor<R>,
    options: &GlobalOptions,
    polish: bool,
) -> OptimizeResult<Annealed<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + CompareOps<R> + RandomOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    let (lower, upper) = (host_f64(lower_bounds)?, host_f64(upper_bounds)?);
    let n = lower.len();
    if n == 0 || upper.len() != n {
        return Err(OptimizeError::InvalidInput {
            context: format!("{name}: one lower and one upper bound per variable are needed"),
        });
    }
    validate_bounds(client, lower_bounds, upper_bounds)?;
    if lower.iter().chain(&upper).any(|b| !b.is_finite()) {
        return Err(OptimizeError::InvalidInput {
            context: format!("{name}: the bounds must be finite"),
        });
    }

    let draws = Draws::new(client, options.seed);
    let uniform = |count: usize| -> OptimizeResult<Vec<f64>> {
        Ok(host_f64(&draws.rand(&[count], DType::F64)?)?)
    };
    let tensor = |x: &[f64]| Tensor::<R>::from_slice(x, &[n], client.device());
    let anywhere = || -> OptimizeResult<Vec<f64>> {
        Ok(uniform(n)?
            .iter()
            .enumerate()
            .map(|(i, u)| lower[i] + u * (upper[i] - lower[i]))
            .collect())
    };
    // Points without a finite value are never accepted.
    let value = |x: &Tensor<R>| -> Result<f64> {
        let fx = f(x)?;
        Ok(if fx.is_nan() { f64::INFINITY } else { fx })
    };

    let local = MinimizeOptions {
        max_iter: 200 * n,
        f_tol: 1e-10,
        x_tol: 1e-8,
        g_tol: 1e-8,
        eps: 1e-8,
    };
    // The local search sees the function continued beyond the bounds by its
    // values on the boundary.
    let inside = |x: &Tensor<R>| client.minimum(&client.maximum(x, lower_bounds)?, upper_bounds);
    let refine = |x: &[f64]| -> OptimizeResult<(Vec<f64>, f64, usize)> {
        let s = nelder_mead_impl(
            client,
            |x: &Tensor<R>| value(&inside(x)?),
            &tensor(x)?,
            &local,
        )?;
        Ok((host_f64(&inside(&s.x)?)?, s.fun, s.nfev))
    };

    let mut x = anywhere()?;
    let mut fx = value(&tensor(&x)?)?;
    let mut nfev = 1;
    let (mut best, mut f_best) = (x.clone(), fx);
    let mut since_best = 0;
    // Temperature steps since the last heating.
    let mut age = 0;
    let mut iterations = 0;

    while iterations < options.max_iter && since_best < PATIENCE {
        let first = 2f64.powf(VISIT - 1.0) - 1.0;
        let mut temperature =
            START_TEMPERATURE * first / ((age as f64 + 2.0).powf(VISIT - 1.0) - 1.0);
        if temperature < START_TEMPERATURE * REHEAT {
            age = 0;
            temperature = START_TEMPERATURE;
            x = anywhere()?;
            fx = value(&tensor(&x)?)?;
            nfev += 1;
        }
        let spread = temperature.powf(1.0 / (3.0 - VISIT))
            * VISIT_SCALE.powf(-(VISIT - 1.0) / (3.0 - VISIT));
        let before = f_best;

        // First steps in all variables at once, then in one after the other.
        for k in 0..2 * n {
            let moving = if k < n { 0..n } else { k - n..k - n + 1 };
            let u = uniform(3 * moving.len() + 1)?;
            let mut next = x.clone();
            for (i, u) in moving.zip(u.as_chunks::<3>().0) {
                // Two normal numbers from three uniform ones.
                let radius = (-2.0 * (1.0 - u[0]).ln()).sqrt();
                let turn = std::f64::consts::TAU * u[1];
                let (a, b) = (radius * turn.cos(), radius * turn.sin());
                let step = spread * a / b.abs().powf((VISIT - 1.0) / (3.0 - VISIT));
                let step = if step.is_nan() {
                    0.0
                } else {
                    // Beyond this, only the place inside the box is random.
                    step.clamp(-1e8, 1e8) + if step.abs() > 1e8 { u[2] } else { 0.0 }
                };
                // A step that leaves the box enters it again on the other side.
                let range = upper[i] - lower[i];
                next[i] = (lower[i] + (x[i] - lower[i] + step).rem_euclid(range))
                    .clamp(lower[i], upper[i]);
            }
            let f_next = value(&tensor(&next)?)?;
            nfev += 1;
            let accept = f_next <= fx || {
                let cold = temperature / (age as f64 + 1.0);
                let base = 1.0 - (1.0 - ACCEPT) * (f_next - fx) / cold;
                base > 0.0 && u[3 * (u.len() / 3)] < base.powf(1.0 / (1.0 - ACCEPT))
            };
            if accept {
                (x, fx) = (next, f_next);
                if fx < f_best {
                    (best, f_best) = (x.clone(), fx);
                }
            }
        }

        if polish && f_best < before {
            let (at, value, evals) = refine(&best)?;
            nfev += evals;
            if value < f_best {
                (best, f_best) = (at, value);
                (x, fx) = (best.clone(), f_best);
            }
        } else if polish && iterations % 10 == 9 {
            // The walk may rest in a better valley without having seen its floor.
            let (at, value, evals) = refine(&x)?;
            nfev += evals;
            if value < f_best {
                (best, f_best) = (at, value);
            }
        }
        since_best = if before - f_best > options.tol * (1.0 + f_best.abs()) {
            0
        } else {
            since_best + 1
        };
        age += 1;
        iterations += 1;
    }

    Ok(Annealed {
        x: tensor(&best)?,
        fun: f_best,
        iterations,
        nfev,
        converged: since_best >= PATIENCE,
    })
}
