//! COBYLA (Constrained Optimization BY Linear Approximation) implementation.
//!
//! Derivative-free trust-region method using linear interpolation models.
//! Reference: scipy.optimize.cobyla, M.J.D. Powell (1994)
//!
//! `n + 1` points give a linear model of the objective and of each constraint.
//! Each step solves the linear program of these models inside a box around the
//! best point. The box shrinks when a step does not deliver what fresh models
//! promise.

use crate::common::host_f64;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::error::Result;
use numr::ops::{CompareOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::constrained::traits::types::{
    Bounds, ConstrainedOptions, ConstrainedResult, Constraint, ConstraintType,
};
use crate::optimize::error::{OptimizeError, OptimizeResult};
use crate::optimize::linprog::LinProgOptions;
use crate::optimize::linprog::impl_generic::{TensorLinearConstraints, simplex_impl};

/// One evaluated point. Every constraint is `c >= 0`, equalities as two.
#[derive(Clone)]
struct Site {
    x: Vec<f64>,
    fx: f64,
    c: Vec<f64>,
}

impl Site {
    fn violation(&self) -> f64 {
        self.c.iter().fold(0.0f64, |m, &c| m.max(-c))
    }
}

struct Problem<'a, R: Runtime<DType = DType>, C, F> {
    client: &'a C,
    f: F,
    constraints: &'a [Constraint<'a, R>],
    lower: Vec<f64>,
    upper: Vec<f64>,
}

/// COBYLA implementation generic over Runtime.
pub fn cobyla_impl<R, C, F>(
    client: &C,
    f: F,
    x0: &Tensor<R>,
    constraints: &[Constraint<'_, R>],
    bounds: &Bounds<R>,
    options: &ConstrainedOptions,
) -> OptimizeResult<ConstrainedResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + CompareOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    let mut x = host_f64(x0)?;
    let n = x.len();
    if n == 0 {
        return Err(OptimizeError::InvalidInput {
            context: "cobyla: empty initial guess".to_string(),
        });
    }
    let read = |b: &Option<Tensor<R>>, missing: f64| -> OptimizeResult<Vec<f64>> {
        let b = match b {
            Some(b) => host_f64(b)?,
            None => vec![missing; n],
        };
        if b.len() != n {
            return Err(OptimizeError::InvalidInput {
                context: format!("cobyla: {} bounds for {n} variables", b.len()),
            });
        }
        Ok(b)
    };
    let problem = Problem {
        client,
        f,
        constraints,
        lower: read(&bounds.lower, f64::NEG_INFINITY)?,
        upper: read(&bounds.upper, f64::INFINITY)?,
    };
    for (i, x) in x.iter_mut().enumerate() {
        *x = x.max(problem.lower[i]).min(problem.upper[i]);
    }

    let mut nfev = 1 + constraints.len();
    let mut base = problem.evaluate(x)?.ok_or(OptimizeError::NumericalError {
        message: "cobyla: initial f eval returned non-finite value".to_string(),
    })?;

    let mut rho = 0.5;
    // Price of the largest violation in the merit function.
    let mut price = 0.0f64;
    let mut others = problem.surround(&base, rho, &mut nfev)?;
    // Whether the other points were placed for the present `base` and `rho`.
    let mut fresh = true;
    let mut iterations = 0;

    while iterations < options.max_iter && rho >= options.tol {
        iterations += 1;
        let Some(slopes) = problem.slopes(&base, &others)? else {
            if fresh {
                rho *= 0.5;
            }
            others = problem.surround(&base, rho, &mut nfev)?;
            fresh = true;
            continue;
        };
        let (d, left) = problem.step(&base, &slopes, rho)?;

        let fall = -d.iter().zip(&slopes).map(|(d, s)| d * s[0]).sum::<f64>();
        let relief = base.violation() - left;
        if relief > 0.0 && fall < 0.0 {
            price = price.max(-2.0 * fall / relief);
        }
        let promised = fall + price * relief;
        let merit = |s: &Site| s.fx + price * s.violation();

        let mut better = None;
        if promised > 0.0 {
            let x = (0..n)
                .map(|i| (base.x[i] + d[i]).clamp(problem.lower[i], problem.upper[i]))
                .collect();
            nfev += 1 + constraints.len();
            better = problem
                .evaluate(x)?
                .filter(|s| merit(&base) - merit(s) > 0.1 * promised);
        }
        let Some(better) = better else {
            if fresh {
                rho *= 0.5;
            }
            others = problem.surround(&base, rho, &mut nfev)?;
            fresh = true;
            continue;
        };

        // A long step that kept its promise earns a larger box.
        let gained = merit(&base) - merit(&better);
        let length = d.iter().fold(0.0f64, |m, d| m.max(d.abs()));
        if fresh && gained > 0.75 * promised && length > 0.99 * rho {
            rho *= 2.0;
        }
        // The new point takes the place of the one farthest from it.
        let far = |s: &Site| -> f64 {
            s.x.iter()
                .zip(&better.x)
                .map(|(a, b)| (a - b).powi(2))
                .sum()
        };
        if let Some(slot) =
            (0..others.len()).max_by(|&i, &j| far(&others[i]).total_cmp(&far(&others[j])))
        {
            others[slot] = base;
        }
        base = better;
        fresh = false;
    }

    let violation = base.violation();
    let small = rho < options.tol;
    let converged = small && violation < options.constraint_tol;
    Ok(ConstrainedResult {
        x: Tensor::from_slice(&base.x, &[n], client.device())?,
        fun: base.fx,
        iterations,
        nfev,
        converged,
        constraint_violation: violation,
        message: match (converged, small) {
            (true, _) => "Optimization converged",
            (_, true) => "No nearby point meets the constraints",
            _ => "Maximum iterations reached",
        }
        .to_string(),
    })
}

impl<R, C, F> Problem<'_, R, C, F>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R> + CompareOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>) -> Result<f64>,
{
    /// The objective and constraints at `x`, `None` where one is not finite.
    fn evaluate(&self, x: Vec<f64>) -> OptimizeResult<Option<Site>> {
        let at = Tensor::<R>::from_slice(&x, &[x.len()], self.client.device())?;
        let Ok(fx) = (self.f)(&at) else {
            return Ok(None);
        };
        let mut c = Vec::new();
        for constraint in self.constraints {
            let Ok(values) = (constraint.fun)(&at) else {
                return Ok(None);
            };
            for v in host_f64(&values)? {
                c.push(v);
                if constraint.kind == ConstraintType::Equality {
                    c.push(-v);
                }
            }
        }
        let finite = fx.is_finite() && c.iter().all(|c| c.is_finite());
        Ok(finite.then_some(Site { x, fx, c }))
    }

    /// One point at a distance of `rho` along each axis, closer where the
    /// bounds or the domain of the objective end. Fixed variables have none.
    fn surround(&self, base: &Site, rho: f64, nfev: &mut usize) -> OptimizeResult<Vec<Site>> {
        let mut sites = Vec::with_capacity(base.x.len());
        for i in 0..base.x.len() {
            let (up, down) = (self.upper[i] - base.x[i], base.x[i] - self.lower[i]);
            if up <= 0.0 && down <= 0.0 {
                continue;
            }
            let sign = if up >= rho || up >= down { 1.0 } else { -1.0 };
            let mut found = None;
            for k in 0..20 {
                let side = if k % 2 == 0 { sign } else { -sign };
                let room = if side > 0.0 { up } else { down };
                let h = (rho * 0.25f64.powi(k / 2)).min(room);
                let mut x = base.x.clone();
                x[i] += side * h;
                if x[i] == base.x[i] {
                    continue;
                }
                *nfev += 1 + self.constraints.len();
                found = self.evaluate(x)?;
                if found.is_some() {
                    break;
                }
            }
            sites.push(found.ok_or_else(|| OptimizeError::NumericalError {
                message: format!("cobyla: no finite value near the point along variable {i}"),
            })?);
        }
        Ok(sites)
    }

    /// Slopes of the objective and constraints, one row per variable, through
    /// `base` and `others`. `None` when the points do not span the space.
    fn slopes(&self, base: &Site, others: &[Site]) -> OptimizeResult<Option<Vec<Vec<f64>>>> {
        let n = base.x.len();
        let width = 1 + base.c.len();
        // A variable that no point moves gets the slope 0.
        let moving: Vec<usize> = (0..n)
            .filter(|&i| others.iter().any(|s| s.x[i] != base.x[i]))
            .collect();
        let k = moving.len();
        if k != others.len() {
            return Ok(None);
        }
        let mut slopes = vec![vec![0.0; width]; n];
        if k == 0 {
            return Ok(Some(slopes));
        }
        let (mut offsets, mut changes) = (Vec::new(), Vec::new());
        for s in others {
            let length = moving
                .iter()
                .fold(0.0f64, |m, &i| m.max((s.x[i] - base.x[i]).abs()));
            offsets.extend(moving.iter().map(|&i| (s.x[i] - base.x[i]) / length));
            changes.push((s.fx - base.fx) / length);
            changes.extend(s.c.iter().zip(&base.c).map(|(a, b)| (a - b) / length));
        }
        let device = self.client.device();
        let offsets = Tensor::<R>::from_slice(&offsets, &[k, k], device)?;
        let changes = Tensor::<R>::from_slice(&changes, &[k, width], device)?;
        // Nearly flat simplices give wild slopes: treat them as singular.
        let Ok(inverse) = LinearAlgebraAlgorithms::inverse(self.client, &offsets) else {
            return Ok(None);
        };
        if host_f64(&inverse)?
            .iter()
            .any(|v| v.is_nan() || v.abs() >= 1e3)
        {
            return Ok(None);
        }
        let solved = host_f64(&self.client.matmul(&inverse, &changes)?)?;
        for (row, &i) in solved.chunks_exact(width).zip(&moving) {
            slopes[i] = row.to_vec();
        }
        Ok(Some(slopes))
    }

    /// Reduce the modelled violation as far as the box allows, then the
    /// modelled objective without giving any of that up. Returns the step and
    /// the violation that the models leave.
    fn step(&self, base: &Site, slopes: &[Vec<f64>], rho: f64) -> OptimizeResult<(Vec<f64>, f64)> {
        let device = self.client.device();
        let (n, m) = (base.x.len(), base.c.len());
        let present = base.violation();
        // Variables: the step, then the violation left.
        // Rows: -slope . d - left <= c.
        let mut rows = Vec::with_capacity(m * (n + 1));
        for j in 0..m {
            rows.extend(slopes.iter().map(|s| -s[j + 1]));
            rows.push(-1.0);
        }
        let solve = |cost: &[f64], most: f64| -> OptimizeResult<Option<Vec<f64>>> {
            let mut low: Vec<f64> = (0..n)
                .map(|i| (self.lower[i] - base.x[i]).max(-rho).min(0.0))
                .collect();
            let mut high: Vec<f64> = (0..n)
                .map(|i| (self.upper[i] - base.x[i]).min(rho).max(0.0))
                .collect();
            low.push(0.0);
            high.push(most);
            let vector = |v: &[f64]| Tensor::<R>::from_slice(v, &[v.len()], device);
            let constraints = TensorLinearConstraints {
                a_ub: (m > 0)
                    .then(|| Tensor::<R>::from_slice(&rows, &[m, n + 1], device))
                    .transpose()?,
                b_ub: (m > 0).then(|| vector(&base.c)).transpose()?,
                a_eq: None,
                b_eq: None,
                lower_bounds: Some(vector(&low)?),
                upper_bounds: Some(vector(&high)?),
            };
            let options = LinProgOptions {
                tol: 1e-12,
                ..Default::default()
            };
            let s = simplex_impl(self.client, &vector(cost)?, &constraints, &options)?;
            Ok(if s.success {
                Some(host_f64(&s.x)?)
            } else {
                None
            })
        };

        let mut best = vec![0.0; n + 1];
        best[n] = present;
        if present > 0.0 {
            let mut cost = vec![0.0; n + 1];
            cost[n] = 1.0;
            if let Some(s) = solve(&cost, present)? {
                best = s;
            }
        }
        let mut cost: Vec<f64> = slopes.iter().map(|s| s[0]).collect();
        // Only the direction matters here, and the solver has a fixed tolerance.
        let size = cost.iter().fold(0.0f64, |m, c| m.max(c.abs()));
        if size > 0.0 {
            cost.iter_mut().for_each(|c| *c /= size);
            cost.push(0.0);
            if let Some(s) = solve(&cost, best[n] * (1.0 + 1e-12))? {
                best = s;
            }
        }
        let left = (0..m).fold(0.0f64, |worst, j| {
            let moved: f64 = slopes.iter().zip(&best).map(|(s, d)| s[j + 1] * d).sum();
            worst.max(-(base.c[j] + moved))
        });
        best.truncate(n);
        Ok((best, left))
    }
}
