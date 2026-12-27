//! Variable-order multistep steps for BDF, LSODA and the DAE solver.
//!
//! The past is kept as backward differences at equal distances. A change of the
//! step size interpolates them to the new distance (Shampine and Reichelt, "The
//! MATLAB ODE Suite", 1997), so that the coefficients of equal steps stay right.

use numr::dtype::DType;
use numr::error::Result;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::integrate::error::{IntegrateError, IntegrateResult};
use crate::integrate::ode::{ODEOptions, SparseJacobianConfig};

#[cfg(feature = "sparse")]
use super::direct_solver::DirectSparseSolver;
#[cfg(feature = "sparse")]
use super::sparse_utils::{create_direct_solver, solve_sparse_system};
use super::stiff_client::StiffSolverClient;

const SAFETY: f64 = 0.9;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;

/// Where an integration is, and its next step.
#[derive(Debug, Clone)]
pub(super) struct Clock {
    pub t: f64,
    /// Next step, negative when integrating backwards.
    pub h: f64,
    end: f64,
    shortest: f64,
    longest: f64,
    name: &'static str,
}

impl Clock {
    /// # Errors
    ///
    /// An error for an empty or unbounded interval, or unusable options.
    pub fn new(span: [f64; 2], options: &ODEOptions, name: &'static str) -> IntegrateResult<Self> {
        let [t, end] = span;
        if t == end || !(end - t).is_finite() {
            return Err(IntegrateError::InvalidInterval {
                a: t,
                b: end,
                context: name.to_string(),
            });
        }
        let positive = |v: f64| v > 0.0 && v.is_finite();
        let limits = [options.h0, options.max_step];
        if !(options.rtol >= 0.0 && options.atol >= 0.0 && positive(options.rtol + options.atol))
            || limits.iter().flatten().any(|&v| !positive(v))
        {
            return Err(IntegrateError::InvalidInput {
                context: format!("{name}: the tolerances and step sizes must be positive"),
            });
        }
        Ok(Self {
            t,
            h: 0.0,
            end,
            shortest: options.min_step.unwrap_or(0.0),
            longest: options.max_step.unwrap_or(f64::INFINITY),
            name,
        })
    }

    pub fn done(&self) -> bool {
        self.t == self.end
    }

    /// Set the first step to the length `h`.
    pub fn start(&mut self, h: f64) {
        let left = (self.end - self.t).abs();
        self.h = h.max(self.shortest).min(self.longest).min(left) * (self.end - self.t).signum();
    }

    /// The factor that keeps the next step within its limits and the interval.
    pub fn fit(&self) -> f64 {
        let left = (self.end - self.t).abs();
        let h = self.h.abs().min(self.longest);
        let h = if h * 1.01 >= left { left } else { h };
        h / self.h.abs()
    }

    /// The time after the next step.
    pub fn next(&self) -> f64 {
        let left = self.end - self.t;
        if (self.h / left - 1.0).abs() < 1e-9 {
            self.end
        } else {
            self.t + self.h
        }
    }

    /// Whether the step can still shrink.
    ///
    /// # Errors
    ///
    /// An error when it is shorter than allowed, or than time can resolve.
    pub fn check(&self) -> IntegrateResult<()> {
        let h = self.h.abs();
        if h >= self.shortest.max(10.0 * f64::EPSILON * self.t.abs()) && h >= f64::MIN_POSITIVE {
            return Ok(());
        }
        Err(IntegrateError::StepSizeTooSmall {
            step: h,
            t: self.t,
            context: format!("{} cannot meet the tolerances", self.name),
        })
    }
}

/// Work done and steps taken.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Counts {
    pub evaluations: usize,
    pub jacobians: usize,
    pub accepted: usize,
    pub rejected: usize,
}

/// The sum of `weight * tensor`.
pub(super) fn combine<R, C>(client: &C, terms: &[(f64, &Tensor<R>)]) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R>,
{
    let (&(weight, first), rest) = terms.split_first().expect("a term");
    let mut sum = client.mul_scalar(first, weight)?;
    for &(weight, t) in rest {
        sum = client.add(&sum, &client.mul_scalar(t, weight)?)?;
    }
    Ok(sum)
}

/// Error tolerance of each variable, and which of them count.
pub(super) struct Scale<R: Runtime<DType = DType>> {
    pub rtol: f64,
    pub atol: f64,
    /// 1 for variables under error control and 0 for others, and their number.
    pub mask: Option<(Tensor<R>, f64)>,
}

impl<R: Runtime<DType = DType>> Scale<R> {
    pub fn new(options: &ODEOptions) -> Self {
        Self {
            rtol: options.rtol,
            atol: options.atol,
            mask: None,
        }
    }

    /// The tolerances at the state `y`.
    pub fn at<C: TensorOps<R> + ScalarOps<R>>(
        &self,
        client: &C,
        y: &Tensor<R>,
    ) -> Result<Tensor<R>> {
        client.add_scalar(&client.mul_scalar(&client.abs(y)?, self.rtol)?, self.atol)
    }

    /// Root mean square of `x / tolerance` over all variables.
    pub fn norm<C: TensorOps<R> + ScalarOps<R>>(
        client: &C,
        x: &Tensor<R>,
        tolerance: &Tensor<R>,
    ) -> Result<f64> {
        let x = client.div(x, tolerance)?;
        let mean: f64 = client.mean(&client.mul(&x, &x)?, &[0], false)?.item()?;
        Ok(mean.sqrt())
    }

    /// Like [`norm`](Self::norm), over the variables under error control.
    pub fn error<C: TensorOps<R> + ScalarOps<R>>(
        &self,
        client: &C,
        x: &Tensor<R>,
        tolerance: &Tensor<R>,
    ) -> Result<f64> {
        match &self.mask {
            None => Self::norm(client, x, tolerance),
            Some((mask, count)) => {
                let share = x.numel() as f64 / count;
                Ok(Self::norm(client, &client.mul(x, mask)?, tolerance)? * share.sqrt())
            }
        }
    }
}

/// Solves the linear systems of Newton's method, dense or sparse.
pub(super) struct LinearSolver<'a, R: Runtime<DType = DType>> {
    #[cfg_attr(not(feature = "sparse"), allow(dead_code))]
    config: Option<&'a SparseJacobianConfig<R>>,
    #[cfg(feature = "sparse")]
    direct: Option<DirectSparseSolver<R>>,
    #[cfg(feature = "sparse")]
    name: &'static str,
}

impl<'a, R: Runtime<DType = DType>> LinearSolver<'a, R> {
    /// A solver for `n` unknowns, dense without an enabled `config`.
    #[cfg_attr(not(feature = "sparse"), allow(unused_variables))]
    pub fn new(config: Option<&'a SparseJacobianConfig<R>>, n: usize, name: &'static str) -> Self {
        let config = config.filter(|c| c.enabled);
        Self {
            #[cfg(feature = "sparse")]
            direct: config.and_then(|c| create_direct_solver(c, n)),
            #[cfg(feature = "sparse")]
            name,
            config,
        }
    }

    /// Solve `m x = b` for 1-D `b`.
    pub fn solve<C: StiffSolverClient<R>>(
        &mut self,
        client: &C,
        m: &Tensor<R>,
        b: &Tensor<R>,
    ) -> Result<Tensor<R>> {
        let n = b.numel();
        #[cfg(feature = "sparse")]
        if let Some(config) = self.config {
            let direct = &mut self.direct;
            let x = solve_sparse_system(client, m, b, config, direct, None, self.name)?;
            return x.reshape(&[n]);
        }
        client.solve(m, &b.reshape(&[n, 1])?)?.reshape(&[n])
    }
}

/// When Newton's method has converged.
#[derive(Debug, Clone, Copy)]
pub(super) struct NewtonLimits {
    /// Allowed error as a share of the error tolerance.
    tolerance: f64,
    pub max_iterations: usize,
}

impl NewtonLimits {
    pub fn new(tolerance: f64, max_iterations: usize, rtol: f64) -> Self {
        Self {
            // Rounding keeps the corrections above some size.
            tolerance: tolerance.max(10.0 * f64::EPSILON / rtol.max(f64::EPSILON)),
            max_iterations: max_iterations.max(2),
        }
    }

    /// Judge the size of the latest correction from the one before it:
    /// `Some(true)` for converged, `Some(false)` for hopeless.
    pub fn judge(&self, iteration: usize, size: f64, before: Option<f64>) -> Option<bool> {
        if size <= 1e-3 * self.tolerance {
            return Some(true);
        }
        if !size.is_finite() {
            return Some(false);
        }
        let rate = size / before?;
        if rate >= 1.0 {
            return Some(false);
        }
        let left = rate / (1.0 - rate) * size;
        if left < self.tolerance {
            return Some(true);
        }
        let remaining = self.max_iterations.saturating_sub(iteration + 1);
        (left * rate.powi(remaining as i32) > self.tolerance).then_some(false)
    }

    /// Share of the error-optimal step to take after this many iterations.
    pub fn safety(&self, iterations: usize) -> f64 {
        let most = 2.0 * self.max_iterations as f64;
        SAFETY * (most + 1.0) / (most + iterations as f64)
    }
}

/// An implicit differential equation `F(t, y, y') = 0`.
pub(super) trait Implicit<R: Runtime<DType = DType>, C> {
    fn residual(
        &self,
        client: &C,
        t: &Tensor<R>,
        y: &Tensor<R>,
        yp: &Tensor<R>,
    ) -> Result<Tensor<R>>;

    /// `dF/dy` and `dF/dy'`.
    fn partials(
        &self,
        client: &C,
        t: &Tensor<R>,
        y: &Tensor<R>,
        yp: &Tensor<R>,
    ) -> Result<(Tensor<R>, Tensor<R>)>;
}

/// The matrix that turns backward differences up to `order` into those at
/// `factor` times the distance.
fn stretch(order: usize, factor: f64) -> Vec<Vec<f64>> {
    let table = |factor: f64| {
        let mut m = vec![vec![1.0; order + 1]; order + 1];
        for i in 1..=order {
            m[i][0] = 0.0;
            for j in 1..=order {
                m[i][j] = m[i - 1][j] * (i as f64 - 1.0 - factor * j as f64) / i as f64;
            }
        }
        m
    };
    let (stretched, plain) = (table(factor), table(1.0));
    (0..=order)
        .map(|i| {
            (0..=order)
                .map(|j| (0..=order).map(|k| stretched[i][k] * plain[k][j]).sum())
                .collect()
        })
        .collect()
}

/// Bring the first `order + 1` differences to `factor` times their distance.
fn rescale<R, C>(client: &C, diffs: &mut [Tensor<R>], order: usize, factor: f64) -> Result<()>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R>,
{
    let m = stretch(order, factor);
    let scaled = (1..=order)
        .map(|j| {
            let terms: Vec<_> = (1..=order).map(|i| (m[i][j], &diffs[i])).collect();
            combine(client, &terms)
        })
        .collect::<Result<Vec<_>>>()?;
    for (old, new) in diffs[1..].iter_mut().zip(scaled) {
        *old = new;
    }
    Ok(())
}

/// The change of order and the step factor that promise the longest step, given
/// the errors of the orders below, at and above `order`.
fn best_order(order: usize, errors: [f64; 3], safety: f64) -> (usize, f64) {
    let mut best = (order, 0.0);
    for (k, error) in (order.saturating_sub(1)..).zip(errors) {
        let factor = error.powf(-1.0 / (k as f64 + 1.0));
        if factor > best.1 {
            best = (k, factor);
        }
    }
    (best.0, (safety * best.1).clamp(MIN_FACTOR, MAX_FACTOR))
}

/// Largest order of the backward differentiation formulas.
const MAX_BDF: usize = 5;

/// Backward differentiation formulas in Klopfenstein-Shampine form.
pub(super) struct Bdf<R: Runtime<DType = DType>> {
    order: usize,
    max_order: usize,
    /// Steps of the present length and order so far.
    equal: usize,
    /// Differences of `y`, of which the first `order + 1` are always right.
    diffs: Vec<Tensor<R>>,
    /// `dF/dy` and `dF/dy'`, and whether they belong to the present step.
    partials: Option<(Tensor<R>, Tensor<R>)>,
    fresh: bool,
    matrix: Option<Tensor<R>>,
}

impl<R: Runtime<DType = DType>> Bdf<R> {
    /// Coefficients `(alpha, error constant)` of the formula of `order`.
    fn constants(order: usize) -> (f64, f64) {
        const KAPPA: [f64; MAX_BDF + 2] = [0.0, -0.1850, -1.0 / 9.0, -0.0823, -0.0415, 0.0, 0.0];
        let gamma: f64 = (1..=order).map(|j| 1.0 / j as f64).sum();
        let kappa = KAPPA[order];
        (
            (1.0 - kappa) * gamma,
            kappa * gamma + 1.0 / (order as f64 + 1.0),
        )
    }

    pub fn new<C: TensorOps<R> + ScalarOps<R>>(
        client: &C,
        y: &Tensor<R>,
        yp: &Tensor<R>,
        h: f64,
        max_order: usize,
    ) -> Result<Self> {
        let max_order = max_order.clamp(1, MAX_BDF);
        let mut diffs = vec![client.mul_scalar(y, 0.0)?; max_order + 3];
        diffs[0] = y.clone();
        diffs[1] = client.mul_scalar(yp, h)?;
        Ok(Self {
            order: 1,
            max_order,
            equal: 0,
            diffs,
            partials: None,
            fresh: false,
            matrix: None,
        })
    }

    fn resize<C>(&mut self, client: &C, clock: &mut Clock, factor: f64) -> Result<()>
    where
        C: TensorOps<R> + ScalarOps<R>,
    {
        if factor != 1.0 {
            rescale(client, &mut self.diffs, self.order, factor)?;
            clock.h *= factor;
            self.equal = 0;
            self.matrix = None;
        }
        Ok(())
    }

    /// `dF/dy` where it was last computed.
    pub fn slope(&self) -> Option<&Tensor<R>> {
        self.partials.as_ref().map(|p| &p.0)
    }

    /// Try one step. Returns the new `y` and `y'`, or `None` when the step was
    /// refused and shortened.
    #[allow(clippy::too_many_arguments)]
    pub fn step<C, P>(
        &mut self,
        client: &C,
        problem: &P,
        clock: &mut Clock,
        scale: &Scale<R>,
        limits: &NewtonLimits,
        solver: &mut LinearSolver<'_, R>,
        counts: &mut Counts,
    ) -> IntegrateResult<Option<(Tensor<R>, Tensor<R>)>>
    where
        C: StiffSolverClient<R>,
        P: Implicit<R, C>,
    {
        self.resize(client, clock, clock.fit())?;
        let (alpha, error_constant) = Self::constants(self.order);
        let c = clock.h / alpha;
        let t = Tensor::<R>::from_slice(&[clock.next()], &[1], client.device())?;
        let past: Vec<_> = self.diffs[..=self.order].iter().map(|d| (1.0, d)).collect();
        let guess = combine(client, &past)?;
        // y' = (psi + d) / c after the correction d.
        let mut gamma = 0.0;
        let terms: Vec<_> = (1..=self.order)
            .map(|j| {
                gamma += 1.0 / j as f64;
                (gamma / clock.h, &self.diffs[j])
            })
            .collect();
        let guess_rate = combine(client, &terms)?;
        let tolerance = scale.at(client, &guess)?;

        let (d, iterations) = loop {
            let (dy, dyp) = match &self.partials {
                Some(p) => p,
                None => {
                    self.fresh = true;
                    counts.jacobians += 1;
                    counts.evaluations += guess.numel();
                    let partials = problem.partials(client, &t, &guess, &guess_rate)?;
                    self.partials.insert(partials)
                }
            };
            let matrix = match &self.matrix {
                Some(m) => m,
                None => {
                    let m = client.add(dy, &client.mul_scalar(dyp, 1.0 / c)?)?;
                    self.matrix.insert(m)
                }
            };

            let mut d = client.mul_scalar(&guess, 0.0)?;
            let (mut before, mut found) = (None, None);
            for k in 0..limits.max_iterations {
                let y = client.add(&guess, &d)?;
                let yp = client.add(&guess_rate, &client.mul_scalar(&d, 1.0 / c)?)?;
                let left = problem.residual(client, &t, &y, &yp)?;
                counts.evaluations += 1;
                let Ok(change) = solver.solve(client, matrix, &client.neg(&left)?) else {
                    break;
                };
                let size = Scale::norm(client, &change, &tolerance)?;
                let verdict = limits.judge(k, size, before);
                if verdict == Some(false) {
                    break;
                }
                d = client.add(&d, &change)?;
                if verdict == Some(true) {
                    found = Some(k + 1);
                    break;
                }
                before = Some(size);
            }
            if let Some(iterations) = found {
                break (d, iterations);
            }
            // Try again with the slopes of this step before shortening it.
            let stale = !self.fresh;
            self.partials = None;
            self.matrix = None;
            if !stale {
                counts.rejected += 1;
                self.resize(client, clock, 0.5)?;
                clock.check()?;
                return Ok(None);
            }
        };

        let safety = limits.safety(iterations);
        let y = client.add(&guess, &d)?;
        let tolerance = scale.at(client, &y)?;
        let size = scale.error(client, &d, &tolerance)?;
        let error = error_constant * size;
        if error.is_nan() || error > 1.0 {
            counts.rejected += 1;
            let factor = safety * error.powf(-1.0 / (self.order as f64 + 1.0));
            self.resize(client, clock, factor.max(MIN_FACTOR))?;
            clock.check()?;
            return Ok(None);
        }

        counts.accepted += 1;
        clock.t = clock.next();
        self.fresh = false;
        self.equal += 1;
        let k = self.order;
        let yp = client.add(&guess_rate, &client.mul_scalar(&d, 1.0 / c)?)?;
        self.diffs[k + 2] = client.sub(&d, &self.diffs[k + 1])?;
        self.diffs[k + 1] = d;
        for i in (0..=k).rev() {
            self.diffs[i] = client.add(&self.diffs[i], &self.diffs[i + 1])?;
        }
        if self.equal > k {
            let of = |order: usize| -> Result<f64> {
                let size = scale.error(client, &self.diffs[order + 1], &tolerance)?;
                Ok(Self::constants(order).1.abs() * size)
            };
            let below = if k > 1 { of(k - 1)? } else { f64::INFINITY };
            let above = if k < self.max_order {
                of(k + 1)?
            } else {
                f64::INFINITY
            };
            let (order, factor) = best_order(k, [below, error, above], safety);
            self.order = order;
            // Small gains are not worth a new matrix.
            if order != k || !(1.0..1.2).contains(&factor) {
                self.equal = 0;
                self.matrix = None;
                self.resize(client, clock, factor)?;
            }
        }
        Ok(Some((y, yp)))
    }
}

/// Adams formulas: predict with order `k`, correct with order `k + 1`.
pub(super) struct Adams<R: Runtime<DType = DType>> {
    order: usize,
    max_order: usize,
    equal: usize,
    /// Differences of `f`, of which the first `order` are always right.
    diffs: Vec<Tensor<R>>,
    /// Coefficients of the explicit formulas.
    gamma: Vec<f64>,
}

/// An accepted step of [`Adams`].
pub(super) struct AdamsStep<R: Runtime<DType = DType>> {
    pub y: Tensor<R>,
    pub f: Tensor<R>,
    /// Whether stability rather than accuracy seems to limit the step.
    pub stiff: bool,
}

impl<R: Runtime<DType = DType>> Adams<R> {
    pub fn new<C>(client: &C, f: &Tensor<R>, max_order: usize) -> Result<Self>
    where
        C: TensorOps<R> + ScalarOps<R>,
    {
        let max_order = max_order.clamp(1, 12);
        let mut gamma = vec![1.0];
        for m in 1..=max_order + 1 {
            let sum: f64 = (0..m).map(|j| gamma[j] / (m + 1 - j) as f64).sum();
            gamma.push(1.0 - sum);
        }
        let mut diffs = vec![client.mul_scalar(f, 0.0)?; max_order + 2];
        diffs[0] = f.clone();
        Ok(Self {
            order: 1,
            max_order,
            equal: 0,
            diffs,
            gamma,
        })
    }

    fn resize<C>(&mut self, client: &C, clock: &mut Clock, factor: f64) -> Result<()>
    where
        C: TensorOps<R> + ScalarOps<R>,
    {
        if factor != 1.0 {
            if self.order > 1 {
                rescale(client, &mut self.diffs, self.order - 1, factor)?;
            }
            clock.h *= factor;
            self.equal = 0;
        }
        Ok(())
    }

    /// Try one step from `y`, `None` when it was refused and shortened.
    pub fn step<C, F>(
        &mut self,
        client: &C,
        f: &F,
        y: &Tensor<R>,
        clock: &mut Clock,
        scale: &Scale<R>,
        counts: &mut Counts,
    ) -> IntegrateResult<Option<AdamsStep<R>>>
    where
        C: TensorOps<R> + ScalarOps<R> + RuntimeClient<R>,
        F: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
    {
        self.resize(client, clock, clock.fit())?;
        let (k, h) = (self.order, clock.h);
        let t = Tensor::<R>::from_slice(&[clock.next()], &[1], client.device())?;
        let mut terms = vec![(1.0, y)];
        terms.extend((0..k).map(|j| (h * self.gamma[j], &self.diffs[j])));
        let guess = combine(client, &terms)?;
        let past: Vec<_> = self.diffs[..k].iter().map(|d| (1.0, d)).collect();
        let ahead = combine(client, &past)?;
        let f_guess = f(&t, &guess)?;
        // The new difference of order k.
        let bend = client.sub(&f_guess, &ahead)?;
        let shift = client.mul_scalar(&bend, h * self.gamma[k])?;
        let y_new = client.add(&guess, &shift)?;
        counts.evaluations += 1;

        let tolerance = scale.at(client, &y_new)?;
        let constant = |k: usize| h * (self.gamma[k - 1] - self.gamma[k]);
        let error = constant(k).abs() * scale.error(client, &bend, &tolerance)?;
        if error.is_nan() || error > 1.0 {
            counts.rejected += 1;
            let factor = SAFETY * error.powf(-1.0 / (k as f64 + 1.0));
            self.resize(client, clock, factor.max(MIN_FACTOR))?;
            clock.check()?;
            return Ok(None);
        }

        let f_new = f(&t, &y_new)?;
        counts.evaluations += 1;
        counts.accepted += 1;
        // The formulas get unstable where |h df/dy| passes a bound.
        let change = Scale::norm(client, &client.sub(&f_new, &f_guess)?, &tolerance)?;
        let shift = Scale::norm(client, &shift, &tolerance)?;
        const BOUNDS: [f64; 12] = [
            1.0, 1.2, 1.0, 0.8, 0.65, 0.5, 0.4, 0.3, 0.25, 0.2, 0.17, 0.15,
        ];
        let stiff = shift > 1e-6 && h.abs() * change > BOUNDS[k - 1] * shift;

        clock.t = clock.next();
        self.equal += 1;
        let mut difference = f_new.clone();
        for old in self.diffs.iter_mut().take(k + 2) {
            let next = client.sub(&difference, old)?;
            *old = std::mem::replace(&mut difference, next);
        }
        if self.equal > k {
            let of = |order: usize| -> Result<f64> {
                Ok(constant(order).abs() * scale.error(client, &self.diffs[order], &tolerance)?)
            };
            let below = if k > 1 { of(k - 1)? } else { f64::INFINITY };
            let above = if k < self.max_order {
                of(k + 1)?
            } else {
                f64::INFINITY
            };
            let (order, factor) = best_order(k, [below, error, above], SAFETY);
            self.order = order;
            if order != k || !(1.0..1.2).contains(&factor) {
                self.equal = 0;
                self.resize(client, clock, factor)?;
            }
        }
        Ok(Some(AdamsStep {
            y: y_new,
            f: f_new,
            stiff,
        }))
    }
}

/// Length of a first step of order 1 from the state `y` that moves with `yp`.
pub(super) fn first_step<R, C>(
    client: &C,
    scale: &Scale<R>,
    y: &Tensor<R>,
    yp: &Tensor<R>,
    span: [f64; 2],
    options: &ODEOptions,
) -> Result<f64>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R>,
{
    if let Some(h) = options.h0 {
        return Ok(h);
    }
    let tolerance = scale.at(client, y)?;
    let speed = scale.error(client, yp, &tolerance)?;
    let size = scale.error(client, y, &tolerance)?;
    let whole = 1e-3 * (span[1] - span[0]).abs();
    // Move by a hundredth of the state, or by the tolerance if that is more.
    let h = (0.01 * size).max(0.5) / speed;
    Ok(if h.is_finite() { h.min(whole) } else { whole })
}

/// Everything an integration of `F(t, y, y') = 0` found.
pub(super) struct Path<R: Runtime<DType = DType>> {
    pub t: Vec<f64>,
    pub y: Vec<Tensor<R>>,
    pub yp: Vec<Tensor<R>>,
    pub counts: Counts,
    /// Why it ended early.
    pub failure: Option<String>,
}

impl<R: Runtime<DType = DType>> Path<R> {
    pub fn new(t: f64, y: &Tensor<R>, yp: &Tensor<R>) -> Self {
        Self {
            t: vec![t],
            y: vec![y.clone()],
            yp: vec![yp.clone()],
            counts: Counts::default(),
            failure: None,
        }
    }

    pub fn push(&mut self, t: f64, y: Tensor<R>, yp: Tensor<R>) {
        self.t.push(t);
        self.y.push(y);
        self.yp.push(yp);
    }

    /// Whether the steps are used up, noting it as the failure.
    pub fn exhausted(&mut self, options: &ODEOptions, t: f64) -> bool {
        let over = self.counts.accepted + self.counts.rejected >= options.max_steps;
        if over {
            let most = options.max_steps;
            self.failure = Some(format!("Maximum steps ({most}) exceeded at t = {t:.6}"));
        }
        over
    }
}

/// Integrate `F(t, y, y') = 0` from consistent values with BDF.
#[allow(clippy::too_many_arguments)]
pub(super) fn integrate_bdf<R, C, P>(
    client: &C,
    problem: &P,
    span: [f64; 2],
    y0: &Tensor<R>,
    yp0: &Tensor<R>,
    options: &ODEOptions,
    scale: &Scale<R>,
    limits: &NewtonLimits,
    max_order: usize,
    mut solver: LinearSolver<'_, R>,
    name: &'static str,
) -> IntegrateResult<Path<R>>
where
    R: Runtime<DType = DType>,
    C: StiffSolverClient<R>,
    P: Implicit<R, C>,
{
    let mut clock = Clock::new(span, options, name)?;
    clock.start(first_step(client, scale, y0, yp0, span, options)?);
    let mut bdf = Bdf::new(client, y0, yp0, clock.h, max_order)?;
    let mut path = Path::new(clock.t, y0, yp0);
    while !clock.done() && !path.exhausted(options, clock.t) {
        let counts = &mut path.counts;
        if let Some((y, yp)) = bdf.step(
            client,
            problem,
            &mut clock,
            scale,
            limits,
            &mut solver,
            counts,
        )? {
            path.push(clock.t, y, yp);
        }
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stretching_differences_resamples_their_polynomial() {
        // Values of x^3 - 2x at 0, -h, -2h, -3h, as differences.
        let f = |x: f64| x * x * x - 2.0 * x;
        let differences = |h: f64| {
            let mut row: Vec<f64> = (0..4).map(|k| f(-h * k as f64)).collect();
            let mut all = vec![];
            while let Some(&first) = row.first() {
                all.push(first);
                row = row.windows(2).map(|w| w[0] - w[1]).collect();
            }
            all
        };
        let (old, new, m) = (differences(0.5), differences(0.85), stretch(3, 1.7));
        for j in 0..4 {
            let got: f64 = (0..4).map(|i| m[i][j] * old[i]).sum();
            assert!((got - new[j]).abs() < 1e-12, "{j}: {got} {}", new[j]);
        }
    }
}
