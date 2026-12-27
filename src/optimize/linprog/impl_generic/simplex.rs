//! Two-phase simplex method for linear programming.
//!
//! Every variable is first written as an offset from one of its bounds, so
//! that the tableau only holds non-negative variables. The first phase drives
//! the artificial variables to zero, which finds a feasible vertex. The second
//! phase walks from there to the best one.
//!
//! The tableau stays on the device and each pivot is one outer product. The
//! host reads the cost row and one column per pivot to choose the next one.

use crate::DType;
use crate::common::host_f64;

use numr::ops::{CompareOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::optimize::error::{OptimizeError, OptimizeResult};
use crate::optimize::linprog::LinProgOptions;

use super::TensorLinearConstraints;

/// Smallest tableau element that may serve as a pivot.
const PIVOT_TOL: f64 = 1e-9;

/// Pivots without progress before Bland's rule takes over, which cannot cycle.
const STALL_LIMIT: usize = 20;

/// Result from tensor-based linear programming.
#[derive(Debug, Clone)]
pub struct TensorLinProgResult<R: Runtime<DType = DType>> {
    /// Optimal solution vector
    pub x: Tensor<R>,
    /// Optimal objective value
    pub fun: f64,
    /// Whether optimization succeeded
    pub success: bool,
    /// Number of iterations performed
    pub nit: usize,
    /// Status message
    pub message: String,
    /// Slack `b_ub - A_ub * x` of each inequality constraint
    pub slack: Tensor<R>,
}

/// Why a simplex phase stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Optimal,
    Unbounded,
    OutOfPivots,
}

/// `x = offset + sign * column`, minus the next column for a free variable.
struct Variable {
    column: usize,
    offset: f64,
    sign: f64,
    free: bool,
}

/// A tableau whose last column is the right-hand side.
struct Tableau<'a, R: Runtime<DType = DType>, C> {
    client: &'a C,
    data: Tensor<R>,
    /// The column that each constraint row solves for.
    basis: Vec<usize>,
    /// Columns that may enter the basis. The artificial ones come after them.
    usable: usize,
    pivots: usize,
}

/// Simplex method for linear programming using tensor operations.
///
/// Minimize: c^T * x
/// Subject to:
///   A_ub * x <= b_ub
///   A_eq * x == b_eq
///   lower_bounds <= x <= upper_bounds
///
/// Missing lower bounds are 0 and missing upper bounds are infinite. An
/// infeasible or unbounded program is not an error: `success` is false and
/// `message` says which it is.
pub fn simplex_impl<R, C>(
    client: &C,
    c: &Tensor<R>,
    constraints: &TensorLinearConstraints<R>,
    options: &LinProgOptions,
) -> OptimizeResult<TensorLinProgResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + CompareOps<R> + RuntimeClient<R>,
{
    let cost = host_f64(c)?;
    let n = cost.len();
    if n == 0 {
        return Err(invalid("empty objective vector"));
    }
    let (lower, upper) = read_bounds(constraints, n)?;
    let (a_ub, b_ub) = read_rows(&constraints.a_ub, &constraints.b_ub, n, "A_ub and b_ub")?;
    let (a_eq, b_eq) = read_rows(&constraints.a_eq, &constraints.b_eq, n, "A_eq and b_eq")?;

    let finish = |x: Vec<f64>, fun: f64, nit: usize, success: bool, message: &str| {
        let slack: Vec<f64> = b_ub
            .iter()
            .zip(a_ub.chunks_exact(n))
            .map(|(b, row)| b - dot(row, &x))
            .collect();
        let device = client.device();
        Ok(TensorLinProgResult {
            x: Tensor::from_slice(&x, &[n], device)?,
            fun,
            success,
            nit,
            message: message.to_string(),
            slack: Tensor::from_slice(&slack, &[slack.len()], device)?,
        })
    };
    let nearest_to_zero = || -> Vec<f64> {
        lower
            .iter()
            .zip(&upper)
            .map(|(&l, &u)| 0f64.max(l).min(u))
            .collect()
    };
    if lower.iter().zip(&upper).any(|(l, u)| l > u) {
        return finish(
            nearest_to_zero(),
            f64::INFINITY,
            0,
            false,
            "Problem is infeasible",
        );
    }

    let (variables, n_structural) = place_variables(&lower, &upper);

    // Rows `coefficients . x (<= or ==) rhs`, bounds that remain included.
    let mut rows: Vec<(Vec<f64>, f64, bool)> = Vec::new();
    let mut add = |row: &[f64], rhs: f64, equality: bool| {
        let mut out = vec![0.0; n_structural];
        let mut rhs = rhs;
        for (v, &a) in variables.iter().zip(row) {
            rhs -= a * v.offset;
            out[v.column] = a * v.sign;
            if v.free {
                out[v.column + 1] = -a;
            }
        }
        rows.push((out, rhs, equality));
    };
    for (row, &b) in a_ub.chunks_exact(n).zip(&b_ub) {
        add(row, b, false);
    }
    for (row, &b) in a_eq.chunks_exact(n).zip(&b_eq) {
        add(row, b, true);
    }
    for (v, (&l, &u)) in variables.iter().zip(lower.iter().zip(&upper)) {
        if l.is_finite() && u.is_finite() {
            let mut out = vec![0.0; n_structural];
            out[v.column] = 1.0;
            rows.push((out, u - l, false));
        }
    }

    // Columns: variables, one slack per inequality, artificials, right-hand side.
    let m = rows.len();
    let n_slack = rows.iter().filter(|r| !r.2).count();
    let n_artificial = rows.iter().filter(|r| r.2 || r.1 < 0.0).count();
    let usable = n_structural + n_slack;
    let width = usable + n_artificial + 1;
    // The last two rows hold the reduced costs of the real and first-phase cost.
    let mut data = vec![0.0; (m + 2) * width];
    let mut basis = vec![0; m];
    let (mut slack, mut artificial) = (n_structural, usable);
    let scale = rows.iter().fold(1.0f64, |s, r| s.max(r.1.abs()));
    for (i, (row, rhs, equality)) in rows.iter().enumerate() {
        let sign = if *rhs < 0.0 { -1.0 } else { 1.0 };
        let out = &mut data[i * width..][..width];
        for (o, a) in out.iter_mut().zip(row) {
            *o = sign * a;
        }
        out[width - 1] = sign * rhs;
        if !equality {
            out[slack] = sign;
            basis[i] = slack;
            slack += 1;
        }
        if *equality || *rhs < 0.0 {
            out[artificial] = 1.0;
            basis[i] = artificial;
            artificial += 1;
            for j in (0..usable).chain([width - 1]) {
                data[(m + 1) * width + j] -= data[i * width + j];
            }
        }
    }
    for (v, &c) in variables.iter().zip(&cost) {
        data[m * width + v.column] = c * v.sign;
        if v.free {
            data[m * width + v.column + 1] = -c;
        }
    }

    let mut tableau = Tableau {
        client,
        data: Tensor::<R>::from_slice(&data, &[m + 2, width], client.device())?,
        basis,
        usable,
        pivots: 0,
    };

    if n_artificial > 0 {
        let phase = tableau.run(m + 1, options)?;
        let missing = -tableau.row(m + 1)?[width - 1];
        if missing > options.tol.max(PIVOT_TOL) * scale * (m as f64) {
            let message = match phase {
                Phase::OutOfPivots => "Maximum iterations reached",
                _ => "Problem is infeasible",
            };
            return finish(
                nearest_to_zero(),
                f64::INFINITY,
                tableau.pivots,
                false,
                message,
            );
        }
        tableau.expel_artificials()?;
    }
    let phase = tableau.run(m, options)?;

    let rhs = tableau.column(width - 1)?;
    let mut values = vec![0.0; width];
    for (&b, &r) in tableau.basis.iter().zip(&rhs) {
        values[b] = r.max(0.0);
    }
    let x: Vec<f64> = variables
        .iter()
        .enumerate()
        .map(|(j, v)| {
            let split = if v.free { values[v.column + 1] } else { 0.0 };
            let x = v.offset + v.sign * values[v.column] - split;
            x.max(lower[j]).min(upper[j])
        })
        .collect();
    let fun = dot(&cost, &x);
    let nit = tableau.pivots;
    match phase {
        Phase::Optimal => finish(x, fun, nit, true, "Optimal solution found"),
        Phase::Unbounded => finish(x, f64::NEG_INFINITY, nit, false, "Problem is unbounded"),
        Phase::OutOfPivots => finish(x, fun, nit, false, "Maximum iterations reached"),
    }
}

impl<R, C> Tableau<'_, R, C>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + CompareOps<R> + RuntimeClient<R>,
{
    fn row(&self, i: usize) -> OptimizeResult<Vec<f64>> {
        Ok(host_f64(&self.data.narrow(0, i, 1)?)?)
    }

    fn column(&self, j: usize) -> OptimizeResult<Vec<f64>> {
        Ok(host_f64(&self.data.narrow(1, j, 1)?)?)
    }

    /// Pivot until no usable column lowers the cost in row `cost_row`.
    fn run(&mut self, cost_row: usize, options: &LinProgOptions) -> OptimizeResult<Phase> {
        let rhs_column = self.data.shape()[1] - 1;
        let mut stalled = 0;
        loop {
            let costs = self.row(cost_row)?;
            let costs = &costs[..self.usable];
            let bland = stalled > STALL_LIMIT;
            let entering = if bland {
                costs.iter().position(|&c| c < -options.tol)
            } else {
                (0..costs.len())
                    .filter(|&j| costs[j] < -options.tol)
                    .min_by(|&i, &j| costs[i].total_cmp(&costs[j]))
            };
            let Some(entering) = entering else {
                return Ok(Phase::Optimal);
            };
            if self.pivots >= options.max_iter {
                return Ok(Phase::OutOfPivots);
            }

            // The row that reaches zero first. Ties go to the largest pivot,
            // or to the lowest variable under Bland's rule.
            let column = self.column(entering)?;
            let rhs = self.column(rhs_column)?;
            let ratio = |i: usize| rhs[i].max(0.0) / column[i];
            let open: Vec<usize> = (0..self.basis.len())
                .filter(|&i| column[i] > PIVOT_TOL)
                .collect();
            let least = open.iter().map(|&i| ratio(i)).fold(f64::INFINITY, f64::min);
            let tied = open
                .into_iter()
                .filter(|&i| ratio(i) <= least + 1e-12 * (1.0 + least));
            let leaving = if bland {
                tied.min_by_key(|&i| self.basis[i])
            } else {
                tied.max_by(|&i, &j| column[i].total_cmp(&column[j]))
            };
            let Some(leaving) = leaving else {
                return Ok(Phase::Unbounded);
            };
            stalled = if least > 1e-12 { 0 } else { stalled + 1 };
            self.pivot(leaving, entering, column)?;
        }
    }

    /// Swap artificial variables, now zero, for real ones. A row without a
    /// pivot repeats the others and stays as it is.
    fn expel_artificials(&mut self) -> OptimizeResult<()> {
        for i in 0..self.basis.len() {
            if self.basis[i] < self.usable {
                continue;
            }
            let row = self.row(i)?;
            let best = (0..self.usable).max_by(|&a, &b| row[a].abs().total_cmp(&row[b].abs()));
            if let Some(j) = best
                && row[j].abs() > PIVOT_TOL
            {
                let column = self.column(j)?;
                self.pivot(i, j, column)?;
            }
        }
        Ok(())
    }

    /// Solve row `row` for `column`, whose current values are `factors`.
    fn pivot(&mut self, row: usize, column: usize, factors: Vec<f64>) -> OptimizeResult<()> {
        let scaled = self
            .client
            .div_scalar(&self.data.narrow(0, row, 1)?.contiguous()?, factors[row])?;
        // Subtracting `factor - 1` times the scaled row leaves the pivot row scaled.
        let rows = factors.len();
        let mut factors = factors;
        factors[row] -= 1.0;
        let factors = Tensor::<R>::from_slice(&factors, &[rows, 1], self.client.device())?;
        let update = self.client.matmul(&factors, &scaled)?;
        self.data = self.client.sub(&self.data, &update)?;
        self.basis[row] = column;
        self.pivots += 1;
        Ok(())
    }
}

/// Write each variable as a non-negative column, or two when it has no bound.
fn place_variables(lower: &[f64], upper: &[f64]) -> (Vec<Variable>, usize) {
    let mut next = 0;
    let variables = lower
        .iter()
        .zip(upper)
        .map(|(&l, &u)| {
            let column = next;
            let free = !l.is_finite() && !u.is_finite();
            next += 1 + usize::from(free);
            let (offset, sign) = match (l.is_finite(), u.is_finite()) {
                (true, _) => (l, 1.0),
                (false, true) => (u, -1.0),
                (false, false) => (0.0, 1.0),
            };
            Variable {
                column,
                offset,
                sign,
                free,
            }
        })
        .collect();
    (variables, next)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn invalid(what: &str) -> OptimizeError {
    OptimizeError::InvalidInput {
        context: format!("simplex: {what}"),
    }
}

/// Lower and upper bounds, 0 and infinity where missing.
pub(super) fn read_bounds<R: Runtime<DType = DType>>(
    constraints: &TensorLinearConstraints<R>,
    n: usize,
) -> OptimizeResult<(Vec<f64>, Vec<f64>)> {
    let read = |t: &Option<Tensor<R>>, missing: f64| -> OptimizeResult<Vec<f64>> {
        let Some(t) = t else {
            return Ok(vec![missing; n]);
        };
        let v = host_f64(t)?;
        if v.len() != n {
            return Err(invalid("one bound per variable is needed"));
        }
        if v.iter().any(|b| b.is_nan()) {
            return Err(invalid("a bound is not a number"));
        }
        Ok(v)
    };
    let lower = read(&constraints.lower_bounds, 0.0)?;
    let upper = read(&constraints.upper_bounds, f64::INFINITY)?;
    if lower.contains(&f64::INFINITY) || upper.contains(&f64::NEG_INFINITY) {
        return Err(invalid("a bound leaves no finite value"));
    }
    Ok((lower, upper))
}

/// The rows of one constraint matrix and their right-hand sides.
fn read_rows<R: Runtime<DType = DType>>(
    a: &Option<Tensor<R>>,
    b: &Option<Tensor<R>>,
    n: usize,
    names: &str,
) -> OptimizeResult<(Vec<f64>, Vec<f64>)> {
    match (a, b) {
        (Some(a), Some(b)) => {
            let rows = host_f64(a)?;
            let rhs = host_f64(b)?;
            if a.shape().len() != 2 || a.shape()[1] != n || a.shape()[0] != rhs.len() {
                return Err(invalid(&format!(
                    "{names} have shapes {:?} and {:?} for {n} variables",
                    a.shape(),
                    b.shape()
                )));
            }
            if rows.iter().chain(&rhs).any(|v| !v.is_finite()) {
                return Err(invalid(&format!("{names} must be finite")));
            }
            Ok((rows, rhs))
        }
        (None, None) => Ok((vec![], vec![])),
        _ => Err(invalid(&format!(
            "{names} must both be provided or both be None"
        ))),
    }
}
