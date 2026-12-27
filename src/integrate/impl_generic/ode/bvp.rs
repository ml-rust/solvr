//! Boundary Value Problem (BVP) solver using collocation.
//!
//! Solves two-point BVPs of the form:
//!   dy/dx = f(x, y)
//!   bc(y(a), y(b)) = 0
//!
//! Three-stage Lobatto IIIA collocation of order 4. The solution between the
//! mesh points is a cubic, and the mesh is refined where that cubic misses the
//! equation (Kierzenka and Shampine, "A BVP Solver Based on Residual Control
//! and the MATLAB PSE", 2001).
//!
//! `f` runs on the device. The mesh and the small blocks of Newton's method are
//! handled on the host.
use crate::DType;
use crate::common::host_f64;

use numr::error::Result;
use numr::ops::{LinalgOps, ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::integrate::error::{IntegrateError, IntegrateResult};
use crate::integrate::ode::BVPOptions;
use crate::integrate::traits::BVPResult;

/// Newton steps on one mesh.
const NEWTON_STEPS: usize = 30;

/// How exactly the collocation equations are solved, relative to the tolerance.
const NEWTON_SHARE: f64 = 1e-3;

fn invalid(context: String) -> IntegrateError {
    IntegrateError::InvalidInput { context }
}

/// The user's equations with states as host vectors.
struct Problem<'a, R: Runtime<DType = DType>, F, BC> {
    f: F,
    bc: BC,
    n: usize,
    device: &'a R::Device,
}

impl<R, F, BC> Problem<'_, R, F, BC>
where
    R: Runtime<DType = DType>,
    F: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
    BC: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
{
    fn read(&self, t: &Tensor<R>, name: &str) -> IntegrateResult<Vec<f64>> {
        let values = host_f64(t)?;
        if values.len() != self.n {
            let (got, n) = (values.len(), self.n);
            return Err(invalid(format!(
                "solve_bvp: {name} gave {got} values, not {n}"
            )));
        }
        Ok(values)
    }

    fn state(&self, y: &[f64]) -> Result<Tensor<R>> {
        Tensor::from_slice(y, &[self.n], self.device)
    }

    fn slope(&self, x: f64, y: &[f64]) -> IntegrateResult<Vec<f64>> {
        let x = Tensor::<R>::from_slice(&[x], &[1], self.device)?;
        self.read(&(self.f)(&x, &self.state(y)?)?, "f")
    }

    fn ends(&self, a: &[f64], b: &[f64]) -> IntegrateResult<Vec<f64>> {
        self.read(&(self.bc)(&self.state(a)?, &self.state(b)?)?, "bc")
    }
}

/// Row-major Jacobian of `g` at `y` by forward differences from `g(y) = base`.
fn differences(
    y: &[f64],
    base: &[f64],
    g: impl Fn(&[f64]) -> IntegrateResult<Vec<f64>>,
) -> IntegrateResult<Vec<f64>> {
    let n = y.len();
    let mut m = vec![0.0; n * n];
    let mut moved = y.to_vec();
    for j in 0..n {
        moved[j] = y[j] + f64::EPSILON.sqrt() * (1.0 + y[j].abs());
        let step = moved[j] - y[j];
        for (i, v) in g(&moved)?.iter().enumerate() {
            m[i * n + j] = (v - base[i]) / step;
        }
        moved[j] = y[j];
    }
    Ok(m)
}

/// A solution on a mesh, `y` and `f` with one row per mesh point.
struct Solution {
    x: Vec<f64>,
    y: Vec<Vec<f64>>,
    f: Vec<Vec<f64>>,
    /// Slopes at the middle of each interval.
    middle: Vec<Vec<f64>>,
    /// Left-over of the collocation equations per interval, then of `bc`.
    residual: Vec<Vec<f64>>,
}

/// The middle of the cubic through both ends with the slopes `f`.
fn midpoint(h: f64, y: [&[f64]; 2], f: [&[f64]; 2]) -> Vec<f64> {
    (0..y[0].len())
        .map(|v| (y[0][v] + y[1][v]) / 2.0 - h / 8.0 * (f[1][v] - f[0][v]))
        .collect()
}

impl Solution {
    fn at<R, F, BC>(
        problem: &Problem<'_, R, F, BC>,
        x: Vec<f64>,
        y: Vec<Vec<f64>>,
    ) -> IntegrateResult<Self>
    where
        R: Runtime<DType = DType>,
        F: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
        BC: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
    {
        let slopes = x.iter().zip(&y).map(|(&x, y)| problem.slope(x, y));
        let f = slopes.collect::<IntegrateResult<Vec<_>>>()?;
        let (mut middle, mut residual) = (vec![], vec![]);
        for i in 0..x.len() - 1 {
            let h = x[i + 1] - x[i];
            let centre = midpoint(h, [&y[i], &y[i + 1]], [&f[i], &f[i + 1]]);
            let slope = problem.slope(x[i] + h / 2.0, &centre)?;
            let left = (0..problem.n)
                .map(|v| {
                    let mean = (f[i][v] + 4.0 * slope[v] + f[i + 1][v]) / 6.0;
                    y[i + 1][v] - y[i][v] - h * mean
                })
                .collect();
            residual.push(left);
            middle.push(slope);
        }
        residual.push(problem.ends(&y[0], &y[x.len() - 1])?);
        Ok(Self {
            x,
            y,
            f,
            middle,
            residual,
        })
    }

    /// Largest left-over as a share of what the tolerances allow.
    fn miss(&self, options: &BVPOptions) -> f64 {
        let mut worst = 0.0f64;
        for (i, slope) in self.middle.iter().enumerate() {
            let h = self.x[i + 1] - self.x[i];
            for (r, s) in self.residual[i].iter().zip(slope) {
                worst = worst.max((1.5 * r / h).abs() / (options.atol + options.rtol * s.abs()));
            }
        }
        let size = self.y.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
        for r in &self.residual[self.middle.len()] {
            worst = worst.max(r.abs() / (options.atol + options.rtol * size));
        }
        if self.residual.iter().flatten().all(|r| r.is_finite()) {
            worst
        } else {
            f64::INFINITY
        }
    }

    /// Value and slope of the cubic of interval `i` at the share `s` of it.
    fn cubic(&self, i: usize, s: f64) -> (Vec<f64>, Vec<f64>) {
        let h = self.x[i + 1] - self.x[i];
        (0..self.y[i].len())
            .map(|v| {
                let (a, b) = (self.y[i][v], self.y[i + 1][v]);
                let (p, q) = (h * self.f[i][v], h * self.f[i + 1][v]);
                let (c, d) = (3.0 * (b - a) - 2.0 * p - q, 2.0 * (a - b) + p + q);
                (
                    a + s * (p + s * (c + s * d)),
                    (p + s * (2.0 * c + s * 3.0 * d)) / h,
                )
            })
            .unzip()
    }

    /// Root mean square by which each cubic misses the equation, as a share of
    /// what the tolerances allow.
    fn defects<R, F, BC>(
        &self,
        problem: &Problem<'_, R, F, BC>,
        options: &BVPOptions,
    ) -> IntegrateResult<Vec<f64>>
    where
        R: Runtime<DType = DType>,
        F: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
        BC: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
    {
        // Lobatto's rule with 5 points. The ends have no defect.
        let shift = (3.0f64 / 7.0).sqrt() / 2.0;
        let points = [(0.5 - shift, 49.0), (0.5, 64.0), (0.5 + shift, 49.0)];
        (0..self.middle.len())
            .map(|i| {
                let h = self.x[i + 1] - self.x[i];
                let mut sum = 0.0;
                for (s, weight) in points {
                    let (y, slope) = self.cubic(i, s);
                    let f = problem.slope(self.x[i] + s * h, &y)?;
                    for (slope, f) in slope.iter().zip(&f) {
                        let miss = (slope - f) / (options.atol + options.rtol * f.abs());
                        sum += weight / 180.0 * miss * miss;
                    }
                }
                Ok(sum.sqrt())
            })
            .collect()
    }
}

/// Reduce the first `columns` of the rows to an upper triangle.
///
/// Returns `false` when they are singular.
fn eliminate(rows: &mut [Vec<f64>], columns: usize) -> bool {
    for c in 0..columns {
        let size = |r: &Vec<f64>| r[c].abs();
        let Some(p) = (c..rows.len()).max_by(|&a, &b| size(&rows[a]).total_cmp(&size(&rows[b])))
        else {
            return false;
        };
        rows.swap(c, p);
        let (top, below) = rows.split_at_mut(c + 1);
        let pivot = &top[c];
        if pivot[c] == 0.0 || !pivot[c].is_finite() {
            return false;
        }
        for row in below {
            let factor = row[c] / pivot[c];
            if factor != 0.0 {
                for (v, p) in row[c..].iter_mut().zip(&pivot[c..]) {
                    *v -= factor * p;
                }
            }
        }
    }
    true
}

/// The Newton correction of every state, `None` when it is not unique.
///
/// The equations of an interval only tie its two ends together. Going from
/// left to right, each inner state is eliminated in favour of the first and the
/// next one, which leaves a system for both ends.
fn correction<R, F, BC>(
    problem: &Problem<'_, R, F, BC>,
    now: &Solution,
) -> IntegrateResult<Option<Vec<Vec<f64>>>>
where
    R: Runtime<DType = DType>,
    F: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
    BC: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
{
    let (n, m) = (problem.n, now.x.len());
    let jacobian =
        |x: f64, y: &[f64], f: &[f64]| differences(y, f, |y: &[f64]| problem.slope(x, y));
    let mut slopes = Vec::with_capacity(m);
    for i in 0..m {
        slopes.push(jacobian(now.x[i], &now.y[i], &now.f[i])?);
    }
    // Rows over [state i, first state, state i + 1, right-hand side].
    let width = 3 * n + 1;
    let mut open: Vec<Vec<f64>> = vec![];
    let mut done: Vec<Vec<Vec<f64>>> = vec![];
    for i in 0..m - 1 {
        let h = now.x[i + 1] - now.x[i];
        let ys = [&now.y[i][..], &now.y[i + 1]];
        let centre = midpoint(h, ys, [&now.f[i], &now.f[i + 1]]);
        let middle = jacobian(now.x[i] + h / 2.0, &centre, &now.middle[i])?;
        let mut rows = std::mem::take(&mut open);
        for r in 0..n {
            let mut row = vec![0.0; width];
            for c in 0..n {
                let through =
                    |j: &[f64]| -> f64 { (0..n).map(|k| middle[r * n + k] * j[k * n + c]).sum() };
                let (left, right) = (&slopes[i], &slopes[i + 1]);
                let (one, both) = (f64::from(r == c), 2.0 * middle[r * n + c]);
                let dl = -one - h / 6.0 * (left[r * n + c] + both + h / 2.0 * through(left));
                let dr = one - h / 6.0 * (right[r * n + c] + both - h / 2.0 * through(right));
                row[if i == 0 { n + c } else { c }] = dl;
                row[2 * n + c] = dr;
            }
            row[3 * n] = -now.residual[i][r];
            rows.push(row);
        }
        if i > 0 {
            if !eliminate(&mut rows, n) {
                return Ok(None);
            }
            open = rows.split_off(n);
            done.push(rows);
        } else {
            open = rows;
        }
        // The next state becomes the one to eliminate.
        for row in &mut open {
            for c in 0..n {
                row[c] = std::mem::take(&mut row[2 * n + c]);
            }
        }
    }
    // [last state, first state, right-hand side]
    let (first, last) = (&now.y[0], &now.y[m - 1]);
    let base = &now.residual[m - 1];
    let by_first = differences(first, base, |y| problem.ends(y, last))?;
    let by_last = differences(last, base, |y| problem.ends(first, y))?;
    let mut rows: Vec<Vec<f64>> = open
        .iter()
        .map(|r| [&r[..2 * n], &r[3 * n..]].concat())
        .collect();
    for (r, residual) in base.iter().enumerate().take(n) {
        let row = r * n..(r + 1) * n;
        rows.push([&by_last[row.clone()], &by_first[row], &[-residual]].concat());
    }
    if !eliminate(&mut rows, 2 * n) {
        return Ok(None);
    }
    let back = |rows: &[Vec<f64>], size: usize, rhs: &dyn Fn(&[f64]) -> f64| {
        let mut x = vec![0.0; size];
        for i in (0..size).rev() {
            let known: f64 = (i + 1..size).map(|j| rows[i][j] * x[j]).sum();
            x[i] = (rhs(&rows[i]) - known) / rows[i][i];
        }
        x
    };
    let mut ends = back(&rows, 2 * n, &|r| r[2 * n]);
    let first = ends.split_off(n);
    let mut all = vec![vec![]; m];
    all[m - 1] = ends;
    for i in (1..m - 1).rev() {
        let next = &all[i + 1];
        all[i] = back(&done[i - 1], n, &|r| {
            let known: f64 = (0..n)
                .map(|c| r[n + c] * first[c] + r[2 * n + c] * next[c])
                .sum();
            r[3 * n] - known
        });
    }
    all[0] = first;
    Ok(all.iter().flatten().all(|v| v.is_finite()).then_some(all))
}

/// Solve the collocation equations on the mesh of `now` by damped Newton steps.
///
/// Returns whether that worked.
fn settle<R, F, BC>(
    problem: &Problem<'_, R, F, BC>,
    now: &mut Solution,
    options: &BVPOptions,
) -> IntegrateResult<bool>
where
    R: Runtime<DType = DType>,
    F: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
    BC: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
{
    let mut miss = now.miss(options);
    for _ in 0..NEWTON_STEPS {
        if miss <= NEWTON_SHARE {
            return Ok(true);
        }
        let Some(change) = correction(problem, now)? else {
            return Ok(false);
        };
        let mut share = 1.0;
        loop {
            let moved = now
                .y
                .iter()
                .zip(&change)
                .map(|(y, d)| y.iter().zip(d).map(|(y, d)| y + share * d).collect())
                .collect();
            let next = Solution::at(problem, now.x.clone(), moved)?;
            let after = next.miss(options);
            if after <= (1.0 - 0.2 * share) * miss {
                (*now, miss) = (next, after);
                break;
            }
            share /= 2.0;
            if share < 1e-3 {
                // Rounding may stop the progress just before the goal.
                return Ok(miss <= 0.1);
            }
        }
    }
    Ok(miss <= NEWTON_SHARE)
}

/// BVP solver implementation using collocation method.
///
/// Uses 4th order Lobatto IIIA collocation with mesh refinement. Not
/// converging is not an error: the result then has `success` false and says why.
///
/// # Errors
///
/// An error for unusable inputs, and when `f` or `bc` fails.
pub fn bvp_impl<R, C, F, BC>(
    client: &C,
    f: F,
    bc: BC,
    x_init: &Tensor<R>,
    y_init: &Tensor<R>,
    options: &BVPOptions,
) -> IntegrateResult<BVPResult<R>>
where
    R: Runtime<DType = DType>,
    C: TensorOps<R> + ScalarOps<R> + LinalgOps<R> + RuntimeClient<R>,
    F: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
    BC: Fn(&Tensor<R>, &Tensor<R>) -> Result<Tensor<R>>,
{
    let device = client.device();
    let (x, y) = (host_f64(x_init)?, host_f64(y_init)?);
    let m = x.len();
    let n = match *y_init.shape() {
        [n, columns] if columns == m && n > 0 => n,
        [columns] if columns == m => 1,
        ref shape => {
            return Err(invalid(format!(
                "solve_bvp: y has shape {shape:?}, expected [variables, {m}]"
            )));
        }
    };
    if m < 2 || !x.windows(2).all(|w| w[0] < w[1]) || !x[m - 1].is_finite() || !x[0].is_finite() {
        return Err(invalid(
            "solve_bvp: x needs at least 2 points in ascending order".to_string(),
        ));
    }
    if !(options.rtol >= 0.0 && options.atol >= 0.0 && options.rtol + options.atol > 0.0) {
        return Err(invalid(
            "solve_bvp: the tolerances must be positive".to_string(),
        ));
    }
    let problem = Problem::<R, F, BC> { f, bc, n, device };
    let y = (0..m)
        .map(|i| (0..n).map(|v| y[v * m + i]).collect())
        .collect();
    let mut now = Solution::at(&problem, x, y)?;
    let mut niter = 0;
    let failure = loop {
        if niter >= options.max_iter {
            break Some("Maximum iterations reached".to_string());
        }
        niter += 1;
        if !settle(&problem, &mut now, options)? {
            break Some("Newton's method found no solution from this guess".to_string());
        }
        let defects = now.defects(&problem, options)?;
        // One more point halves an interval, two divide it by three.
        let extra: Vec<usize> = defects
            .iter()
            .map(|&d| {
                if d <= 1.0 {
                    0
                } else {
                    1 + usize::from(d > 100.0)
                }
            })
            .collect();
        let added: usize = extra.iter().sum();
        if added == 0 {
            break None;
        }
        if now.x.len() + added > options.max_mesh_size {
            let most = options.max_mesh_size;
            break Some(format!("the tolerances need more than {most} mesh points"));
        }
        let (mut x, mut y) = (vec![], vec![]);
        for (i, &extra) in extra.iter().enumerate() {
            x.push(now.x[i]);
            y.push(now.y[i].clone());
            for k in 1..=extra {
                let s = k as f64 / (extra + 1) as f64;
                x.push(now.x[i] + s * (now.x[i + 1] - now.x[i]));
                y.push(now.cubic(i, s).0);
            }
        }
        x.extend(now.x.last());
        y.extend(now.y.last().cloned());
        now = Solution::at(&problem, x, y)?;
    };

    let m = now.x.len();
    let by_variable = |rows: &[Vec<f64>]| -> Vec<f64> {
        (0..n)
            .flat_map(|v| rows.iter().map(move |r| r[v]))
            .collect()
    };
    Ok(BVPResult {
        x: Tensor::from_slice(&now.x, &[m], device)?,
        y: Tensor::from_slice(&by_variable(&now.y), &[n, m], device)?,
        residual: Tensor::from_slice(&by_variable(&now.residual), &[n * m], device)?,
        success: failure.is_none(),
        niter,
        mesh_size: m,
        message: failure,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    fn setup() -> (CpuDevice, CpuClient) {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        (device, client)
    }

    #[test]
    fn test_bvp_linear() {
        let (device, client) = setup();

        // Solve y'' = 0 with y(0) = 0, y(1) = 1
        // As first-order system: y1' = y2, y2' = 0
        // Solution: y1 = x, y2 = 1

        let n_points = 5;
        let x_data: Vec<f64> = (0..n_points)
            .map(|i| i as f64 / (n_points - 1) as f64)
            .collect();
        let x = Tensor::<CpuRuntime>::from_slice(&x_data, &[n_points], &device).unwrap();

        // Initial guess: y1 = x, y2 = 1
        let mut y_data = Vec::with_capacity(2 * n_points);
        for &xi in &x_data {
            y_data.push(xi); // y1 initial guess
        }
        y_data.extend(std::iter::repeat_n(1.0, n_points)); // y2 initial guess
        let y = Tensor::<CpuRuntime>::from_slice(&y_data, &[2, n_points], &device).unwrap();

        let result = bvp_impl(
            &client,
            |_x, y| {
                // f(x, y) = [y2, 0]
                let y_vec: Vec<f64> = y.to_vec();
                let n_vars = y_vec.len();
                let f_vec = vec![y_vec[n_vars / 2], 0.0]; // y2 and 0
                Tensor::<CpuRuntime>::from_slice(&f_vec, &[2], &device)
            },
            |ya, yb| {
                // bc: y1(0) = 0, y1(1) = 1
                let ya_vec: Vec<f64> = ya.to_vec();
                let yb_vec: Vec<f64> = yb.to_vec();
                let bc_vec = vec![ya_vec[0], yb_vec[0] - 1.0];
                Tensor::<CpuRuntime>::from_slice(&bc_vec, &[2], &device)
            },
            &x,
            &y,
            &BVPOptions::default(),
        )
        .unwrap();

        assert!(result.success, "BVP should converge: {:?}", result.message);

        // Check solution: y1 should be close to x
        let y_final: Vec<f64> = result.y.to_vec();
        let x_final: Vec<f64> = result.x.to_vec();
        let n = x_final.len();

        for i in 0..n {
            let y1 = y_final[i];
            let expected = x_final[i];
            assert!(
                (y1 - expected).abs() < 0.1,
                "At x={}, y1={}, expected {}",
                x_final[i],
                y1,
                expected
            );
        }
    }
}
