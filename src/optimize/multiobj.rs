//! Constrained multi-objective optimization via NSGA-II.
//!
//! Implements Deb et al. (2002) Non-dominated Sorting Genetic Algorithm II
//! with constrained domination, Simulated Binary Crossover (SBX), polynomial
//! mutation, elitist `(mu + lambda)` selection, and exact 2D hypervolume.

use std::cmp::Ordering;

use crate::optimize::constrained::traits::types::EvalStatus;
use crate::optimize::doe::{
    LatinHypercubeOptions, Xoshiro256PlusPlus, latin_hypercube, validate_box_bounds,
};
use crate::optimize::error::{OptimizeError, OptimizeResult};

/// Objective and constraint evaluation returned by a multi-objective callback.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiObjEval {
    /// Objective values to minimize (all objectives are minimized).
    pub objectives: Vec<f64>,
    /// Total constraint violation (`<= 0.0` means feasible, `> 0.0` means infeasible).
    pub constraint_violation: f64,
}

/// Configuration options for [`nsga2`].
#[derive(Debug, Clone, PartialEq)]
pub struct Nsga2Options {
    /// Population size (must be `>= 4`).
    pub pop_size: usize,
    /// Number of evolutionary generations.
    pub generations: usize,
    /// Probability of applying Simulated Binary Crossover (SBX) to a parent pair.
    pub crossover_prob: f64,
    /// SBX distribution index (`eta_c >= 0.0`).
    pub crossover_eta: f64,
    /// Per-variable polynomial mutation probability; defaults to `1.0 / dim` when `None`.
    pub mutation_prob: Option<f64>,
    /// Polynomial mutation distribution index (`eta_m >= 0.0`).
    pub mutation_eta: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// When `true`, initialize the population with maximin Latin Hypercube Sampling.
    pub init_with_lhs: bool,
}

impl Default for Nsga2Options {
    fn default() -> Self {
        Self {
            pop_size: 60,
            generations: 100,
            crossover_prob: 0.9,
            crossover_eta: 20.0,
            mutation_prob: None,
            mutation_eta: 20.0,
            seed: 42,
            init_with_lhs: true,
        }
    }
}

/// A single evaluated candidate solution from [`nsga2`].
#[derive(Debug, Clone, PartialEq)]
pub struct Nsga2Solution {
    /// Decision vector within `[lower, upper]`.
    pub x: Vec<f64>,
    /// Objective values (empty when the evaluation fell in `EvalStatus::InfeasibleDomain`).
    pub objectives: Vec<f64>,
    /// Non-negative constraint violation (`f64::INFINITY` for domain-infeasible points).
    pub constraint_violation: f64,
    /// `true` when the point is domain-valid and `constraint_violation <= 0.0`.
    pub feasible: bool,
    /// Non-domination rank (`0` is the first Pareto front).
    pub rank: usize,
    /// NSGA-II crowding distance (`f64::INFINITY` for boundary points).
    pub crowding_distance: f64,
}

/// Result returned by [`nsga2`].
#[derive(Debug, Clone, PartialEq)]
pub struct Nsga2Result {
    /// Rank-0 feasible (or best-available if none feasible) non-dominated solutions,
    /// sorted deterministically by `objectives[0]`.
    pub pareto_front: Vec<Nsga2Solution>,
    /// Final population of size `pop_size`.
    pub population: Vec<Nsga2Solution>,
    /// Number of generations executed.
    pub generations: usize,
    /// Total number of objective callback evaluations.
    pub nfev: usize,
    /// Number of evaluations that returned [`EvalStatus::InfeasibleDomain`] or non-finite values.
    pub infeasible_evals: usize,
}

#[derive(Clone)]
struct Individual {
    x: Vec<f64>,
    objectives: Vec<f64>,
    cv: f64,
    domain_valid: bool,
    rank: usize,
    crowding_distance: f64,
}

impl Individual {
    fn is_feasible(&self) -> bool {
        self.domain_valid && self.cv <= 0.0
    }

    fn into_solution(self) -> Nsga2Solution {
        let feasible = self.is_feasible();
        Nsga2Solution {
            x: self.x,
            objectives: self.objectives,
            constraint_violation: self.cv,
            feasible,
            rank: self.rank,
            crowding_distance: self.crowding_distance,
        }
    }
}

/// Constrained domination check (Deb et al., 2002) with non-fatal domain infeasibility.
///
/// - Any domain-valid point dominates an `InfeasibleDomain` point.
/// - Any feasible point (`cv <= 0`) dominates an infeasible point (`cv > 0`).
/// - Between two infeasible points, smaller `cv` dominates.
/// - Between two feasible points, standard Pareto domination applies (minimization).
fn dominates(a: &Individual, b: &Individual) -> bool {
    if a.domain_valid && !b.domain_valid {
        return true;
    }
    if !a.domain_valid {
        return false;
    }

    let a_feas = a.cv <= 0.0;
    let b_feas = b.cv <= 0.0;

    if a_feas && !b_feas {
        return true;
    }
    if !a_feas && b_feas {
        return false;
    }
    if !a_feas && !b_feas {
        return a.cv < b.cv;
    }

    let mut strictly_better = false;
    for (&fa, &fb) in a.objectives.iter().zip(b.objectives.iter()) {
        if fa > fb {
            return false;
        }
        if fa < fb {
            strictly_better = true;
        }
    }
    strictly_better
}

/// Reusable buffers for NSGA-II non-dominated sorting, crowding distance, and truncation.
struct Nsga2Workspace {
    domination_count: Vec<usize>,
    dominated_sets: Vec<Vec<usize>>,
    crowding_order: Vec<usize>,
    keep: Vec<bool>,
}

impl Nsga2Workspace {
    fn new(pop_size: usize) -> Self {
        let cap = pop_size * 2;
        Self {
            domination_count: vec![0; cap],
            dominated_sets: vec![Vec::new(); cap],
            crowding_order: Vec::with_capacity(cap),
            keep: vec![false; cap],
        }
    }
}

/// Fast non-dominated sorting (Deb et al., 2002). Assigns `rank` to each individual
/// and returns indices grouped by front.
fn fast_non_dominated_sort(pop: &mut [Individual], ws: &mut Nsga2Workspace) -> Vec<Vec<usize>> {
    let n = pop.len();
    ws.domination_count.resize(n, 0);
    ws.domination_count[..n].fill(0);
    if ws.dominated_sets.len() < n {
        ws.dominated_sets.resize_with(n, Vec::new);
    }
    for s in &mut ws.dominated_sets[..n] {
        s.clear();
    }

    let mut fronts: Vec<Vec<usize>> = Vec::new();
    let mut first_front = Vec::new();
    for p in 0..n {
        for q in 0..n {
            if p == q {
                continue;
            }
            if dominates(&pop[p], &pop[q]) {
                ws.dominated_sets[p].push(q);
            } else if dominates(&pop[q], &pop[p]) {
                ws.domination_count[p] += 1;
            }
        }
        if ws.domination_count[p] == 0 {
            pop[p].rank = 0;
            first_front.push(p);
        }
    }

    if first_front.is_empty() {
        return fronts;
    }

    fronts.push(first_front);
    let mut rank = 0usize;

    while rank < fronts.len() {
        let mut next_front = Vec::new();
        for &p in &fronts[rank] {
            for &q in &ws.dominated_sets[p] {
                ws.domination_count[q] -= 1;
                if ws.domination_count[q] == 0 {
                    pop[q].rank = rank + 1;
                    next_front.push(q);
                }
            }
        }
        rank += 1;
        if !next_front.is_empty() {
            fronts.push(next_front);
        }
    }

    fronts
}

/// Assign NSGA-II crowding distances within a single Pareto front.
fn assign_crowding_distance(
    pop: &mut [Individual],
    front: &[usize],
    n_obj: usize,
    order: &mut Vec<usize>,
) {
    let len = front.len();
    for &idx in front {
        pop[idx].crowding_distance = 0.0;
    }
    if len <= 2 {
        for &idx in front {
            pop[idx].crowding_distance = f64::INFINITY;
        }
        return;
    }
    if n_obj == 0 {
        return;
    }

    // Separate domain-valid individuals so objective indexing is always safe.
    order.clear();
    order.extend(
        front
            .iter()
            .copied()
            .filter(|&idx| pop[idx].domain_valid && pop[idx].objectives.len() == n_obj),
    );

    if order.len() <= 2 {
        for &idx in order.iter() {
            pop[idx].crowding_distance = f64::INFINITY;
        }
        return;
    }

    let vlen = order.len();
    for m in 0..n_obj {
        order.sort_by(|&a, &b| pop[a].objectives[m].total_cmp(&pop[b].objectives[m]));
        pop[order[0]].crowding_distance = f64::INFINITY;
        pop[order[vlen - 1]].crowding_distance = f64::INFINITY;

        let f_min = pop[order[0]].objectives[m];
        let f_max = pop[order[vlen - 1]].objectives[m];
        let span = f_max - f_min;
        if span > 0.0 && span.is_finite() {
            for i in 1..(vlen - 1) {
                let idx = order[i];
                if pop[idx].crowding_distance.is_finite() {
                    let prev_f = pop[order[i - 1]].objectives[m];
                    let next_f = pop[order[i + 1]].objectives[m];
                    pop[idx].crowding_distance += (next_f - prev_f) / span;
                }
            }
        }
    }
}

/// Crowded comparison operator: lower rank wins; ties break by larger crowding distance.
fn crowded_cmp(a: &Individual, b: &Individual) -> Ordering {
    match a.rank.cmp(&b.rank) {
        Ordering::Equal => b.crowding_distance.total_cmp(&a.crowding_distance),
        ord => ord,
    }
}

/// Binary tournament selection using [`crowded_cmp`].
fn binary_tournament(pop: &[Individual], rng: &mut Xoshiro256PlusPlus) -> usize {
    let n = pop.len();
    let i = rng.gen_range(n);
    let mut j = rng.gen_range(n);
    if j == i && n > 1 {
        j = (j + 1) % n;
    }
    if crowded_cmp(&pop[i], &pop[j]) != Ordering::Greater {
        i
    } else {
        j
    }
}

#[inline]
fn sbx_betaq(dist: f64, span: f64, u: f64, eta_c: f64, inv_eta: f64) -> f64 {
    let beta = 1.0 + 2.0 * dist / span;
    let alpha = 2.0 - beta.powf(-(eta_c + 1.0));
    if u <= 1.0 / alpha {
        (u * alpha).powf(inv_eta)
    } else {
        (1.0 / (2.0 - u * alpha).max(1e-30)).powf(inv_eta)
    }
}

/// Bounded Simulated Binary Crossover (SBX).
fn sbx_crossover(
    p1: &[f64],
    p2: &[f64],
    lower: &[f64],
    upper: &[f64],
    crossover_prob: f64,
    eta_c: f64,
    rng: &mut Xoshiro256PlusPlus,
) -> (Vec<f64>, Vec<f64>) {
    let dim = p1.len();
    let mut c1 = p1.to_vec();
    let mut c2 = p2.to_vec();

    if rng.next_f64() > crossover_prob {
        return (c1, c2);
    }

    let inv_eta = 1.0 / (eta_c + 1.0);
    for i in 0..dim {
        let xl = lower[i];
        let xu = upper[i];
        if xu <= xl || rng.next_f64() > 0.5 {
            continue;
        }
        let diff = (p1[i] - p2[i]).abs();
        if diff <= 1e-14 {
            continue;
        }

        let y1 = p1[i].min(p2[i]);
        let y2 = p1[i].max(p2[i]);
        let span = y2 - y1;
        let u = rng.next_f64();

        let betaq1 = sbx_betaq(y1 - xl, span, u, eta_c, inv_eta);
        let child1 = (0.5 * ((y1 + y2) - betaq1 * span)).clamp(xl, xu);

        let betaq2 = sbx_betaq(xu - y2, span, u, eta_c, inv_eta);
        let child2 = (0.5 * ((y1 + y2) + betaq2 * span)).clamp(xl, xu);

        if rng.next_f64() <= 0.5 {
            c1[i] = child1;
            c2[i] = child2;
        } else {
            c1[i] = child2;
            c2[i] = child1;
        }
    }

    (c1, c2)
}

/// Bounded polynomial mutation.
fn polynomial_mutation(
    x: &mut [f64],
    lower: &[f64],
    upper: &[f64],
    mutation_prob: f64,
    eta_m: f64,
    rng: &mut Xoshiro256PlusPlus,
) {
    let mut_pow = 1.0 / (eta_m + 1.0);
    for i in 0..x.len() {
        let xl = lower[i];
        let xu = upper[i];
        let span = xu - xl;
        if span <= 0.0 || rng.next_f64() >= mutation_prob {
            continue;
        }

        let y = x[i].clamp(xl, xu);
        let delta1 = (y - xl) / span;
        let delta2 = (xu - y) / span;
        let u = rng.next_f64();

        let deltaq = if u < 0.5 {
            let xy = 1.0 - delta1;
            let val = (2.0 * u + (1.0 - 2.0 * u) * xy.powf(eta_m + 1.0)).clamp(0.0, 1.0);
            val.powf(mut_pow) - 1.0
        } else {
            let xy = 1.0 - delta2;
            let val = (2.0 * (1.0 - u) + 2.0 * (u - 0.5) * xy.powf(eta_m + 1.0)).clamp(0.0, 1.0);
            1.0 - val.powf(mut_pow)
        };

        x[i] = (y + deltaq * span).clamp(xl, xu);
    }
}

/// Evaluate a single decision vector and convert into an [`Individual`].
fn evaluate_individual<F>(
    eval: &mut F,
    x: Vec<f64>,
    n_obj: &mut Option<usize>,
    nfev: &mut usize,
    infeasible_evals: &mut usize,
) -> OptimizeResult<Individual>
where
    F: FnMut(&[f64]) -> EvalStatus<MultiObjEval>,
{
    *nfev += 1;
    match eval(&x) {
        EvalStatus::Feasible(res)
            if !res.objectives.is_empty()
                && res.objectives.iter().all(|v| v.is_finite())
                && res.constraint_violation.is_finite() =>
        {
            match *n_obj {
                None => *n_obj = Some(res.objectives.len()),
                Some(expected) if res.objectives.len() != expected => {
                    return Err(OptimizeError::InvalidInput {
                        context: format!(
                            "nsga2: objective length {} does not match previous length {}",
                            res.objectives.len(),
                            expected
                        ),
                    });
                }
                Some(_) => {}
            }
            Ok(Individual {
                x,
                objectives: res.objectives,
                cv: res.constraint_violation.max(0.0),
                domain_valid: true,
                rank: 0,
                crowding_distance: 0.0,
            })
        }
        _ => {
            *infeasible_evals += 1;
            Ok(Individual {
                x,
                objectives: Vec::new(),
                cv: f64::INFINITY,
                domain_valid: false,
                rank: 0,
                crowding_distance: 0.0,
            })
        }
    }
}

/// Run constrained NSGA-II multi-objective optimization over `[lower, upper]`.
///
/// Minimizes all objectives returned by `eval`. Points returning
/// [`EvalStatus::InfeasibleDomain`] (or non-finite objectives/constraint violation)
/// are treated as domain-infeasible and strictly dominated by any evaluated point
/// without aborting the run. Requires `options.pop_size >= 4` (odd or even);
/// `options.generations == 0` evaluates and ranks the initial population only.
pub fn nsga2<F>(
    mut eval: F,
    lower: &[f64],
    upper: &[f64],
    options: &Nsga2Options,
) -> OptimizeResult<Nsga2Result>
where
    F: FnMut(&[f64]) -> EvalStatus<MultiObjEval>,
{
    validate_box_bounds(lower, upper, "nsga2")?;

    if options.pop_size < 4 {
        return Err(OptimizeError::InvalidParameter {
            parameter: "pop_size".to_string(),
            message: "nsga2: pop_size must be at least 4".to_string(),
        });
    }
    if !(0.0..=1.0).contains(&options.crossover_prob) {
        return Err(OptimizeError::InvalidParameter {
            parameter: "crossover_prob".to_string(),
            message: "nsga2: crossover_prob must be in [0.0, 1.0]".to_string(),
        });
    }
    if !options.crossover_eta.is_finite() || options.crossover_eta < 0.0 {
        return Err(OptimizeError::InvalidParameter {
            parameter: "crossover_eta".to_string(),
            message: "nsga2: crossover_eta must be finite and >= 0.0".to_string(),
        });
    }
    if !options.mutation_eta.is_finite() || options.mutation_eta < 0.0 {
        return Err(OptimizeError::InvalidParameter {
            parameter: "mutation_eta".to_string(),
            message: "nsga2: mutation_eta must be finite and >= 0.0".to_string(),
        });
    }
    if let Some(mp) = options.mutation_prob
        && !(0.0..=1.0).contains(&mp)
    {
        return Err(OptimizeError::InvalidParameter {
            parameter: "mutation_prob".to_string(),
            message: "nsga2: mutation_prob must be in [0.0, 1.0]".to_string(),
        });
    }

    let dim = lower.len();
    let pop_size = options.pop_size;
    let mutation_prob = options.mutation_prob.unwrap_or(1.0 / (dim as f64));
    let mut rng = Xoshiro256PlusPlus::from_seed(options.seed);

    // Initialize population
    let init_points = if options.init_with_lhs {
        let lhs_opts = LatinHypercubeOptions {
            n_samples: pop_size,
            seed: options.seed,
            centered: false,
            maximin_iters: 25,
        };
        latin_hypercube(lower, upper, &lhs_opts)?
    } else {
        let mut pts = Vec::with_capacity(pop_size);
        for _ in 0..pop_size {
            let mut pt = Vec::with_capacity(dim);
            for j in 0..dim {
                pt.push(lower[j] + rng.next_f64() * (upper[j] - lower[j]));
            }
            pts.push(pt);
        }
        pts
    };

    let mut n_obj: Option<usize> = None;
    let mut nfev = 0usize;
    let mut infeasible_evals = 0usize;

    let mut population = Vec::with_capacity(pop_size);
    for pt in init_points {
        let ind = evaluate_individual(&mut eval, pt, &mut n_obj, &mut nfev, &mut infeasible_evals)?;
        population.push(ind);
    }

    let mut ws = Nsga2Workspace::new(pop_size);

    let fronts = fast_non_dominated_sort(&mut population, &mut ws);
    let obj_dim = n_obj.unwrap_or(0);
    for front in &fronts {
        assign_crowding_distance(&mut population, front, obj_dim, &mut ws.crowding_order);
    }

    // Main evolutionary loop
    for _ in 0..options.generations {
        let mut offspring = Vec::with_capacity(pop_size);
        while offspring.len() < pop_size {
            let p1_idx = binary_tournament(&population, &mut rng);
            let p2_idx = binary_tournament(&population, &mut rng);

            let (mut c1, mut c2) = sbx_crossover(
                &population[p1_idx].x,
                &population[p2_idx].x,
                lower,
                upper,
                options.crossover_prob,
                options.crossover_eta,
                &mut rng,
            );
            polynomial_mutation(
                &mut c1,
                lower,
                upper,
                mutation_prob,
                options.mutation_eta,
                &mut rng,
            );
            polynomial_mutation(
                &mut c2,
                lower,
                upper,
                mutation_prob,
                options.mutation_eta,
                &mut rng,
            );

            offspring.push(evaluate_individual(
                &mut eval,
                c1,
                &mut n_obj,
                &mut nfev,
                &mut infeasible_evals,
            )?);
            if offspring.len() < pop_size {
                offspring.push(evaluate_individual(
                    &mut eval,
                    c2,
                    &mut n_obj,
                    &mut nfev,
                    &mut infeasible_evals,
                )?);
            }
        }

        // Elitist (mu + lambda) truncation
        let mut combined = Vec::with_capacity(population.len() + offspring.len());
        combined.append(&mut population);
        combined.append(&mut offspring);

        let combined_fronts = fast_non_dominated_sort(&mut combined, &mut ws);
        let obj_dim = n_obj.unwrap_or(0);

        let mut selected_indices = Vec::with_capacity(pop_size);
        for mut front in combined_fronts {
            assign_crowding_distance(&mut combined, &front, obj_dim, &mut ws.crowding_order);
            if selected_indices.len() + front.len() <= pop_size {
                selected_indices.extend_from_slice(&front);
            } else {
                front.sort_by(|&a, &b| {
                    combined[b]
                        .crowding_distance
                        .total_cmp(&combined[a].crowding_distance)
                });
                let remaining = pop_size - selected_indices.len();
                selected_indices.extend_from_slice(&front[..remaining]);
                break;
            }
        }

        // Move selected individuals into the next population (reusing population's buffer)
        ws.keep.resize(combined.len(), false);
        ws.keep.fill(false);
        for &idx in &selected_indices {
            ws.keep[idx] = true;
        }
        population.extend(
            combined
                .into_iter()
                .zip(ws.keep.iter().copied())
                .filter_map(|(ind, kept)| if kept { Some(ind) } else { None }),
        );
    }

    // Final non-dominated sort and crowding distance assignment
    let final_fronts = fast_non_dominated_sort(&mut population, &mut ws);
    let obj_dim = n_obj.unwrap_or(0);
    for front in &final_fronts {
        assign_crowding_distance(&mut population, front, obj_dim, &mut ws.crowding_order);
    }

    // Extract rank-0 feasible (or best-available) Pareto front, sorted deterministically by objectives[0]
    let has_feasible = population
        .iter()
        .any(|ind| ind.rank == 0 && ind.is_feasible());
    let mut pareto_front: Vec<Nsga2Solution> = population
        .iter()
        .filter(|ind| ind.rank == 0 && (!has_feasible || ind.is_feasible()))
        .cloned()
        .map(Individual::into_solution)
        .collect();

    pareto_front.sort_by(|a, b| match (a.objectives.first(), b.objectives.first()) {
        (Some(fa), Some(fb)) => match fa.total_cmp(fb) {
            Ordering::Equal => {
                for (oa, ob) in a.objectives.iter().zip(b.objectives.iter()) {
                    let ord = oa.total_cmp(ob);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                a.constraint_violation.total_cmp(&b.constraint_violation)
            }
            ord => ord,
        },
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => a.constraint_violation.total_cmp(&b.constraint_violation),
    });

    let final_pop: Vec<Nsga2Solution> = population
        .into_iter()
        .map(Individual::into_solution)
        .collect();

    Ok(Nsga2Result {
        pareto_front,
        population: final_pop,
        generations: options.generations,
        nfev,
        infeasible_evals,
    })
}

/// Compute exact 2D hypervolume dominated by `front` with respect to `ref_point` (minimization).
///
/// Points not strictly dominated by `ref_point` (i.e. `p[0] >= ref_point[0]` or
/// `p[1] >= ref_point[1]` or non-finite) are ignored. Dominated points within `front`
/// are handled automatically by the sweep-line algorithm.
pub fn hypervolume_2d(front: &[[f64; 2]], ref_point: [f64; 2]) -> f64 {
    if !ref_point[0].is_finite() || !ref_point[1].is_finite() {
        return 0.0;
    }

    let mut pts: Vec<[f64; 2]> = front
        .iter()
        .copied()
        .filter(|p| {
            p[0].is_finite() && p[1].is_finite() && p[0] < ref_point[0] && p[1] < ref_point[1]
        })
        .collect();

    if pts.is_empty() {
        return 0.0;
    }

    pts.sort_by(|a, b| match a[0].total_cmp(&b[0]) {
        Ordering::Equal => a[1].total_cmp(&b[1]),
        ord => ord,
    });

    let mut hv = 0.0;
    let mut best_y = ref_point[1];
    for p in pts {
        if p[1] < best_y {
            hv += (ref_point[0] - p[0]) * (best_y - p[1]);
            best_y = p[1];
        }
    }
    hv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hypervolume_2d_exact() {
        let front = [[0.2, 0.8], [0.5, 0.3], [0.6, 0.6], [1.5, 0.1]];
        let hv = hypervolume_2d(&front, [1.1, 1.1]);
        // Exact: (1.1 - 0.2) * (1.1 - 0.8) + (1.1 - 0.5) * (0.8 - 0.3) = 0.27 + 0.30 = 0.57
        assert!((hv - 0.57).abs() < 1e-12, "got {hv}, expected 0.57");
        assert_eq!(hypervolume_2d(&[], [1.0, 1.0]), 0.0);
    }

    #[test]
    fn test_nsga2_zdt1() {
        let dim = 10;
        let lower = vec![0.0; dim];
        let upper = vec![1.0; dim];
        let options = Nsga2Options {
            pop_size: 60,
            generations: 120,
            seed: 42,
            ..Default::default()
        };

        let result = nsga2(
            |x| {
                let f1 = x[0];
                let sum_tail: f64 = x[1..].iter().sum();
                let g = 1.0 + 9.0 * sum_tail / ((dim - 1) as f64);
                let f2 = g * (1.0 - (f1 / g).sqrt());
                EvalStatus::Feasible(MultiObjEval {
                    objectives: vec![f1, f2],
                    constraint_violation: 0.0,
                })
            },
            &lower,
            &upper,
            &options,
        )
        .unwrap();

        assert!(!result.pareto_front.is_empty());
        assert_eq!(result.infeasible_evals, 0);

        let mean_err: f64 = result
            .pareto_front
            .iter()
            .map(|s| {
                let f1 = s.objectives[0];
                let f2 = s.objectives[1];
                (f2 - (1.0 - f1.sqrt())).abs()
            })
            .sum::<f64>()
            / (result.pareto_front.len() as f64);
        assert!(mean_err < 0.05, "ZDT1 mean Pareto error {mean_err} >= 0.05");

        let pts: Vec<[f64; 2]> = result
            .pareto_front
            .iter()
            .map(|s| [s.objectives[0], s.objectives[1]])
            .collect();
        let hv = hypervolume_2d(&pts, [1.1, 1.1]);
        assert!(hv > 0.80, "ZDT1 hypervolume {hv} <= 0.80");
    }

    #[test]
    fn test_nsga2_zdt3() {
        let dim = 10;
        let lower = vec![0.0; dim];
        let upper = vec![1.0; dim];
        let options = Nsga2Options {
            pop_size: 60,
            generations: 120,
            seed: 99,
            ..Default::default()
        };

        let result = nsga2(
            |x| {
                let f1 = x[0];
                let sum_tail: f64 = x[1..].iter().sum();
                let g = 1.0 + 9.0 * sum_tail / ((dim - 1) as f64);
                let ratio = f1 / g;
                let f2 =
                    g * (1.0 - ratio.sqrt() - ratio * (10.0 * std::f64::consts::PI * f1).sin());
                EvalStatus::Feasible(MultiObjEval {
                    objectives: vec![f1, f2],
                    constraint_violation: 0.0,
                })
            },
            &lower,
            &upper,
            &options,
        )
        .unwrap();

        assert!(!result.pareto_front.is_empty());
        let has_low = result.pareto_front.iter().any(|s| s.objectives[0] < 0.1);
        let has_high = result.pareto_front.iter().any(|s| s.objectives[0] > 0.6);
        assert!(has_low, "ZDT3 front missing low-f1 segment (< 0.1)");
        assert!(has_high, "ZDT3 front missing high-f1 segment (> 0.6)");
    }

    #[test]
    fn test_nsga2_constrained_with_infeasible_domain() {
        let lower = [0.0, 0.0];
        let upper = [1.0, 1.0];
        let options = Nsga2Options {
            pop_size: 50,
            generations: 60,
            seed: 7,
            ..Default::default()
        };

        // Deterministically mark 20% of the domain as InfeasibleDomain (x[1] > 0.8)
        // and enforce an inequality constraint x[0] + x[1] >= 0.4.
        let result = nsga2(
            |x| {
                if x[1] > 0.8 {
                    return EvalStatus::InfeasibleDomain;
                }
                let f1 = x[0];
                let f2 = (1.0 - x[0]).powi(2) + x[1].powi(2);
                let cv = (0.4 - (x[0] + x[1])).max(0.0);
                EvalStatus::Feasible(MultiObjEval {
                    objectives: vec![f1, f2],
                    constraint_violation: cv,
                })
            },
            &lower,
            &upper,
            &options,
        )
        .unwrap();

        assert!(
            result.infeasible_evals > 0,
            "expected some InfeasibleDomain evaluations"
        );
        assert!(!result.pareto_front.is_empty());
        assert!(
            result.pareto_front.iter().all(|s| s.feasible),
            "all Pareto front solutions must be feasible"
        );
        for s in &result.pareto_front {
            assert!(s.x[1] <= 0.8);
            assert!(s.x[0] + s.x[1] >= 0.4 - 1e-12);
        }
    }

    #[test]
    fn test_nsga2_validation_errors() {
        let dummy = |x: &[f64]| {
            EvalStatus::Feasible(MultiObjEval {
                objectives: vec![x[0], 1.0 - x[0]],
                constraint_violation: 0.0,
            })
        };

        assert!(
            nsga2(
                dummy,
                &[0.0],
                &[1.0],
                &Nsga2Options {
                    pop_size: 3,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(nsga2(dummy, &[1.0], &[0.0], &Nsga2Options::default()).is_err());
        assert!(
            nsga2(
                dummy,
                &[0.0],
                &[1.0],
                &Nsga2Options {
                    crossover_prob: 1.5,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}
