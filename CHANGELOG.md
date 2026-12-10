# Changelog

All notable changes to solvr are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
solvr uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Tags `v0.1.0` through `v0.2.0` predate this file. Every entry is a delta against the one below it.

---

## [Unreleased]

## [0.7.0] - 2026-12-10

### Added

- `spatial::icp`: add `IcpAlgorithms` (`estimate_normals`, `register_icp_point_to_plane`), `IcpConfig`, `IcpResult`, and `RigidTransform3D` across CPU, CUDA, and WebGPU backends. Call `estimate_normals` for k-NN PCA normals or `register_icp_point_to_plane` for 3D point-to-plane ICP registration.
- `spatial::ransac`: add `RansacAlgorithms` (`fit_plane_ransac`, `fit_cylinder_ransac`, `fit_sphere_ransac`), `RansacConfig`, `RansacPlane`, `RansacCylinder`, and `RansacSphere` across CPU, CUDA, and WebGPU backends. Call `fit_plane_ransac`, `fit_cylinder_ransac`, or `fit_sphere_ransac` for seeded 3D primitive fitting.
- `spatial::csf`: add `CsfAlgorithms` (`classify_ground_csf`), `CsfConfig`, and `CsfResult` across CPU, CUDA, and WebGPU backends. Call `classify_ground_csf` on a 3D point cloud tensor to separate bare-earth ground and off-ground points.

## [0.6.3] - 2026-12-10

### Added

- `optimize::scalar`: `bisect_predicate` bisects a monotone predicate for a fixed number of iterations. Use it when the function is undefined over part of the interval and a sign-based bracket does not apply.

## [0.6.2] - 2026-12-08

### Added

- `optimize::doe`: add maximin `latin_hypercube` and `latin_hypercube_tensor` space-filling DOE samplers. Call `latin_hypercube` with `LatinHypercubeOptions` to generate stratified samples.
- `optimize::multiobj`: add constrained `nsga2` multi-objective optimizer, `EvalStatus::InfeasibleDomain`, and exact `hypervolume_2d`. Return `EvalStatus::InfeasibleDomain` from callbacks when trial evaluations fail.
- `optimize::minimize`: add `finite_difference_gradient_bounded` and `finite_difference_jacobian_bounded` and wire them into `slsqp` and `trust_constr`. Trial steps stay inside variable bounds and backtrack on non-finite evaluations.

### Fixed

- `optimize::constrained`: fix active-set QP Lagrange multiplier sign (`mu = -lambda`) in `qp_subproblem_impl`. Bound-constrained SLSQP problems now converge on active box faces without cycling.

## [0.6.1] - 2026-12-06

### Changed

- `spatial::delaunay`: replace `O(N^2)` Bowyer-Watson triangulation with `O(N log N)` Spatial-Hilbert + BRIO walking Bowyer-Watson using adaptive Shewchuk `orient2d` and `incircle` predicates, Jump-and-Walk `delaunay_find_simplex`, and flat CSR `delaunay_vertex_neighbors`.

### Fixed

- `spatial::voronoi`: align ridge generator vertex indexing with opposite-vertex `neighbors[i, j]` ordering.

## [0.6.0] - 2026-11-29

### Breaking

- `numr`: Requires numr 1.0. Update callers to the same tensor version.

## [0.5.0] - 2026-11-25

### Breaking

- `numr`: Requires numr 0.17.0. Update callers to the same tensor version.

## [0.4.0] - 2026-11-24

### Breaking

- `numr`: Requires numr 0.16.0. Update callers to the same tensor version.

### Added

- `IntervalContext::acos`, `IntervalContext::log_positive`: Enclose F64 arc cosine and logarithm. Use a client with numr's `CorrectlyRoundedOps`.
- `bisect_batched`: Solves independent F32/F64 roots with retained brackets and optional upper expansion. Use `BatchedBisectionAlgorithms` on runtime clients.
- `bisect_certified`, `CertifiedSimpsonAlgorithms`, `Interp1dAlgorithms`: Adds certified root-finding with budgeted secant probes, certified Simpson quadrature, and linear interpolation diagnostics. Use them through runtime clients.

## [0.3.1] - 2026-11-06

### Changed

- `README`, crate description: state what the crate does.

## [0.3.0] — 2026-11-01

solvr moves to numr 0.14 and MSRV 1.95. Both QP solvers return correct solutions and multipliers.

### Breaking

- **numr 0.14** — solvr depends on `numr = "0.14"`, up from 0.6. The re-exported `Tensor`, `Runtime`, `RuntimeClient`, `DType`, `Error` and `Result` change with it. Callers that name them must use the same numr version.
- **`Tensor::from_slice` returns `Result`** — numr's constructor is fallible. Code that builds tensors for solvr must handle the `Result`.
- **MSRV 1.95** — `rust-version` was 1.88.
- **`QpResult::dual_ineq` from the active-set solver** — a converged solve with inequality constraints returns `Some` multipliers `[m_ineq]`. Before, it returned `None`.

### Added

- **`QpResult` sign convention** — `dual_eq` holds `y` and `dual_ineq` holds `z` of `L = f(x) + y'(A_eq*x - b_eq) - z'(A_ineq*x - b_ineq)`. At the optimum `Q*x + c + A_eq'*y - A_ineq'*z = 0` and `z >= 0`. Both solvers follow it.

### Fixed

- **Interior-point QP with equality and inequality constraints** — `solve_qp` returns a point with `A_eq*x = b_eq` and reports `dual_eq`. Before, the solver ignored the equality constraints whenever inequalities were present and returned `dual_eq: None`.
- **Interior-point QP convergence** — a solve converges only when the complementarity gap and the dual, equality and inequality residuals fall below `tol`. Before, the gap alone decided, so an infeasible point reported `converged: true`. Before, a sign error in the slack and multiplier steps also kept the iterates off the central path.
- **Active-set QP constraint drop** — the solver drops the active row with the most negative inequality multiplier. Before, it dropped the first active row and tested the multiplier sign backwards. Such a solve cycled and never converged.
- **Active-set QP with dependent working constraints** — dependent rows give the minimum-norm solution. Before, a singular KKT matrix returned an error.
