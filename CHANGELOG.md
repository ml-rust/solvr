# Changelog

All notable changes to solvr are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
solvr uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Tags `v0.1.0` through `v0.2.0` predate this file. Every entry is a delta against the one below it.

---

## [Unreleased]

### Breaking

- Requires the next numr release.
- `cluster` functions return labels as `I64`, and `linkage` numbers clusters like SciPy: a merge in row `i` makes cluster `n + i`.
- `FlowResult` has a `total_cost`, and `min_cost_flow` fills in `max_flow`. Add the field where you build one.
- `linprog` returns one `slack` for each inequality.
- `griddata` with `Linear` interpolates over triangles. Use the new `InverseDistance` for the former weighting.
- The heat and wave solvers use the boundary conditions they are given, take `dt` as the longest step and keep every `save_every`-th step. Sides you do not name are held at zero.
- `newton_tol` of the stiff ODE options is a share of the error tolerance, with a default of 0.001.

### Added

- `griddata` accepts `InverseDistance`.
- `solve_ivp`, `solve_dae` and the symplectic solvers integrate backwards when the time span descends.

### Changed

- Problems without a solution or without a finite minimum are reported in the result of `linprog`, `quadprog`, `milp`, `socp` and `sdp`, where they gave a wrong point or an error.
- Global searches repeat with the same seed and differ with another.
- Shortest paths refuse negative weights in `dijkstra` and negative cycles elsewhere.
- `kruskal` and `friedmanchisquare` correct for ties and refuse data that are all equal.
- `stft` scales by the window like SciPy, and `istft` undoes it.
- The `Reflect` boundary of filters repeats the edge value, as SciPy does. Use `Mirror` to leave it out.
- `interpnd` refuses points outside the grid unless told to extrapolate.
- `adjoint_sensitivity` integrates backwards with LSODA by default, uses the chosen adjoint method and tolerances, and returns an error when a pass does not reach its end.
- PDE solvers refuse sources, boundaries and initial values of the wrong length.
- Poisson problems without a fixed value lose the mean of their source and are zero in the first point.

### Fixed

- `radau`, `bdf` and `lsoda` hold their tolerances on stiff problems and take tens of steps where they took thousands or stopped.
- `solve_dae` starts from consistent values and keeps its constraints.
- `solve_bvp` refines its mesh until the residual meets the tolerance.
- Symplectic solvers end exactly at the end of the time span.
- Sparse Newton systems are solved correctly when rows must be swapped or new entries appear in the Jacobian.
- `ODEResultTensor::y_final` returns the last state, where it returned all of them.
- `DOP853` uses the right coefficients.
- `simpson` is exact for cubics on an even number of points, and `tanh_sinh` reaches its tolerance at endpoint singularities.
- `linprog`, `milp`, `quadprog`, `socp`, `sdp`, `slsqp`, `trust_constr`, `cobyla` and `lsq_linear` find the optimum of problems they missed.
- Poisson, heat and wave solvers meet Neumann and periodic boundaries, and spectral solvers no longer swap the left and right values.
- Finite elements on triangles accept small and stretched triangles.
- Cubic splines, B-splines, `interpnd` and Clough-Tocher reproduce the polynomials they should.
- Rankings, Spearman, Kruskal and Friedman tests handle ties.
- Several distributions return the right density, distribution function and quantile in their tails and at the edges of their range.
- Hierarchical clustering, cluster metrics, connected labels and the chessboard distance transform match their definitions.
- Maximum and minimum cost flows are optimal, and shortest paths are right for graphs with negative edges.
- `medfilt`, `convolve` with `Valid`, Gaussian derivatives and n-dimensional filters match SciPy at the borders.
- Rotations convert to and from Euler angles in every order.
- `solve_sylvester`, `ordschur` and `ordqz` handle complex pairs of eigenvalues.
- Solvers no longer panic on empty, sliced or mismatched inputs.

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
