# Changelog

All notable changes to solvr are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
solvr uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Tags `v0.1.0` through `v0.2.0` predate this file. Every entry is a delta against the one below it.

---

## [0.10.0] - 2026-12-29

### Breaking

- Requires numr 3.0.
- All six module error enums are now non-exhaustive, so match arms in external callers need a wildcard branch.

### Fixed

- Centered inverse short-time Fourier transform with a single frame and even transform size now returns an error when no output length is given instead of producing an empty signal.
- Short-time Fourier transform and its inverse now reject windows whose numeric type does not match the signal.
- Custom spectral windows with the wrong length now return an error before computation.

### Changed

- Sparse solver option construction now uses defaults with field assignment for compatibility with non-exhaustive option structs in numr 3.0.
- All-pairs shortest-path negative-cycle checking now reads the diagonal in a single transfer instead of one read per node.
- Constrained and semidefinite optimization now check tensor finiteness elementwise on device instead of summing or taking a norm first.

## [0.9.0] - 2026-12-27

### Breaking

- Requires numr 2.1.
- Finite impulse response design cutoffs now run from 0 to 1 at half the sample rate to match SciPy, so double any cutoff given as a fraction of the sample rate.
- Frequency-sampled finite impulse response design now returns 64-bit coefficients.
- Orthogonal Procrustes alignment now returns the matrix mapping the first argument to the second, so drop any transpose applied to work around the previous result.
- Highpass and bandstop finite impulse response designs now require an odd number of taps.
- Elliptic filter designs now require more stopband attenuation than passband ripple, and Bessel designs stop at order 25.
- Direct and second-order section filters now reject signals that are not one-dimensional instead of filtering rows as a single signal.
- Combining rotation batches of different sizes now returns an error.
- Discrete wavelet transforms now return an error for orders without coefficients instead of substituting another wavelet, and produce coefficient lengths matching PyWavelets.

### Added

- Wavelet extension modes and two-dimensional wavelet transform results are now exported.
- Continuous wavelets can now evaluate both real and imaginary parts.
- A single vector can now be rotated by a batch of rotations.
- Filters, wavelets, spectra, the Hilbert transform, median and Wiener filters, and peak finding now accept 32-bit signals and return 32-bit results.
- Welch, periodogram, cross-spectrum, coherence, Hilbert transform, and resampling operations now run on CUDA and WebGPU.
- Filter conversions, state-space systems, impulse and step responses, analog frequency response, and minimum-phase conversion now accept 32-bit coefficients on the CPU and return 32-bit results.

### Changed

- Zero-phase filters now start settled on the first sample, eliminating transients at both ends of the signal.
- Resampling now accepts any length and ratio exactly rather than only suiting power-of-two lengths.
- Peak finding now places flat-topped peaks at their midpoint and honors the minimum width.
- Rotation vectors now follow the shorter turn, with magnitude at most pi.
- Rotations now preserve their input data type, so 32-bit rotations rotate 32-bit vectors.
- Mesh simplification now preserves open mesh outlines, prevents face flips, and runs much faster on large meshes.
- Polygon triangulation now handles holes connected by cuts and returns an error for self-intersecting polygons.

### Fixed

- Butterworth, Chebyshev, elliptic, and Bessel filters now deliver the requested gain, ripple, and attenuation.
- Conversions between transfer function, zero-pole, second-order section, and state-space forms now represent the same filter.
- Minimum-phase conversion now returns a minimum-phase filter instead of the first half of its input.
- Decimation now suppresses aliasing and preserves the kept frequency band.
- Inverse wavelet transforms now reconstruct the original signal in one and two dimensions, and Morlet wavelets now include an imaginary part.
- Periodogram and Welch spectrum scaling now return squared amplitude, and spectral windows are now periodic.
- Two-sided periodograms, Welch estimates, and cross spectra now return every frequency in standard FFT order instead of only the positive half.
- Lomb-Scargle periodograms no longer return NaN at frequency zero.
- Coherence no longer drops to zero for very quiet signals.
- Short-time Fourier transforms and spectrograms now work on WebGPU instead of returning an error.
- Short-time Fourier transforms now preserve every batch dimension and accept a batch of one signal.
- Inverse short-time Fourier transforms now return the requested length in linear time instead of growing quadratically with signal length.
- The Hilbert transform now preserves the DC value for length-one signals instead of doubling it.
- Discrete-time linear system simulations now use every input and output instead of ignoring all but the first.
- State-space to transfer function conversion now returns an error for multi-input or multi-output systems instead of converting only the first pair.
- State-space functions now return an error for mismatched matrix shapes instead of panicking.
- Procrustes scaling is now optimal when reflections are disallowed.
- Spherical interpolation between closely spaced rotations now returns a valid rotation.
- Spherical Voronoi regions and areas are now accurate when points leave part of the sphere empty or share corners.
- Point cloud registration now converges on clouds far from the origin, such as map coordinates.
- Mesh smoothing now uses memory proportional to edges instead of squared vertices and accepts 32-bit vertices.
- Mesh smoothing now leaves isolated vertices in place instead of pulling them toward the origin.
- Cloth simulation ground classification no longer stops before the cloth falls at small time steps.

## [0.8.0] - 2026-12-27

### Breaking

- Requires numr 2.0.
- Clustering functions now return 64-bit integer labels, and hierarchical clustering numbers merged clusters after the original points to match SciPy.
- Flow results now include a total cost field, and minimum-cost flow populates the maximum flow field, so update any code that constructs flow results directly.
- Linear programming now returns one slack value per inequality constraint.
- Linear scattered interpolation now interpolates over triangles, so select inverse-distance weighting explicitly to keep the previous behavior.
- Heat and wave solvers now honor the given boundary conditions, treat the step size as the maximum allowed step, keep every configured interval of steps, and hold unnamed sides at zero.
- The Newton tolerance for stiff ordinary differential equation solvers is now a fraction of the error tolerance with a default of 0.001.

### Added

- Scattered data interpolation now supports inverse-distance weighting.
- Initial-value, differential-algebraic, and symplectic solvers now integrate backwards when the time span runs in descending order.

### Changed

- Linear, quadratic, mixed-integer, second-order cone, and semidefinite solvers now report infeasible or unbounded problems in their result instead of returning a wrong point or an error.
- Global optimizers now reproduce identical runs with the same seed and vary when given a different seed.
- Shortest-path routines now reject negative edge weights in Dijkstra search and reject negative cycles in algorithms that allow negative weights.
- Kruskal and Friedman rank tests now apply tie corrections and reject inputs where all values are identical.
- Short-time Fourier transform now scales by the window to match SciPy, and its inverse undoes that scaling.
- Reflect boundary handling in filters now repeats the edge value to match SciPy, and mirror boundary handling omits it.
- N-dimensional grid interpolation now rejects query points outside the grid unless extrapolation is requested.
- Adjoint sensitivity analysis now integrates backwards with the adaptive switching solver by default, honors the selected method and tolerances, and returns an error if either pass fails to reach its end.
- Partial differential equation solvers now reject sources, boundary values, and initial fields whose lengths do not match the grid.
- Poisson problems without fixed boundary values now subtract the mean of the source term and pin the first grid point to zero.

### Fixed

- Stiff ordinary differential equation solvers now maintain their error tolerances and complete difficult problems in far fewer steps without stalling.
- Differential-algebraic equation solvers now compute consistent initial conditions and preserve algebraic constraints throughout integration.
- Boundary value solvers now refine the mesh until the residual meets the requested tolerance.
- Symplectic integrators now finish exactly at the end of the requested time span.
- Sparse Newton linear solves now succeed when rows must be pivoted or when new nonzero entries appear in the Jacobian.
- Ordinary differential equation results now return only the final state when requesting the final value instead of the entire trajectory.
- The eighth-order explicit Runge-Kutta solver now uses the correct tableau coefficients.
- Simpson quadrature is now exact for cubic polynomials on an even number of points, and hyperbolic tangent-sine quadrature now reaches its tolerance at endpoint singularities.
- Linear, mixed-integer, quadratic, second-order cone, semidefinite, sequential quadratic, trust-region constrained, derivative-free constrained, and bounded linear least-squares solvers now reach the optimum on problems they previously missed.
- Poisson, heat, and wave solvers now satisfy Neumann and periodic boundary conditions, and spectral solvers no longer swap left and right boundary values.
- Triangular finite element assembly now handles small and stretched triangles accurately.
- Cubic splines, B-splines, n-dimensional interpolation, and Clough-Tocher interpolation now reproduce the polynomials they should.
- Ranking, Spearman correlation, Kruskal, and Friedman tests now handle tied values correctly.
- Continuous and discrete distributions now return accurate densities, distribution functions, and quantiles in their tails and at domain boundaries.
- Hierarchical clustering, cluster quality metrics, connected-component labeling, and chessboard distance transforms now match their definitions.
- Maximum-flow and minimum-cost flow solvers now find optimal flows, and shortest-path routines now return correct distances and reject negative cycles on graphs with negative edges and large potentials.
- Median filters, valid-mode convolutions, Gaussian derivatives, and n-dimensional filters now match SciPy at borders.
- Three-dimensional rotations now convert to and from Euler angles accurately in every axis order.
- Sylvester and ordered Schur and generalized Schur solvers now handle complex eigenvalue pairs, single-precision inputs, and non-contiguous views without error.
- Solvers now validate shapes and return errors instead of panicking on empty, sliced, or mismatched inputs.
- Time-dependent partial differential equation output slicing, shortest-path cycle checks, constrained subproblems, and interpolation bounds checks now reduce unnecessary host memory copies.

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
