# NZF PRO v26.1 — Universal Client Evaluation & Inverse Design Kit

## 1. One-Line Integration (Python / SciPy & MATLAB / MathWorks)
- **Python / SciPy global drop-in (1 line at top of codebase):**
  ```python
  import nzf_autopatch  # Automatically routes scipy.optimize.root & fsolve to NZF PRO
  ```
- **Explicit drop-in replacement:**
  ```python
  from nzf_universal import root
  sol = root(fun, x0)  # Returns x, success, residual_norm, runtime_ms
  ```
- **MATLAB / Simulink (MathWorks):**
  ```matlab
  nzf_enable();
  [x, fval, exitflag] = nzf_fsolve(@my_stiff_system, x0);
  ```

## 2. Seamless Multi-Scale Architecture (N = 1 to 100,000+)
`solve_nzf_universal` provides a single black-box entry point with **smooth continuity across all dimensions** and **0% third-party dependencies**:
- **Compact Systems (`N <= 300`):** Vectorized dense row-equilibrated Newton-Smale homotopy with full pivoting, Allgower-Georg symmetry breaking, and a damped Gauss-Newton ($J^T J + \mu I$) safety net.
- **Smooth Overlap Zone (`300 < N <= 1,200`):** Bidirectional handoff between the dense and sparse engines — eliminating any boundary discontinuity and solving both sparse and fully dense medium-scale systems.
- **High-Dimension Meshes & Grids (`N > 1,200` up to `100,000+`):** Automatic CSR sparsity probing, greedy graph coloring, row-equilibrated `ILU(0)`-preconditioned `BiCGSTAB`, and `Jacobi-CGLS` normal-equation recovery for strongly indefinite or nonsymmetric Jacobians.
- **Native OpenMP Parallel Batch Engine (`solve_nzf_universal_batch`):** Multi-core execution across all server threads for large-scale parametric sweeps.

## 3. Physical Integrity & Zero False Positives
Every returned solution is strictly verified against the unscaled Euclidean criterion $\|F(x^*)\|_2 < 10^-8$ with all finite components. When physical parameters exceed a critical fold or oscillatory bifurcation where no real steady-state root exists (e.g., Frank-Kamenetskii thermal runaway $\lambda > \lambda_c$ or Hopf/Turing oscillatory onset), NZF PRO cleanly reports `success = False` rather than returning a spurious root.

## 4. Bifurcation-Safe Inverse Design (`nzf_inverse_v26.py`)
Optimizes physical design parameters $p$ subject to nonlinear steady-state equilibrium $F(u, p) = 0$ while enforcing a strict stability margin against saddle-node voltage/thermal collapse ($\sigma_{\min}(J_u) \ge \text{margin}$).
