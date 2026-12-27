"""
NZF PRO — Demo 33: Symmetric Head-to-Head vs SciPy on Two Famous "Killer" Literature Benchmarks
Protocol: Binary (CONVERGED / FAIL), Zero-Bias Cold-Start from identical x0, 100% Published References.
References:
  [1] Frank-Kamenetskii (1955) / Boyd (1986), J. Comput. Phys.
      (Cylindrical thermal explosion PDE d2u/dr2 + (1/r)du/dr + lambda*exp(u) = 0 near critical fold lambda -> 2.0).
  [2] Troesch (1976), J. Comput. Phys. 21, 279-290 / Stoer & Bulirsch
      (Extreme exponential boundary-layer killer problem y'' = lambda * sinh(lambda * y), lambda in [20, 45]).
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf
assert "scipy" not in sys.modules, "Sovereignty check failed: scipy imported by nzf!"

try:
    from scipy.optimize import root as scipy_root
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

def run_scipy_combined(F, x0, tol=1e-9):
    if not HAS_SCIPY:
        return False
    for method in ("hybr", "lm", "trf"):
        try:
            sol = scipy_root(F, x0, method=method)
            if sol.success and np.linalg.norm(F(sol.x)) < tol:
                return True
        except Exception:
            pass
    return False

def duel_frank_kamenetskii_killer(n_cases=30, n_grid=80):
    """Ref [1]: Frank-Kamenetskii (1955) cylindrical thermal explosion near critical lambda_c = 2.0."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    r = np.linspace(0.0, 1.0, n_grid)
    dr = r[1] - r[0]
    for i in range(n_cases):
        lam = 1.60 + 0.395 * (i / max(1, n_cases - 1))  # lambda in [1.60, 1.995] right up to fold singularity
        def F_fk(u):
            res = np.zeros_like(u)
            # Symmetry at r=0: lim_{r->0} (u'' + u'/r) = 2*u''(0)
            res[0] = 4.0 * (u[1] - u[0]) / (dr * dr) + lam * np.exp(np.clip(u[0], -20.0, 20.0))
            d2 = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dr * dr)
            d1 = (u[2:] - u[:-2]) / (2.0 * dr * r[1:-1])
            res[1:-1] = d2 + d1 + lam * np.exp(np.clip(u[1:-1], -20.0, 20.0))
            res[-1] = u[-1]
            return res
        x0 = 2.8 * (1.0 - r**2)  # Challenging cold-start near upper branch
        res = nzf.solve(F_fk, x0)
        if res.success and np.linalg.norm(F_fk(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_fk, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

def duel_troesch_killer_45(n_cases=30, n_grid=100):
    """Ref [2]: Troesch (1976) extreme boundary-layer plasma sheath problem lambda in [20, 45]."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    x = np.linspace(0.0, 1.0, n_grid)
    h = x[1] - x[0]
    for i in range(n_cases):
        lam = 20.0 + 25.0 * (i / max(1, n_cases - 1))  # lambda in [20, 45] (sinh(45) ~ 1.7e19)
        def F_tr(y):
            res = np.zeros_like(y)
            res[0] = y[0]
            d2 = (y[2:] - 2.0 * y[1:-1] + y[:-2]) / (h * h)
            arg = np.clip(lam * y[1:-1], -40.0, 40.0)
            res[1:-1] = d2 - lam * np.sinh(arg)
            res[-1] = y[-1] - 1.0
            return res
        x0 = x.copy()  # Linear cold-start (causes immediate exponential overflow in standard solvers)
        res = nzf.solve(F_tr, x0)
        if res.success and np.linalg.norm(F_tr(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_tr, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

if __name__ == "__main__":
    print("=== NZF PRO — DEMO 33: HEAD-TO-HEAD VS SCIPY (KILLER AEROSPACE & PLASMA BENCHMARKS) ===")
    s_sci1, s_nzf1, tot1, ms1 = duel_frank_kamenetskii_killer(30, 80)
    print(f"[Killer 1] Frank-Kamenetskii (1955) Fold lam->2.0 : SciPy {s_sci1}/{tot1} ({100*s_sci1/tot1:.1f}%) vs NZF PRO {s_nzf1}/{tot1} ({100*s_nzf1/tot1:.1f}%) | {ms1:.2f} ms/case")
    s_sci2, s_nzf2, tot2, ms2 = duel_troesch_killer_45(30, 100)
    print(f"[Killer 2] Troesch (1976) Extreme Sheath lam=20..45: SciPy {s_sci2}/{tot2} ({100*s_sci2/tot2:.1f}%) vs NZF PRO {s_nzf2}/{tot2} ({100*s_nzf2/tot2:.1f}%) | {ms2:.2f} ms/case")
