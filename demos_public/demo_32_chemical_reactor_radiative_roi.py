"""
NZF PRO — Demo 32: Symmetric Head-to-Head vs SciPy on Chemical Reactor & Radiative Transfer Literature
Protocol: Binary (CONVERGED / FAIL), Zero-Bias Cold-Start from identical x0, 100% Published References.
References:
  [1] Uppal, Ray & Poore (1974), Chemical Engineering Science 29(4), 967-985
      (Non-adiabatic CSTR multiplicity, ignition/extinction & Arrhenius thermal runaway).
  [2] Chandrasekhar (1960), Radiative Transfer / Kelley (1995), Iterative Methods for Nonlinear Equations
      (Nonlinear Chandrasekhar H-equation near critical singular limit c -> 1.0, N=100 quadrature nodes).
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

def duel_uppal_ray_poore_cstr(n_cases=50):
    """Ref [1]: Uppal, Ray & Poore (1974) stiff non-adiabatic CSTR multiplicity & ignition."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    for i in range(n_cases):
        Da = 0.08 + 0.008 * i
        B = 14.0 + 0.25 * i
        beta = 2.5
        gamma = 28.0
        def F_cstr(x):
            # x[0] = conversion X in [0,1], x[1] = dimensionless temperature theta
            X, th = x[0], x[1]
            arrh = np.exp(np.clip(th / (1.0 + th / gamma), -30.0, 30.0))
            r1 = -X + Da * (1.0 - X) * arrh
            r2 = -th + B * Da * (1.0 - X) * arrh - beta * th
            return np.array([r1, r2])
        x0 = np.array([0.92, 11.5])  # Cold-start near upper ignited branch
        res = nzf.solve(F_cstr, x0)
        if res.success and np.linalg.norm(F_cstr(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_cstr, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

def duel_chandrasekhar_kelley_100(n_cases=25, n_quad=100):
    """Ref [2]: Chandrasekhar (1960) & Kelley (1995) H-equation near critical limit c -> 1."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    mu = (np.arange(1, n_quad + 1) - 0.5) / n_quad
    w = np.full(n_quad, 1.0 / n_quad)
    M = mu[:, None] / (mu[:, None] + mu[None, :])
    for i in range(n_cases):
        c = 0.95 + 0.0499 * (i / max(1, n_cases - 1))  # c in [0.95, 0.9999]
        def F_h(H):
            integral = M @ (w * H)
            return H - 1.0 / np.maximum(1e-12, 1.0 - 0.5 * c * integral)
        x0 = np.full(n_quad, 3.5)  # Challenging cold-start far from H(0)=1
        res = nzf.solve(F_h, x0)
        if res.success and np.linalg.norm(F_h(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_h, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

if __name__ == "__main__":
    print("=== NZF PRO — DEMO 32: HEAD-TO-HEAD VS SCIPY (CHEMICAL REACTOR & RADIATIVE TRANSFER) ===")
    s_sci1, s_nzf1, tot1, ms1 = duel_uppal_ray_poore_cstr(50)
    print(f"[Ref 1] Uppal-Ray-Poore (1974) Stiff CSTR Ignition : SciPy {s_sci1}/{tot1} ({100*s_sci1/tot1:.1f}%) vs NZF PRO {s_nzf1}/{tot1} ({100*s_nzf1/tot1:.1f}%) | {ms1:.2f} ms/case")
    s_sci2, s_nzf2, tot2, ms2 = duel_chandrasekhar_kelley_100(25, 100)
    print(f"[Ref 2] Chandrasekhar-Kelley (c->0.9999, 100 vars) : SciPy {s_sci2}/{tot2} ({100*s_sci2/tot2:.1f}%) vs NZF PRO {s_nzf2}/{tot2} ({100*s_nzf2/tot2:.1f}%) | {ms2:.2f} ms/case")
