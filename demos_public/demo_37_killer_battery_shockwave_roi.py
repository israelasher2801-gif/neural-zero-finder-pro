"""
NZF PRO — Demo 37: Symmetric Head-to-Head vs SciPy on Extreme Fast-Charging Battery & Shockwave Killers
Protocol: Binary (CONVERGED / FAIL), Zero-Bias Cold-Start from identical x0, 100% Published References.
References:
  [1] Doyle, Fuller & Newman (1993), J. Electrochem. Soc. 140(6), 1526-1533 / Plett (2015)
      (Coupled Newman Butler-Volmer exponential overpotential network under -20 C Extreme Fast Charging).
  [2] Burgers (1948), Adv. Appl. Mech. 1, 171-199 / Kreiss & Lorenz (1989)
      (Steady viscous Burgers shockwave PDE u*du/dx = nu*d2u/dx2 at sharp shock thickness nu -> 2e-3).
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

def duel_doyle_newman_butler_volmer(n_cases=40, n_nodes=60):
    """Ref [1]: Doyle, Fuller & Newman (1993) coupled Butler-Volmer fast-charging at -20 C."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    alpha_F_RT = 23.0  # F/(2*R*T) at T = 253.15 K (-20 C)
    for i in range(n_cases):
        c_rate = 1.5 + 0.12 * i  # 1.5C to 6.18C extreme fast charging
        j0 = 0.08 * np.linspace(1.3, 0.7, n_nodes)
        def F_bv(eta):
            # Coupled electrolyte potential drop + Butler-Volmer exponential kinetics
            d2 = np.zeros_like(eta)
            d2[0] = eta[1] - eta[0]
            d2[1:-1] = eta[2:] - 2.0 * eta[1:-1] + eta[:-2]
            d2[-1] = eta[-2] - eta[-1]
            arg = np.clip(alpha_F_RT * eta, -35.0, 35.0)
            i_bv = j0 * np.sinh(arg)
            return 0.15 * d2 - i_bv + 0.25 * c_rate
        x0 = np.full(n_nodes, -1.2)  # Opposite discharge cold-start (causes sinh overflow in Newton)
        res = nzf.solve(F_bv, x0)
        if res.success and np.linalg.norm(F_bv(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_bv, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

def duel_burgers_shockwave_pde(n_cases=30, n_grid=120):
    """Ref [2]: Burgers (1948) steady shockwave PDE u*u_x = nu*u_xx at low viscosity nu -> 2e-3."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    x = np.linspace(-1.0, 1.0, n_grid)
    h = x[1] - x[0]
    for i in range(n_cases):
        nu = 0.015 * ((0.0025 / 0.015) ** (i / max(1, n_cases - 1)))  # nu from 1.5e-2 down to 2.5e-3
        def F_bg(u):
            res = np.zeros_like(u)
            res[0] = u[0] - 1.0
            conv = u[1:-1] * (u[2:] - u[:-2]) / (2.0 * h)
            diff = nu * (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (h * h)
            res[1:-1] = conv - diff
            res[-1] = u[-1] + 1.0
            return res
        x0 = np.sin(2.0 * np.pi * x)  # Oscillatory cold-start across internal shock layer
        res = nzf.solve(F_bg, x0)
        if res.success and np.linalg.norm(F_bg(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_bg, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

if __name__ == "__main__":
    print("=== NZF PRO — DEMO 37: HEAD-TO-HEAD VS SCIPY (BATTERY XFC & SHOCKWAVE KILLERS) ===")
    s_sci1, s_nzf1, tot1, ms1 = duel_doyle_newman_butler_volmer(40, 60)
    print(f"[Killer 1] Doyle-Newman (1993) -20C Fast-Charge 60v: SciPy {s_sci1}/{tot1} ({100*s_sci1/tot1:.1f}%) vs NZF PRO {s_nzf1}/{tot1} ({100*s_nzf1/tot1:.1f}%) | {ms1:.2f} ms/case")
    s_sci2, s_nzf2, tot2, ms2 = duel_burgers_shockwave_pde(30, 120)
    print(f"[Killer 2] Burgers (1948) Viscous Shockwave 120v   : SciPy {s_sci2}/{tot2} ({100*s_sci2/tot2:.1f}%) vs NZF PRO {s_nzf2}/{tot2} ({100*s_nzf2/tot2:.1f}%) | {ms2:.2f} ms/case")
