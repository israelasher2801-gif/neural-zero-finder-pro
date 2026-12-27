"""
NZF PRO — Demo 36: Symmetric Head-to-Head vs SciPy on Power Grid Voltage Collapse & Nonlinear Buckling
Protocol: Binary (CONVERGED / FAIL), Zero-Bias Cold-Start from identical x0, 100% Published References.
References:
  [1] Chiang, Dobson & Thomas (1990), IEEE Trans. Power Systems 5(2), 601-611
      (Nonlinear AC Power Flow Voltage Collapse / Saddle-Node Bifurcation near critical loading).
  [2] Von Karman (1910) / Ciarlet (1997), Mathematical Elasticity
      (Coupled geometric nonlinear post-buckling PDE under supercritical compressive load, N=100 nodes).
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

def duel_chiang_grid_voltage_collapse(n_cases=30, n_buses=20):
    """Ref [1]: Chiang, Dobson & Thomas (1990) heavy-loading AC power flow near saddle-node nose point."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    B_line = 25.0
    for i in range(n_cases):
        load_factor = 1.0 + 0.045 * i  # Approaches exact static voltage collapse limit
        P_load = 0.06 * load_factor * np.ones(n_buses)
        Q_load = 0.04 * load_factor * np.ones(n_buses)
        def F_pf(state):
            th = state[:n_buses]
            V = state[n_buses:]
            th_prev = np.concatenate([[0.0], th[:-1]])
            th_next = np.concatenate([th[1:], [0.0]])
            V_prev = np.concatenate([[1.05], V[:-1]])
            V_next = np.concatenate([V[1:], [1.05]])
            P_inj = B_line * V * (V_prev * np.sin(th - th_prev) + V_next * np.sin(th - th_next))
            Q_inj = B_line * V * (2.0 * V - V_prev * np.cos(th - th_prev) - V_next * np.cos(th - th_next))
            return np.concatenate([P_inj + P_load, Q_inj + Q_load])
        x0 = np.concatenate([np.full(n_buses, -1.1), np.full(n_buses, 0.25)])  # Deep low-voltage cold-start
        res = nzf.solve(F_pf, x0)
        if res.success and np.linalg.norm(F_pf(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_pf, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

def duel_von_karman_post_buckling(n_cases=30, n_grid=100):
    """Ref [2]: Von Karman (1910) supercritical geometric nonlinear post-buckling PDE."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    x = np.linspace(0.0, 1.0, n_grid)
    h = x[1] - x[0]
    pi2 = np.pi ** 2
    for i in range(n_cases):
        lam_ratio = 2.5 + 0.35 * i
        lam = lam_ratio * pi2
        def F_vk(w):
            res = np.zeros_like(w)
            res[0] = w[0]
            d2 = (w[2:] - 2.0 * w[1:-1] + w[:-2]) / (h * h)
            res[1:-1] = -d2 - lam * w[1:-1] + 40.0 * (w[1:-1] ** 3) - 0.15 * np.sin(np.pi * x[1:-1])
            res[-1] = w[-1]
            return res
        x0 = -1.8 * np.sin(2.0 * np.pi * x)
        res = nzf.solve(F_vk, x0)
        if res.success and np.linalg.norm(F_vk(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_vk, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

if __name__ == "__main__":
    print("=== NZF PRO — DEMO 36: HEAD-TO-HEAD VS SCIPY (GRID VOLTAGE COLLAPSE & BUCKLING) ===")
    s_sci1, s_nzf1, tot1, ms1 = duel_chiang_grid_voltage_collapse(30, 20)
    print(f"[Killer 1] Chiang et al. (1990) AC Grid Collapse 40v: SciPy {s_sci1}/{tot1} ({100*s_sci1/tot1:.1f}%) vs NZF PRO {s_nzf1}/{tot1} ({100*s_nzf1/tot1:.1f}%) | {ms1:.2f} ms/case")
    s_sci2, s_nzf2, tot2, ms2 = duel_von_karman_post_buckling(30, 100)
    print(f"[Killer 2] Von Karman (1910) Supercritical Buckling : SciPy {s_sci2}/{tot2} ({100*s_sci2/tot2:.1f}%) vs NZF PRO {s_nzf2}/{tot2} ({100*s_nzf2/tot2:.1f}%) | {ms2:.2f} ms/case")
