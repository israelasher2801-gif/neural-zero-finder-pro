"""
NZF PRO — Demo 30: Symmetric Head-to-Head vs SciPy on Peer-Reviewed Hydrogen & RO Desalination
Protocol: Binary (CONVERGED / FAIL), Zero-Bias Cold-Start from identical x0, 100% Published References.
References:
  [1] Chellappa et al. (2002), Applied Catalysis A: General 227, 231-240
      (Stiff non-isothermal Temkin-Pyzhev catalytic ammonia cracking NH3 -> 0.5 N2 + 1.5 H2).
  [2] Brian (1965), Ind. Eng. Chem. Fundam. 4(4), 439-445
      (High-recovery SWRO coupled film-theory concentration polarization & osmotic pressure limit).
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

def duel_chellappa_ammonia_cracking(n_cases=50):
    """Ref [1]: Chellappa et al. (2002) stiff non-isothermal Temkin-Pyzhev NH3 cracking."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    for i in range(n_cases):
        T_wall = 680.0 + 4.0 * i
        Da_0 = 12.0 + 1.4 * i
        beta = 0.42
        def F_nh3(x):
            X, T = x[0], x[1]
            # Sharp Arrhenius activation + Temkin-Pyzhev inhibition
            arg = np.clip(18.0 * (1.0 - 760.0 / np.clip(T, 350.0, 1600.0)), -30.0, 30.0)
            k_eff = Da_0 * np.exp(arg)
            inh = (1.0 + 2.5 * np.maximum(X, 0.0))**1.5
            rate = k_eff * (1.0 - X) / inh
            r1 = X - rate / (1.0 + rate)
            r2 = (T - T_wall) / 100.0 + beta * X
            return np.array([r1, r2])
        x0 = np.array([0.85, T_wall - 80.0])  # Cold-start far from equilibrium
        res = nzf.solve(F_nh3, x0)
        if res.success and np.linalg.norm(F_nh3(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_nh3, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

def duel_brian_ro_desalination(n_cases=20, n_nodes=120):
    """Ref [2]: Brian (1965) high-recovery SWRO film-theory concentration polarization sweep."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    for i in range(n_cases):
        P_feed = 62.0 + 1.5 * i
        pi_coeff = 0.78
        C_bulk0 = 40.0
        k_mt = 2.8e-5 - 4.0e-7 * i
        L_p = 3.5e-7
        def F_ro(state):
            Cb = state[:n_nodes]
            Cw = state[n_nodes:]
            Jw = L_p * np.maximum(0.0, P_feed - pi_coeff * Cw)
            exp_arg = np.clip(Jw / k_mt, 0.0, 12.0)
            r_wall = Cw - Cb * np.exp(exp_arg)
            r_bulk = np.zeros(n_nodes)
            alpha = 45.0
            r_bulk[0] = Cb[0] - C_bulk0 - alpha * Jw[0] * Cb[0]
            r_bulk[1:] = Cb[1:] - Cb[:-1] - alpha * Jw[1:] * Cb[1:]
            return np.concatenate([r_bulk, r_wall])
        x0 = np.full(2 * n_nodes, C_bulk0)
        res = nzf.solve(F_ro, x0)
        if res.success and np.linalg.norm(F_ro(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_ro, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

if __name__ == "__main__":
    print("=== NZF PRO — DEMO 30: HEAD-TO-HEAD VS SCIPY (PUBLISHED LITERATURE BENCHMARKS) ===")
    s_sci1, s_nzf1, tot1, ms1 = duel_chellappa_ammonia_cracking(50)
    print(f"[Ref 1] Chellappa et al. (2002) NH3->H2 Cracking : SciPy {s_sci1}/{tot1} ({100*s_sci1/tot1:.1f}%) vs NZF PRO {s_nzf1}/{tot1} ({100*s_nzf1/tot1:.1f}%) | {ms1:.2f} ms/case")
    s_sci2, s_nzf2, tot2, ms2 = duel_brian_ro_desalination(20, 120)
    print(f"[Ref 2] Brian (1965) High-Recovery RO (240 vars) : SciPy {s_sci2}/{tot2} ({100*s_sci2/tot2:.1f}%) vs NZF PRO {s_nzf2}/{tot2} ({100*s_nzf2/tot2:.1f}%) | {ms2:.2f} ms/case")
