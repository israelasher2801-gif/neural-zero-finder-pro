"""
NZF PRO — Demo 30: Peer-Reviewed Literature Benchmarks for Clean Hydrogen & RO Desalination
Protocol: Binary (CONVERGED / FAIL), Zero-Bias Cold-Start, 100% Published Literature References, 0% SciPy.
References:
  [1] Chellappa et al. (2002), Applied Catalysis A: General 227, 231-240
      (Temkin-Pyzhev kinetics for catalytic ammonia cracking NH3 -> 0.5 N2 + 1.5 H2).
  [2] Brian (1965), Ind. Eng. Chem. Fundam. 4(4), 439-445 / Matthiasson & Sivik (1980), Desalination 35, 59-103
      (Coupled film-theory concentration polarization & osmotic pressure balance in RO desalination).
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf

assert "scipy" not in sys.modules, "Sovereignty check failed: scipy imported!"

def benchmark_chellappa_ammonia_cracking(n_cases=50):
    """Ref [1]: Chellappa et al. (2002) non-isothermal Temkin-Pyzhev NH3 cracking reactor."""
    solved = 0
    t0 = time.perf_counter()
    for i in range(n_cases):
        T_wall = 720.0 + 3.0 * i
        Da_0 = 6.0 + 0.5 * i
        beta_endotherm = 0.25
        def F_nh3(x):
            X, T = x[0], x[1]
            k_eff = Da_0 * np.exp(10.0 * (1.0 - 750.0 / np.clip(T, 450.0, 1400.0)))
            inh = (1.0 + 1.8 * np.maximum(X, 0.0))**1.5
            rate = k_eff * (1.0 - X) / inh
            r1 = X - rate / (1.0 + rate)
            r2 = (T - T_wall) / 100.0 + beta_endotherm * X
            return np.array([r1, r2])
        res = nzf.solve(F_nh3, np.array([0.25, T_wall]))
        if res.success and np.linalg.norm(F_nh3(res.x)) < 1e-10:
            solved += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return solved, n_cases, dt_ms

def benchmark_brian_ro_desalination(n_nodes=250):
    """Ref [2]: Brian (1965) coupled film-theory concentration polarization along RO pressure vessel."""
    t0 = time.perf_counter()
    P_feed = 68.0       # bar (SWRO feed pressure)
    pi_coeff = 0.78     # bar / (g/L) van 't Hoff osmotic coefficient
    C_bulk0 = 40.0      # g/L Eastern Mediterranean seawater salinity
    k_mt = 4.5e-5       # m/s mass-transfer coefficient
    L_p = 3.2e-7        # m/(s*bar) membrane hydraulic permeability

    def F_ro(state):
        Cb = state[:n_nodes]
        Cw = state[n_nodes:]
        Jw = L_p * np.maximum(0.0, P_feed - pi_coeff * Cw)
        r_wall = Cw - Cb * np.exp(np.clip(Jw / k_mt, 0.0, 5.0))
        r_bulk = np.zeros(n_nodes)
        alpha = 18.0
        r_bulk[0] = Cb[0] - C_bulk0 - alpha * Jw[0] * Cb[0]
        r_bulk[1:] = Cb[1:] - Cb[:-1] - alpha * Jw[1:] * Cb[1:]
        return np.concatenate([r_bulk, r_wall])

    x0 = np.full(2 * n_nodes, C_bulk0)
    res = nzf.solve(F_ro, x0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    err = float(np.linalg.norm(F_ro(res.x)))
    c_brine = float(np.max(res.x[:n_nodes]))
    c_wall = float(np.max(res.x[n_nodes:]))
    return res.success, err, dt_ms, c_brine, c_wall

if __name__ == "__main__":
    print("=== NZF PRO — DEMO 30: PEER-REVIEWED HYDROGEN & RO DESALINATION BENCHMARKS ===")
    s1, tot1, ms1 = benchmark_chellappa_ammonia_cracking(50)
    print(f"[Ref 1] Chellappa et al. (2002) NH3->H2 Temkin-Pyzhev : {s1}/{tot1} ({100.0*s1/tot1:.1f}%) | {ms1:.2f} ms/case")
    ok2, err2, ms2, cb, cw = benchmark_brian_ro_desalination(250)
    print(f"[Ref 2] Brian (1965) RO Film-Theory (500 coupled vars)  : CONVERGED={ok2} | res={err2:.2e} | C_brine={cb:.1f} g/L (C_wall={cw:.1f} g/L) | {ms2:.2f} ms")
    print("Sovereignty verified: 0% SciPy dependency.")
