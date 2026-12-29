"""
NZF PRO v25.2 — Vertical Industrial Demo: AC Power Grid Voltage Collapse & Li-Ion Thermal Stability
Powered by unified level-agnostic binary libnzf_universal.so (0% SciPy dependency in solver core).
"""
import numpy as np
from scipy.optimize import root as scipy_root
from nzf_universal import root as nzf_root

def ac_grid_voltage_collapse(x, p_load=2.82):
    """
    Coupled nonlinear AC power-flow balance near saddle-node voltage collapse bifurcation.
    x = [V1, theta1, V2, theta2, V3, theta3]
    """
    V = x[0::2]
    th = x[1::2]
    B = np.array([[10.0, -4.0, -3.0], [-4.0, 9.0, -3.5], [-3.0, -3.5, 8.5]])
    P_spec = np.array([-p_load, -0.85 * p_load, -0.75 * p_load])
    Q_spec = np.array([-0.55 * p_load, -0.45 * p_load, -0.35 * p_load])
    f = np.zeros(6)
    for i in range(3):
        p_calc = sum(V[i] * V[j] * B[i, j] * np.sin(th[i] - th[j]) for j in range(3)) + V[i] * B[i, i] * np.sin(th[i])
        q_calc = -sum(V[i] * V[j] * B[i, j] * np.cos(th[i] - th[j]) for j in range(3)) - V[i] * B[i, i] * np.cos(th[i])
        f[2 * i] = p_calc - P_spec[i]
        f[2 * i + 1] = q_calc - Q_spec[i]
    return f

def li_ion_thermal_equilibrium_cell(x, c_rate=2.14):
    """
    Sub-critical high-rate Li-Ion thermal balance just below the Frank-Kamenetskii runaway fold (lambda_eff = 3.46 < 3.5138).
    """
    n = len(x)
    inv_h2 = (n + 1.0) ** 2
    ul = np.concatenate(([0.0], x[:-1]))
    ur = np.concatenate((x[1:], [0.0]))
    joule_heat = 0.18 * (c_rate ** 2) * np.exp(np.clip(4.2 * x, -30.0, 30.0))
    return -(ul - 2.0 * x + ur) * inv_h2 - joule_heat

if __name__ == "__main__":
    print("=== NZF PRO v25.2 — ENERGY, MICRO-GRID & BATTERY VERTICAL BENCHMARK ===\n")
    tests = [
        ("AC Grid Near Voltage Collapse (P=2.82 pu)", ac_grid_voltage_collapse, np.array([0.85, -0.2, 0.85, -0.2, 0.85, -0.2])),
        ("Li-Ion High-Rate Thermal Balance (2.14C, lambda=3.46)", li_ion_thermal_equilibrium_cell, np.zeros(10)),
    ]
    for title, fn, x0 in tests:
        r_nzf = nzf_root(fn, x0)
        r_sp = scipy_root(fn, x0.copy(), method="hybr")
        sp_norm = float(np.linalg.norm(fn(r_sp.x))) if np.all(np.isfinite(r_sp.x)) else float("inf")
        sp_ok = bool(np.all(np.isfinite(r_sp.x)) and sp_norm < 1e-8)
        print(f"Case : {title}")
        print(f"  * NZF PRO Universal : {'PASS' if r_nzf.success else 'FAIL'} | ||F(x*)||_2 = {r_nzf.residual_norm:.2e} | Time = {r_nzf.runtime_ms:.2f} ms")
        print(f"  * SciPy hybr        : {'PASS' if sp_ok else 'FAIL'} | ||F(x*)||_2 = {sp_norm:.2e}\n")
