"""
NZF PRO v25.2 — 30-Second Executive Live Demo vs SciPy MINPACK
Drop-in black-box demonstration: identical starting point x0, zero problem-class tuning.
"""
import time
import numpy as np
from scipy.optimize import root as scipy_root
from nzf_universal import root as nzf_root

def troesch_plasma(x, lam=32.0):
    n = len(x)
    inv_h2 = (n + 1.0) ** 2
    ul = np.concatenate(([0.0], x[:-1]))
    ur = np.concatenate((x[1:], [1.0]))
    return (ul - 2.0 * x + ur) * inv_h2 - lam * np.sinh(np.clip(lam * x, -45.0, 45.0))

def arrhenius_combustion(x):
    rhs = 0.3 + 0.25 * np.sin(np.arange(1, len(x) + 1) * 2.3)
    return (x - 0.2) + 1e-5 * np.exp(np.clip(35.0 * x, -40.0, 40.0)) - rhs

def mckean_vlasov_meanfield(x, beta=3.5):
    xi = np.arange(1, len(x) + 1) / (len(x) + 1.0)
    rhs = 0.45 + 0.2 * np.sin(2.0 * np.pi * xi)
    return (x**3 - x) + beta * (x - np.mean(x)) - rhs

def powell_badly_scaled(x):
    return np.array([1e5 * x[0] * x[1] - 1.0, np.exp(-x[0]) + np.exp(-x[1]) - (1.0 + 1e-5)])

if __name__ == "__main__":
    cases = [
        ("Troesch Plasma Sheath (lam=32, N=12)", troesch_plasma, np.arange(1, 13) / 13.0),
        ("Arrhenius Combustion exp(35x) (N=6)", arrhenius_combustion, np.zeros(6)),
        ("McKean-Vlasov Mean-Field (beta=3.5, N=12)", mckean_vlasov_meanfield, np.zeros(12)),
        ("Powell Badly Scaled 10^5 (MGH-03, N=2)", powell_badly_scaled, np.array([0.0, 1.0])),
    ]

    print("=== NZF PRO v25.2 — 30-SECOND EXECUTIVE BLACK-BOX DEMO vs SCIPY ===\n")
    for name, fn, x0 in cases:
        res_nzf = nzf_root(fn, x0)
        res_sp = scipy_root(fn, x0.copy(), method="hybr")
        sp_norm = float(np.linalg.norm(fn(res_sp.x))) if np.all(np.isfinite(res_sp.x)) else float("inf")
        sp_ok = np.all(np.isfinite(res_sp.x)) and sp_norm < 1e-8

        print(f"Problem : {name}")
        print(f"  * NZF PRO Universal : {'PASS' if res_nzf.success else 'FAIL'} | ||F(x*)||_2 = {res_nzf.residual_norm:.2e} | Time = {res_nzf.runtime_ms:.2f} ms")
        print(f"  * SciPy hybr        : {'PASS' if sp_ok else 'FAIL'} | ||F(x*)||_2 = {sp_norm:.2e}\n")
