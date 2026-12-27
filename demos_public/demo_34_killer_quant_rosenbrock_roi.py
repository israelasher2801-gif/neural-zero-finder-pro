"""
NZF PRO — Demo 34: Symmetric Head-to-Head vs SciPy on Quant SABR & High-Dim Rosenbrock Killers
Protocol: Binary (CONVERGED / FAIL), Zero-Bias Cold-Start from identical x0, 100% Published References.
References:
  [1] Hagan, Kumar, Lesniewski & Woodward (2002), Wilmott Magazine ("Managing Smile Risk" —
      Nonlinear SABR stochastic volatility smile calibration under extreme skew/vol-of-vol).
  [2] More, Garbow & Hillstrom (1981), ACM Trans. Math. Software 7(1), 17-41
      (Extended Coupled Rosenbrock Valley Killer Benchmark, N=200 coupled nonlinear variables).
"""
import os, sys, time, math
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

def _sabr_implied_vol(F_fwd, K, T, alpha, beta, rho, nu):
    F_fwd = max(float(F_fwd), 1e-6)
    K = max(float(K), 1e-6)
    fk = (F_fwd * K) ** (0.5 * (1.0 - beta))
    log_fk = math.log(F_fwd / K)
    z = (nu / max(alpha, 1e-8)) * fk * log_fk
    if abs(z) < 1e-7:
        x_z = 1.0
    else:
        disc = max(1e-12, 1.0 - 2.0 * rho * z + z * z)
        num = math.sqrt(disc) + z - rho
        den = max(1e-12, 1.0 - rho)
        x_z = math.log(max(1e-12, num / den)) / z
    term1 = ((1.0 - beta)**2 / 24.0) * (alpha**2) / (fk**2)
    term2 = 0.25 * rho * beta * nu * alpha / fk
    term3 = ((2.0 - 3.0 * rho**2) / 24.0) * (nu**2)
    denom = fk * (1.0 + ((1.0 - beta)**2 / 24.0) * (log_fk**2))
    return (alpha / denom) * (1.0 / max(x_z, 1e-6)) * (1.0 + (term1 + term2 + term3) * T)

def duel_hagan_sabr_calibration(n_cases=50):
    """Ref [1]: Hagan et al. (2002) nonlinear 3-parameter SABR smile calibration (alpha, rho, nu)."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    F_fwd, T, beta = 100.0, 1.0, 0.35
    strikes = np.array([75.0, 100.0, 130.0])
    for i in range(n_cases):
        a_true = 0.45 + 0.008 * i
        r_true = -0.65 - 0.004 * i
        n_true = 1.10 + 0.025 * i
        target_vols = np.array([_sabr_implied_vol(F_fwd, k, T, a_true, beta, r_true, n_true) for k in strikes])
        def F_sabr(u):
            alpha = np.exp(np.clip(u[0], -5.0, 3.0))
            rho = np.tanh(np.clip(u[1], -4.0, 4.0))
            nu = np.exp(np.clip(u[2], -5.0, 3.0))
            pred = np.array([_sabr_implied_vol(F_fwd, k, T, alpha, beta, rho, nu) for k in strikes])
            return pred - target_vols
        x0 = np.array([math.log(2.2), 2.5, math.log(0.15)])  # Opposite skew & extreme cold-start
        res = nzf.solve(F_sabr, x0)
        if res.success and np.linalg.norm(F_sabr(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_sabr, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

def duel_more_coupled_rosenbrock_200(n_cases=20, n_dim=200):
    """Ref [2]: More, Garbow & Hillstrom (1981) N=200 coupled stiff Rosenbrock valley."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    for i in range(n_cases):
        scale = 10.0 + 2.5 * i
        def F_ros(x):
            f = np.zeros(n_dim)
            f[0::2] = scale * (x[1::2] - x[0::2]**2)
            f[1::2] = 1.0 - x[0::2]
            return f
        x0 = np.full(n_dim, -2.5)
        res = nzf.solve(F_ros, x0)
        if res.success and np.linalg.norm(F_ros(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_ros, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

if __name__ == "__main__":
    print("=== NZF PRO — DEMO 34: HEAD-TO-HEAD VS SCIPY (QUANT SABR & ROSENBROCK KILLERS) ===")
    s_sci1, s_nzf1, tot1, ms1 = duel_hagan_sabr_calibration(50)
    print(f"[Killer 1] Hagan et al. (2002) SABR Calibration  : SciPy {s_sci1}/{tot1} ({100*s_sci1/tot1:.1f}%) vs NZF PRO {s_nzf1}/{tot1} ({100*s_nzf1/tot1:.1f}%) | {ms1:.2f} ms/case")
    s_sci2, s_nzf2, tot2, ms2 = duel_more_coupled_rosenbrock_200(20, 200)
    print(f"[Killer 2] More-Garbow-Hillstrom (1981) N=200 Ros : SciPy {s_sci2}/{tot2} ({100*s_sci2/tot2:.1f}%) vs NZF PRO {s_nzf2}/{tot2} ({100*s_nzf2/tot2:.1f}%) | {ms2:.2f} ms/case")
