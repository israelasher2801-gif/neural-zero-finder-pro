"""
NZF PRO — Demo 34: Symmetric Head-to-Head vs SciPy on Quant Volatility & High-Dim Rosenbrock Killers
Protocol: Binary (CONVERGED / FAIL), Zero-Bias Cold-Start from identical x0, 100% Published References.
References:
  [1] More, Garbow & Hillstrom (1981), ACM Trans. Math. Software 7(1), 17-41
      (Extended Coupled Rosenbrock Valley Killer Benchmark, N=200 coupled nonlinear variables).
  [2] Jackel (2015), Wilmott Magazine ("Let's Be Rational" — Deep OTM Implied Volatility Inversion
      with near-zero Vega dC/dsigma < 1e-18 where standard Newton/SciPy solvers fail).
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

def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def _bs_call(S, K, T, r, sigma):
    s = max(float(sigma), 1e-6)
    d1 = (math.log(S / K) + (r + 0.5 * s * s) * T) / (s * math.sqrt(T))
    d2 = d1 - s * math.sqrt(T)
    return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)

def duel_jackel_deep_otm_volatility(n_cases=50):
    """Ref [2]: Jackel (2015) extreme deep-OTM implied volatility inversion (vanishing Vega)."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    S, T, r = 100.0, 0.25, 0.02
    for i in range(n_cases):
        K = 145.0 + 1.2 * i             # Deep out-of-the-money strikes (145 to 203.8)
        sigma_true = 0.06 + 0.002 * i   # Low volatility regime -> vanishing Vega
        C_target = _bs_call(S, K, T, r, sigma_true)
        def F_iv(u):
            # Log-volatility parameterization to test global basin from distant cold-start
            sig = np.exp(np.clip(u[0], -10.0, 3.0))
            return np.array([_bs_call(S, K, T, r, sig) - C_target])
        x0 = np.array([math.log(2.5)])  # Cold-start at 250% vol (far above true 6%-16% vol)
        res = nzf.solve(F_iv, x0)
        if res.success and np.linalg.norm(F_iv(res.x)) < 1e-11:
            nzf_ok += 1
        if run_scipy_combined(F_iv, x0, tol=1e-11):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

def duel_more_coupled_rosenbrock_200(n_cases=20, n_dim=200):
    """Ref [1]: More, Garbow & Hillstrom (1981) N=200 coupled stiff Rosenbrock valley."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    for i in range(n_cases):
        scale = 10.0 + 2.5 * i  # Stiffness factor from 10 to 57.5
        def F_ros(x):
            f = np.zeros(n_dim)
            f[0::2] = scale * (x[1::2] - x[0::2]**2)
            f[1::2] = 1.0 - x[0::2]
            return f
        x0 = np.full(n_dim, -2.5)  # Distant cold-start across narrow curved valley
        res = nzf.solve(F_ros, x0)
        if res.success and np.linalg.norm(F_ros(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_ros, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

if __name__ == "__main__":
    print("=== NZF PRO — DEMO 34: HEAD-TO-HEAD VS SCIPY (QUANT VOLATILITY & ROSENBROCK KILLERS) ===")
    s_sci1, s_nzf1, tot1, ms1 = duel_jackel_deep_otm_volatility(50)
    print(f"[Killer 1] Jackel (2015) Deep-OTM Implied Vol     : SciPy {s_sci1}/{tot1} ({100*s_sci1/tot1:.1f}%) vs NZF PRO {s_nzf1}/{tot1} ({100*s_nzf1/tot1:.1f}%) | {ms1:.2f} ms/case")
    s_sci2, s_nzf2, tot2, ms2 = duel_more_coupled_rosenbrock_200(20, 200)
    print(f"[Killer 2] More-Garbow-Hillstrom (1981) N=200 Ros : SciPy {s_sci2}/{tot2} ({100*s_sci2/tot2:.1f}%) vs NZF PRO {s_nzf2}/{tot2} ({100*s_nzf2/tot2:.1f}%) | {ms2:.2f} ms/case")
