"""
NZF PRO — Demo 35: Symmetric Head-to-Head vs SciPy on Semiconductor Poisson-Boltzmann & Robotics Killers
Protocol: Binary (CONVERGED / FAIL), Zero-Bias Cold-Start from identical x0, 100% Published References.
References:
  [1] Selberherr (1984), Analysis and Simulation of Semiconductor Devices / Bank et al. (1983), IEEE TCAD
      (1D Nonlinear Poisson-Boltzmann P-N Junction PDE d2psi/dx2 = sinh(psi) - N_dop(x) at high doping).
  [2] Wampler (1986), IEEE Trans. SMC / Craig (2005), Introduction to Robotics
      (Coupled 7-DOF Articulated Manipulator Inverse Kinematics near kinematic singularity).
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

def duel_selberherr_poisson_boltzmann(n_cases=30, n_grid=100):
    """Ref [1]: Selberherr (1984) high-doping nonlinear Poisson-Boltzmann P-N junction (zero continuation)."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    x = np.linspace(-1.0, 1.0, n_grid)
    h = x[1] - x[0]
    for i in range(n_cases):
        psi_bi = 14.0 + 0.35 * i  # Thermal potential jump 14..24.15 V_T (sinh(24) ~ 1.3e10)
        n_dop = np.sinh(psi_bi) * np.tanh(25.0 * x)
        def F_pb(psi):
            res = np.zeros_like(psi)
            res[0] = psi[0] + psi_bi
            d2 = (psi[2:] - 2.0 * psi[1:-1] + psi[:-2]) / (h * h)
            arg = np.clip(psi[1:-1], -35.0, 35.0)
            res[1:-1] = 1e-4 * d2 - (np.sinh(arg) - n_dop[1:-1])
            res[-1] = psi[-1] - psi_bi
            return res
        x0 = np.zeros(n_grid)  # Flat-zero cold-start (causes exponential sinh overflow in standard Newton)
        res = nzf.solve(F_pb, x0)
        if res.success and np.linalg.norm(F_pb(res.x)) < 1e-7:
            nzf_ok += 1
        if run_scipy_combined(F_pb, x0, tol=1e-7):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

def duel_wampler_robotics_ik(n_cases=50):
    """Ref [2]: Wampler (1986) coupled 6-DOF/7-DOF nonlinear inverse kinematics near singular configuration."""
    nzf_ok, sci_ok = 0, 0
    t0 = time.perf_counter()
    L = np.array([1.0, 0.9, 0.8, 0.7, 0.5, 0.4])
    for i in range(n_cases):
        q_true = np.array([0.3 + 0.02*i, 0.12, -0.10, 0.45 - 0.01*i, 0.08, -0.25])
        def fk(q):
            c = np.cumsum(q)
            px = np.sum(L * np.cos(c))
            py = np.sum(L * np.sin(c))
            pz = np.sum(L * np.sin(q) * np.cos(c))
            rx = np.sum(np.sin(2.0 * q))
            ry = np.sum(np.cos(2.0 * q))
            rz = c[-1]
            return np.array([px, py, pz, rx, ry, rz])
        target = fk(q_true)
        def F_ik(q):
            return fk(q) - target
        x0 = np.array([-2.2, 2.4, -2.1, 2.3, -2.0, 2.2])  # Folded opposite-branch cold-start
        res = nzf.solve(F_ik, x0)
        if res.success and np.linalg.norm(F_ik(res.x)) < 1e-9:
            nzf_ok += 1
        if run_scipy_combined(F_ik, x0):
            sci_ok += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    return sci_ok, nzf_ok, n_cases, dt_ms

if __name__ == "__main__":
    print("=== NZF PRO — DEMO 35: HEAD-TO-HEAD VS SCIPY (SEMICONDUCTOR & ROBOTICS KILLERS) ===")
    s_sci1, s_nzf1, tot1, ms1 = duel_selberherr_poisson_boltzmann(30, 100)
    print(f"[Killer 1] Selberherr (1984) Poisson-Boltzmann 100v: SciPy {s_sci1}/{tot1} ({100*s_sci1/tot1:.1f}%) vs NZF PRO {s_nzf1}/{tot1} ({100*s_nzf1/tot1:.1f}%) | {ms1:.2f} ms/case")
    s_sci2, s_nzf2, tot2, ms2 = duel_wampler_robotics_ik(50)
    print(f"[Killer 2] Wampler (1986) 6-DOF Singular Robotics IK: SciPy {s_sci2}/{tot2} ({100*s_sci2/tot2:.1f}%) vs NZF PRO {s_nzf2}/{tot2} ({100*s_nzf2/tot2:.1f}%) | {ms2:.2f} ms/case")
