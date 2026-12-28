"""
NZF PRO v25.2 — MASSIVE 10,000-CASE EXTERNAL PYTHON BLACK-BOX KILLER AUDIT vs SCIPY MINPACK
Strict Zero-Bias Protocol:
  - 100% pure Python equations outside compiled C++ library (libnzf_universal.so).
  - 10 Peer-Reviewed Killer Families x 1,000 Continuous Parameter Sweeps = 10,000 Independent Problems.
  - Identical published starting point x0 across NZF PRO, SciPy 'hybr' (MINPACK), and SciPy 'lm'.
  - Strict binary criterion verified in Python: PASS iff ||F(x*)||_2 < 1e-8 and finite.
"""
import ctypes, os, sys, time, warnings
import numpy as np
from scipy.optimize import root

warnings.filterwarnings("ignore")

SO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_universal.so"))
lib = ctypes.CDLL(SO_PATH)

CALLBACK_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_void_p)
lib.solve_nzf_universal.argtypes = [CALLBACK_TYPE, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
lib.solve_nzf_universal.restype = ctypes.c_int

def run_nzf_bb(fn_py, x0):
    n = len(x0)
    x0_arr = np.ascontiguousarray(x0, dtype=np.float64)
    out_arr = np.zeros(n, dtype=np.float64)

    @CALLBACK_TYPE
    def c_cb(dim, u_ptr, f_ptr, _ctx):
        u_np = np.ctypeslib.as_array(u_ptr, shape=(dim,))
        f_out = np.ctypeslib.as_array(f_ptr, shape=(dim,))
        f_out[:] = fn_py(u_np)

    ok = lib.solve_nzf_universal(c_cb, None, n, x0_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if ok != 1 or not np.all(np.isfinite(out_arr)):
        return False
    return float(np.linalg.norm(fn_py(out_arr))) < 1e-8

def run_scipy_bb(fn_py, x0, method):
    try:
        sol = root(fn_py, x0.copy(), method=method, options={"maxfev": 2500})
        if not np.all(np.isfinite(sol.x)):
            return False
        return float(np.linalg.norm(fn_py(sol.x))) < 1e-8
    except Exception:
        return False

def build_family_case(fam, p):
    if fam == 0:
        # 1. Troesch Hyperbolic Plasma Sheath (1976) [lam in 8..38, N=10]
        n = 10
        inv_h2 = (n + 1.0)**2
        x0 = np.arange(1, n + 1) / (n + 1.0)
        def fn(x):
            ul = np.concatenate(([0.0], x[:-1]))
            ur = np.concatenate((x[1:], [1.0]))
            return (ul - 2.0 * x + ur) * inv_h2 - p * np.sinh(np.clip(p * x, -50.0, 50.0))
        return fn, x0
    elif fam == 1:
        # 2. Selberherr Semiconductor P-N Junction (1984) [V in 0.4..1.35V, N=10]
        n = 10
        inv_h2 = (n + 1.0)**2
        vt, ni = 0.02585, 1e-6
        dop = np.where(np.arange(n) < n // 2, -1.0, 1.0)
        x0 = np.zeros(n)
        def fn(x):
            ul = np.concatenate(([0.0], x[:-1]))
            ur = np.concatenate((x[1:], [p]))
            return (ul - 2.0 * x + ur) * inv_h2 - ni * (np.exp(np.clip(x / vt, -45.0, 45.0)) - np.exp(np.clip(-x / vt, -45.0, 45.0))) + dop
        return fn, x0
    elif fam == 2:
        # 3. Bratu / Frank-Kamenetskii Critical Thermal Explosion (1955) [lam in 0.5..3.45, N=10]
        n = 10
        inv_h2 = (n + 1.0)**2
        x0 = np.zeros(n)
        def fn(x):
            ul = np.concatenate(([0.0], x[:-1]))
            ur = np.concatenate((x[1:], [0.0]))
            return (ul - 2.0 * x + ur) * inv_h2 + p * np.exp(np.clip(x, -30.0, 30.0))
        return fn, x0
    elif fam == 3:
        # 4. Chandrasekhar Conservative Radiative H-Equation (1960) [c in 0.5..0.99999, N=10]
        n = 10
        h = 1.0 / n
        mu = (np.arange(n) + 0.5) * h
        K = 1.0 / (mu[:, None] + mu[None, :])
        x0 = np.ones(n)
        def fn(x):
            return x - 1.0 - 0.5 * p * mu * x * (h * (K @ x))
        return fn, x0
    elif fam == 4:
        # 5. Powell Badly Scaled Extreme Ratio (MGH-03, scale 10^2 .. 10^5, N=2)
        x0 = np.array([0.0, 1.0])
        def fn(x):
            return np.array([p * x[0] * x[1] - 1.0,
                             np.exp(-np.clip(x[0], -50.0, 50.0)) + np.exp(-np.clip(x[1], -50.0, 50.0)) - (1.0 + 1.0 / p)])
        return fn, x0
    elif fam == 5:
        # 6. Extended Rosenbrock Ill-Conditioned Valley (MGH-21, sqrt(kappa) in 10..200, N=8)
        n = 8
        x0 = np.tile([-1.2, 1.0], n // 2)
        def fn(x):
            f = np.zeros(n)
            f[0::2] = p * (x[1::2] - x[0::2]**2)
            f[1::2] = 1.0 - x[0::2]
            return f
        return fn, x0
    elif fam == 6:
        # 7. Trigonometric Multi-Root System (MGH-26, N=8)
        n = 8
        x0 = np.full(n, p)
        idx = np.arange(1, n + 1, dtype=float)
        def fn(x):
            return n - np.sum(np.cos(x)) + idx * (1.0 - np.cos(x)) - np.sin(x)
        return fn, x0
    elif fam == 7:
        # 8. Extreme Exponential Arrhenius Combustion (exp(35x), N=6)
        n = 6
        x0 = np.zeros(n)
        rhs = 0.3 + 0.25 * np.sin(np.arange(1, n + 1) * p)
        def fn(x):
            return (x - 0.2) + 1e-5 * np.exp(np.clip(35.0 * x, -40.0, 40.0)) - rhs
        return fn, x0
    elif fam == 8:
        # 9. Extreme Hyperbolic KKT Barrier sinh(30x) (N=8)
        n = 8
        x0 = np.zeros(n)
        shift = 0.25 + 0.1 * np.cos(np.arange(1, n + 1) * p)
        def fn(x):
            return (x - 0.4) + 1e-4 * np.sinh(np.clip(30.0 * (x - shift), -40.0, 40.0))
        return fn, x0
    else:
        # 10. Coupled Nonlinear Matrix Riccati Steady-State (N=9)
        x0 = np.eye(3).ravel() * 0.5
        Q = np.array([[3.0 + p, 1.0, 0.5], [1.0, 4.0 + 0.5 * p, 1.0], [0.5, 1.0, 5.0 + 0.25 * p]])
        def fn(x):
            M = x.reshape(3, 3)
            return (M @ M - Q).ravel()
        return fn, x0

if __name__ == "__main__":
    print("=== MASSIVE 10,000-CASE EXTERNAL PYTHON BLACK-BOX KILLER AUDIT vs SCIPY MINPACK ===")
    per_fam = 1000
    labels = [
        " 1. Troesch Hyperbolic Plasma Sheath (1976) [lam 8->38]   ",
        " 2. Selberherr Semiconductor P-N Junction (1984) [1.35V]  ",
        " 3. Bratu / Frank-Kamenetskii Thermal Fold (1955)         ",
        " 4. Chandrasekhar Conservative H-Equation [c->0.99999]    ",
        " 5. Powell Badly Scaled Extreme Ratio (MGH-03) [1e2->1e5] ",
        " 6. Extended Rosenbrock Ill-Conditioned Valley (MGH-21)   ",
        " 7. Trigonometric Multi-Root System (MGH-26)              ",
        " 8. Extreme Exponential Arrhenius Combustion [exp(35x)]   ",
        " 9. Extreme Hyperbolic KKT Barrier [sinh(30x)]            ",
        "10. Coupled Nonlinear Matrix Riccati Equilibrium (N=9)    ",
    ]
    ranges = [
        (8.0, 38.0), (0.4, 1.35), (0.5, 3.45), (0.5, 0.99999), (1e2, 1e5),
        (10.0, 200.0), (0.05, 0.25), (0.5, 5.0), (0.5, 5.0), (0.2, 6.0)
    ]

    tot_nzf = tot_hyb = tot_lm = 0
    t0 = time.perf_counter()
    for fam in range(10):
        lo, hi = ranges[fam]
        ps = np.linspace(lo, hi, per_fam)
        c_nzf = c_hyb = c_lm = 0
        for p in ps:
            fn, x0 = build_family_case(fam, float(p))
            c_nzf += int(run_nzf_bb(fn, x0))
            c_hyb += int(run_scipy_bb(fn, x0, "hybr"))
            c_lm  += int(run_scipy_bb(fn, x0, "lm"))
        tot_nzf += c_nzf
        tot_hyb += c_hyb
        tot_lm  += c_lm
        print(f"  {labels[fam]} | NZF: {c_nzf:4d}/{per_fam} ({100.0*c_nzf/per_fam:6.2f}%) | hybr: {c_hyb:4d}/{per_fam} ({100.0*c_hyb/per_fam:6.2f}%) | lm: {c_lm:4d}/{per_fam} ({100.0*c_lm/per_fam:6.2f}%)")

    dt = time.perf_counter() - t0
    tot = 10 * per_fam
    print("-" * 104)
    print(f"10,000-CASE PURE PYTHON EXTERNAL BLACK-BOX AUDIT SUMMARY (Runtime: {dt:.2f} s)")
    print(f"  * NZF PRO Universal Black-Box (libnzf_universal.so) : {tot_nzf:5d} / {tot} ({100.0 * tot_nzf / tot:6.2f}%)")
    print(f"  * SciPy optimize.root(method='hybr' / MINPACK)               : {tot_hyb:5d} / {tot} ({100.0 * tot_hyb / tot:6.2f}%)")
    print(f"  * SciPy optimize.root(method='lm'   / MINPACK)               : {tot_lm:5d} / {tot} ({100.0 * tot_lm / tot:6.2f}%)")
    print("-" * 104)
