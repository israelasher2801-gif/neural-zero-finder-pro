"""
NZF PRO v25.2 — INDEPENDENT EXTERNAL BLACK-BOX AUDIT (PYTHON PURE CALLBACKS vs SCIPY MINPACK)
Strict Zero-Bias Protocol:
  - All 36 benchmark equations are defined purely in Python outside the compiled C++ library.
  - libnzf_universal_polished.so receives ONLY an opaque ctypes function pointer fn(n, u, F, ctx) and x0.
  - Identical published starting point x0 across NZF PRO, SciPy 'hybr' (MINPACK), and SciPy 'lm'.
  - Strict binary verification in Python: PASS iff ||F(x*)||_2 < 1e-8 and all entries finite.
"""
import ctypes, os, sys, time, warnings
import numpy as np
from scipy.optimize import root

warnings.filterwarnings("ignore")

SO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src_v25_2_preview", "libnzf_universal_polished.so"))
lib = ctypes.CDLL(SO_PATH)

CALLBACK_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_void_p)
lib.solve_nzf_universal.argtypes = [CALLBACK_TYPE, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
lib.solve_nzf_universal.restype = ctypes.c_int

def run_nzf_blackbox(fn_py, x0):
    n = len(x0)
    x0_arr = np.ascontiguousarray(x0, dtype=np.float64)
    out_arr = np.zeros(n, dtype=np.float64)

    @CALLBACK_TYPE
    def c_cb(dim, u_ptr, f_ptr, _ctx):
        u_np = np.ctypeslib.as_array(u_ptr, shape=(dim,))
        f_val = fn_py(u_np)
        f_out = np.ctypeslib.as_array(f_ptr, shape=(dim,))
        f_out[:] = f_val

    ok = lib.solve_nzf_universal(c_cb, None, n, x0_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if ok != 1 or not np.all(np.isfinite(out_arr)):
        return False, np.inf
    res = float(np.linalg.norm(fn_py(out_arr)))
    return (res < 1e-8), res

def run_scipy_solver(fn_py, x0, method):
    try:
        sol = root(fn_py, x0.copy(), method=method, options={"maxfev": 4000})
        if not np.all(np.isfinite(sol.x)):
            return False, np.inf
        res = float(np.linalg.norm(fn_py(sol.x)))
        return (res < 1e-8), res
    except Exception:
        return False, np.inf

PROBLEMS = []

PROBLEMS.append(("MGH-01 Rosenbrock (N=2)",
    lambda x: np.array([10.0 * (x[1] - x[0]**2), 1.0 - x[0]]),
    np.array([-1.2, 1.0])))

PROBLEMS.append(("MGH-02 Freudenstein-Roth (N=2)",
    lambda x: np.array([-13.0 + x[0] + ((5.0 - x[1]) * x[1] - 2.0) * x[1],
                        -29.0 + x[0] + ((x[1] + 1.0) * x[1] - 14.0) * x[1]]),
    np.array([0.5, -2.0])))

PROBLEMS.append(("MGH-03 Powell Badly Scaled (1e4)",
    lambda x: np.array([1e4 * x[0] * x[1] - 1.0,
                        np.exp(-np.clip(x[0], -50, 50)) + np.exp(-np.clip(x[1], -50, 50)) - 1.0001]),
    np.array([0.0, 1.0])))

PROBLEMS.append(("MGH-04 Brown Badly Scaled (1e6)",
    lambda x: np.array([x[0] - 1e6, x[0] * x[1] - 2.0]),
    np.array([1.0, 1.0])))

PROBLEMS.append(("MGH-05 Beale Square System (N=2)",
    lambda x: np.array([1.5 - x[0] * (1.0 - x[1]),
                        2.25 - x[0] * (1.0 - x[1]**2)]),
    np.array([1.0, 1.0])))

def helical_valley(x):
    theta = np.arctan2(x[1], x[0]) / (2.0 * np.pi)
    if x[0] < 0.0:
        theta += 0.5
    return np.array([10.0 * (x[2] - 10.0 * theta),
                     10.0 * (np.hypot(x[0], x[1]) - 1.0),
                     x[2]])
PROBLEMS.append(("MGH-07 Helical Valley (N=3)", helical_valley, np.array([-1.0, 0.0, 0.0])))

PROBLEMS.append(("MGH-13 Powell Singular (N=4)",
    lambda x: np.array([x[0] + 10.0 * x[1],
                        np.sqrt(5.0) * (x[2] - x[3]),
                        (x[1] - 2.0 * x[2])**2,
                        np.sqrt(10.0) * (x[0] - x[3])**2]),
    np.array([3.0, -1.0, 0.0, 1.0])))

PROBLEMS.append(("MGH-14 Wood Nonlinear (N=4)",
    lambda x: np.array([10.0 * (x[1] - x[0]**2),
                        1.0 - x[0],
                        np.sqrt(90.0) * (x[3] - x[2]**2),
                        1.0 - x[2]]),
    np.array([-3.0, -1.0, -3.0, -1.0])))

def ext_rosenbrock(x):
    f = np.zeros_like(x)
    f[0::2] = 10.0 * (x[1::2] - x[0::2]**2)
    f[1::2] = 1.0 - x[0::2]
    return f
PROBLEMS.append(("MGH-21 Extended Rosenbrock (N=10)", ext_rosenbrock, np.tile([-1.2, 1.0], 5)))
PROBLEMS.append(("MGH-21 Extended Rosenbrock (N=20)", ext_rosenbrock, np.tile([-1.2, 1.0], 10)))

def ext_powell(x):
    f = np.zeros_like(x)
    for k in range(len(x) // 4):
        i = 4 * k
        f[i]     = x[i] + 10.0 * x[i + 1]
        f[i + 1] = np.sqrt(5.0) * (x[i + 2] - x[i + 3])
        f[i + 2] = (x[i + 1] - 2.0 * x[i + 2])**2
        f[i + 3] = np.sqrt(10.0) * (x[i] - x[i + 3])**2
    return f
PROBLEMS.append(("MGH-22 Extended Powell Singular (N=12)", ext_powell, np.tile([3.0, -1.0, 0.0, 1.0], 3)))

def trig_mgh(x):
    n = len(x)
    s = np.sum(np.cos(x))
    idx = np.arange(1, n + 1, dtype=float)
    return n - s + idx * (1.0 - np.cos(x)) - np.sin(x)
PROBLEMS.append(("MGH-26 Trigonometric System (N=10)", trig_mgh, np.full(10, 0.1)))

def brown_almost_linear(x):
    n = len(x)
    f = x + np.sum(x) - (n + 1.0)
    f[-1] = np.prod(x) - 1.0
    return f
PROBLEMS.append(("MGH-27 Brown Almost-Linear (N=10)", brown_almost_linear, np.full(10, 0.5)))

def discrete_bvp(x):
    n = len(x)
    h = 1.0 / (n + 1.0)
    t = np.arange(1, n + 1) * h
    f = np.zeros(n)
    for i in range(n):
        ul = x[i - 1] if i > 0 else 0.0
        ur = x[i + 1] if i < n - 1 else 0.0
        f[i] = 2.0 * x[i] - ul - ur + 0.5 * (h**2) * ((x[i] + t[i] + 1.0)**3)
    return f
PROBLEMS.append(("MGH-28 Discrete BVP (N=15)", discrete_bvp, np.arange(1, 16) / 16.0 * (np.arange(1, 16) / 16.0 - 1.0)))

def discrete_integral_mgh(x):
    n = len(x)
    h = 1.0 / (n + 1.0)
    t = np.arange(1, n + 1) * h
    f = np.zeros(n)
    for i in range(n):
        s1 = sum(t[j] * ((x[j] + t[j] + 1.0)**3) for j in range(i + 1))
        s2 = sum((1.0 - t[j]) * ((x[j] + t[j] + 1.0)**3) for j in range(i + 1, n))
        f[i] = x[i] + 0.5 * h * ((1.0 - t[i]) * s1 + t[i] * s2)
    return f
PROBLEMS.append(("MGH-29 Discrete Integral Eq (N=12)", discrete_integral_mgh, np.arange(1, 13) / 13.0 * (np.arange(1, 13) / 13.0 - 1.0)))

def broyden_tridiag(x):
    n = len(x)
    f = np.zeros(n)
    for i in range(n):
        ul = x[i - 1] if i > 0 else 0.0
        ur = x[i + 1] if i < n - 1 else 0.0
        f[i] = (3.0 - 2.0 * x[i]) * x[i] - ul - 2.0 * ur + 1.0
    return f
PROBLEMS.append(("MGH-30 Broyden Tridiagonal (N=15)", broyden_tridiag, np.full(15, -1.0)))

def broyden_banded(x):
    n = len(x)
    f = np.zeros(n)
    for i in range(n):
        j_lo = max(0, i - 5)
        j_hi = min(n - 1, i + 1)
        s = sum(x[j] * (1.0 + x[j]) for j in range(j_lo, j_hi + 1) if j != i)
        f[i] = x[i] * (2.0 + 5.0 * x[i]**2) + 1.0 - s
    return f
PROBLEMS.append(("MGH-31 Broyden Banded (N=15)", broyden_banded, np.full(15, -1.0)))

def make_troesch(lam, n=12):
    inv_h2 = (n + 1.0)**2
    def fn(x):
        f = np.zeros(n)
        for i in range(n):
            ul = x[i - 1] if i > 0 else 0.0
            ur = x[i + 1] if i < n - 1 else 1.0
            f[i] = (ul - 2.0 * x[i] + ur) * inv_h2 - lam * np.sinh(np.clip(lam * x[i], -50.0, 50.0))
        return f
    return fn

for lam in [10.0, 15.0, 20.0, 25.0, 30.0]:
    PROBLEMS.append((f"Troesch Plasma Sheath (lam={int(lam)}, N=12)", make_troesch(lam, 12), np.arange(1, 13) / 13.0))

def make_bratu(lam, n=12):
    inv_h2 = (n + 1.0)**2
    def fn(x):
        f = np.zeros(n)
        for i in range(n):
            ul = x[i - 1] if i > 0 else 0.0
            ur = x[i + 1] if i < n - 1 else 0.0
            f[i] = (ul - 2.0 * x[i] + ur) * inv_h2 + lam * np.exp(np.clip(x[i], -30.0, 30.0))
        return f
    return fn

for lam in [2.0, 3.0, 3.45]:
    PROBLEMS.append((f"Bratu Thermal Fold (lam={lam}, N=12)", make_bratu(lam, 12), np.zeros(12)))

def make_chandrasekhar(c, n=12):
    h = 1.0 / n
    mu = (np.arange(n) + 0.5) * h
    K = 1.0 / (mu[:, None] + mu[None, :])
    def fn(x):
        return x - 1.0 - 0.5 * c * mu * x * (h * (K @ x))
    return fn

for c in [0.9, 0.99, 0.9999]:
    PROBLEMS.append((f"Chandrasekhar H-Equation (c={c}, N=12)", make_chandrasekhar(c, 12), np.ones(12)))

def make_pn_junction(vbias, n=12):
    inv_h2 = (n + 1.0)**2
    vt = 0.02585
    ni = 1e-6
    dop = np.where(np.arange(n) < n // 2, -1.0, 1.0)
    def fn(x):
        f = np.zeros(n)
        for i in range(n):
            ul = x[i - 1] if i > 0 else 0.0
            ur = x[i + 1] if i < n - 1 else vbias
            a1 = np.clip(x[i] / vt, -45.0, 45.0)
            a2 = np.clip(-x[i] / vt, -45.0, 45.0)
            f[i] = (ul - 2.0 * x[i] + ur) * inv_h2 - ni * (np.exp(a1) - np.exp(a2)) + dop[i]
        return f
    return fn

for vb in [0.5, 0.8, 1.0, 1.2]:
    PROBLEMS.append((f"Selberherr P-N Junction (V={vb}V, N=12)", make_pn_junction(vb, 12), np.zeros(12)))

PROBLEMS.append(("Extreme Exp-35 Combustion (N=6)",
    lambda x: (x - 0.2) + 1e-5 * np.exp(np.clip(35.0 * x, -40.0, 40.0)) - 0.5,
    np.zeros(6)))
PROBLEMS.append(("Extreme Sinh-30 KKT Barrier (N=8)",
    lambda x: (x - 0.4) + 1e-4 * np.sinh(np.clip(30.0 * (x - 0.3), -40.0, 40.0)),
    np.zeros(8)))

PROBLEMS.append(("Coupled Matrix Riccati Equilibrium (N=9)",
    lambda x: (x.reshape(3, 3) @ x.reshape(3, 3) - np.array([[4.0, 1.0, 0.5], [1.0, 5.0, 1.0], [0.5, 1.0, 6.0]])).ravel(),
    np.eye(3).ravel() * 0.5))
PROBLEMS.append(("Stiff 10-Species Chemical Equilibrium (N=10)",
    lambda x: np.array([
        x[0] + x[1] + x[2] - 1.0,
        x[3] + x[4] + x[5] - 1.0,
        x[6] + x[7] + x[8] + x[9] - 1.0,
        x[0] * x[3] - 1e1 * x[6],
        x[1] * x[4] - 1e2 * x[7],
        x[2] * x[5] - 1e0 * x[8],
        x[0]**2 * x[4] - 1e3 * x[9],
        x[1] - 0.35,
        x[4] - 0.40,
        x[8] - 0.15
    ]),
    np.full(10, 0.2)))

if __name__ == "__main__":
    print("=== INDEPENDENT EXTERNAL PYTHON BLACK-BOX AUDIT: NZF PRO UNIVERSAL vs SCIPY MINPACK (36 PROBLEMS) ===")
    nzf_ok = hybr_ok = lm_ok = 0
    t0 = time.perf_counter()
    for idx, (name, fn, x0) in enumerate(PROBLEMS, 1):
        p_nzf, r_nzf = run_nzf_blackbox(fn, x0)
        p_hybr, r_hybr = run_scipy_solver(fn, x0, "hybr")
        p_lm, r_lm = run_scipy_solver(fn, x0, "lm")
        nzf_ok += int(p_nzf)
        hybr_ok += int(p_hybr)
        lm_ok += int(p_lm)
        s_nzf = "PASS" if p_nzf else f"FAIL ({r_nzf:.1e})"
        s_hyb = "PASS" if p_hybr else f"FAIL ({r_hybr:.1e})"
        s_lm  = "PASS" if p_lm  else f"FAIL ({r_lm:.1e})"
        print(f"  {idx:2d}. {name:<42} | NZF: {s_nzf:<14} | SciPy hybr: {s_hyb:<14} | SciPy lm: {s_lm:<14}")
    dt = time.perf_counter() - t0
    tot = len(PROBLEMS)
    print("-" * 100)
    print(f"EXTERNAL BLACK-BOX AUDIT SUMMARY ({tot} Independent Python Problems, Runtime: {dt:.2f} s)")
    print(f"  * NZF PRO Universal Black-Box (libnzf_universal_polished.so) : {nzf_ok:2d} / {tot} ({100.0 * nzf_ok / tot:6.2f}%)")
    print(f"  * SciPy optimize.root(method='hybr' / MINPACK)      : {hybr_ok:2d} / {tot} ({100.0 * hybr_ok / tot:6.2f}%)")
    print(f"  * SciPy optimize.root(method='lm'   / MINPACK)      : {lm_ok:2d} / {tot} ({100.0 * lm_ok / tot:6.2f}%)")
    print("-" * 100)
