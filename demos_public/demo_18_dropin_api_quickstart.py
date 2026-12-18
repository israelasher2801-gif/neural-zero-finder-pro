import json, subprocess, sys, time, numpy as np

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte !"
sys.path.insert(0, '.')
import nzf

# 3 cas de test industriels via l'API unifiee nzf.solve(F, x0) :
# 1. Jonction PN TCAD raide (exp(V/Vt) sur 38 ordres de grandeur)
# 2. Systeme chimie / combustion multi-echelles (Robertson / Arrhenius)
# 3. EDP 2D non lineaire 1 250 variables (routage automatique vers Krylov BiCGSTAB)

def case_tcad_pn():
    vt = 0.02585
    def F(x):
        v1, v2 = np.clip(x, -40.0, 40.0)
        return np.array([
            1e-14 * (np.exp(v1 / vt) - 1.0) + (v1 - 0.85) / 50.0,
            1e-14 * (np.exp((v2 - v1) / vt) - 1.0) + (v2 - 1.60) / 100.0
        ])
    return F, np.array([0.0, 0.0])

def case_chemical_arrhenius():
    def F(x):
        return np.array([
            1e4 * x[0] * x[1] - 4e-2 * (1.0 - x[0] - x[1]),
            3e7 * (x[1] ** 2) - 1e4 * x[0] * x[1],
            x[0] + x[1] + x[2] - 1.0
        ])
    return F, np.array([0.1, 0.1, 0.8])

def case_pde_1250vars():
    Nx, Ny = 25, 25
    N = Nx * Ny
    inv_h2 = float((Nx + 1) ** 2)
    src = 12.0 * np.ones((Ny, Nx))
    def F(state):
        u = state[:N].reshape((Ny, Nx))
        v = state[N:].reshape((Ny, Nx))
        up = np.pad(u, 1)
        vp = np.pad(v, 1)
        lu = (up[1:-1, 2:] + up[1:-1, :-2] + up[2:, 1:-1] + up[:-2, 1:-1] - 4.0 * u) * inv_h2
        lv = (vp[1:-1, 2:] + vp[1:-1, :-2] + vp[2:, 1:-1] + vp[:-2, 1:-1] - 4.0 * v) * inv_h2
        ru = -lu + 4.0 * (np.exp(np.clip(2.0 * u - 0.5 * v, -20.0, 20.0)) - 1.0) - src
        rv = -lv + 3.0 * (v ** 3) - 4.0 * u
        return np.concatenate([ru.ravel(), rv.ravel()])
    return F, np.zeros(2 * N)

def eval_scipy():
    code = """import warnings, json, sys, time, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, 'demos_public')
import demo_18_dropin_api_quickstart as d18
from scipy.optimize import root

res = []
for name, fn, meth in [
    ("TCAD Double-Diode (2v)", d18.case_tcad_pn, "hybr"),
    ("Cinetique Stiff (3v)", d18.case_chemical_arrhenius, "hybr"),
    ("EDP 2D Couplage (1250v)", d18.case_pde_1250vars, "krylov")
]:
    F, x0 = fn()
    t0 = time.perf_counter()
    s = root(F, x0.copy(), method=meth)
    r = float(np.linalg.norm(F(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
    res.append({'name': name, 'ok': bool(np.isfinite(r) and r < 1e-5), 'res': r, 'ms': (time.perf_counter()-t0)*1000.0})
print(json.dumps(res))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])

if __name__ == "__main__":
    sci = eval_scipy()
    cases = [
        ("TCAD Double-Diode (2v)", case_tcad_pn),
        ("Cinetique Stiff (3v)", case_chemical_arrhenius),
        ("EDP 2D Couplage (1250v)", case_pde_1250vars),
    ]
    print("=" * 112)
    print(f"API UNIFIEE NZF PRO v{nzf.__version__} (nzf.solve(F, x0)) — ROUTAGE AUTO DENSE/KRYLOV vs SCIPY")
    print("=" * 112)
    for (name, fn), sr in zip(cases, sci):
        F, x0 = fn()
        out = nzf.solve(F, x0)
        st_s = f"OK ({sr['ms']:.1f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({out.norm:.1e}, {out.time_ms:.1f}ms) [{out.backend}]" if out.success else f"ECHEC ({out.norm:.1e})"
        print(f"  {name:<24s} | SciPy: {st_s:<18s} | NZF: {st_n}")
    print("=" * 112)
