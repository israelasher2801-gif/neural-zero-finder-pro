import json, subprocess, sys, time, numpy as np

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte !"
sys.path.insert(0, '.')
import nzf

# Benchmark haute dimension 4 000 variables couplées (appel direct nzf.solve(F, x0) SANS precond manuel)
# 1. Reacteur chimique tubulaire 1D advection-dispersion-reaction raide (N = 2 000 noeuds x 2 especes = 4 000 vars)
# 2. Ligne de transmission non lineaire / soliton / Jonctions Josephson couplees (N = 4 000 vars)

def build_tubular_reactor_4000(N=2000, damkohler=18.0):
    inv_h2 = float((N + 1) ** 2) * 1e-4
    inv_h = float(N + 1) * 0.05
    def F(state):
        cA = state[:N]
        cB = state[N:]
        cAp = np.concatenate([[1.0], cA, [cA[-1]]])
        cBp = np.concatenate([[0.0], cB, [cB[-1]]])

        diff_A = (cAp[2:] - 2.0 * cA + cAp[:-2]) * inv_h2
        diff_B = (cBp[2:] - 2.0 * cB + cBp[:-2]) * inv_h2
        adv_A = (cA - cAp[:-2]) * inv_h
        adv_B = (cB - cBp[:-2]) * inv_h

        # Cinetique Arrhenius fortement non lineaire
        rate = damkohler * (np.maximum(cA, 0.0) ** 2) * np.exp(np.clip(3.5 * cB, -15.0, 15.0))
        res_A = -diff_A + adv_A + rate
        res_B = -diff_B + adv_B - 0.85 * rate + 2.5 * (cB ** 3)
        return np.concatenate([res_A, res_B])

    x0 = np.concatenate([np.ones(N) * 0.5, np.zeros(N)])
    return F, x0

def build_josephson_array_4000(N=4000, coupling=45.0):
    i_bias = 0.72 * np.sin(np.linspace(0, 5 * np.pi, N))
    def F(phi):
        pp = np.concatenate([[0.0], phi, [0.0]])
        lap = coupling * (pp[2:] - 2.0 * phi + pp[:-2])
        return -lap + np.sin(phi) + 0.15 * (phi ** 3) - i_bias
    return F, np.zeros(N)

def eval_scipy():
    code = """import warnings, json, sys, time, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, 'demos_public')
import demo_19_auto_precond_4000vars as d19
from scipy.optimize import root

out = []
for name, fn in [
    ("Reacteur Tubulaire (4 000v)", lambda: d19.build_tubular_reactor_4000(2000, 18.0)),
    ("Reseau Josephson (4 000v)", lambda: d19.build_josephson_array_4000(4000, 45.0)),
]:
    F, x0 = fn()
    t0 = time.perf_counter()
    s = root(F, x0.copy(), method='krylov', options={'maxiter': 80})
    r = float(np.linalg.norm(F(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
    out.append({'name': name, 'ok': bool(np.isfinite(r) and r < 1e-5), 'res': r, 'ms': (time.perf_counter()-t0)*1000.0})
print(json.dumps(out))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])

if __name__ == "__main__":
    sci = eval_scipy()
    cases = [
        ("Reacteur Tubulaire (4 000v)", lambda: build_tubular_reactor_4000(2000, 18.0)),
        ("Reseau Josephson (4 000v)", lambda: build_josephson_array_4000(4000, 45.0)),
    ]
    print("=" * 114)
    print("PRECONDITIONNEMENT TRIDIAGONAL AUTO (nzf.solve(F, x0), 4 000 VARIABLES, 0% SCIPY) vs SCIPY KRYLOV")
    print("=" * 114)
    for (name, fn), sr in zip(cases, sci):
        F, x0 = fn()
        res = nzf.solve(F, x0, tol=1e-7)
        st_s = f"OK ({sr['ms']:.0f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({res.norm:.1e}, {res.time_ms:.1f}ms) [{res.backend}]" if res.success else f"ECHEC ({res.norm:.1e})"
        print(f"  {name:<28s} | SciPy Krylov: {st_s:<18s} | NZF: {st_n}")
    print("=" * 114)
