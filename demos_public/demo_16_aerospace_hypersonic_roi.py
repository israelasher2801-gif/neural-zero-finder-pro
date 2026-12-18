import json, subprocess, sys, time, numpy as np

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte !"

# ==============================================================================
# 1. EQUILIBRE THERMOCHIMIQUE PLASMA DE RENTREE HYPERSONIQUE (3 500 K -> 8 000 K)
#    Especes : N2, O2, NO, N, O, NO+, e- (7 equations fortement non lineaires)
# ==============================================================================
def build_hypersonic_plasma_eq(T_kelvin=6000.0, P_atm=0.05):
    R_kcal = 1.987e-3
    RT = R_kcal * T_kelvin
    Kp_N2 = np.exp(16.8 - 225.0 / RT)     # N2 <-> 2 N
    Kp_O2 = np.exp(15.4 - 118.0 / RT)     # O2 <-> 2 O
    Kp_NO = np.exp(3.2 - 21.5 / RT)       # 1/2 N2 + 1/2 O2 <-> NO
    Kp_ion = np.exp(-6.5 - 63.5 / RT)     # N + O <-> NO+ + e-
    ratio_NO = 79.0 / 21.0

    def F(log_p):
        lp = np.clip(log_p, -60.0, 20.0)
        p_N2, p_O2, p_NO, p_N, p_O, p_NOp, p_e = np.exp(lp)

        r1 = 2.0 * lp[3] - lp[0] - np.log(max(Kp_N2, 1e-300))
        r2 = 2.0 * lp[4] - lp[1] - np.log(max(Kp_O2, 1e-300))
        r3 = lp[2] - 0.5 * lp[0] - 0.5 * lp[1] - np.log(max(Kp_NO, 1e-300))
        r4 = lp[5] + lp[6] - lp[3] - lp[4] - np.log(max(Kp_ion, 1e-300))

        r5 = (p_N2 + p_O2 + p_NO + p_N + p_O + p_NOp + p_e - P_atm) / P_atm
        n_tot_N = 2.0 * p_N2 + p_NO + p_N + p_NOp
        n_tot_O = 2.0 * p_O2 + p_NO + p_O + p_NOp
        r6 = (n_tot_N - ratio_NO * n_tot_O) / P_atm
        r7 = (p_NOp - p_e) / max(p_e, 1e-16)
        return np.array([r1, r2, r3, r4, r5, r6, r7], dtype=float)

    x0 = np.full(7, np.log(P_atm / 7.0))
    return F, x0

# ==============================================================================
# 2. TUYERE DE LAVAL TRANSSONIQUE AVEC ONDE DE CHOC NORMALE (N = 40 SECTIONS)
# ==============================================================================
def build_laval_nozzle_shock(N=40, p_back_ratio=0.72):
    gamma = 1.4
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    x_grid = np.linspace(-1.0, 1.0, N)
    A_ratio = 1.0 + 1.8 * (x_grid ** 2)

    def F(M):
        Mc = np.clip(M, 0.05, 5.0)
        term = (2.0 / gp1) * (1.0 + 0.5 * gm1 * (Mc ** 2))
        area_eq = (1.0 / Mc) * (term ** (gp1 / (2.0 * gm1))) - A_ratio
        lap = np.zeros(N)
        lap[1:-1] = 0.015 * (Mc[2:] - 2.0 * Mc[1:-1] + Mc[:-2])
        res = area_eq + lap
        res[0] = Mc[0] - 0.18
        res[-1] = (1.0 + 0.5 * gm1 * Mc[-1] ** 2) ** (-gamma / gm1) - p_back_ratio
        return res

    x0 = np.full(N, 0.50)
    return F, x0

def solve_sovereign_equilibrated(F, x0, tol=1e-10, max_iter=150):
    x = x0.copy()
    n = len(x)
    fx = F(x)
    lam = 1e-11
    for _ in range(max_iter):
        nr = float(np.linalg.norm(fx))
        if nr < tol:
            break
        J = np.empty((n, n), dtype=float)
        for j in range(n):
            eps = 1.49e-8 * max(1.0, abs(x[j]))
            xp = x.copy()
            xp[j] += eps
            J[:, j] = (F(xp) - fx) / eps
        rs = np.maximum(np.max(np.abs(J), axis=1), 1e-15)
        cs = np.maximum(np.max(np.abs(J), axis=0), 1e-15)
        Js = (J / rs[:, None]) / cs[None, :]
        fs = fx / rs
        merit_c = float(np.linalg.norm(fs))
        accepted = False
        for _ in range(14):
            if lam <= 1e-11:
                try:
                    dy = -np.linalg.solve(Js, fs)
                except np.linalg.LinAlgError:
                    lam = 1e-7
                    continue
            else:
                dy = -np.linalg.solve(Js.T @ Js + lam * np.eye(n), Js.T @ fs)
            md = float(np.max(np.abs(dy)))
            if md > 5.0:
                dy *= (5.0 / md)
            dx = dy / cs
            alpha = 1.0
            while alpha > 1e-7:
                xt = x + alpha * dx
                ft = F(xt)
                if np.all(np.isfinite(ft)) and (float(np.linalg.norm(ft / rs)) < merit_c or float(np.linalg.norm(ft)) < nr):
                    x = xt
                    fx = ft
                    lam = max(lam * 0.15, 1e-13)
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                break
            lam *= 10.0
        if not accepted:
            break
    return x

def eval_scipy_aerospace(temps, p_backs):
    code = f"""import warnings, json, sys, time, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, 'demos_public')
import demo_16_aerospace_hypersonic_roi as d16
from scipy.optimize import root

out_p = []
for T in {list(temps)}:
    F, x0 = d16.build_hypersonic_plasma_eq(T, 0.05)
    t0 = time.perf_counter()
    s = root(F, x0.copy(), method='hybr', options={{'maxfev': 3000}})
    r = float(np.linalg.norm(F(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
    out_p.append({{'ok': bool(np.isfinite(r) and r < 1e-7), 'res': r, 'ms': (time.perf_counter()-t0)*1000.0}})

out_n = []
for pb in {list(p_backs)}:
    F, x0 = d16.build_laval_nozzle_shock(40, pb)
    t0 = time.perf_counter()
    s = root(F, x0.copy(), method='hybr', options={{'maxfev': 3000}})
    r = float(np.linalg.norm(F(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
    out_n.append({{'ok': bool(np.isfinite(r) and r < 1e-7), 'res': r, 'ms': (time.perf_counter()-t0)*1000.0}})

print(json.dumps({{'plasma': out_p, 'nozzle': out_n}}))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])

if __name__ == "__main__":
    temps = [3500.0, 5000.0, 6500.0, 8000.0]
    p_backs = [0.85, 0.72, 0.60]
    sci = eval_scipy_aerospace(temps, p_backs)

    print("=" * 112)
    print("FILIERE AERONAUTIQUE & PROPULSION HYPERSONIQUE : SCIPY vs NZF PRO v24.8 (MEME F, MEME x0)")
    print("=" * 112)
    print("[1] PLASMA DE RENTREE ATMOSPHERIQUE (7 ESPECES IONISEES N2/O2/NO/N/O/NO+/e-, 14 ORDRES DE GRANDEUR)")
    for T, sr in zip(temps, sci["plasma"]):
        F, x0 = build_hypersonic_plasma_eq(T, 0.05)
        t0 = time.perf_counter()
        sol = solve_sovereign_equilibrated(F, x0)
        dt = (time.perf_counter() - t0) * 1000.0
        nr = float(np.linalg.norm(F(sol)))
        ne = float(np.exp(sol[6]))
        st_s = f"OK ({sr['ms']:.1f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({nr:.1e}, p_e={ne:.1e}atm, {dt:.1f}ms)" if nr < 1e-7 else f"ECHEC ({nr:.1e})"
        print(f"  Rentree T={T:6.0f} K | SciPy: {st_s:<18s} | NZF PRO v24.8: {st_n}")

    print("-" * 112)
    print("[2] TUYERE DE LAVAL TRANSSONIQUE & ONDE DE CHOC (N = 40 SECTIONS, DEPART UNIFORME M0=0.50)")
    for pb, sr in zip(p_backs, sci["nozzle"]):
        F, x0 = build_laval_nozzle_shock(40, pb)
        t0 = time.perf_counter()
        sol = solve_sovereign_equilibrated(F, x0)
        dt = (time.perf_counter() - t0) * 1000.0
        nr = float(np.linalg.norm(F(sol)))
        m_max = float(np.max(sol))
        st_s = f"OK ({sr['ms']:.1f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({nr:.1e}, M_max={m_max:.2f}, {dt:.1f}ms)" if nr < 1e-7 else f"ECHEC ({nr:.1e})"
        print(f"  Tuyere P_back={pb:4.2f} | SciPy: {st_s:<18s} | NZF PRO v24.8: {st_n}")
    print("=" * 112)
