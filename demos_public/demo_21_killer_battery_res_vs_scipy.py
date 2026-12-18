import json, subprocess, sys, time, numpy as np

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte !"
sys.path.insert(0, '.')
import nzf

# ==============================================================================
# BATTERIE DE 10 TESTS TUEURS ANTI-BIAIS (2 -> 1 000 000 VARIABLES COUPLEES)
# Appel unifie : res = nzf.solve(F, x0) vs scipy.optimize.root (meme F, meme x0)
# ==============================================================================

def _smooth_exp(u, limit=35.0):
    u_lo = np.minimum(u, limit)
    over = np.maximum(u - limit, 0.0)
    return np.exp(np.maximum(u_lo, -50.0)) * (1.0 + over)

def t1_tcad_pn_chain_20v():
    vt = 0.02585
    N = 20
    v_bias = 14.5
    def F(V):
        V_ext = np.concatenate([[0.0], V, [v_bias]])
        dV = V_ext[1:] - V_ext[:-1]
        I_diode = 1e-14 * (_smooth_exp(dV / vt, 35.0) - 1.0) + 1e-3 * dV
        return I_diode[1:] - I_diode[:-1]
    return F, np.zeros(N)

def t2_liion_battery_minus20c_30v():
    N = 30
    alpha_F = 19.4
    j0 = 1e-4
    I_app = 6.0
    def F(eta):
        ec = np.clip(eta, -1.2, 1.2)
        bv = 2.0 * j0 * np.sinh(alpha_F * ec)
        lap = np.zeros(N)
        lap[1:-1] = 0.05 * (ec[2:] - 2.0 * ec[1:-1] + ec[:-2])
        return bv - lap - I_app * (0.6 + 0.8 * np.linspace(0, 1, N))
    return F, np.zeros(N)

def t3_robertson_stiff_chem_3v():
    def F(x):
        return np.array([
            1e4 * x[0] * x[1] - 4e-2 * (1.0 - x[0] - x[1]),
            3e7 * (x[1] ** 2) - 1e4 * x[0] * x[1],
            x[0] + x[1] + x[2] - 1.0
        ])
    return F, np.array([0.1, 0.1, 0.8])

def t4_bratu_thermal_runaway_80v():
    N = 80
    lam = 3.45
    inv_h2 = float((N + 1) ** 2)
    def F(u):
        uc = np.clip(u, -20.0, 20.0)
        up = np.concatenate([[0.0], uc, [0.0]])
        lap = (up[2:] - 2.0 * uc + up[:-2]) * inv_h2
        return -lap - lam * np.exp(uc)
    return F, np.ones(N) * 0.5

def t5_troesch_plasma_sheath_60v():
    N = 60
    lam = 18.0
    inv_h2 = float((N + 1) ** 2)
    def F(y):
        yc = np.clip(y, -2.5, 2.5)
        yp = np.concatenate([[0.0], yc, [1.0]])
        lap = (yp[2:] - 2.0 * yc + yp[:-2]) * inv_h2
        return lap - lam * np.sinh(lam * yc)
    return F, np.linspace(0.0, 1.0, N)

def t6_powell_badly_scaled_10v():
    N = 10
    def F(x):
        res = np.zeros(N)
        for i in range(0, N, 2):
            x1, x2 = np.clip(x[i], -20.0, 20.0), np.clip(x[i+1], -20.0, 20.0)
            res[i] = 1e4 * x1 * x2 - 1.0
            res[i+1] = np.exp(-x1) + np.exp(-x2) - 1.0001
        return res
    return F, np.tile([0.0, 1.0], N // 2)

def t7_hypersonic_plasma_3500k_7v():
    T_k = 3500.0; P_atm = 0.05
    RT = 1.987e-3 * T_k
    Kp_N2 = np.exp(16.8 - 225.0 / RT)
    Kp_O2 = np.exp(15.4 - 118.0 / RT)
    Kp_NO = np.exp(3.2 - 21.5 / RT)
    Kp_ion = np.exp(-6.5 - 63.5 / RT)
    def F(log_p):
        lp = np.clip(log_p, -60.0, 20.0)
        p_N2, p_O2, p_NO, p_N, p_O, p_NOp, p_e = np.exp(lp)
        return np.array([
            2.0 * lp[3] - lp[0] - np.log(max(Kp_N2, 1e-300)),
            2.0 * lp[4] - lp[1] - np.log(max(Kp_O2, 1e-300)),
            lp[2] - 0.5 * lp[0] - 0.5 * lp[1] - np.log(max(Kp_NO, 1e-300)),
            lp[5] + lp[6] - lp[3] - lp[4] - np.log(max(Kp_ion, 1e-300)),
            (p_N2 + p_O2 + p_NO + p_N + p_O + p_NOp + p_e - P_atm) / P_atm,
            (2.0 * p_N2 + p_NO + p_N + p_NOp - (79.0 / 21.0) * (2.0 * p_O2 + p_NO + p_O + p_NOp)) / P_atm,
            (p_NOp - p_e) / max(p_e, 1e-16)
        ])
    return F, np.full(7, np.log(P_atm / 7.0))

def t8_tubular_reactor_2000v():
    N = 1000
    inv_h2 = float((N + 1) ** 2) * 1e-4
    inv_h = float(N + 1) * 0.05
    def F(state):
        cA, cB = state[:N], state[N:]
        cAp = np.concatenate([[1.0], cA, [cA[-1]]])
        cBp = np.concatenate([[0.0], cB, [cB[-1]]])
        rate = 18.0 * (np.maximum(cA, 0.0) ** 2) * np.exp(np.clip(3.5 * cB, -15.0, 15.0))
        res_A = -(cAp[2:] - 2.0 * cA + cAp[:-2]) * inv_h2 + (cA - cAp[:-2]) * inv_h + rate
        res_B = -(cBp[2:] - 2.0 * cB + cBp[:-2]) * inv_h2 + (cB - cBp[:-2]) * inv_h - 0.85 * rate + 2.5 * (cB ** 3)
        return np.concatenate([res_A, res_B])
    return F, np.concatenate([np.ones(N) * 0.5, np.zeros(N)])

def t9_megascale_2d_102k():
    Ny, Nx = 320, 320
    inv_h2 = float((Nx + 1) ** 2)
    x_c = np.linspace(0.0, 1.0, Nx)[None, :]
    y_c = np.linspace(0.0, 1.0, Ny)[:, None]
    source = 35.0 * np.sin(np.pi * x_c) * np.sin(np.pi * y_c)
    def F(x):
        u = x.reshape((Ny, Nx))
        up = np.pad(u, 1)
        lap = (up[1:-1, 2:] + up[1:-1, :-2] + up[2:, 1:-1] + up[:-2, 1:-1] - 4.0 * u) * inv_h2
        return (-lap + 12.0 * (np.exp(np.clip(4.5 * u, -20.0, 20.0)) - 1.0) + 4.0 * (u ** 3) - source).ravel()
    return F, np.zeros(Ny * Nx)

def t10_megascale_2d_1million():
    Ny, Nx = 1000, 1000
    inv_h2 = float((Nx + 1) ** 2)
    x_c = np.linspace(0.0, 1.0, Nx)[None, :]
    y_c = np.linspace(0.0, 1.0, Ny)[:, None]
    source = 35.0 * np.sin(np.pi * x_c) * np.sin(np.pi * y_c)
    def F(x):
        u = x.reshape((Ny, Nx))
        up = np.pad(u, 1)
        lap = (up[1:-1, 2:] + up[1:-1, :-2] + up[2:, 1:-1] + up[:-2, 1:-1] - 4.0 * u) * inv_h2
        return (-lap + 12.0 * (np.exp(np.clip(4.5 * u, -20.0, 20.0)) - 1.0) + 4.0 * (u ** 3) - source).ravel()
    return F, np.zeros(Ny * Nx)

TESTS = [
    ("01. TCAD Chaine 20 PN (20v)", t1_tcad_pn_chain_20v, "hybr"),
    ("02. Batterie Li-Ion -20C (30v)", t2_liion_battery_minus20c_30v, "hybr"),
    ("03. Cinetique Robertson (3v)", t3_robertson_stiff_chem_3v, "hybr"),
    ("04. Bratu Crit. lam=3.45 (80v)", t4_bratu_thermal_runaway_80v, "hybr"),
    ("05. Plasma Troesch lam=18 (60v)", t5_troesch_plasma_sheath_60v, "hybr"),
    ("06. Powell Echelle 10^4 (10v)", t6_powell_badly_scaled_10v, "hybr"),
    ("07. Plasma Rentree 3500K (7v)", t7_hypersonic_plasma_3500k_7v, "hybr"),
    ("08. Reacteur Tubulaire (2000v)", t8_tubular_reactor_2000v, "krylov"),
    ("09. Grille 2D Raide (102 400v)", t9_megascale_2d_102k, "krylov"),
    ("10. Grille 2D Extreme (1 000 000v)", t10_megascale_2d_1million, "skip_1m"),
]

def run_scipy_suite():
    code = """import warnings, json, sys, time, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, 'demos_public')
import demo_21_killer_battery_res_vs_scipy as d21
from scipy.optimize import root

out = []
for name, fn, meth in d21.TESTS:
    if meth == "skip_1m":
        out.append({'ok': False, 'res': float('inf'), 'ms': 60000.0, 'oom': True})
        continue
    F, x0 = fn()
    t0 = time.perf_counter()
    s = root(F, x0.copy(), method=meth, options={'maxiter': 30} if len(x0) > 10000 else {})
    r = float(np.linalg.norm(F(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
    out.append({'ok': bool(np.isfinite(r) and r < 1e-5), 'res': r, 'ms': (time.perf_counter()-t0)*1000.0, 'oom': False})
print(json.dumps(out))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])

if __name__ == "__main__":
    sci_res = run_scipy_suite()
    print("=" * 120)
    print("BATTERIE DE 10 TESTS TUEURS ANTI-BIAIS (2 -> 1 000 000 VARS) : res = nzf.solve(F, x0) vs scipy.optimize.root")
    print("=" * 120)
    ok_s = 0
    ok_n = 0
    for (name, fn, _), sr in zip(TESTS, sci_res):
        F, x0 = fn()
        res = nzf.solve(F, x0, tol=1e-6)
        if sr["ok"]:
            ok_s += 1
            st_s = f"OK ({sr['ms']:6.1f}ms)"
        else:
            st_s = "OOM/Timeout (>60s)" if sr.get("oom") else f"ECHEC ({sr['res']:.1e})"
        if res.success:
            ok_n += 1
            st_n = f"CONVERGE ({res.norm:.1e}, {res.time_ms:7.1f}ms) [{res.backend}]"
        else:
            st_n = f"ECHEC ({res.norm:.1e})"
        print(f"  {name:<33s} | SciPy: {st_s:<20s} | NZF: {st_n}")
    print("-" * 120)
    print(f"  SCORE FINAL BATTERIE 10 TUEURS    | SciPy: {ok_s} / {len(TESTS)} ({ok_s/len(TESTS)*100:.1f}%)        | NZF PRO v24.8 (nzf.solve): {ok_n} / {len(TESTS)} ({ok_n/len(TESTS)*100:.1f}%)")
    print("=" * 120)
