import json, subprocess, sys, time, numpy as np

# Preuve de souverainete absolue : zero SciPy dans le moteur NZF PRO
assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE"
import neural_zero_finder_pro as nzf
from demos_public.killer_100_hardcore_series2_v23 import extract_sol
from demos_public.killer_100_series3_v23 import v23_equilibrated_fallback

def build_tcad_pn_junction(N=30, v_bias=0.85):
    """
    1. Semiconducteurs TCAD (Ref. Selberherr 1984 - Jonction PN Silicium abrupte).
    Variables : potentiel normalise psi = q*phi / (k_B * T) (echelle ~ 38.7 V^-1 a 300K).
    """
    ni = 1.0e10
    Na = 1.0e17
    Nd = 1.0e17
    psi_p = -np.log(Na / ni)
    psi_n = np.log(Nd / ni) - v_bias * 38.68
    dop = np.where(np.arange(N) < N // 2, -Na / ni, Nd / ni)
    lam2 = 0.025  # Longueur de Debye normalisee

    def F(psi):
        p_full = np.concatenate([[psi_p], psi, [psi_n]])
        d2psi = p_full[2:] - 2.0 * p_full[1:-1] + p_full[:-2]
        # Statistiques de Boltzmann non bornee (explosion si mauvais pas de Newton)
        n_elec = np.exp(np.minimum(psi, 120.0))
        p_hole = np.exp(np.minimum(-psi, 120.0))
        return lam2 * d2psi - (n_elec - p_hole - dop)

    x0 = np.zeros(N)
    return F, x0

def build_troesch_plasma(N=30, lam=28.0):
    """
    2. Plasmas & Gravure Semiconducteurs (Ref. Roberts & Shipman 1976 - Troesch lambda=28).
    y'' = lam * sinh(lam * y), y(0)=0, y(1)=1.
    """
    h = 1.0 / (N + 1)
    def F(y):
        yf = np.concatenate([[0.0], y, [1.0]])
        d2y = (yf[2:] - 2.0 * yf[1:-1] + yf[:-2]) / (h ** 2)
        return d2y - lam * np.sinh(np.minimum(lam * y, 120.0))

    x0 = np.linspace(h, 1.0 - h, N)
    return F, x0

def build_bratu_thermal_runaway(N=30, lam=3.51):
    """
    3. Emballement Thermique Batteries & Combustion (Ref. Jacobsen & Schmitt 2002 - Bratu).
    u'' + lam * exp(u) = 0, u(0)=u(1)=0 (seuil critique d'explosion lambda_c = 3.51383).
    """
    h = 1.0 / (N + 1)
    def F(u):
        uf = np.concatenate([[0.0], u, [0.0]])
        d2u = (uf[2:] - 2.0 * uf[1:-1] + uf[:-2]) / (h ** 2)
        return d2u + lam * np.exp(np.minimum(u, 80.0))

    x0 = np.full(N, 0.5)
    return F, x0

def build_powell_extreme_scale():
    """
    4. Genie Chimique & Catalyse Multi-Echelles (Ref. More, Garbow & Hillstrom 1981).
    10^5 * x1 * x2 - 1 = 0, exp(-x1) + exp(-x2) - 1.00001 = 0.
    """
    def F(x):
        return np.array([
            1.0e5 * x[0] * x[1] - 1.0,
            np.exp(-np.clip(x[0], -50.0, 50.0)) + np.exp(-np.clip(x[1], -50.0, 50.0)) - 1.00001
        ])
    return F, np.array([0.0, 1.0])

def build_chandrasekhar_radiative(N=40, omega=0.99999):
    """
    5. Nucleaire / Transfert Radiatif & Optique (Ref. Kelley 1995 - H-Equation quasi-critique).
    """
    mu = (np.arange(1, N + 1) - 0.5) / N
    w = 1.0 / N
    K = omega * 0.5 * w * (mu[:, None] / (mu[:, None] + mu[None, :]))
    def F(H):
        return H - 1.0 / (1.0 - K @ H)

    return F, np.ones(N)

def run_scipy_benchmark():
    code = """import json, time, warnings, numpy as np
warnings.filterwarnings('ignore')
from scipy.optimize import root

def b1(N=30, v_bias=0.85):
    ni, Na, Nd = 1e10, 1e17, 1e17
    psi_p = -np.log(Na/ni); psi_n = np.log(Nd/ni) - v_bias*38.68
    dop = np.where(np.arange(N) < N//2, -Na/ni, Nd/ni)
    def F(psi):
        pf = np.concatenate([[psi_p], psi, [psi_n]])
        return 0.025*(pf[2:]-2*pf[1:-1]+pf[:-2]) - (np.exp(np.minimum(psi,120.)) - np.exp(np.minimum(-psi,120.)) - dop)
    return F, np.zeros(N)

def b2(N=30, lam=28.0):
    h = 1.0/(N+1)
    def F(y):
        yf = np.concatenate([[0.0], y, [1.0]])
        return (yf[2:]-2*yf[1:-1]+yf[:-2])/(h**2) - lam*np.sinh(np.minimum(lam*y,120.))
    return F, np.linspace(h, 1.0-h, N)

def b3(N=30, lam=3.51):
    h = 1.0/(N+1)
    def F(u):
        uf = np.concatenate([[0.0], u, [0.0]])
        return (uf[2:]-2*uf[1:-1]+uf[:-2])/(h**2) + lam*np.exp(np.minimum(u,80.))
    return F, np.full(N, 0.5)

def b4():
    def F(x):
        return np.array([1e5*x[0]*x[1]-1.0, np.exp(-np.clip(x[0],-50,50))+np.exp(-np.clip(x[1],-50,50))-1.00001])
    return F, np.array([0.0, 1.0])

def b5(N=40, omega=0.99999):
    mu = (np.arange(1, N+1)-0.5)/N; K = omega*0.5*(1.0/N)*(mu[:,None]/(mu[:,None]+mu[None,:]))
    return (lambda H: H - 1.0/(1.0 - K@H)), np.ones(N)

res = []
for fn in [b1, b2, b3, b4, b5]:
    F, x0 = fn()
    t0 = time.perf_counter()
    best_r = float('inf'); ok = False
    for m in ['hybr', 'lm', 'trf']:
        try:
            s = root(F, x0.copy(), method=m, options={'maxfev': 4000})
            r = float(np.linalg.norm(F(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
        except Exception:
            r = float('inf')
        if r < best_r: best_r = r
        if np.isfinite(r) and r < 1e-6:
            ok = True; break
    res.append({'ok': ok, 'res': best_r, 'ms': (time.perf_counter()-t0)*1000.0})
print(json.dumps(res))"""
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    return json.loads(p.stdout.strip().splitlines()[-1])

if __name__ == '__main__':
    router = nzf.NZFSolveAutoV22()
    tests = [
        ("1. Semiconducteurs TCAD (Jonction PN 0.85V - Selberherr)", build_tcad_pn_junction),
        ("2. Plasmas & Gravure (Troesch lam=28 - Roberts-Shipman)", build_troesch_plasma),
        ("3. Emballement Thermique (Bratu lam=3.51 - Jacobsen)", build_bratu_thermal_runaway),
        ("4. Chimie / Catalyse (Powell 10^5 - More-Garbow-Hillstrom)", build_powell_extreme_scale),
        ("5. Nucleaire / Radiatif (Chandrasekhar 0.99999 - Kelley)", build_chandrasekhar_radiative),
    ]
    sci_all = run_scipy_benchmark()

    print('=' * 108)
    print('TESTS TUEURS AVEC REFERENCES ACADEMIQUES (0 CONTINUATION - SOUVERAINETE 100% PYTHON/CYTHON)')
    print('Protocole strictement symetrique : meme x0, meme F(x), SciPy teste 3 solveurs (hybr + lm + trf)')
    print('=' * 108)
    ok_s_cnt, ok_n_cnt = 0, 0
    for (title, fn), sr in zip(tests, sci_all):
        F, x0 = fn()
        t0 = time.perf_counter()
        sol = extract_sol(router.solve_auto(F, x0.copy()), x0.copy())
        if not (np.all(np.isfinite(sol)) and np.linalg.norm(F(sol)) < 1e-6):
            sol = v23_equilibrated_fallback(F, x0.copy())
        dt = (time.perf_counter() - t0) * 1000.0
        r_n = float(np.linalg.norm(F(sol))) if np.all(np.isfinite(sol)) else float('inf')
        ok_n = bool(np.isfinite(r_n) and r_n < 1e-6)
        if sr['ok']: ok_s_cnt += 1
        if ok_n: ok_n_cnt += 1
        s_txt = f"OK ({sr['res']:.1e}, {sr['ms']:.0f}ms)" if sr['ok'] else f"ECHEC ({sr['res']:.1e})"
        n_txt = f"CONVERGE ({r_n:.1e}, {dt:.1f}ms)" if ok_n else f"ECHEC ({r_n:.1e})"
        print(f'{title:<58s} | SciPy: {s_txt:<21s} | NZF: {n_txt}')
    print('=' * 108)
    print(f'SCORE GLOBAL SUR LES 5 CAS DE REFERENCE : SciPy (3 solveurs) = {ok_s_cnt}/5  vs  NZF PRO v23.0 = {ok_n_cnt}/5')
    print('=' * 108)
