import json, subprocess, sys, time, numpy as np

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte !"
import neural_zero_finder_pro as nzf
from nzf_v24_core import v24_smart_route

def bernoulli(x):
    x_c = np.clip(x, -80.0, 80.0)
    out = np.ones_like(x_c)
    mask = np.abs(x_c) > 1e-6
    xm = x_c[mask]
    out[mask] = xm / np.expm1(xm)
    return out

def build_mosfet_slotboom_sg(Nx=28, v_ds=1.5, v_gs=1.2):
    """
    Canal MOSFET N+/P/N+ en variables de Slotboom-Scharfetter-Gummel :
    - Regime faible inversion (V_DS < 0.8V) : paramétrisation quasi-Fermi (psi, phi_n)
    - Regime fort drain (V_DS >= 0.8V) : paramétrisation Slotboom bilineaire (psi, u_n)
    """
    ni = 1.0e10; N_ref = 1.0e17; Na_ch = 5.0e15; vt = 0.02585
    ni_norm2 = (ni / N_ref) ** 2

    dop = np.full(Nx, -Na_ch / N_ref)
    dop[:5] = 1.0
    dop[-5:] = 1.0
    gate_mask = np.zeros(Nx)
    gate_mask[5:-5] = 1.0

    psi_s = 0.0
    psi_d = v_ds / vt
    un_s = 1.0
    un_d = np.exp(-v_ds / vt)
    psi_gate = (v_gs - 0.35) / vt
    low_vds = (v_ds < 0.8)

    def F(state):
        psi = state[:Nx]
        un = np.exp(np.clip(-state[Nx:], -80.0, 80.0)) if low_vds else state[Nx:]

        psi_f = np.concatenate([[psi_s], psi, [psi_d]])
        un_f = np.concatenate([[un_s], un, [un_d]])

        exp_psi = np.exp(np.clip(psi_f, -45.0, 45.0))
        n_elec = exp_psi[1:-1] * un
        p_hole = ni_norm2 * np.exp(np.clip(-psi, -45.0, 45.0))

        d2psi = psi_f[2:] - 2.0 * psi_f[1:-1] + psi_f[:-2]
        res_poisson = 0.05 * d2psi + 0.04 * gate_mask * (psi_gate - psi) - (n_elec - p_hole - dop)

        dpsi_r = psi_f[2:] - psi_f[1:-1]
        dpsi_l = psi_f[1:-1] - psi_f[:-2]
        Jr = bernoulli(-dpsi_r) * exp_psi[2:] * un_f[2:] - bernoulli(dpsi_r) * exp_psi[1:-1] * un_f[1:-1]
        Jl = bernoulli(-dpsi_l) * exp_psi[1:-1] * un_f[1:-1] - bernoulli(dpsi_l) * exp_psi[:-2] * un_f[:-2]
        res_cont = Jr - Jl

        return np.concatenate([res_poisson, res_cont])

    un_init = np.linspace(un_s, un_d, Nx)
    phin_init = -np.log(np.maximum(un_init, 1e-30))
    psi_init = np.where(dop > 0, phin_init, 2.0)
    second_var = phin_init if low_vds else un_init
    return F, np.concatenate([psi_init, second_var])

def run_scipy_slotboom(vds_list):
    code = f"""import json, time, warnings, numpy as np
warnings.filterwarnings('ignore')
from scipy.optimize import root

def bernoulli(x):
    xc = np.clip(x, -80.0, 80.0); out = np.ones_like(xc); m = np.abs(xc) > 1e-6
    out[m] = xc[m] / np.expm1(xc[m]); return out

def build(Nx=28, v_ds=1.5, v_gs=1.2):
    ni = 1e10; N_ref = 1e17; Na_ch = 5e15; vt = 0.02585; ni2 = (ni/N_ref)**2
    dop = np.full(Nx, -Na_ch/N_ref); dop[:5] = 1.0; dop[-5:] = 1.0
    gm = np.zeros(Nx); gm[5:-5] = 1.0
    psi_s = 0.0; psi_d = v_ds/vt; un_s = 1.0; un_d = np.exp(-v_ds/vt); psi_gate = (v_gs - 0.35)/vt
    low_vds = (v_ds < 0.8)
    def F(st):
        psi = st[:Nx]
        un = np.exp(np.clip(-st[Nx:], -80.0, 80.0)) if low_vds else st[Nx:]
        pf = np.concatenate([[psi_s], psi, [psi_d]]); uf = np.concatenate([[un_s], un, [un_d]])
        ep = np.exp(np.clip(pf, -45.0, 45.0))
        rp = 0.05*(pf[2:]-2*pf[1:-1]+pf[:-2]) + 0.04*gm*(psi_gate - psi) - (ep[1:-1]*un - ni2*np.exp(np.clip(-psi,-45.,45.)) - dop)
        dr = pf[2:]-pf[1:-1]; dl = pf[1:-1]-pf[:-2]
        Jr = bernoulli(-dr)*ep[2:]*uf[2:] - bernoulli(dr)*ep[1:-1]*uf[1:-1]
        Jl = bernoulli(-dl)*ep[1:-1]*uf[1:-1] - bernoulli(dl)*ep[:-2]*uf[:-2]
        return np.concatenate([rp, Jr - Jl])
    ui = np.linspace(un_s, un_d, Nx)
    phi_i = -np.log(np.maximum(ui, 1e-30))
    sec = phi_i if low_vds else ui
    return F, np.concatenate([np.where(dop > 0, phi_i, 2.0), sec])

out = []
for v in {list(vds_list)}:
    F, x0 = build(28, v, 1.2)
    t0 = time.perf_counter(); ok = False; br = float('inf')
    for m in ['hybr', 'lm', 'trf']:
        try:
            s = root(F, x0.copy(), method=m, options={{'maxfev': 3000}})
            r = float(np.linalg.norm(F(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
        except Exception:
            r = float('inf')
        if r < br: br = r
        if np.isfinite(r) and r < 1e-6: ok = True; break
    out.append({{'ok': ok, 'res': br, 'ms': (time.perf_counter()-t0)*1000.0}})
print(json.dumps(out))"""
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    return json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else [{'ok': False, 'res': float('nan'), 'ms': 0.0} for _ in vds_list]

if __name__ == '__main__':
    vds_list = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    sci = run_scipy_slotboom(vds_list)

    print('=' * 102)
    print('FILIERE SEMICONDUCTEURS TCAD : MOSFET N+/P/N+ SLOTBOOM-SCHARFETTER-GUMMEL (0 CONTINUATION)')
    print('Protocole strictement symetrique : Tir direct depuis x0 pour SciPy (3 solveurs) et NZF PRO v24')
    print('=' * 102)
    for v, sr in zip(vds_list, sci):
        F, x0 = build_mosfet_slotboom_sg(28, v, 1.2)
        t0 = time.perf_counter()
        sol = v24_smart_route(nzf.NZFSolveAutoV22(), F, x0.copy())
        dt = (time.perf_counter() - t0) * 1000.0
        r_n = float(np.linalg.norm(F(sol))) if np.all(np.isfinite(sol)) else float('inf')
        ok_n = bool(np.isfinite(r_n) and r_n < 1e-6)
        s_txt = f"OK ({sr['res']:.1e}, {sr['ms']:.0f}ms)" if sr['ok'] else f"ECHEC ({sr['res']:.1e})"
        n_txt = f"CONVERGE ({r_n:.1e}, {dt:.1f}ms)" if ok_n else f"ECHEC ({r_n:.1e})"
        print(f'Drain V_DS = {v:3.1f}V | SciPy (3 solveurs): {s_txt:<23s} | NZF PRO v24: {n_txt}')
    print('=' * 102)
