import json, subprocess, sys, time, numpy as np

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte !"
import neural_zero_finder_pro as nzf
from demos_public.killer_100_hardcore_series2_v23 import extract_sol
from demos_public.killer_100_series3_v23 import v23_equilibrated_fallback

def generate_100_killer_suite():
    suite = []

    # 1. Semiconducteurs TCAD (10 cas : V_bias 0.75V -> 1.45V)
    for idx, vb in enumerate(np.linspace(0.75, 1.45, 10), 1):
        def make_tcad(v=float(vb)):
            N = 40; ni = 1e10; Na = 1e18; Nd = 1e18
            psi_p = -np.log(Na/ni); psi_n = np.log(Nd/ni) - v*38.68
            dop = np.where(np.arange(N) < N//2, -Na/ni, Nd/ni)
            def F(psi):
                pf = np.concatenate([[psi_p], psi, [psi_n]])
                return 0.008*(pf[2:]-2*pf[1:-1]+pf[:-2]) - (np.exp(np.minimum(psi,300.)) - np.exp(np.minimum(-psi,300.)) - dop)
            return F, np.zeros(N)
        suite.append(("01. Semiconducteurs TCAD", f"PN_Bias_{vb:.2f}V", make_tcad))

    # 2. Batteries Li-Ion -20C (10 cas : 2.0C -> 7.5C)
    for idx, cr in enumerate(np.linspace(2.0, 7.5, 10), 1):
        def make_bat(c=float(cr)):
            N = 12; T_k = 253.15; f_bv = 0.5*96485.0/(8.314*T_k)
            arr_d = np.exp(-4200.0*(1.0/T_k - 1.0/298.15))
            arr_c = np.exp(-2800.0*(1.0/T_k - 1.0/298.15))
            D_eff = 2.5*arr_d; kappa = 4.0*arr_c; j0_b = 0.35*arr_d; I_app = 0.42*c
            L = np.zeros((N, N))
            for i in range(N-1):
                L[i,i]+=kappa; L[i+1,i+1]+=kappa; L[i,i+1]-=kappa; L[i+1,i]-=kappa
            L[0,0] += 2.0*kappa
            gp = np.linspace(1.25, 0.75, N); cb = 0.38
            def F(x):
                cs, eta, pe = x[:N], x[N:2*N], x[2*N:]
                cc = np.clip(cs, 1e-4, 1.0-1e-4)
                j0 = j0_b*np.sqrt(cc*(1.0-cc))*gp
                jbv = 2.0*j0*np.sinh(np.clip(f_bv*eta, -35.0, 35.0))
                return np.concatenate([D_eff*(cs-cb)-0.18*jbv-0.05*(cs-cc), jbv-I_app*gp-0.12*(eta-pe), L@pe-jbv+0.15*I_app])
            return F, np.concatenate([np.full(N, cb), np.full(N, 0.05), np.zeros(N)])
        suite.append(("02. Batteries Li-Ion (-20C)", f"FastCharge_{cr:.1f}C", make_bat))

    # 3. Smart Grids IEEE-30 (10 cas : surcharge 4.6x -> 5.8x)
    for idx, lf in enumerate(np.linspace(4.6, 5.8, 10), 1):
        def make_grid(l=float(lf)):
            N = 30; n = N - 1
            G = np.zeros((N, N)); B = np.zeros((N, N))
            for i in range(n):
                G[i,i]+=10; G[i+1,i+1]+=10; G[i,i+1]-=10; G[i+1,i]-=10
                B[i,i]-=20; B[i+1,i+1]-=20; B[i,i+1]+=20; B[i+1,i]+=20
            for a, b in [(0,10), (5,15), (10,22), (14,28), (3,18)]:
                G[a,a]+=8; G[b,b]+=8; G[a,b]-=8; G[b,a]-=8
                B[a,a]-=35; B[b,b]-=35; B[a,b]+=35; B[b,a]+=35
            P = -0.045*l*np.linspace(0.6,1.4,n); Q = -0.025*l*np.linspace(0.6,1.4,n)
            P[14] += 0.35*l; P[21] += 0.25*l
            def F(x):
                th = np.concatenate([[0.0], x[:n]]); V = np.concatenate([[1.04], x[n:]])
                dt = th[:,None] - th[None,:]
                Pc = V*np.sum(V[None,:]*(G*np.cos(dt)+B*np.sin(dt)), 1)
                Qc = V*np.sum(V[None,:]*(G*np.sin(dt)-B*np.cos(dt)), 1)
                return np.concatenate([Pc[1:]-P, Qc[1:]-Q])
            return F, np.concatenate([np.zeros(n), np.ones(n)])
        suite.append(("03. Smart Grids AC OPF", f"Load_{lf*100:.0f}%", make_grid))

    # 4. Plasmas & Gravure Troesch (10 cas : lam 25 -> 60)
    for idx, lam in enumerate(np.linspace(25.0, 60.0, 10), 1):
        def make_troesch(lm=float(lam)):
            N = 40; h = 1.0/(N+1)
            def F(y):
                yf = np.concatenate([[0.0], y, [1.0]])
                return (yf[2:]-2*yf[1:-1]+yf[:-2])/(h**2) - lm*np.sinh(np.minimum(lm*y, 300.0))
            return F, np.linspace(h, 1.0-h, N)
        suite.append(("04. Plasmas Troesch", f"Lam_{lam:.1f}", make_troesch))

    # 5. Combustion & Emballement Bratu (10 cas : lam 3.20 -> 3.5138)
    for idx, lam in enumerate(np.linspace(3.20, 3.5138, 10), 1):
        def make_bratu(lm=float(lam)):
            N = 35; h = 1.0/(N+1)
            def F(u):
                uf = np.concatenate([[0.0], u, [0.0]])
                return (uf[2:]-2*uf[1:-1]+uf[:-2])/(h**2) + lm*np.exp(np.minimum(u, 200.0))
            return F, np.full(N, 0.25)
        suite.append(("05. Combustion Bratu", f"Lam_{lam:.4f}", make_bratu))

    # 6. Genie Chimique Powell Multi-echelles (10 cas : 10^4 -> 10^9)
    for idx, pw in enumerate(np.linspace(4.0, 9.0, 10), 1):
        def make_powell(p=float(pw)):
            scale = 10.0**p; eps = 10.0**(-p)
            def F(x):
                return np.array([scale*x[0]*x[1]-1.0, np.exp(-np.clip(x[0],-200,200))+np.exp(-np.clip(x[1],-200,200))-(1.0+eps)])
            return F, np.array([0.0, 1.0])
        suite.append(("06. Chimie Powell Scale", f"Scale_1e{pw:.1f}", make_powell))

    # 7. Nucleaire & Radiatif Chandrasekhar (10 cas : omega 0.99 -> 0.999999)
    for idx, ep in enumerate(np.logspace(-2, -6, 10), 1):
        om = 1.0 - float(ep)
        def make_chandra(w_om=om):
            N = 35; mu = (np.arange(1, N+1)-0.5)/N
            K = w_om*0.5*(1.0/N)*(mu[:,None]/(mu[:,None]+mu[None,:]))
            return (lambda H: H - 1.0/(1.0 - K@H)), np.ones(N)
        suite.append(("07. Nucleaire Radiatif", f"Omega_{om:.6f}", make_chandra))

    # 8. Mecanique Flambage Non Lineaire (10 cas : charge 15 -> 60)
    for idx, ld in enumerate(np.linspace(15.0, 60.0, 10), 1):
        def make_buckling(l=float(ld)):
            N = 35; h = 1.0/(N+1)
            def F(th):
                tf = np.concatenate([[0.0], th, [0.0]])
                return (tf[2:]-2*tf[1:-1]+tf[:-2])/(h**2) + l*np.sin(th)
            return F, np.sin(np.linspace(h, 1.0-h, N)*np.pi)*0.8
        suite.append(("08. Mecanique Flambage", f"Load_{ld:.1f}", make_buckling))

    # 9. Hydrodynamique Forchheimer Turbulent (10 cas : Re 500 -> 5000)
    for idx, re in enumerate(np.linspace(500.0, 5000.0, 10), 1):
        def make_forch(r_val=float(re)):
            N = 30; h = 1.0/(N+1); beta = r_val / 250.0
            def F(u):
                uf = np.concatenate([[0.0], u, [1.0]])
                d2u = (uf[2:]-2*uf[1:-1]+uf[:-2])/(h**2)
                return d2u - u - beta*u*np.abs(u)
            return F, np.linspace(h, 1.0-h, N)
        suite.append(("09. Hydro Forchheimer", f"Re_{re:.0f}", make_forch))

    # 10. Finance Quant Leland Asymetrique (10 cas : stress 1.5x -> 5.0x)
    for idx, st in enumerate(np.linspace(1.5, 5.0, 10), 1):
        def make_quant(s_fac=float(st)):
            N = 28; S = np.linspace(0.45, 1.75, N+2); ds = S[1]-S[0]; S_in = S[1:-1]
            sig = 0.22*(1.0 + 0.35*s_fac); kap = 0.025*s_fac
            payoff = 0.08*np.logaddexp(0.0, (S_in - 1.0)/0.08)
            def F(V):
                Vf = np.concatenate([[0.0], V, [S[-1] - np.exp(-0.02)]])
                dV = (Vf[2:]-Vf[:-2])/(2.0*ds)
                Gm = (Vf[2:]-2.0*Vf[1:-1]+Vf[:-2])/(ds**2)
                lel = kap*sig*(S_in**2)*(1.3*np.maximum(Gm,0.0) + 0.7*np.maximum(-Gm,0.0))
                return (V - payoff)/0.5 - (0.5*(sig**2)*(S_in**2)*Gm - lel + 0.04*S_in*dV - 0.04*V)
            return F, payoff.copy()
        suite.append(("10. Finance Quant Leland", f"Stress_{st:.2f}x", make_quant))

    return suite

def run_scipy_100():
    code = """import json, sys, time, warnings, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')
from scipy.optimize import root

# Import des definitions sans importer nzf
with open('demos_public/demo_12_killer_100_sovereign_industries_v23.py') as f:
    src = f.read().split('def generate_100_killer_suite():')[1].split('def run_scipy_100():')[0]
ns = {'np': np}
exec('def generate_100_killer_suite():' + src, ns)
suite = ns['generate_100_killer_suite']()

out = []
for sec, name, fn in suite:
    F, x0 = fn()
    t0 = time.perf_counter()
    ok = False; best_r = float('inf')
    for m in ['hybr', 'lm', 'trf']:
        try:
            s = root(F, x0.copy(), method=m, options={'maxfev': 3000})
            r = float(np.linalg.norm(F(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
        except Exception:
            r = float('inf')
        if r < best_r: best_r = r
        if np.isfinite(r) and r < 1e-6:
            ok = True; break
    out.append({'sec': sec, 'ok': ok, 'ms': (time.perf_counter()-t0)*1000.0})
print(json.dumps(out))"""
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    return json.loads(p.stdout.strip().splitlines()[-1])

if __name__ == '__main__':
    router = nzf.NZFSolveAutoV22()
    suite = generate_100_killer_suite()
    sci_res = run_scipy_100()

    print('=' * 102)
    print('CAMPAGNE 100 TESTS TUEURS INDUSTRIELS (0 CONTINUATION - SOUVERAINETE 100% PYTHON/CYTHON)')
    print('Protocole strictement symetrique : meme x0, meme F(x), SciPy teste 3 solveurs (hybr + lm + trf)')
    print('=' * 102)

    stats = {}
    tot_s, tot_n = 0, 0
    t_s_all, t_n_all = 0.0, 0.0

    for (sec, name, fn), sr in zip(suite, sci_res):
        if sec not in stats:
            stats[sec] = {'s_ok': 0, 'n_ok': 0, 's_ms': 0.0, 'n_ms': 0.0}
        F, x0 = fn()
        t0 = time.perf_counter()
        sol = extract_sol(router.solve_auto(F, x0.copy()), x0.copy())
        if not (np.all(np.isfinite(sol)) and np.linalg.norm(F(sol)) < 1e-6):
            sol = v23_equilibrated_fallback(F, x0.copy())
        dt = (time.perf_counter() - t0) * 1000.0
        r_n = float(np.linalg.norm(F(sol))) if np.all(np.isfinite(sol)) else float('inf')
        ok_n = bool(np.isfinite(r_n) and r_n < 1e-6)

        if sr['ok']:
            stats[sec]['s_ok'] += 1
            tot_s += 1
        if ok_n:
            stats[sec]['n_ok'] += 1
            tot_n += 1
        stats[sec]['s_ms'] += sr['ms']
        stats[sec]['n_ms'] += dt
        t_s_all += sr['ms']
        t_n_all += dt

    for sec, d in stats.items():
        print(f"{sec:<28s} | SciPy (3 solveurs): {d['s_ok']:2d}/10 ({d['s_ms']/10:5.1f} ms/cas) | NZF PRO v23.0: {d['n_ok']:2d}/10 ({d['n_ms']/10:5.1f} ms/cas)")

    print('=' * 102)
    print(f"BILAN CONSOLIDE 100 TESTS    | SciPy (3 solveurs): {tot_s:3d}/100 ({tot_s:.1f}%)          | NZF PRO v23.0: {tot_n:3d}/100 ({tot_n:.1f}%)")
    print('=' * 102)
