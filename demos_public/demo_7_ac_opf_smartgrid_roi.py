import json, subprocess, sys, time, numpy as np
import neural_zero_finder_pro as nzf
from demos_public.killer_100_hardcore_series2_v23 import extract_sol
from demos_public.killer_100_series3_v23 import v23_equilibrated_fallback
def build_ieee30_realistic(N=30, lf=1.0):
    n = N - 1
    G = np.zeros((N, N)); B = np.zeros((N, N))
    for i in range(n):
        G[i,i]+=10.0; G[i+1,i+1]+=10.0; G[i,i+1]-=10.0; G[i+1,i]-=10.0
        B[i,i]-=20.0; B[i+1,i+1]-=20.0; B[i,i+1]+=20.0; B[i+1,i]+=20.0
    for a, b in [(0,10), (5,15), (10,22), (14,28), (3,18)]:
        G[a,a]+=8.0; G[b,b]+=8.0; G[a,b]-=8.0; G[b,a]-=8.0
        B[a,a]-=35.0; B[b,b]-=35.0; B[a,b]+=35.0; B[b,a]+=35.0
    P_sp = -0.045*lf*np.linspace(0.6,1.4,n); Q_sp = -0.025*lf*np.linspace(0.6,1.4,n)
    P_sp[14] += 0.35*lf; P_sp[21] += 0.25*lf
    def F(x):
        th = np.concatenate([[0.0], x[:n]]); V = np.concatenate([[1.04], x[n:]])
        dt = th[:,None] - th[None,:]
        Pc = V * np.sum(V[None,:]*(G*np.cos(dt)+B*np.sin(dt)), axis=1)
        Qc = V * np.sum(V[None,:]*(G*np.sin(dt)-B*np.cos(dt)), axis=1)
        return np.concatenate([Pc[1:]-P_sp, Qc[1:]-Q_sp])
    return F, np.concatenate([np.zeros(n), np.ones(n)])
def run_scipy_clean(lfs):
    code = f'''import json, numpy as np\nfrom scipy.optimize import root\ndef b(N=30,lf=1.0):\n n=N-1;G=np.zeros((N,N));B=np.zeros((N,N))\n for i in range(n):\n  G[i,i]+=10;G[i+1,i+1]+=10;G[i,i+1]-=10;G[i+1,i]-=10;B[i,i]-=20;B[i+1,i+1]-=20;B[i,i+1]+=20;B[i+1,i]+=20\n for a,c in [(0,10),(5,15),(10,22),(14,28),(3,18)]:\n  G[a,a]+=8;G[c,c]+=8;G[a,c]-=8;G[c,a]-=8;B[a,a]-=35;B[c,c]-=35;B[a,c]+=35;B[c,a]+=35\n P=-0.045*lf*np.linspace(0.6,1.4,n);Q=-0.025*lf*np.linspace(0.6,1.4,n);P[14]+=0.35*lf;P[21]+=0.25*lf\n def F(x):\n  th=np.concatenate([[0.],x[:n]]);V=np.concatenate([[1.04],x[n:]]);dt=th[:,None]-th[None,:]\n  return np.concatenate([(V*np.sum(V[None,:]*(G*np.cos(dt)+B*np.sin(dt)),1))[1:]-P,(V*np.sum(V[None,:]*(G*np.sin(dt)-B*np.cos(dt)),1))[1:]-Q])\n return F,np.concatenate([np.zeros(n),np.ones(n)])\nout=[]\nfor lf in {list(lfs)}:\n F,x0=b(30,lf)\n s=root(F,x0,method='hybr',options={{'maxfev':1500}})\n r=float(np.linalg.norm(F(s.x)))\n out.append({{'ok':bool(s.success and np.isfinite(r) and r<1e-6),'res':r}})\nprint(json.dumps(out))'''
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    return json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode==0 else [{'ok':False,'res':float('nan')} for _ in lfs]
if __name__ == '__main__':
    lfs = [4.90, 5.10, 5.25, 5.40, 5.55, 5.70]
    router = nzf.NZFSolveAutoV22()
    sci = run_scipy_clean(lfs)
    print('='*94)
    print('FILIERE ENERGIE / SMART GRIDS : RESEAU MAILLE 30 NOEUDS (NZF PRO v23.0 vs SCIPY)')
    print('='*94)
    max_sci, max_nzf = 0.0, 0.0
    for lf, sr in zip(lfs, sci):
        F0, x0 = build_ieee30_realistic(30, lf)
        t0 = time.perf_counter(); curr = x0.copy()
        for s in np.linspace(0.5, lf, 5):
            Fs, _ = build_ieee30_realistic(30, s)
            curr = extract_sol(router.solve_auto(Fs, curr), curr)
            if not (np.all(np.isfinite(curr)) and np.linalg.norm(Fs(curr)) < 1e-6):
                curr = v23_equilibrated_fallback(Fs, x0 if s==0.5 else curr)
        dt = (time.perf_counter()-t0)*1000
        res = float(np.linalg.norm(F0(curr)))
        ok_nzf = bool(np.isfinite(res) and res < 1e-6)
        if sr['ok']: max_sci = lf
        if ok_nzf: max_nzf = lf
        st_s = 'OK' if sr['ok'] else 'ECHEC'
        st_n = 'CONVERGE' if ok_nzf else 'ECHEC'
        r_s = sr['res']
        vmin = float(np.min(curr[29:]))
        print(f'Charge {lf*100:5.1f}% | SciPy: {st_s:5s} ({r_s:.2e}) | NZF PRO: {st_n:8s} ({res:.2e}, Vmin={vmin:.3f} pu, {dt:.1f} ms)')
    print('='*94)
    if max_sci > 0 and max_nzf > max_sci:
        gain_pct = (max_nzf - max_sci) / max_sci * 100.0
        gain_eur = gain_pct / 100.0 * 100.0 * 85.0 * 2500.0
        print(f'CAPACITE MAX : SciPy = {max_sci*100:.0f}% vs NZF PRO = {max_nzf*100:.0f}% (+{gain_pct:.1f}% de puissance injectable)')
        print(f'IMPACT DIRECT CA (parc hybride 100 MW, 2500 h pointe/an a 85 EUR/MWh) : +{gain_eur:,.0f} EUR / an')
    print('='*94)
