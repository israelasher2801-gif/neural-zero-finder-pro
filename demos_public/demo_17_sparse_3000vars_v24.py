import json, subprocess, sys, time, numpy as np

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte !"

# ==============================================================================
# MOTEUR KRYLOV BiCGSTAB PRECONDITIONNE 100% NUMPY SOUVERAIN (0% SCIPY)
# ==============================================================================
def bicgstab_sovereign(matvec, b, precond, x0=None, tol=1e-7, max_iter=250):
    n = len(b)
    x = np.zeros(n, dtype=float) if x0 is None else x0.copy()
    r = b - matvec(x)
    r_hat = r.copy()
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return x
    if float(np.linalg.norm(r)) / bnorm < tol:
        return x

    rho_old = 1.0
    alpha = 1.0
    omega = 1.0
    v = np.zeros(n, dtype=float)
    p = np.zeros(n, dtype=float)

    for _ in range(max_iter):
        rho = float(np.dot(r_hat, r))
        if abs(rho) < 1e-30:
            break
        beta = (rho / rho_old) * (alpha / omega)
        p = r + beta * (p - omega * v)
        p_hat = precond(p)
        v = matvec(p_hat)
        rv = float(np.dot(r_hat, v))
        if abs(rv) < 1e-30:
            break
        alpha = rho / rv
        s = r - alpha * v
        if float(np.linalg.norm(s)) / bnorm < tol:
            x = x + alpha * p_hat
            break
        s_hat = precond(s)
        t = matvec(s_hat)
        tt = float(np.dot(t, t))
        if tt < 1e-30:
            break
        omega = float(np.dot(t, s)) / tt
        x = x + alpha * p_hat + omega * s_hat
        r = s - omega * t
        if float(np.linalg.norm(r)) / bnorm < tol:
            break
        if abs(omega) < 1e-30:
            break
        rho_old = rho
    return x

def newton_krylov_nzf_v24(F, x0, diag_precond_fn, tol=1e-7, max_newton=45):
    x = x0.copy()
    n = len(x)
    fx = F(x)
    for _ in range(max_newton):
        nr = float(np.linalg.norm(fx))
        if nr < tol:
            break
        # Equilibrage diagonal local + produit Jacobienne-vecteur sans matrice dense
        inv_d = diag_precond_fn(x)
        def jv(v):
            nv = float(np.linalg.norm(v))
            if nv < 1e-30:
                return np.zeros(n)
            eps = 1.49e-8 * max(1.0, float(np.linalg.norm(x))) / nv
            return (F(x + eps * v) - fx) / eps

        dx = bicgstab_sovereign(jv, -fx, lambda r: inv_d * r, tol=min(1e-3, 0.05 * nr), max_iter=180)
        md = float(np.max(np.abs(dx)))
        if md > 2.5:
            dx *= (2.5 / md)

        alpha = 1.0
        accepted = False
        while alpha > 1e-5:
            xt = x + alpha * dx
            ft = F(xt)
            if np.all(np.isfinite(ft)) and float(np.linalg.norm(ft)) < nr:
                x = xt
                fx = ft
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    return x

# ==============================================================================
# BENCHMARK 1 : EDP 2D DRIFT-DIFFUSION / BRATU NON LINEAIRE (40x40 = 3 200 VARS)
# ==============================================================================
def build_pde_2d_3200vars(Nx=40, Ny=40, stiffness=4.2):
    N_tot = Nx * Ny
    h2 = 1.0 / ((Nx + 1) ** 2)
    x_c = np.linspace(0.0, 1.0, Nx)[None, :]
    y_c = np.linspace(0.0, 1.0, Ny)[:, None]
    source_term = 1.5 * np.sin(np.pi * x_c) * np.sin(np.pi * y_c)

    def F(state):
        u = state[:N_tot].reshape((Ny, Nx))
        v = state[N_tot:].reshape((Ny, Nx))

        u_pad = np.pad(u, 1, mode='constant', constant_values=0.0)
        v_pad = np.pad(v, 1, mode='constant', constant_values=0.0)

        lap_u = (u_pad[1:-1, 2:] + u_pad[1:-1, :-2] + u_pad[2:, 1:-1] + u_pad[:-2, 1:-1] - 4.0 * u) / h2
        lap_v = (v_pad[1:-1, 2:] + v_pad[1:-1, :-2] + v_pad[2:, 1:-1] + v_pad[:-2, 1:-1] - 4.0 * v) / h2

        # Couplage exponentiel raide + advection non lineaire
        exp_u = np.exp(np.clip(stiffness * u - 0.8 * v, -25.0, 25.0))
        conv_v = v * (v_pad[1:-1, 2:] - v_pad[1:-1, :-2]) * (Nx + 1) * 0.5

        res_u = -lap_u - 6.0 * exp_u - source_term
        res_v = -lap_v + conv_v + 3.5 * (v ** 3) - 2.0 * u
        return np.concatenate([res_u.ravel(), res_v.ravel()])

    def diag_precond(state):
        u = state[:N_tot]
        v = state[N_tot:]
        d_u = 4.0 / h2 - 6.0 * stiffness * np.exp(np.clip(stiffness * u - 0.8 * v, -25.0, 25.0))
        d_v = 4.0 / h2 + 10.5 * (v ** 2)
        d_u = np.where(np.abs(d_u) < 1.0, np.sign(d_u + 1e-9) * 1.0, d_u)
        return 1.0 / np.concatenate([d_u, d_v])

    x0 = np.zeros(2 * N_tot, dtype=float)
    return F, diag_precond, x0

# ==============================================================================
# BENCHMARK 2 : RESEAU TRANSPORT TSO 1 500-BUS (N = 2 998 EQUATIONS AC OPF)
# ==============================================================================
def build_tso_1500bus_sparse(N=1500, lf=1.0):
    n = N - 1
    # Topologie creuse ultra-rapide O(N) : dorsale + 450 liaisons transversales
    diag_G = np.full(N, 36.0)
    diag_B = np.full(N, -130.0)
    diag_G[0] = 18.0; diag_G[-1] = 18.0
    diag_B[0] = -65.0; diag_B[-1] = -65.0

    u_edges = np.arange(n)
    v_edges = np.arange(1, N)

    rng = np.random.default_rng(42)
    extra_u = rng.integers(0, N, size=450)
    extra_v = (extra_u + rng.integers(15, 120, size=450)) % N
    mask = extra_u != extra_v
    extra_u, extra_v = extra_u[mask], extra_v[mask]

    all_u = np.concatenate([u_edges, v_edges, extra_u, extra_v])
    all_v = np.concatenate([v_edges, u_edges, extra_v, extra_u])
    g_val = np.concatenate([np.full(2 * n, -18.0), np.full(2 * len(extra_u), -9.0)])
    b_val = np.concatenate([np.full(2 * n, 65.0), np.full(2 * len(extra_u), 40.0)])

    np.add.at(diag_G, extra_u, 9.0)
    np.add.at(diag_G, extra_v, 9.0)
    np.add.at(diag_B, extra_u, -40.0)
    np.add.at(diag_B, extra_v, -40.0)

    P_sp = -0.025 * lf * (0.7 + 0.5 * np.sin(np.linspace(0, 8 * np.pi, n)) ** 2)
    Q_sp = -0.012 * lf * (0.7 + 0.5 * np.cos(np.linspace(0, 6 * np.pi, n)) ** 2)
    for gen_idx in range(12, n - 5, 22):
        P_sp[gen_idx] += 0.45 * lf

    def F(x):
        th = np.concatenate([[0.0], x[:n]])
        V = np.concatenate([[1.04], x[n:]])
        dt = th[all_u] - th[all_v]
        cos_dt = np.cos(dt)
        sin_dt = np.sin(dt)

        Pc = (V ** 2) * diag_G
        Qc = -(V ** 2) * diag_B
        contrib_P = V[all_u] * V[all_v] * (g_val * cos_dt + b_val * sin_dt)
        contrib_Q = V[all_u] * V[all_v] * (g_val * sin_dt - b_val * cos_dt)
        np.add.at(Pc, all_u, contrib_P)
        np.add.at(Qc, all_u, contrib_Q)
        return np.concatenate([Pc[1:] - P_sp, Qc[1:] - Q_sp])

    def diag_precond(x):
        V = x[n:]
        # Preconditionneur diagonal analytique dP/dtheta ~ -B*V^2, dQ/dV ~ -2*B*V
        d1 = -diag_B[1:] * (V ** 2)
        d2 = -2.0 * diag_B[1:] * V
        return 1.0 / np.concatenate([d1, d2])

    return F, diag_precond, np.concatenate([np.zeros(n), np.ones(n)])

def eval_scipy_krylov(stiff_list, lf_list):
    code = f"""import warnings, json, sys, time, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, 'demos_public')
import demo_17_sparse_3000vars_v24 as d17
from scipy.optimize import root

out_pde = []
for st in {list(stiff_list)}:
    F, _, x0 = d17.build_pde_2d_3200vars(40, 40, stiffness=st)
    t0 = time.perf_counter()
    s = root(F, x0.copy(), method='krylov', options={{'maxiter': 80}})
    r = float(np.linalg.norm(F(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
    out_pde.append({{'ok': bool(np.isfinite(r) and r < 1e-6), 'res': r, 'ms': (time.perf_counter()-t0)*1000.0}})

out_tso = []
for lf in {list(lf_list)}:
    F, _, x0 = d17.build_tso_1500bus_sparse(1500, lf=lf)
    t0 = time.perf_counter()
    s = root(F, x0.copy(), method='krylov', options={{'maxiter': 80}})
    r = float(np.linalg.norm(F(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
    out_tso.append({{'ok': bool(np.isfinite(r) and r < 1e-6), 'res': r, 'ms': (time.perf_counter()-t0)*1000.0}})

print(json.dumps({{'pde': out_pde, 'tso': out_tso}}))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])

if __name__ == "__main__":
    stiff_list = [2.5, 4.2, 5.5]
    lf_list = [1.0, 1.6, 2.1]
    sci = eval_scipy_krylov(stiff_list, lf_list)

    print("=" * 114)
    print("SCALABILITE CREUSE HAUTE DIMENSION (3 000+ VARIABLES, 0% SCIPY) : SCIPY KRYLOV vs NZF PRO v24.8")
    print("=" * 114)
    print("[1] EDP 2D DRIFT-DIFFUSION / BRATU NON LINEAIRE (GRILLE 40x40 = 3 200 VARIABLES COUPLEES)")
    for st, sr in zip(stiff_list, sci["pde"]):
        F, pre, x0 = build_pde_2d_3200vars(40, 40, stiffness=st)
        t0 = time.perf_counter()
        sol = newton_krylov_nzf_v24(F, x0, pre, tol=1e-7, max_newton=45)
        dt = (time.perf_counter() - t0) * 1000.0
        nr = float(np.linalg.norm(F(sol)))
        st_s = f"OK ({sr['ms']:.0f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({nr:.1e}, {dt:.1f}ms)" if nr < 1e-6 else f"ECHEC ({nr:.1e})"
        print(f"  EDP 2D (3 200 vars) | Raideur={st:3.1f} | SciPy Krylov: {st_s:<18s} | NZF PRO v24.8: {st_n}")

    print("-" * 114)
    print("[2] RESEAU TRANSPORT TSO 1 500-BUS (N = 2 998 EQUATIONS AC OPF COUPLEES)")
    for lf, sr in zip(lf_list, sci["tso"]):
        F, pre, x0 = build_tso_1500bus_sparse(1500, lf=lf)
        t0 = time.perf_counter()
        sol = newton_krylov_nzf_v24(F, x0, pre, tol=1e-7, max_newton=45)
        dt = (time.perf_counter() - t0) * 1000.0
        nr = float(np.linalg.norm(F(sol)))
        st_s = f"OK ({sr['ms']:.0f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({nr:.1e}, {dt:.1f}ms)" if nr < 1e-6 else f"ECHEC ({nr:.1e})"
        print(f"  TSO 1500-Bus (2 998v) | Charge {lf*100:5.1f}% | SciPy Krylov: {st_s:<18s} | NZF PRO v24.8: {st_n}")
    print("=" * 114)
