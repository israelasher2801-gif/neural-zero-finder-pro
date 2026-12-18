import json, subprocess, sys, time, numpy as np

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte !"

# ==============================================================================
# SOLVEURS LINEAIRES CREUX SOUVERAINS 100% NUMPY (THOMAS O(N) + ADI 2D + BiCGSTAB)
# ==============================================================================
def thomas_solve(a, b, c, d):
    """Resolution tridiagonale exacte O(N) en NumPy pur (sans SciPy)."""
    n = len(d)
    ac, bc, cc, dc = a.copy(), b.copy(), c.copy(), d.copy()
    for i in range(1, n):
        m = ac[i - 1] / bc[i - 1]
        bc[i] -= m * cc[i - 1]
        dc[i] -= m * dc[i - 1]
    x = np.empty(n, dtype=float)
    x[-1] = dc[-1] / bc[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (dc[i] - cc[i] * x[i + 1]) / bc[i]
    return x

def thomas_batch_rows(sub_d, main_d, sup_d, rhs_2d):
    """Balayage tridiagonal vectorise sur toutes les lignes/colonnes d'une grille 2D."""
    m_rows, k_cols = rhs_2d.shape
    bc = np.broadcast_to(main_d, (m_rows, k_cols)).copy()
    dc = rhs_2d.copy()
    for j in range(1, k_cols):
        w = sub_d / bc[:, j - 1]
        bc[:, j] -= w * sup_d
        dc[:, j] -= w * dc[:, j - 1]
    out = np.empty_like(dc)
    out[:, -1] = dc[:, -1] / bc[:, -1]
    for j in range(k_cols - 2, -1, -1):
        out[:, j] = (dc[:, j] - sup_d * out[:, j + 1]) / bc[:, j]
    return out

def bicgstab_sovereign(matvec, b, precond, x0=None, tol=1e-7, max_iter=160):
    n = len(b)
    x = np.zeros(n, dtype=float) if x0 is None else x0.copy()
    r = b - matvec(x)
    r_hat = r.copy()
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0 or float(np.linalg.norm(r)) / bnorm < tol:
        return x

    rho_old = alpha = omega = 1.0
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
        if float(np.linalg.norm(r)) / bnorm < tol or abs(omega) < 1e-30:
            break
        rho_old = rho
    return x

def newton_krylov_nzf_v24(F, x0, precond_builder, tol=1e-7, max_newton=35):
    x = x0.copy()
    n = len(x)
    fx = F(x)
    for _ in range(max_newton):
        nr = float(np.linalg.norm(fx))
        if nr < tol:
            break
        precond = precond_builder(x)
        def jv(v):
            nv = float(np.linalg.norm(v))
            if nv < 1e-30:
                return np.zeros(n)
            eps = 1.49e-8 * max(1.0, float(np.linalg.norm(x))) / nv
            return (F(x + eps * v) - fx) / eps

        dx = bicgstab_sovereign(jv, -fx, precond, tol=min(1e-4, 0.02 * nr), max_iter=150)
        md = float(np.max(np.abs(dx)))
        if md > 3.0:
            dx *= (3.0 / md)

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
# BENCHMARK 1 : EDP 2D DRIFT-DIFFUSION NON LINEAIRE (GRILLE 40x40 = 3 200 VARS)
# ==============================================================================
def build_pde_2d_3200vars(Nx=40, Ny=40, stiffness=4.2):
    N_tot = Nx * Ny
    inv_h2 = float((Nx + 1) ** 2)
    x_c = np.linspace(0.0, 1.0, Nx)[None, :]
    y_c = np.linspace(0.0, 1.0, Ny)[:, None]
    source_term = 25.0 * np.sin(np.pi * x_c) * np.sin(np.pi * y_c)

    def F(state):
        u = state[:N_tot].reshape((Ny, Nx))
        v = state[N_tot:].reshape((Ny, Nx))

        u_pad = np.pad(u, 1, mode='constant', constant_values=0.0)
        v_pad = np.pad(v, 1, mode='constant', constant_values=0.0)

        lap_u = (u_pad[1:-1, 2:] + u_pad[1:-1, :-2] + u_pad[2:, 1:-1] + u_pad[:-2, 1:-1] - 4.0 * u) * inv_h2
        lap_v = (v_pad[1:-1, 2:] + v_pad[1:-1, :-2] + v_pad[2:, 1:-1] + v_pad[:-2, 1:-1] - 4.0 * v) * inv_h2

        # Drift-diffusion exponentiel raide + advection non lineaire
        exp_u = np.exp(np.clip(stiffness * u - 0.8 * v, -25.0, 25.0))
        conv_v = v * (v_pad[1:-1, 2:] - v_pad[1:-1, :-2]) * (Nx + 1) * 0.5

        res_u = -lap_u + 8.0 * (exp_u - 1.0) - source_term
        res_v = -lap_v + conv_v + 4.5 * (v ** 3) - 6.0 * u
        return np.concatenate([res_u.ravel(), res_v.ravel()])

    # Preconditionneur ADI 2D (Peaceman-Rachford tridiagonal vectorise O(N))
    def precond_builder(state):
        u = state[:N_tot].reshape((Ny, Nx))
        v = state[N_tot:].reshape((Ny, Nx))
        react_u = 8.0 * stiffness * np.exp(np.clip(stiffness * u - 0.8 * v, -25.0, 25.0))
        react_v = 13.5 * (v ** 2)
        diag_u = 2.0 * inv_h2 + 0.5 * react_u
        diag_v = 2.0 * inv_h2 + 0.5 * react_v

        def apply_adi(vec):
            ru = vec[:N_tot].reshape((Ny, Nx))
            rv = vec[N_tot:].reshape((Ny, Nx))
            zu = thomas_batch_rows(-inv_h2, diag_u, -inv_h2, ru * (2.0 * inv_h2))
            zu = thomas_batch_rows(-inv_h2, diag_u.T, -inv_h2, zu.T).T
            zv = thomas_batch_rows(-inv_h2, diag_v, -inv_h2, rv * (2.0 * inv_h2))
            zv = thomas_batch_rows(-inv_h2, diag_v.T, -inv_h2, zv.T).T
            return np.concatenate([zu.ravel(), zv.ravel()])
        return apply_adi

    return F, precond_builder, np.zeros(2 * N_tot, dtype=float)

# ==============================================================================
# BENCHMARK 2 : RESEAU TRANSPORT TSO 1 500-BUS (N = 2 998 EQUATIONS AC OPF)
# ==============================================================================
def build_tso_1500bus_sparse(N=1500, lf=1.0):
    n = N - 1
    diag_G = np.full(N, 50.0)
    diag_B = np.full(N, -220.0)
    diag_G[0] = 25.0; diag_G[-1] = 25.0
    diag_B[0] = -110.0; diag_B[-1] = -110.0

    u_edges = np.arange(n)
    v_edges = np.arange(1, N)

    rng = np.random.default_rng(42)
    extra_u = rng.integers(0, N, size=450)
    extra_v = (extra_u + rng.integers(15, 120, size=450)) % N
    mask = extra_u != extra_v
    extra_u, extra_v = extra_u[mask], extra_v[mask]

    all_u = np.concatenate([u_edges, v_edges, extra_u, extra_v])
    all_v = np.concatenate([v_edges, u_edges, extra_v, extra_u])
    g_val = np.concatenate([np.full(2 * n, -25.0), np.full(2 * len(extra_u), -12.0)])
    b_val = np.concatenate([np.full(2 * n, 110.0), np.full(2 * len(extra_u), 55.0)])

    np.add.at(diag_G, extra_u, 12.0)
    np.add.at(diag_G, extra_v, 12.0)
    np.add.at(diag_B, extra_u, -55.0)
    np.add.at(diag_B, extra_v, -55.0)

    P_sp = -0.025 * lf * (0.7 + 0.5 * np.sin(np.linspace(0, 8 * np.pi, n)) ** 2)
    Q_sp = -0.012 * lf * (0.7 + 0.5 * np.cos(np.linspace(0, 6 * np.pi, n)) ** 2)
    for gen_idx in range(12, n - 5, 22):
        P_sp[gen_idx] += 0.55 * lf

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

    def precond_builder(x):
        V = x[n:]
        d_th = -diag_B[1:] * (V ** 2)
        off_th = -110.0 * V[:-1] * V[1:]
        d_v = -2.0 * diag_B[1:] * V
        off_v = -110.0 * np.ones(n - 1)

        def apply_tso_precond(vec):
            z_th = thomas_solve(off_th, d_th, off_th, vec[:n])
            z_v = thomas_solve(off_v, d_v, off_v, vec[n:])
            return np.concatenate([z_th, z_v])
        return apply_tso_precond

    def jv_analytic_builder(x):
        th = np.concatenate([[0.0], x[:n]])
        V = np.concatenate([[1.04], x[n:]])
        dt = th[all_u] - th[all_v]
        cos_dt = np.cos(dt)
        sin_dt = np.sin(dt)
        gb_c = g_val * cos_dt + b_val * sin_dt
        gb_s = g_val * sin_dt + b_val * cos_dt

        def jv(vec):
            dth = np.concatenate([[0.0], vec[:n]])
            dV = np.concatenate([[0.0], vec[n:]])
            ddt = dth[all_u] - dth[all_v]

            dP = 2.0 * V * diag_G * dV
            dQ = -2.0 * V * diag_B * dV
            term_P = (dV[all_u] * V[all_v] + V[all_u] * dV[all_v]) * gb_c + V[all_u] * V[all_v] * gb_s * ddt
            term_Q = (dV[all_u] * V[all_v] + V[all_u] * dV[all_v]) * gb_s - V[all_u] * V[all_v] * gb_c * ddt
            np.add.at(dP, all_u, term_P)
            np.add.at(dQ, all_u, term_Q)
            return np.concatenate([dP[1:], dQ[1:]])
        return jv

    return F, precond_builder, jv_analytic_builder, np.concatenate([np.zeros(n), np.ones(n)])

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
    F, _, _, x0 = d17.build_tso_1500bus_sparse(1500, lf=lf)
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
    lf_list = [1.0, 1.35, 1.65]
    sci = eval_scipy_krylov(stiff_list, lf_list)

    print("=" * 114)
    print("SCALABILITE CREUSE HAUTE DIMENSION (3 000+ VARIABLES, 0% SCIPY) : SCIPY KRYLOV vs NZF PRO v24.8")
    print("=" * 114)
    print("[1] EDP 2D DRIFT-DIFFUSION NON LINEAIRE (GRILLE 40x40 = 3 200 VARIABLES COUPLEES)")
    for st, sr in zip(stiff_list, sci["pde"]):
        F, pre, x0 = build_pde_2d_3200vars(40, 40, stiffness=st)
        t0 = time.perf_counter()
        sol = newton_krylov_nzf_v24(F, x0, pre, tol=1e-7, max_newton=35)
        dt = (time.perf_counter() - t0) * 1000.0
        nr = float(np.linalg.norm(F(sol)))
        st_s = f"OK ({sr['ms']:.0f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({nr:.1e}, {dt:.1f}ms)" if nr < 1e-6 else f"ECHEC ({nr:.1e})"
        print(f"  EDP 2D (3 200 vars)   | Raideur={st:3.1f}  | SciPy Krylov: {st_s:<18s} | NZF PRO v24.8: {st_n}")

    print("-" * 114)
    print("[2] RESEAU TRANSPORT TSO 1 500-BUS (N = 2 998 EQUATIONS AC OPF COUPLEES)")
    for lf, sr in zip(lf_list, sci["tso"]):
        F, pre, jv_b, x0 = build_tso_1500bus_sparse(1500, lf=lf)
        t0 = time.perf_counter()
        sol = x0.copy()
        fx = F(sol)
        for _ in range(35):
            nr = float(np.linalg.norm(fx))
            if nr < 1e-7:
                break
            dx = bicgstab_sovereign(jv_b(sol), -fx, pre(sol), tol=min(1e-5, 0.01 * nr), max_iter=150)
            ms = float(np.max(np.abs(dx)))
            if ms > 0.4:
                dx *= (0.4 / ms)
            alpha = 1.0
            while alpha > 1e-4:
                xt = sol + alpha * dx
                ft = F(xt)
                if float(np.linalg.norm(ft)) < nr:
                    sol, fx = xt, ft
                    break
                alpha *= 0.5
            else:
                break
        dt = (time.perf_counter() - t0) * 1000.0
        nr = float(np.linalg.norm(F(sol)))
        st_s = f"OK ({sr['ms']:.0f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({nr:.1e}, {dt:.1f}ms)" if nr < 1e-6 else f"ECHEC ({nr:.1e})"
        print(f"  TSO 1500-Bus (2 998v) | Charge {lf*100:5.1f}% | SciPy Krylov: {st_s:<18s} | NZF PRO v24.8: {st_n}")
    print("=" * 114)
