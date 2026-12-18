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
# BENCHMARK 2 : RESEAU TRANSPORT TSO MAILLE 39x39 (N = 3 040 EQUATIONS AC OPF)
# ==============================================================================
def build_tso_3040vars_mesh(Nx=39, Ny=39, lf=1.0):
    N_nodes = Nx * Ny
    n = N_nodes - 1
    g_line = 22.0
    b_line = -95.0

    P_sp = -0.022 * lf * (0.7 + 0.5 * np.sin(np.linspace(0, 6 * np.pi, n)) ** 2)
    Q_sp = -0.010 * lf * (0.7 + 0.5 * np.cos(np.linspace(0, 5 * np.pi, n)) ** 2)
    for gen_idx in range(10, n - 5, 20):
        P_sp[gen_idx] += 0.44 * lf

    def F(x):
        th = np.concatenate([[0.0], x[:n]]).reshape((Ny, Nx))
        V = np.concatenate([[1.04], x[n:]]).reshape((Ny, Nx))

        Pc = np.zeros((Ny, Nx))
        Qc = np.zeros((Ny, Nx))

        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            y0, y1 = max(0, -dy), Ny - max(0, dy)
            x0, x1 = max(0, -dx), Nx - max(0, dx)
            Vu = V[y0:y1, x0:x1]
            Vv = V[y0+dy:y1+dy, x0+dx:x1+dx]
            dt = th[y0:y1, x0:x1] - th[y0+dy:y1+dy, x0+dx:x1+dx]
            c_dt, s_dt = np.cos(dt), np.sin(dt)
            Pc[y0:y1, x0:x1] += (Vu ** 2) * g_line - Vu * Vv * (g_line * c_dt + b_line * s_dt)
            Qc[y0:y1, x0:x1] += -(Vu ** 2) * b_line - Vu * Vv * (g_line * s_dt - b_line * c_dt)

        return np.concatenate([Pc.ravel()[1:] - P_sp, Qc.ravel()[1:] - Q_sp])

    def precond_builder(x):
        V_full = np.concatenate([[1.04], x[n:]]).reshape((Ny, Nx))
        # Preconditionneur ADI 2D vectorise sur le graphe maille TSO 39x39
        diag_th = np.full((Ny, Nx), 4.0 * (-b_line))
        diag_th[0, :] -= (-b_line); diag_th[-1, :] -= (-b_line)
        diag_th[:, 0] -= (-b_line); diag_th[:, -1] -= (-b_line)
        diag_th[0, 0] += 100.0 * (-b_line)

        def apply_adi_tso(vec):
            r_th = np.concatenate([[0.0], vec[:n]]).reshape((Ny, Nx))
            r_v = np.concatenate([[0.0], vec[n:]]).reshape((Ny, Nx))

            z_th = thomas_batch_rows(b_line, 0.5 * diag_th, b_line, r_th * (0.5 * diag_th))
            z_th = thomas_batch_rows(b_line, 0.5 * diag_th.T, b_line, z_th.T).T
            z_th[0, 0] = 0.0

            z_v = thomas_batch_rows(b_line, 0.5 * diag_th, b_line, r_v * (0.5 * diag_th))
            z_v = thomas_batch_rows(b_line, 0.5 * diag_th.T, b_line, z_v.T).T
            z_v[0, 0] = 0.0

            return np.concatenate([z_th.ravel()[1:], z_v.ravel()[1:]])
        return apply_adi_tso

    return F, precond_builder, np.concatenate([np.zeros(n), np.ones(n)])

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
    F, _, x0 = d17.build_tso_3040vars_mesh(39, 39, lf=lf)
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
    print("[2] RESEAU TRANSPORT TSO MAILLE 39x39 (N = 3 040 EQUATIONS AC OPF COUPLEES)")
    for lf, sr in zip(lf_list, sci["tso"]):
        F, pre, x0 = build_tso_3040vars_mesh(39, 39, lf=lf)
        t0 = time.perf_counter()
        sol = newton_krylov_nzf_v24(F, x0, pre, tol=1e-7, max_newton=35)
        dt = (time.perf_counter() - t0) * 1000.0
        nr = float(np.linalg.norm(F(sol)))
        st_s = f"OK ({sr['ms']:.0f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({nr:.1e}, {dt:.1f}ms)" if nr < 1e-6 else f"ECHEC ({nr:.1e})"
        print(f"  TSO Mesh 39x39 (3 040v) | Charge {lf*100:5.1f}% | SciPy Krylov: {st_s:<18s} | NZF PRO v24.8: {st_n}")
    print("=" * 114)
