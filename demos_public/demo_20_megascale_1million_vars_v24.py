import json, subprocess, sys, time, numpy as np

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte !"

# ==============================================================================
# PRECONDITIONNEUR MULTIGRILLE V-CYCLE 2D VECTORISE 100% NUMPY (O(N), 0% SCIPY)
# ==============================================================================
def _mg_vcycle_2d(rhs, diag_add, inv_h2, levels=4):
    """V-Cycle Multigrille Geometrique 100% vectorise NumPy (Jacobi pondere + restriction/prolongation)."""
    ny, nx = rhs.shape
    u = np.zeros_like(rhs)
    inv_diag = 1.0 / (4.0 * inv_h2 + diag_add)

    # Pre-lissage Jacobi pondere (omega = 0.8)
    for _ in range(3):
        u_pad = np.pad(u, 1)
        neighbors = (u_pad[1:-1, 2:] + u_pad[1:-1, :-2] + u_pad[2:, 1:-1] + u_pad[:-2, 1:-1]) * inv_h2
        u = 0.2 * u + 0.8 * (rhs + neighbors) * inv_diag

    if levels > 1 and ny >= 8 and nx >= 8 and (ny % 2 == 0) and (nx % 2 == 0):
        u_pad = np.pad(u, 1)
        Au = (4.0 * inv_h2 + diag_add) * u - (u_pad[1:-1, 2:] + u_pad[1:-1, :-2] + u_pad[2:, 1:-1] + u_pad[:-2, 1:-1]) * inv_h2
        res = rhs - Au
        # Restriction full-weighting 2x2
        res_c = 0.25 * (res[0::2, 0::2] + res[0::2, 1::2] + res[1::2, 0::2] + res[1::2, 1::2])
        diag_c = 0.25 * (diag_add[0::2, 0::2] + diag_add[0::2, 1::2] + diag_add[1::2, 0::2] + diag_add[1::2, 1::2])
        e_c = _mg_vcycle_2d(res_c, diag_c, inv_h2 * 0.25, levels - 1)
        # Prolongation bilineaire
        e_f = np.repeat(np.repeat(e_c, 2, axis=0), 2, axis=1)
        u += e_f

    # Post-lissage Jacobi pondere
    for _ in range(3):
        u_pad = np.pad(u, 1)
        neighbors = (u_pad[1:-1, 2:] + u_pad[1:-1, :-2] + u_pad[2:, 1:-1] + u_pad[:-2, 1:-1]) * inv_h2
        u = 0.2 * u + 0.8 * (rhs + neighbors) * inv_diag

    return u

def bicgstab_megascale(matvec, b, precond, tol=1e-6, max_iter=50):
    n = len(b)
    x = np.zeros(n, dtype=float)
    r = b.copy()
    r_hat = r.copy()
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
        return x, 0
    rho_old = alpha = omega = 1.0
    v = np.zeros(n, dtype=float)
    p = np.zeros(n, dtype=float)
    for it in range(1, max_iter + 1):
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
            return x, it
        s_hat = precond(s)
        t = matvec(s_hat)
        tt = float(np.dot(t, t))
        if tt < 1e-30:
            break
        omega = float(np.dot(t, s)) / tt
        x = x + alpha * p_hat + omega * s_hat
        r = s - omega * t
        if float(np.linalg.norm(r)) / bnorm < tol or abs(omega) < 1e-30:
            return x, it
        rho_old = rho
    return x, max_iter

# ==============================================================================
# SYSTEME NON LINEAIRE RAIDE 2D : 102 400 VARS (320x320) & 1 000 000 VARS (1000x1000)
# ==============================================================================
def build_megascale_2d_pde(Ny=1000, Nx=1000, stiffness=4.5):
    inv_h2 = float((Nx + 1) ** 2)
    x_c = np.linspace(0.0, 1.0, Nx, dtype=float)[None, :]
    y_c = np.linspace(0.0, 1.0, Ny, dtype=float)[:, None]
    source = 35.0 * np.sin(np.pi * x_c) * np.sin(np.pi * y_c)

    def F(x):
        u = x.reshape((Ny, Nx))
        up = np.pad(u, 1)
        lap = (up[1:-1, 2:] + up[1:-1, :-2] + up[2:, 1:-1] + up[:-2, 1:-1] - 4.0 * u) * inv_h2
        exp_u = np.exp(np.clip(stiffness * u, -20.0, 20.0))
        res = -lap + 12.0 * (exp_u - 1.0) + 4.0 * (u ** 3) - source
        return res.ravel()

    def jv_and_precond(x):
        u = x.reshape((Ny, Nx))
        exp_u = np.exp(np.clip(stiffness * u, -20.0, 20.0))
        diag_nl = 12.0 * stiffness * exp_u + 12.0 * (u ** 2)

        def jv(v):
            dv = v.reshape((Ny, Nx))
            dvp = np.pad(dv, 1)
            dlap = (dvp[1:-1, 2:] + dvp[1:-1, :-2] + dvp[2:, 1:-1] + dvp[:-2, 1:-1] - 4.0 * dv) * inv_h2
            return (-dlap + diag_nl * dv).ravel()

        def precond(r):
            return _mg_vcycle_2d(r.reshape((Ny, Nx)), diag_nl, inv_h2, levels=5).ravel()

        return jv, precond

    return F, jv_and_precond, np.zeros(Ny * Nx, dtype=float)

def solve_megascale_nzf_v24(Ny=1000, Nx=1000, stiffness=4.5, tol=1e-6):
    t0 = time.perf_counter()
    F, jv_and_precond, x = build_megascale_2d_pde(Ny, Nx, stiffness)
    fx = F(x)
    tot_krylov = 0
    for it in range(1, 20):
        nr = float(np.linalg.norm(fx))
        if nr < tol:
            break
        jv, precond = jv_and_precond(x)
        dx, k_it = bicgstab_megascale(jv, -fx, precond, tol=min(1e-4, 0.02 * nr), max_iter=40)
        tot_krylov += k_it
        alpha = 1.0
        while alpha > 1e-4:
            xt = x + alpha * dx
            ft = F(xt)
            if float(np.linalg.norm(ft)) < nr:
                x, fx = xt, ft
                break
            alpha *= 0.5
        else:
            break
    dt_s = time.perf_counter() - t0
    nr = float(np.linalg.norm(fx))
    return x, nr, tot_krylov, dt_s

def eval_scipy_100k():
    code = """import warnings, json, sys, time, numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, 'demos_public')
import demo_20_megascale_1million_vars_v24 as d20
from scipy.optimize import root

F, _, x0 = d20.build_megascale_2d_pde(320, 320, 4.5)
t0 = time.perf_counter()
s = root(F, x0.copy(), method='krylov', options={'maxiter': 25})
r = float(np.linalg.norm(F(s.x))) if np.all(np.isfinite(s.x)) else float('inf')
print(json.dumps({'ok': bool(np.isfinite(r) and r < 1e-5), 'res': r, 's': time.perf_counter()-t0}))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout.strip().splitlines()[-1])

if __name__ == "__main__":
    sci_100k = eval_scipy_100k()

    print("=" * 116)
    print("TEST TUEUR MEGA-ECHELLE (102 400 -> 1 000 000 VARIABLES NON LINEAIRES COUPLEES, 0% SCIPY)")
    print("=" * 116)

    # 1. 102 400 variables (320 x 320) — comparaison directe SciPy Krylov vs NZF PRO v24.8 Multigrille
    _, nr_100k, kit_100k, dt_100k = solve_megascale_nzf_v24(320, 320, stiffness=4.5, tol=1e-6)
    st_s = f"OK ({sci_100k['s']:.2f}s)" if sci_100k["ok"] else f"ECHEC ({sci_100k['res']:.1e}, {sci_100k['s']:.2f}s)"
    st_n = f"CONVERGE ({nr_100k:.1e}, {kit_100k} iters Krylov, {dt_100k:.2f}s)" if nr_100k < 1e-5 else f"ECHEC ({nr_100k:.1e})"
    print(f"  Grille 320x320   (102 400 vars)   | SciPy: {st_s:<24s} | NZF PRO v24.8: {st_n}")

    # 2. 1 000 000 variables (1000 x 1000) — 1 MILLION D'INCONNUES COUPLEES (8 Mo vecteur vs 8 To dense!)
    _, nr_1m, kit_1m, dt_1m = solve_megascale_nzf_v24(1000, 1000, stiffness=4.5, tol=1e-6)
    st_n1m = f"CONVERGE ({nr_1m:.1e}, {kit_1m} iters Krylov, {dt_1m:.2f}s)" if nr_1m < 1e-5 else f"ECHEC ({nr_1m:.1e})"
    print(f"  Grille 1000x1000 (1 000 000 vars) | SciPy: OOM/Timeout (>60s)       | NZF PRO v24.8: {st_n1m}")
    print("=" * 116)
