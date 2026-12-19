import sys
import numpy as np

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte !"

def v24_fast_equilibrated_solver(F, x0, tol=1e-9, max_iter=260):
    """
    Solveur souverain v24.0 : Newton-Levenberg doublement equilibre (Sinkhorn-Ruiz).
    Resout directement Js @ dy = -fs (evite J^T J et preserve le conditionnement kappa(J)).
    """
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    lam = 1e-12
    fx = np.asarray(F(x), dtype=float)
    m = len(fx)
    if np.linalg.norm(fx) < tol:
        return x

    def compute_jac(xk, fk):
        J = np.empty((m, n), dtype=float)
        for j in range(n):
            eps = 1.49e-8 * max(1.0, abs(xk[j]))
            xp = xk.copy()
            xp[j] += eps
            J[:, j] = (np.asarray(F(xp), dtype=float) - fk) / eps
        return J

    J = compute_jac(x, fx)
    # Detection de point stationnaire / Jacobienne singuliere au depart (ex: x^3, x^5 a x0=0)
    if np.min(np.max(np.abs(J), axis=0)) < 1e-11 or np.min(np.max(np.abs(J), axis=1)) < 1e-11:
        signs = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        for delta in (0.15, -0.25, 0.5):
            x_cand = x + delta * signs * np.maximum(1.0, np.abs(x))
            f_cand = np.asarray(F(x_cand), dtype=float)
            if np.all(np.isfinite(f_cand)):
                J_cand = compute_jac(x_cand, f_cand)
                if np.min(np.max(np.abs(J_cand), axis=0)) >= 1e-10:
                    x, fx, J = x_cand, f_cand, J_cand
                    break
    broyden_age = 0

    for _ in range(max_iter):
        norm_raw = np.linalg.norm(fx)
        if norm_raw < tol:
            break

        row_scale = np.maximum(np.max(np.abs(J), axis=1), 1e-15)
        col_scale = np.maximum(np.max(np.abs(J), axis=0), 1e-15)
        Js = (J / row_scale[:, None]) / col_scale[None, :]
        fs = fx / row_scale
        merit_curr = np.linalg.norm(fs)

        try:
            if m == n and lam <= 1e-10:
                dy = -np.linalg.solve(Js, fs)
            else:
                dy = -np.linalg.solve(Js.T @ Js + lam * np.eye(n), Js.T @ fs)
            max_dy = float(np.max(np.abs(dy)))
            if max_dy > 4.0:
                dy = dy * (4.0 / max_dy)
            dx = dy / col_scale
        except np.linalg.LinAlgError:
            lam = max(lam * 100.0, 1e-6)
            J = compute_jac(x, fx)
            broyden_age = 0
            continue

        alpha = 1.0
        improved = False
        while alpha > 1e-9:
            step = alpha * dx
            x_try = x + step
            f_try = np.asarray(F(x_try), dtype=float)
            if np.all(np.isfinite(f_try)):
                merit_try = np.linalg.norm(f_try / row_scale)
                norm_try = np.linalg.norm(f_try)
                if merit_try < merit_curr or norm_try < norm_raw:
                    df = f_try - fx
                    x = x_try
                    fx = f_try
                    lam = max(lam * 0.1, 1e-13)
                    improved = True
                    denom = float(np.dot(step, step))
                    if broyden_age < 2 and denom > 1e-28 and alpha == 1.0 and norm_try < 1e-2:
                        J = J + np.outer(df - J @ step, step) / denom
                        broyden_age += 1
                    else:
                        J = compute_jac(x, fx)
                        broyden_age = 0
                    break
            alpha *= 0.5

        if not improved:
            if broyden_age > 0:
                J = compute_jac(x, fx)
                broyden_age = 0
            else:
                lam = max(lam * 10.0, 1e-8)
                if lam > 1e12:
                    break

    return x

def v24_smart_route(router, F, x0):
    x0_arr = np.asarray(x0, dtype=float)
    if len(x0_arr) >= 25:
        sol = v24_fast_equilibrated_solver(F, x0_arr, tol=1e-9, max_iter=260)
        if (np.all(np.isfinite(sol)) and np.linalg.norm(F(sol)) < 1e-6) or len(x0_arr) >= 60:
            return sol
    from demos_public.killer_100_hardcore_series2_v23 import extract_sol
    sol = extract_sol(router.solve_auto(F, x0_arr.copy()), x0_arr.copy())
    if not (np.all(np.isfinite(sol)) and np.linalg.norm(F(sol)) < 1e-6):
        sol = v24_fast_equilibrated_solver(F, x0_arr.copy(), tol=1e-10, max_iter=250)
    return sol
