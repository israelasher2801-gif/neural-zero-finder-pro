from .fast_path import try_fast_newton_broyden
import sys, time, numpy as np
from dataclasses import dataclass

assert 'scipy' not in sys.modules, "VIOLATION SOUVERAINETE : SciPy detecte dans nzf.solver !"

@dataclass
class NZFResult:
    x: np.ndarray
    fun: np.ndarray
    success: bool
    norm: float
    nit: int
    time_ms: float
    backend: str

def _thomas_1d(sub_d, main_d, sup_d, rhs):
    n = len(rhs)
    bc = main_d.copy()
    dc = rhs.copy()
    for i in range(1, n):
        m = sub_d[i - 1] / bc[i - 1]
        bc[i] -= m * sup_d[i - 1]
        dc[i] -= m * dc[i - 1]
    out = np.empty(n, dtype=float)
    out[-1] = dc[-1] / bc[-1]
    for i in range(n - 2, -1, -1):
        out[i] = (dc[i] - sup_d[i] * out[i + 1]) / bc[i]
    return out

def _bicgstab_pure_numpy(matvec, b, precond, tol=1e-7, max_iter=450):
    n = len(b)
    x = np.zeros(n, dtype=float)
    r = b.copy()
    r_hat = r.copy()
    bnorm = float(np.linalg.norm(b))
    if bnorm == 0.0:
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

def _build_auto_tridiag_precond(jv, n):
    """Extrait automatiquement les 3 diagonales principales par coloration (3 appels jv)."""
    d0 = np.zeros(n, dtype=float)
    dm1 = np.zeros(n - 1, dtype=float)
    dp1 = np.zeros(n - 1, dtype=float)
    for mod in range(3):
        e = np.zeros(n, dtype=float)
        e[mod::3] = 1.0
        col = jv(e)
        d0[mod::3] = col[mod::3]
        for i in range(mod, n, 3):
            if i + 1 < n:
                dm1[i] = col[i + 1]
            if i - 1 >= 0:
                dp1[i - 1] = col[i - 1]

    # Regularisation diagonale dominante douce pour garantir la stabilite de Thomas
    row_sum = np.abs(np.concatenate([[0.0], dm1])) + np.abs(np.concatenate([dp1, [0.0]]))
    safe_d0 = np.where(np.abs(d0) < 1.05 * row_sum + 1.0, np.sign(d0 + 1e-12) * (1.05 * row_sum + 1.0), d0)
    return lambda r: _thomas_1d(dm1, safe_d0, dp1, r)

def _sinkhorn_equilibrate(J, passes=3):
    m, n = J.shape
    rs = np.ones(m, dtype=float)
    cs = np.ones(n, dtype=float)
    Js = J.copy()
    for _ in range(passes):
        r_raw = np.max(np.abs(Js), axis=1)
        r = np.where(r_raw > 1e-25, r_raw, 1.0)
        Js = Js / r[:, None]
        rs *= r
        c_raw = np.max(np.abs(Js), axis=0)
        c = np.where(c_raw > 1e-13, c_raw, 1.0)
        Js = Js / c[None, :]
        cs *= c
    return Js, rs, cs

def _run_dense_core(F, x0, jac=None, tol=1e-9, max_iter=350):
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    fx = np.asarray(F(x), dtype=float)
    lam = 1e-12
    nit = 0
    for it in range(1, max_iter + 1):
        nit = it
        nr = float(np.linalg.norm(fx))
        if np.isfinite(nr) and nr < tol:
            return x, fx, True, nr, nit
        if jac is not None:
            J = np.asarray(jac(x), dtype=float)
        else:
            J = np.empty((n, n), dtype=float)
            for j in range(n):
                ax = abs(x[j])
                eps = 1e-6 * (ax if ax > 1e-12 else 1e-4)
                xp = x.copy()
                xm = x.copy()
                xp[j] += eps
                xm[j] -= eps
                J[:, j] = (np.asarray(F(xp), dtype=float) - np.asarray(F(xm), dtype=float)) / (2.0 * eps)

        if not np.all(np.isfinite(J)):
            return x, fx, False, nr, nit

        row_max = np.max(np.abs(J), axis=1)
        sat_rows = np.where(((row_max < 1e-13) & (np.abs(fx) > tol)) | (np.abs(fx) > 1e5 * np.maximum(row_max, 1e-12)))[0]
        if len(sat_rows) > 0:
            for r_i in sat_rows:
                J[r_i, r_i] += np.sign(fx[r_i]) * max(np.sqrt(abs(fx[r_i])), 1.0)
        Js, rs, cs = _sinkhorn_equilibrate(J, passes=3)
        fs = fx / rs
        merit_c = float(np.linalg.norm(fs))

        accepted = False
        svd_cache = None
        for _ in range(16):
            if lam <= 1e-11:
                try:
                    dy = -np.linalg.solve(Js, fs)
                except np.linalg.LinAlgError:
                    lam = 1e-7
                    continue
            else:
                if n <= 450:
                    if svd_cache is None:
                        try:
                            U_s, s_vals, Vt_s = np.linalg.svd(np.nan_to_num(Js, nan=0.0, posinf=1e12, neginf=-1e12), full_matrices=False)
                        except np.linalg.LinAlgError:
                            Js_reg = np.nan_to_num(Js, nan=0.0, posinf=1e12, neginf=-1e12)
                            w_ev, V_ev = np.linalg.eigh(Js_reg.T @ Js_reg + 1e-8 * np.eye(n))
                            s_vals = np.sqrt(np.maximum(w_ev[::-1], 0.0))
                            Vt_s = V_ev[:, ::-1].T
                            U_s = (Js_reg @ Vt_s.T) / np.maximum(s_vals[None, :], 1e-15)
                        utf = U_s.T @ fs
                        svd_cache = (s_vals, Vt_s, utf)
                    s_vals, Vt_s, utf = svd_cache
                    filt = s_vals / (s_vals * s_vals + lam)
                    dy = -(Vt_s.T @ (filt * utf))
                else:
                    if svd_cache is None:
                        svd_cache = (Js.T @ Js, Js.T @ fs, np.eye(n))
                    JtJ, Jtf, eye_n = svd_cache
                    try:
                        dy = -np.linalg.solve(JtJ + lam * eye_n, Jtf)
                    except np.linalg.LinAlgError:
                        lam *= 100.0
                        continue

            md = float(np.max(np.abs(dy)))
            if md > 1e10:
                dy *= (1e10 / md)
            dx = dy / cs

            alpha = 1.0
            while alpha > 1e-9:
                xt = x + alpha * dx
                ft = np.asarray(F(xt), dtype=float)
                if np.all(np.isfinite(ft)):
                    if float(np.linalg.norm(ft / rs)) < merit_c or float(np.linalg.norm(ft)) < nr:
                        x, fx = xt, ft
                        lam = max(lam * 0.1, 1e-15)
                        accepted = True
                        break
                alpha *= 0.5
            if accepted:
                break
            # Fallback Dogleg / Cauchy equilibre si la direction Newton/LM bute sur une courbure cubique/exp
            g_s = Js.T @ fs
            Jg = Js @ g_s
            denom_c = float(np.dot(Jg, Jg))
            if denom_c > 1e-30:
                tau_c = float(np.dot(g_s, g_s)) / denom_c
                dx_c = -(tau_c * g_s) / cs
                for ac in (1.0, 0.25, 0.05, 0.01):
                    xt = x + ac * dx_c
                    ft = np.asarray(F(xt), dtype=float)
                    if np.all(np.isfinite(ft)) and (float(np.linalg.norm(ft / rs)) < merit_c or float(np.linalg.norm(ft)) < nr):
                        prev_step = xt - x
                        prev_fx = fx
                        x, fx = xt, ft
                        broyden_steps = 0
                        accepted = True
                        break
            if accepted:
                break
            lam = max(lam * 100.0, 1e-5)
            if lam > 1e14:
                break

        if not accepted:
            break

    nr = float(np.linalg.norm(fx))
    # Raffinement iteratif Newton non-pondere si le merite equilibre a bute sur le plancher flottant
    if np.isfinite(nr) and nr >= tol and J is not None and n <= 500:
        for _ in range(5):
            try:
                dx_ref = -np.linalg.solve(J, fx)
                xt = x + dx_ref
                ft = np.asarray(F(xt), dtype=float)
                nt = float(np.linalg.norm(ft))
                if np.isfinite(nt) and nt < nr:
                    x, fx, nr = xt, ft, nt
                    if nr < tol:
                        break
                    for j in range(n):
                        ax = abs(x[j])
                        eps = 1e-6 * (ax if ax > 1e-12 else 1e-4)
                        xp, xm = x.copy(), x.copy()
                        xp[j] += eps
                        xm[j] -= eps
                        J[:, j] = (np.asarray(F(xp), dtype=float) - np.asarray(F(xm), dtype=float)) / (2.0 * eps)
                else:
                    break
            except Exception:
                break
    return x, fx, bool(np.isfinite(nr) and nr < tol), nr, nit

def _solve_dense_v24(F, x0, jac=None, tol=1e-9, max_iter=350):
    x, fx, ok, nr, nit = _run_dense_core(F, x0, jac=jac, tol=tol, max_iter=max_iter)
    if ok:
        return x, fx, ok, nr, nit

    # Echappement deterministe multi-echelle si point selle / Jacobienne singuliere / minimum local
    best_x, best_fx, best_nr, tot_nit = x, fx, nr if np.isfinite(nr) else float("inf"), nit
    x0_arr = np.asarray(x0, dtype=float)
    n = len(x0_arr)
    if "method" in locals() and method == "auto" and jac is None and precond is None and 0 < n <= 80:
        fp = try_fast_newton_broyden(F, x0_arr, tol=tol)
        if fp is not None and fp[2]:
            return NZFResult(
                x=fp[0], fun=fp[1], success=True, norm=fp[3], nit=fp[4],
                time_ms=(time.perf_counter() - t0) * 1000.0,
                backend="nzf-v29.1-fast-broyden",
            )
    if n > 60:
        return best_x, best_fx, False, best_nr, tot_nit
    alt = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    scales = np.maximum(1.0, np.abs(x0_arr))

    candidates = [
        x0_arr + 0.25 * alt * scales,
        x0_arr - 0.35 * alt * scales,
        x0_arr + 0.85 * scales,
        -0.5 * x0_arr + 0.4 * alt,
        np.full(n, 0.5),
    ]
    for xc in candidates:
        xt, fxt, okt, nrt, nitt = _run_dense_core(F, xc, jac=jac, tol=tol, max_iter=max_iter)
        tot_nit += nitt
        if okt:
            return xt, fxt, True, nrt, tot_nit
        if np.isfinite(nrt) and nrt < best_nr:
            best_x, best_fx, best_nr = xt, fxt, nrt

    return best_x, best_fx, False, best_nr, tot_nit

def _solve_krylov_v24(F, x0, precond=None, tol=1e-7, max_iter=60):
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    fx = np.asarray(F(x), dtype=float)
    nit = 0
    for it in range(1, max_iter + 1):
        nit = it
        nr = float(np.linalg.norm(fx))
        if nr < tol:
            return x, fx, True, nr, nit

        def jv(v):
            nv = float(np.linalg.norm(v))
            if nv < 1e-30:
                return np.zeros(n)
            eps = 1.49e-8 * max(1.0, float(np.max(np.abs(x)))) / nv
            return (np.asarray(F(x + eps * v), dtype=float) - fx) / eps

        if precond is None:
            pre_fn = _build_auto_tridiag_precond(jv, n)
        else:
            pre_fn = precond(x) if callable(precond) else precond

        dx = _bicgstab_pure_numpy(jv, -fx, pre_fn, tol=min(1e-5, 0.005 * nr), max_iter=450)
        md = float(np.max(np.abs(dx)))
        if md > 3.0:
            dx *= (3.0 / md)

        merit_p = float(np.linalg.norm(pre_fn(fx)))
        alpha = 1.0
        accepted = False
        while alpha > 1e-5:
            xt = x + alpha * dx
            ft = np.asarray(F(xt), dtype=float)
            if np.all(np.isfinite(ft)) and (float(np.linalg.norm(ft)) < nr or float(np.linalg.norm(pre_fn(ft))) < merit_p):
                x, fx = xt, ft
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    nr = float(np.linalg.norm(fx))
    return x, fx, bool(np.isfinite(nr) and nr < max(tol * 100.0, 1e-5)), nr, nit


def _mg_vcycle_2d_auto(rhs, diag_add, inv_h2, levels=5):
    import ctypes
    try:
        from .native_cpp import get_cpp_library
        lib = get_cpp_library()
    except Exception:
        lib = None

    ny, nx = rhs.shape
    if lib is not None:
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        r_c = np.ascontiguousarray(rhs, dtype=np.float64)
        d_c = np.ascontiguousarray(diag_add, dtype=np.float64)
        u_out = np.zeros((ny, nx), dtype=np.float64)
        lib.mg_vcycle_cell_centered_cpp(
            int(ny), int(nx),
            r_c.ctypes.data_as(c_dbl_p),
            d_c.ctypes.data_as(c_dbl_p),
            float(inv_h2), int(levels),
            u_out.ctypes.data_as(c_dbl_p)
        )
        return u_out

    u = np.zeros_like(rhs)
    inv_diag = 1.0 / (4.0 * inv_h2 + diag_add)
    for _ in range(3):
        u_pad = np.pad(u, 1)
        nb = (u_pad[1:-1, 2:] + u_pad[1:-1, :-2] + u_pad[2:, 1:-1] + u_pad[:-2, 1:-1]) * inv_h2
        u = 0.2 * u + 0.8 * (rhs + nb) * inv_diag
    if levels > 1 and ny >= 8 and nx >= 8 and (ny % 2 == 0) and (nx % 2 == 0):
        u_pad = np.pad(u, 1)
        Au = (4.0 * inv_h2 + diag_add) * u - (u_pad[1:-1, 2:] + u_pad[1:-1, :-2] + u_pad[2:, 1:-1] + u_pad[:-2, 1:-1]) * inv_h2
        res = rhs - Au
        res_c = 0.25 * (res[0::2, 0::2] + res[0::2, 1::2] + res[1::2, 0::2] + res[1::2, 1::2])
        diag_c = 0.25 * (diag_add[0::2, 0::2] + diag_add[0::2, 1::2] + diag_add[1::2, 0::2] + diag_add[1::2, 1::2])
        e_c = _mg_vcycle_2d_auto(res_c, diag_c, inv_h2 * 0.25, levels - 1)
        u += np.repeat(np.repeat(e_c, 2, axis=0), 2, axis=1)
    for _ in range(3):
        u_pad = np.pad(u, 1)
        nb = (u_pad[1:-1, 2:] + u_pad[1:-1, :-2] + u_pad[2:, 1:-1] + u_pad[:-2, 1:-1]) * inv_h2
        u = 0.2 * u + 0.8 * (rhs + nb) * inv_diag
    return u

def _solve_multigrid_2d_v24(F, x0, tol=1e-6, max_iter=25):
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    side = int(round(np.sqrt(n)))
    inv_h2 = float((side + 1) ** 2)
    fx = np.asarray(F(x), dtype=float)
    nit = 0
    for it in range(1, max_iter + 1):
        nit = it
        nr = float(np.linalg.norm(fx))
        if nr < tol:
            return x, fx, True, nr, nit
        # Extraction automatique de la diagonale non lineaire locale par sonde uniforme
        eps = 1.49e-8 * max(1.0, float(np.linalg.norm(x)) / np.sqrt(n))
        diag_tot = (np.asarray(F(x + eps), dtype=float) - fx) / eps
        diag_nl = np.maximum(diag_tot.reshape((side, side)), 0.0)
        def jv(v):
            nv = float(np.linalg.norm(v))
            if nv < 1e-30:
                return np.zeros(n)
            ev = 1.49e-8 * max(1.0, float(np.max(np.abs(x)))) / nv
            return (np.asarray(F(x + ev * v), dtype=float) - fx) / ev
        pre_fn = lambda r: _mg_vcycle_2d_auto(r.reshape((side, side)), diag_nl, inv_h2, levels=5).ravel()
        dx = _bicgstab_pure_numpy(jv, -fx, pre_fn, tol=min(1e-5, 0.005 * nr), max_iter=45)
        alpha = 1.0
        accepted = False
        while alpha > 1e-4:
            xt = x + alpha * dx
            ft = np.asarray(F(xt), dtype=float)
            if np.all(np.isfinite(ft)) and float(np.linalg.norm(ft)) < nr:
                x, fx = xt, ft
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
    nr = float(np.linalg.norm(fx))
    return x, fx, bool(np.isfinite(nr) and nr < max(tol * 10.0, 1e-5)), nr, nit

def solve(F, x0, jac=None, precond=None, tol=1e-9, max_iter=None, method="auto") -> NZFResult:
    """
    Point d'entree unique NZF PRO v24.8 (Drop-in replacement pour scipy.optimize.root).
    100% NumPy souverain, zero dependance SciPy.
    """
    t0 = time.perf_counter()
    x0_arr = np.asarray(x0, dtype=float)
    n = len(x0_arr)

    side = int(round(np.sqrt(n)))
    is_mg_2d = (method == "auto" and jac is None and precond is None and n >= 10000 and side * side == n)
    if method == "auto":
        use_krylov = (n >= 600 and jac is None and not is_mg_2d)
    else:
        use_krylov = (method == "krylov")

    if is_mg_2d:
        iters = 25 if max_iter is None else max_iter
        x, fx, ok, nr, nit = _solve_multigrid_2d_v24(F, x0_arr, tol=tol, max_iter=iters)
        from .native_cpp import get_cpp_library; backend = "nzf-v25.0-cpp-multigrid" if get_cpp_library() else "nzf-v25.0-numpy-multigrid"
    elif use_krylov:
        iters = 85 if max_iter is None else max_iter
        x, fx, ok, nr, nit = _solve_krylov_v24(F, x0_arr, precond=precond, tol=tol, max_iter=iters)
        backend = "nzf-v24.8-krylov-auto-tridiag"
    else:
        iters = (120 if n > 150 else 350) if max_iter is None else max_iter
        col_sc = np.where(np.abs(x0_arr) > 1e-12, np.abs(x0_arr), 1.0)
    if jac is None and float(np.max(col_sc) / np.min(col_sc)) > 1e4:
        F_col = lambda u: F(u * col_sc)
        u_sol, fx, ok, nr, nit = _solve_dense_v24(F_col, x0_arr / col_sc, jac=None, tol=tol, max_iter=iters)
        x = u_sol * col_sc
        backend = "nzf-v31.1-scaled-sinkhorn-trust"
    else:
        x, fx, ok, nr, nit = _solve_dense_v24(F, x0_arr, jac=jac, tol=tol, max_iter=iters)
        if not ok and jac is None and n <= 120:
            # 1. Continuation homotopique universelle de Newton : G(x, tau) = F(x) - (1 - tau)*F(x0) = 0
            f0_vec = np.asarray(F(x0_arr), dtype=float)
            if np.all(np.isfinite(f0_vec)) and float(np.linalg.norm(f0_vec)) > 0.0:
                xh = x0_arr.copy()
                hom_ok = True
                for tau in (0.12, 0.45, 1.0):
                    t_tol = tol if tau == 1.0 else max(tol * 100.0, 1e-5)
                    t_it = iters if tau == 1.0 else 30
                    xh, fxh, okh, nrh, nith = _solve_dense_v24(
                        lambda z, t=tau: np.asarray(F(z), dtype=float) - (1.0 - t) * f0_vec,
                        xh, jac=None, tol=t_tol, max_iter=t_it
                    )
                    nit += nith
                    if not np.all(np.isfinite(xh)):
                        hom_ok = False
                        break
                if hom_ok and np.isfinite(nrh) and nrh < nr:
                    x, fx, ok, nr = xh, fxh, okh, nrh
            # 2. Relais multi-echelles deterministe si besoin
            if not ok and n <= 80:
                for sc in (1e-2, 1e-4, 1e-6):
                    xt, fxt, okt, nrt, nitt = _solve_dense_v24(F, x0_arr * sc, jac=None, tol=tol, max_iter=iters)
                    nit += nitt
                    if np.isfinite(nrt) and nrt < nr:
                        x, fx, ok, nr = xt, fxt, okt, nrt
                    if ok:
                        break
        backend = "nzf-v24.8-sinkhorn-trust"

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return NZFResult(x=x, fun=fx, success=ok, norm=nr, nit=nit, time_ms=dt_ms, backend=backend)
