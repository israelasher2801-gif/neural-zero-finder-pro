import sys, time, numpy as np
from dataclasses import dataclass
from nzf_v24_core import v24_fast_equilibrated_solver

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

def _bicgstab_pure_numpy(matvec, b, precond, tol=1e-7, max_iter=200):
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

def _solve_dense_v24(F, x0, jac=None, tol=1e-9, max_iter=350):
    x = np.asarray(x0, dtype=float).copy()
    n = len(x)
    fx = np.asarray(F(x), dtype=float)
    lam = 1e-11
    nit = 0
    for it in range(1, max_iter + 1):
        nit = it
        nr = float(np.linalg.norm(fx))
        if nr < tol:
            return x, fx, True, nr, nit
        if jac is not None:
            J = np.asarray(jac(x), dtype=float)
        else:
            J = np.empty((n, n), dtype=float)
            for j in range(n):
                eps = 1.49e-8 * max(1.0, abs(x[j]))
                xp = x.copy()
                xp[j] += eps
                J[:, j] = (np.asarray(F(xp), dtype=float) - fx) / eps

        # Equilibrage Sinkhorn-Ruiz double (lignes + colonnes)
        rs = np.maximum(np.max(np.abs(J), axis=1), 1e-15)
        cs = np.maximum(np.max(np.abs(J), axis=0), 1e-15)
        Js = (J / rs[:, None]) / cs[None, :]
        fs = fx / rs
        merit_c = float(np.linalg.norm(fs))

        accepted = False
        for _ in range(14):
            if lam <= 1e-11:
                try:
                    dy = -np.linalg.solve(Js, fs)
                except np.linalg.LinAlgError:
                    lam = 1e-7
                    continue
            else:
                dy = -np.linalg.solve(Js.T @ Js + lam * np.eye(n), Js.T @ fs)

            md = float(np.max(np.abs(dy)))
            if md > 6.0:
                dy *= (6.0 / md)
            dx = dy / cs

            alpha = 1.0
            while alpha > 1e-7:
                xt = x + alpha * dx
                ft = np.asarray(F(xt), dtype=float)
                if np.all(np.isfinite(ft)) and (float(np.linalg.norm(ft / rs)) < merit_c or float(np.linalg.norm(ft)) < nr):
                    x, fx = xt, ft
                    lam = max(lam * 0.15, 1e-13)
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                break
            lam *= 10.0
        if not accepted:
            break
    nr = float(np.linalg.norm(fx))
    return x, fx, bool(np.isfinite(nr) and nr < max(tol * 100.0, 1e-6)), nr, nit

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
            eps = 1.49e-8 * max(1.0, float(np.linalg.norm(x))) / nv
            return (np.asarray(F(x + eps * v), dtype=float) - fx) / eps

        if precond is None:
            # Preconditionneur diagonal de sondage rapide
            probe = np.ones(n, dtype=float)
            diag_est = np.abs(jv(probe))
            inv_d = 1.0 / np.maximum(diag_est, 1.0)
            pre_fn = lambda r: inv_d * r
        else:
            pre_fn = precond(x) if callable(precond) else precond

        dx = _bicgstab_pure_numpy(jv, -fx, pre_fn, tol=min(1e-4, 0.02 * nr), max_iter=200)
        md = float(np.max(np.abs(dx)))
        if md > 3.0:
            dx *= (3.0 / md)

        alpha = 1.0
        accepted = False
        while alpha > 1e-5:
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
    return x, fx, bool(np.isfinite(nr) and nr < max(tol * 100.0, 1e-5)), nr, nit

def solve(F, x0, jac=None, precond=None, tol=1e-9, max_iter=None, method="auto") -> NZFResult:
    """
    Point d'entree unique NZF PRO v24.8 (Drop-in replacement pour scipy.optimize.root).
    100% NumPy souverain, zero dependance SciPy.
    """
    t0 = time.perf_counter()
    x0_arr = np.asarray(x0, dtype=float)
    n = len(x0_arr)

    if method == "auto":
        use_krylov = (n >= 600 and jac is None)
    else:
        use_krylov = (method == "krylov")

    if use_krylov:
        iters = 60 if max_iter is None else max_iter
        x, fx, ok, nr, nit = _solve_krylov_v24(F, x0_arr, precond=precond, tol=tol, max_iter=iters)
        backend = "nzf-v24.8-krylov-bicgstab"
    elif jac is None and n < 60:
        iters = 450 if max_iter is None else max_iter
        x = v24_fast_equilibrated_solver(F, x0_arr, tol=tol, max_iter=iters)
        fx = np.asarray(F(x), dtype=float)
        nr = float(np.linalg.norm(fx))
        ok = bool(np.isfinite(nr) and nr < max(tol * 100.0, 1e-6))
        nit = iters
        backend = "nzf-v24.8-core-master"
    else:
        iters = 350 if max_iter is None else max_iter
        x, fx, ok, nr, nit = _solve_dense_v24(F, x0_arr, jac=jac, tol=tol, max_iter=iters)
        backend = "nzf-v24.8-sinkhorn-trust"

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return NZFResult(x=x, fun=fx, success=ok, norm=nr, nit=nit, time_ms=dt_ms, backend=backend)
