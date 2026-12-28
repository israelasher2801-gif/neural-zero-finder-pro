with open("nzf/solver.py", "r", encoding="utf-8") as f:
    src = f.read()

mg_code = """
def _mg_vcycle_2d_auto(rhs, diag_add, inv_h2, levels=5):
    ny, nx = rhs.shape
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
            ev = 1.49e-8 * max(1.0, float(np.linalg.norm(x))) / nv
            return (np.asarray(F(x + ev * v), dtype=float) - fx) / ev
        pre_fn = lambda r: _mg_vcycle_2d_auto(r.reshape((side, side)), diag_nl, inv_h2, levels=5).ravel()
        dx = _bicgstab_pure_numpy(jv, -fx, pre_fn, tol=min(1e-4, 0.02 * nr), max_iter=45)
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
"""

src = src.replace("def solve(", mg_code + "\ndef solve(")
old_route = """    if method == "auto":
        use_krylov = (n >= 600 and jac is None)
    else:
        use_krylov = (method == "krylov")

    if use_krylov:"""

new_route = """    side = int(round(np.sqrt(n)))
    is_mg_2d = (method == "auto" and jac is None and precond is None and n >= 10000 and side * side == n)
    if method == "auto":
        use_krylov = (n >= 600 and jac is None and not is_mg_2d)
    else:
        use_krylov = (method == "krylov")

    if is_mg_2d:
        iters = 25 if max_iter is None else max_iter
        x, fx, ok, nr, nit = _solve_multigrid_2d_v24(F, x0_arr, tol=tol, max_iter=iters)
        backend = "nzf-v24.8-multigrid-vcycle"
    elif use_krylov:"""

assert old_route in src
src = src.replace(old_route, new_route)
with open("nzf/solver.py", "w", encoding="utf-8") as f:
    f.write(src)
