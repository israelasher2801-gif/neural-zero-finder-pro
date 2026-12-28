with open("nzf/solver.py", "r", encoding="utf-8") as f:
    src = f.read()

old_head = "from dataclasses import dataclass"
new_head = "from dataclasses import dataclass\nfrom nzf_v24_core import v24_fast_equilibrated_solver"

old_branch = """    if use_krylov:
        iters = 60 if max_iter is None else max_iter
        x, fx, ok, nr, nit = _solve_krylov_v24(F, x0_arr, precond=precond, tol=tol, max_iter=iters)
        backend = "nzf-v24.8-krylov-bicgstab"
    else:
        iters = 350 if max_iter is None else max_iter
        x, fx, ok, nr, nit = _solve_dense_v24(F, x0_arr, jac=jac, tol=tol, max_iter=iters)
        backend = "nzf-v24.8-sinkhorn-trust\""""

new_branch = """    if use_krylov:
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
        backend = "nzf-v24.8-sinkhorn-trust\""""

assert old_head in src and old_branch in src
src = src.replace(old_head, new_head).replace(old_branch, new_branch)
with open("nzf/solver.py", "w", encoding="utf-8") as f:
    f.write(src)
