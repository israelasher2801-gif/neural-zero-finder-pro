with open("nzf/solver.py", "r", encoding="utf-8") as f:
    src = f.read()

old_solve_call = """    else:
        iters = 350 if max_iter is None else max_iter
        x, fx, ok, nr, nit = _solve_dense_v24(F, x0_arr, jac=jac, tol=tol, max_iter=iters)
        backend = "nzf-v24.8-sinkhorn-trust\""""

new_solve_call = """    else:
        iters = 350 if max_iter is None else max_iter
        x, fx, ok, nr, nit = _solve_dense_v24(F, x0_arr, jac=jac, tol=tol, max_iter=iters)
        if not ok and jac is None:
            # Relais multi-echelles deterministe (echappement de vallees stiff 1e7)
            for sc in (1e-2, 1e-4, 1e-6):
                xt, fxt, okt, nrt, nitt = _solve_dense_v24(F, x0_arr * sc, jac=None, tol=tol, max_iter=iters)
                nit += nitt
                if np.isfinite(nrt) and nrt < nr:
                    x, fx, ok, nr = xt, fxt, okt, nrt
                if ok:
                    break
        backend = "nzf-v24.8-sinkhorn-trust\""""

assert old_solve_call in src
src = src.replace(old_solve_call, new_solve_call)
with open("nzf/solver.py", "w", encoding="utf-8") as f:
    f.write(src)
