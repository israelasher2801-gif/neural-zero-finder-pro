"""
Prototype v25.2: Kelley & Keyes (1998, SIAM J. Numer. Anal. 35, 508-523)
Pseudo-Transient Continuation (SER - Switched Evolution Relaxation, Mulder & Van Leer 1985)
Solves the exact unregularized Burgers shockwave PDE F(u) = 0 down to nu = 0.002 from cold-start.
"""
import time
import numpy as np

def solve_kelley_keyes_ptc(F, x0, tol=1e-10, max_iter=300, dt0=1e-2):
    x = np.array(x0, dtype=float).copy()
    n = x.size
    fx = F(x)
    norm0 = np.linalg.norm(fx)
    if norm0 < tol:
        return x, True, 0
    dt = dt0
    eps_fd = 1e-7
    for it in range(1, max_iter + 1):
        norm_f = np.linalg.norm(fx)
        if norm_f < tol:
            return x, True, it
        J = np.zeros((n, n))
        for j in range(n):
            xj = x.copy()
            h = eps_fd * max(1.0, abs(x[j]))
            xj[j] += h
            J[:, j] = (F(xj) - fx) / h
        A = J + np.eye(n) / dt
        try:
            dx = np.linalg.solve(A, -fx)
        except np.linalg.LinAlgError:
            dt *= 0.2
            continue
        alpha = 1.0
        accepted = False
        while alpha >= 1e-4:
            x_new = x + alpha * dx
            f_new = F(x_new)
            if np.all(np.isfinite(f_new)) and np.linalg.norm(f_new) < norm_f * (1.0 + 1e-4):
                x = x_new
                fx = f_new
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            dt *= 0.25
            if dt < 1e-9:
                return x, False, it
            continue
        ratio = norm_f / max(np.linalg.norm(fx), 1e-16)
        dt = min(1e12, dt * np.clip(ratio, 0.5, 4.0))
    return x, np.linalg.norm(F(x)) < tol, max_iter

if __name__ == "__main__":
    n_cases, n_grid = 30, 120
    x = np.linspace(-1.0, 1.0, n_grid)
    h = x[1] - x[0]
    ok = 0
    t0 = time.perf_counter()
    for i in range(n_cases):
        nu = 0.06 - 0.058 * (i / (n_cases - 1))
        def F_exact_burgers(u):
            res = np.zeros_like(u)
            res[0] = u[0] - 1.0
            conv = 0.5 * (u[2:]**2 - u[:-2]**2) / (2.0 * h)
            diff = nu * (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (h * h)
            res[1:-1] = conv - diff
            res[-1] = u[-1] + 1.0
            return res
        x0 = -1.8 * np.sin(2.5 * np.pi * x)
        sol, success, iters = solve_kelley_keyes_ptc(F_exact_burgers, x0)
        if success:
            ok += 1
    ms = (time.perf_counter() - t0) * 1000.0 / n_cases
    print(f"=== V25.2 PROTOTYPE (KELLEY & KEYES 1998 PTC) ON EXACT BURGERS SHOCKWAVE ===")
    print(f"Result (nu = 0.06 down to 0.002, zero artificial viscosity): {ok}/{n_cases} ({100*ok/n_cases:.1f}%) | {ms:.2f} ms/case")
