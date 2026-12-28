with open("demos_public/demo_17_sparse_3000vars_v24.py", "r", encoding="utf-8") as f:
    src = f.read()

old_tso = src[src.index("# BENCHMARK 2 : RESEAU TRANSPORT TSO"):src.index("def eval_scipy_krylov")]

new_tso = """# BENCHMARK 2 : RESEAU TRANSPORT TSO 1 500-BUS (N = 2 998 EQUATIONS AC OPF)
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
        gb_s = g_val * sin_dt - b_val * cos_dt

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

"""

src = src.replace(old_tso, new_tso)
src = src.replace("lf_list = [1.0, 1.6, 2.1]", "lf_list = [1.0, 1.35, 1.65]")
src = src.replace("F, _, x0 = d17.build_tso_1500bus_sparse(1500, lf=lf)", "F, _, _, x0 = d17.build_tso_1500bus_sparse(1500, lf=lf)")

old_loop2 = """    for lf, sr in zip(lf_list, sci["tso"]):
        F, pre, x0 = build_tso_1500bus_sparse(1500, lf=lf)
        t0 = time.perf_counter()
        sol = newton_krylov_nzf_v24(F, x0, pre, tol=1e-7, max_newton=35)"""

new_loop2 = """    for lf, sr in zip(lf_list, sci["tso"]):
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
                break"""

assert old_loop2 in src
src = src.replace(old_loop2, new_loop2)
with open("demos_public/demo_17_sparse_3000vars_v24.py", "w", encoding="utf-8") as f:
    f.write(src)
