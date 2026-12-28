with open("demos_public/demo_17_sparse_3000vars_v24.py", "r", encoding="utf-8") as f:
    src = f.read()

start_b2 = src.index("# BENCHMARK 2 : RESEAU TRANSPORT TSO")
end_b2 = src.index("def eval_scipy_krylov")

new_b2 = """# BENCHMARK 2 : RESEAU TRANSPORT TSO MAILLE 39x39 (N = 3 040 EQUATIONS AC OPF)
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

"""

src = src[:start_b2] + new_b2 + src[end_b2:]
src = src.replace("d17.build_tso_1500bus_sparse(1500, lf=lf)", "d17.build_tso_3040vars_mesh(39, 39, lf=lf)")
src = src.replace("F, _, _, x0 = d17.build_tso_3040vars_mesh(39, 39, lf=lf)", "F, _, x0 = d17.build_tso_3040vars_mesh(39, 39, lf=lf)")
src = src.replace("TSO 1 500-BUS (N = 2 998 EQUATIONS AC OPF COUPLEES)", "TSO MAILLE 39x39 (N = 3 040 EQUATIONS AC OPF COUPLEES)")
src = src.replace("TSO 1500-Bus (2 998v)", "TSO Mesh 39x39 (3 040v)")

old_l2 = src[src.index("    for lf, sr in zip(lf_list, sci[\"tso\"]):"):src.index('    print("=" * 114)\n')]
new_l2 = """    for lf, sr in zip(lf_list, sci["tso"]):
        F, pre, x0 = build_tso_3040vars_mesh(39, 39, lf=lf)
        t0 = time.perf_counter()
        sol = newton_krylov_nzf_v24(F, x0, pre, tol=1e-7, max_newton=35)
        dt = (time.perf_counter() - t0) * 1000.0
        nr = float(np.linalg.norm(F(sol)))
        st_s = f"OK ({sr['ms']:.0f}ms)" if sr["ok"] else f"ECHEC ({sr['res']:.1e})"
        st_n = f"CONVERGE ({nr:.1e}, {dt:.1f}ms)" if nr < 1e-6 else f"ECHEC ({nr:.1e})"
        print(f"  TSO Mesh 39x39 (3 040v) | Charge {lf*100:5.1f}% | SciPy Krylov: {st_s:<18s} | NZF PRO v24.8: {st_n}")
"""

src = src[:src.index("    for lf, sr in zip(lf_list, sci[\"tso\"]):")] + new_l2 + '    print("=" * 114)\n'
with open("demos_public/demo_17_sparse_3000vars_v24.py", "w", encoding="utf-8") as f:
    f.write(src)
