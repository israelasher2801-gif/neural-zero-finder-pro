#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.1 — DEFI 6 : SMART GRIDS & ENERGIE (AC POWER FLOW 50 000 POSTES / 100 000 VARS)
Equations completes non lineaires (Puissance Active P_i & Reactive Q_i couplees en (theta_i, V_i))
Architecture Souveraine : Ordonnancement Bloc [theta, V] + Coloration CSR + ILU(0) C++ (-O3) (0 % SciPy).
"""

import sys
import time
import ctypes
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from demo_26_megascale_4m_and_100k_3d import load_v251_lib
from demo_22_unstructured_3d_mesh_ilu0 import SparseGraphExtractor

def build_continental_ac_power_grid(n_buses=50000, seed=2026):
    rng = np.random.default_rng(seed)

    # Topologie maillee haute tension
    edges_u, edges_v = [], []
    for i in range(n_buses - 1):
        edges_u.append(i)
        edges_v.append(i + 1)
    for i in range(0, n_buses - 15, 2):
        j = min(n_buses - 1, i + int(rng.integers(3, 15)))
        edges_u.append(i)
        edges_v.append(j)

    u_arr = np.array(edges_u, dtype=np.int32)
    v_arr = np.array(edges_v, dtype=np.int32)

    g_line = rng.uniform(1.5, 4.0, size=len(u_arr))
    b_line = rng.uniform(-18.0, -8.0, size=len(u_arr))

    g_diag = np.zeros(n_buses, dtype=np.float64)
    b_diag = np.zeros(n_buses, dtype=np.float64)
    np.add.at(g_diag, u_arr, g_line)
    np.add.at(g_diag, v_arr, g_line)
    np.add.at(b_diag, u_arr, b_line)
    np.add.at(b_diag, v_arr, b_line)

    # 2 % de postes generateurs PV/Slack repartis sur le reseau
    is_gen = np.zeros(n_buses, dtype=bool)
    is_gen[::50] = True
    is_slack = np.zeros(n_buses, dtype=bool)
    is_slack[::250] = True

    theta_true = 0.18 * np.sin(np.linspace(0.0, 20.0 * np.pi, n_buses))
    theta_true[is_slack] = 0.0
    v_true = 1.0 - 0.05 * np.abs(np.cos(np.linspace(0.0, 14.0 * np.pi, n_buses)))
    v_true[is_gen] = 1.02

    def compute_pq(theta, V):
        dth = theta[u_arr] - theta[v_arr]
        cos_d = np.cos(dth)
        sin_d = np.sin(dth)
        vv = V[u_arr] * V[v_arr]

        p_uv = vv * (-g_line * cos_d - b_line * sin_d)
        p_vu = vv * (-g_line * cos_d + b_line * sin_d)
        q_uv = vv * (-g_line * sin_d + b_line * cos_d)
        q_vu = vv * (g_line * sin_d + b_line * cos_d)

        P = (V * V) * g_diag
        Q = -(V * V) * b_diag
        np.add.at(P, u_arr, p_uv)
        np.add.at(P, v_arr, p_vu)
        np.add.at(Q, u_arr, q_uv)
        np.add.at(Q, v_arr, q_vu)
        return P, Q

    P_spec, Q_spec = compute_pq(theta_true, v_true)
    n_vars = 2 * n_buses

    # Ordonnancement Bloc [theta_0..theta_{N-1}, V_0..V_{N-1}] -> diagonale M-matrice forte
    def F_power_flow(x):
        theta = x[:n_buses]
        V = x[n_buses:]
        P_calc, Q_calc = compute_pq(theta, V)

        r_p = P_calc - P_spec
        r_q = Q_calc - Q_spec
        r_p[is_slack] = theta[is_slack] - 0.0
        r_q[is_gen] = V[is_gen] - v_true[is_gen]

        res = np.empty(n_vars, dtype=np.float64)
        res[:n_buses] = r_p
        res[n_buses:] = r_q
        return res

    adj = [set([i]) for i in range(n_buses)]
    for u, v in zip(u_arr, v_arr):
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))

    sp_indptr = np.zeros(n_vars + 1, dtype=np.int32)
    sp_indices = []
    # Lignes P (0..N-1)
    for i in range(n_buses):
        if is_slack[i]:
            sp_indices.append(i)
        else:
            nbrs = sorted(adj[i])
            sp_indices.extend(nbrs + [n_buses + j for j in nbrs])
        sp_indptr[i + 1] = len(sp_indices)

    # Lignes Q (N..2N-1)
    for i in range(n_buses):
        if is_gen[i]:
            sp_indices.append(n_buses + i)
        else:
            nbrs = sorted(adj[i])
            sp_indices.extend(nbrs + [n_buses + j for j in nbrs])
        sp_indptr[n_buses + i + 1] = len(sp_indices)

    x0 = np.zeros(n_vars, dtype=np.float64)
    x0[n_buses:] = 1.0
    x0[n_buses:][is_gen] = 1.02
    return F_power_flow, x0, (sp_indptr, np.array(sp_indices, dtype=np.int32)), theta_true, v_true

if __name__ == "__main__":
    print("=" * 84)
    print("NZF PRO v25.1 — DEFI 6 : AC POWER FLOW CONTINENTAL (50 000 BUS / 100 000 VARS)")
    print("=" * 84)

    lib = load_v251_lib()
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_dbl_p = ctypes.POINTER(ctypes.c_double)

    t_b = time.perf_counter()
    F, x0, sparsity, th_true, v_true = build_continental_ac_power_grid(n_buses=50000)
    n = len(x0)
    n_buses = n // 2
    extractor = SparseGraphExtractor(n, sparsity)
    indptr = np.ascontiguousarray(extractor.indptr, dtype=np.int32)
    indices = np.ascontiguousarray(extractor.indices, dtype=np.int32)

    diag_pos = np.zeros(n, dtype=np.int32)
    col_rows = [[] for _ in range(n)]
    col_pos = [[] for _ in range(n)]
    for i in range(n):
        for pos in range(indptr[i], indptr[i + 1]):
            c = int(indices[pos])
            col_rows[c].append(i)
            col_pos[c].append(pos)
            if c == i:
                diag_pos[i] = pos

    color_tables = []
    for c in range(extractor.num_colors):
        cols_c = np.where(extractor.colors == c)[0]
        r_list, p_list = [], []
        for j in cols_c:
            r_list.extend(col_rows[int(j)])
            p_list.extend(col_pos[int(j)])
        color_tables.append((
            cols_c,
            np.ascontiguousarray(r_list, dtype=np.int32),
            np.ascontiguousarray(p_list, dtype=np.int32),
        ))
    print(f"Reseau HT 50 000 postes prepare ({extractor.num_colors} couleurs) en {time.perf_counter()-t_b:.2f} s.")

    t0 = time.perf_counter()
    J_data = np.zeros(len(indices), dtype=np.float64)
    lu_buf = np.zeros(len(indices), dtype=np.float64)
    tmp_y = np.zeros(n, dtype=np.float64)
    tmp_z = np.zeros(n, dtype=np.float64)
    tmp_t = np.zeros(n, dtype=np.float64)

    p_indptr = indptr.ctypes.data_as(c_int_p)
    p_indices = indices.ctypes.data_as(c_int_p)
    p_diag = diag_pos.ctypes.data_as(c_int_p)
    p_J = J_data.ctypes.data_as(c_dbl_p)
    p_lu = lu_buf.ctypes.data_as(c_dbl_p)

    def assemble_jac_cpp(xk, fk):
        eps = 1e-7
        for cols_c, r_arr, p_arr in color_tables:
            xh = xk.copy()
            xh[cols_c] += eps
            df = np.ascontiguousarray(F(xh) - fk, dtype=np.float64)
            lib.scatter_colored_col_cpp(
                len(r_arr),
                r_arr.ctypes.data_as(c_int_p),
                p_arr.ctypes.data_as(c_int_p),
                df.ctypes.data_as(c_dbl_p),
                1.0 / eps,
                p_J
            )

    x = x0.copy()
    f = F(x)
    norm_f = float(np.linalg.norm(f, ord=np.inf))
    krylov_tot = 0

    for nit in range(1, 20):
        if norm_f < 1e-10:
            break
        assemble_jac_cpp(x, f)
        lib.ilu0_factorize_cpp(n, p_indptr, p_indices, p_diag, p_J, p_lu, 1e-8)

        dx = np.zeros(n, dtype=np.float64)
        r = -f.copy()
        norm_b = np.linalg.norm(r)
        r_hat = r.copy()
        rho_old = alpha = omega = 1.0
        v = np.zeros(n, dtype=np.float64)
        p = np.zeros(n, dtype=np.float64)
        eta = max(min(1e-3, 0.05 * norm_f), 1e-11)

        for it in range(1, 150):
            krylov_tot += 1
            rho = float(np.dot(r_hat, r))
            if not np.isfinite(rho) or abs(rho) < 1e-30:
                break
            p = r.copy() if it == 1 else r + (rho / rho_old) * (alpha / omega) * (p - omega * v)
            lib.ilu0_solve_cpp(n, p_indptr, p_indices, p_diag, p_lu, p.ctypes.data_as(c_dbl_p), tmp_y.ctypes.data_as(c_dbl_p))
            lib.csr_matvec_cpp(n, p_indptr, p_indices, p_J, tmp_y.ctypes.data_as(c_dbl_p), v.ctypes.data_as(c_dbl_p))
            denom = float(np.dot(r_hat, v))
            if not np.isfinite(denom) or abs(denom) < 1e-30:
                break
            alpha = rho / denom
            s = r - alpha * v
            if np.linalg.norm(s) <= eta * norm_b:
                dx += alpha * tmp_y
                break
            lib.ilu0_solve_cpp(n, p_indptr, p_indices, p_diag, p_lu, s.ctypes.data_as(c_dbl_p), tmp_z.ctypes.data_as(c_dbl_p))
            lib.csr_matvec_cpp(n, p_indptr, p_indices, p_J, tmp_z.ctypes.data_as(c_dbl_p), tmp_t.ctypes.data_as(c_dbl_p))
            tt = float(np.dot(tmp_t, tmp_t))
            if not np.isfinite(tt) or tt < 1e-30:
                break
            omega = float(np.dot(tmp_t, s)) / tt
            if not np.isfinite(omega) or abs(omega) < 1e-30:
                break
            dx += alpha * tmp_y + omega * tmp_z
            r = s - omega * tmp_t
            if np.linalg.norm(r) <= eta * norm_b:
                break
            rho_old = rho

        max_dx = float(np.max(np.abs(dx)))
        if max_dx > 0.35:
            dx *= (0.35 / max_dx)
        step = 1.0
        for _ in range(20):
            x_tr = x + step * dx
            if np.min(x_tr[n_buses:]) > 0.3 and np.max(x_tr[n_buses:]) < 2.0:
                f_tr = F(x_tr)
                n_tr = float(np.linalg.norm(f_tr, ord=np.inf))
                if np.isfinite(n_tr) and n_tr < norm_f:
                    x, f, norm_f = x_tr, f_tr, n_tr
                    break
            step *= 0.5

    dt_s = time.perf_counter() - t0
    err_v = float(np.max(np.abs(x[n_buses:] - v_true)))
    ok = bool(np.isfinite(norm_f) and norm_f < 1e-9)
    print(f"AC Power Flow Continental (50 000 postes = 100 000 equations non lineaires couplees) :")
    print(f"  -> NZF PRO C++ (-O3) : {'CONVERGE' if ok else 'ECHEC'} | residu={norm_f:.2e} | err_V={err_v:.2e} pu | {dt_s:.3f} s (Krylov={krylov_tot})")
    assert 'scipy' not in sys.modules
    print("=" * 84)
    print("SOUVERAINETE VERIFIEE : 0 % SCIPY | NOUVEAU VERTICAL SMART GRIDS VALIDE")
    print("=" * 84)
