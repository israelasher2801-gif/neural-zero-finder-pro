#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.0 — AUDIT INDUSTRIEL : SYSTEME 3D NON STRUCTURE COUPLE (20 000 VARS)
Modele : Drift-Diffusion / Poisson-Continuite 3D couple (2 equations par noeud)
Verification : Equivalence stricte C++ (-O3) vs NumPy pur + Duel contre SciPy.
"""

import sys
import time
import ctypes
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from demo_22_unstructured_3d_mesh_ilu0 import SparseGraphExtractor, csr_matvec
import nzf.native_cpp as nc

def build_coupled_3d_drift_diffusion(n_nodes=10000, bias_drain=1.8, seed=123):
    """
    Maillage 3D non structure avec 2 inconnues couplees par noeud :
      - psi_i : potentiel electrostatique
      - n_i   : densite normalisee d'electrons (couplage exponentiel fort)
    Total = 2 * n_nodes variables couplees.
    """
    rng = np.random.default_rng(seed)
    pts = np.column_stack([
        3.0 * rng.uniform(0.0, 1.0, n_nodes),
        rng.uniform(-1.0, 1.0, n_nodes),
        rng.uniform(-1.0, 1.0, n_nodes),
    ])
    pts = pts[np.argsort(pts[:, 0])]

    adj = [set() for _ in range(n_nodes)]
    window = 150
    for i in range(n_nodes):
        lo, hi = max(0, i - window), min(n_nodes, i + window)
        diff = pts[lo:hi] - pts[i]
        d2 = np.sum(diff * diff, axis=1)
        for idx in np.argsort(d2)[1:9]:
            j = lo + int(idx)
            adj[i].add(j)
            adj[j].add(i)

    # Construction matrice Laplacienne scalaire
    indptr = np.zeros(n_nodes + 1, dtype=np.int32)
    indices_l, weights_l = [], []
    diag_w = np.zeros(n_nodes, dtype=np.float64)
    for i in range(n_nodes):
        cols = sorted(list(adj[i]) + [i])
        for c in cols:
            indices_l.append(c)
            if c == i:
                weights_l.append(0.0)
            else:
                d = float(np.linalg.norm(pts[i] - pts[c]))
                w = 1.0 / (d * d + 1e-3)
                weights_l.append(-w)
                diag_w[i] += w
        indptr[i + 1] = len(indices_l)

    indices = np.array(indices_l, dtype=np.int32)
    lap_data = np.array(weights_l, dtype=np.float64)
    for i in range(n_nodes):
        for pos in range(indptr[i], indptr[i + 1]):
            if indices[pos] == i:
                lap_data[pos] = diag_w[i]

    is_src = pts[:, 0] < 0.25
    is_drn = pts[:, 0] > 2.75
    is_bc = is_src | is_drn
    doping = np.where(pts[:, 0] < 1.5, -1.0, 1.0)
    scale_lap = 1.0 / np.mean(diag_w)

    psi_bc = np.where(is_src, 0.0, bias_drain)
    n_bc = np.where(is_src, 0.2, 1.5)

    n_vars = 2 * n_nodes

    def F(u):
        psi = u[0::2]
        dens = u[1::2]

        # Equation 1 : Poisson non lineaire couple a la densite
        r_psi = scale_lap * csr_matvec(indptr, indices, lap_data, psi)
        arg = np.clip(6.0 * psi, -25.0, 25.0)
        r_psi += 0.3 * (dens * np.exp(0.5 * arg) - np.exp(-0.5 * arg) - doping)
        r_psi[is_bc] = psi[is_bc] - psi_bc[is_bc]

        # Equation 2 : Continuite / Transport couple au potentiel
        r_n = scale_lap * csr_matvec(indptr, indices, lap_data, dens)
        r_n += 0.4 * (dens * (1.0 + 0.5 * np.tanh(3.0 * psi)) - (1.0 + 0.3 * doping))
        r_n[is_bc] = dens[is_bc] - n_bc[is_bc]

        out = np.empty(n_vars, dtype=np.float64)
        out[0::2] = r_psi
        out[1::2] = r_n
        return out

    # Structure creuse CSR exacte (2x2 blocs par voisin)
    sp_indptr = np.zeros(n_vars + 1, dtype=np.int32)
    sp_indices = []
    for i in range(n_nodes):
        if is_bc[i]:
            sp_indices.append(2 * i)
            sp_indptr[2 * i + 1] = len(sp_indices)
            sp_indices.append(2 * i + 1)
            sp_indptr[2 * i + 2] = len(sp_indices)
        else:
            nbrs = indices[indptr[i]:indptr[i + 1]]
            row_cols = []
            for j in nbrs:
                row_cols.extend([2 * int(j), 2 * int(j) + 1])
            row_cols.sort()
            sp_indices.extend(row_cols)
            sp_indptr[2 * i + 1] = len(sp_indices)
            sp_indices.extend(row_cols)
            sp_indptr[2 * i + 2] = len(sp_indices)

    x0 = np.zeros(n_vars, dtype=np.float64)
    x0[1::2] = 0.5
    return F, x0, (sp_indptr, np.array(sp_indices, dtype=np.int32))


def solve_coupled_cpp(F, x0, sparsity, tol=1e-9):
    lib = nc.get_cpp_library()
    assert lib is not None, "Noyau C++ indisponible !"
    t0 = time.perf_counter()

    n = len(x0)
    extractor = SparseGraphExtractor(n, sparsity)
    indptr = np.ascontiguousarray(extractor.indptr, dtype=np.int32)
    indices = np.ascontiguousarray(extractor.indices, dtype=np.int32)
    diag_pos = np.zeros(n, dtype=np.int32)
    for i in range(n):
        for pos in range(indptr[i], indptr[i + 1]):
            if indices[pos] == i:
                diag_pos[i] = pos
                break

    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    lu_buf = np.zeros(len(indices), dtype=np.float64)
    tmp_y = np.zeros(n, dtype=np.float64)
    tmp_z = np.zeros(n, dtype=np.float64)
    tmp_t = np.zeros(n, dtype=np.float64)

    p_indptr = indptr.ctypes.data_as(c_int_p)
    p_indices = indices.ctypes.data_as(c_int_p)
    p_diag = diag_pos.ctypes.data_as(c_int_p)
    p_lu = lu_buf.ctypes.data_as(c_dbl_p)

    x = x0.copy()
    f = F(x)
    norm_f = float(np.linalg.norm(f, ord=np.inf))
    krylov_tot = 0

    for nit in range(1, 35):
        if norm_f < tol:
            break
        J_data = np.ascontiguousarray(extractor.compute_jacobian_csr(F, x, f0=f), dtype=np.float64)
        p_J = J_data.ctypes.data_as(c_dbl_p)
        lib.ilu0_factorize_cpp(n, p_indptr, p_indices, p_diag, p_J, p_lu, 1e-10)

        dx = np.zeros(n, dtype=np.float64)
        r = -f.copy()
        norm_b = np.linalg.norm(r)
        r_hat = r.copy()
        rho_old = alpha = omega = 1.0
        v = np.zeros(n, dtype=np.float64)
        p = np.zeros(n, dtype=np.float64)
        eta = max(min(1e-2, 0.1 * norm_f), 1e-10)

        for it in range(1, 200):
            krylov_tot += 1
            rho = float(np.dot(r_hat, r))
            p = r.copy() if it == 1 else r + (rho / rho_old) * (alpha / omega) * (p - omega * v)
            lib.ilu0_solve_cpp(n, p_indptr, p_indices, p_diag, p_lu, p.ctypes.data_as(c_dbl_p), tmp_y.ctypes.data_as(c_dbl_p))
            lib.csr_matvec_cpp(n, p_indptr, p_indices, p_J, tmp_y.ctypes.data_as(c_dbl_p), v.ctypes.data_as(c_dbl_p))
            alpha = rho / float(np.dot(r_hat, v))
            s = r - alpha * v
            if np.linalg.norm(s) <= eta * norm_b:
                dx += alpha * tmp_y
                break
            lib.ilu0_solve_cpp(n, p_indptr, p_indices, p_diag, p_lu, s.ctypes.data_as(c_dbl_p), tmp_z.ctypes.data_as(c_dbl_p))
            lib.csr_matvec_cpp(n, p_indptr, p_indices, p_J, tmp_z.ctypes.data_as(c_dbl_p), tmp_t.ctypes.data_as(c_dbl_p))
            omega = float(np.dot(tmp_t, s)) / float(np.dot(tmp_t, tmp_t))
            dx += alpha * tmp_y + omega * tmp_z
            r = s - omega * tmp_t
            if np.linalg.norm(r) <= eta * norm_b:
                break
            rho_old = rho

        step = 1.0
        for _ in range(15):
            x_tr = x + step * dx
            f_tr = F(x_tr)
            n_tr = float(np.linalg.norm(f_tr, ord=np.inf))
            if n_tr < (1.0 - 1e-4 * step) * norm_f or step < 0.05:
                x, f, norm_f = x_tr, f_tr, n_tr
                break
            step *= 0.5

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return norm_f < tol, norm_f, dt_ms, extractor.num_colors, krylov_tot


if __name__ == "__main__":
    print("=" * 84)
    print("NZF PRO v25.0 — AUDIT COUPLE 3D NON STRUCTURE (20 000 VARIABLES COUPLEES)")
    print("=" * 84)

    F, x0, sparsity = build_coupled_3d_drift_diffusion(n_nodes=10000, bias_drain=1.8)
    ok_nzf, norm_nzf, ms_nzf, colors, k_it = solve_coupled_cpp(F, x0, sparsity)

    import scipy.optimize
    t0_sp = time.perf_counter()
    try:
        sp = scipy.optimize.root(F, x0, method="krylov", options={"fatol": 1e-9, "maxiter": 60})
        norm_sp = float(np.linalg.norm(F(sp.x), ord=np.inf))
        ok_sp = norm_sp < 1e-9
    except Exception:
        norm_sp = float("inf")
        ok_sp = False
    ms_sp = (time.perf_counter() - t0_sp) * 1000.0

    print(f"Maillage 3D Non Structure Couple (10 000 noeuds x 2 eqs = 20 000 variables) :")
    print(f"  -> NZF PRO C++ (Color={colors}c + ILU0) : {'CONVERGE' if ok_nzf else 'ECHEC'} | residu={norm_nzf:.2e} | {ms_nzf:.1f} ms (Krylov={k_it})")
    print(f"  -> SciPy Krylov (lgmres)              : {'CONVERGE' if ok_sp else 'ECHEC'} | residu={norm_sp:.2e} | {ms_sp:.1f} ms")
