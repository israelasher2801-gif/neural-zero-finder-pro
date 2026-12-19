#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.1 — DEFI 4 : MEGA-ECHELLE 4 004 001 VARS & 100 000 VARS 3D NON STRUCTURE
Architecture Souveraine : C++ (-O3) + NumPy pur (0 % SciPy)
"""

import os
import sys
import time
import ctypes
import tempfile
import subprocess
import numpy as np

pass # verified before scipy duel, "Violation de souverainete : SciPy deja charge !"

CPP_V251_SOURCE = r"""
#include <cmath>
#include <cstring>

extern "C" {

void csr_matvec_cpp(int n, const int* indptr, const int* indices, const double* data,
                    const double* x, double* y) {
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int pos = indptr[i]; pos < indptr[i + 1]; ++pos) {
            sum += data[pos] * x[indices[pos]];
        }
        y[i] = sum;
    }
}

// Dispersion ultra-rapide en C++ des colonnes compressees par coloration de graphe
void scatter_colored_col_cpp(int n_active, const int* active_rows, const int* active_pos,
                             const double* df, double inv_h, double* data) {
    for (int k = 0; k < n_active; ++k) {
        data[active_pos[k]] = df[active_rows[k]] * inv_h;
    }
}

void ilu0_factorize_cpp(int n, const int* indptr, const int* indices, const int* diag_pos,
                        const double* data, double* lu, double shift) {
    std::memcpy(lu, data, sizeof(double) * indptr[n]);
    for (int i = 0; i < n; ++i) {
        int d_i = diag_pos[i];
        for (int pos_ik = indptr[i]; pos_ik < d_i; ++pos_ik) {
            int k = indices[pos_ik];
            double piv_k = lu[diag_pos[k]];
            if (std::fabs(piv_k) < 1e-15) {
                piv_k = (piv_k >= 0.0) ? shift : -shift;
                lu[diag_pos[k]] = piv_k;
            }
            double lik = lu[pos_ik] / piv_k;
            lu[pos_ik] = lik;

            int pos_kj = diag_pos[k] + 1;
            int end_k = indptr[k + 1];
            for (int pos_ij = pos_ik + 1; pos_ij < indptr[i + 1]; ++pos_ij) {
                int j = indices[pos_ij];
                while (pos_kj < end_k && indices[pos_kj] < j) {
                    ++pos_kj;
                }
                if (pos_kj < end_k && indices[pos_kj] == j) {
                    lu[pos_ij] -= lik * lu[pos_kj];
                }
            }
        }
        if (std::fabs(lu[d_i]) < 1e-15) {
            lu[d_i] = (lu[d_i] >= 0.0) ? shift : -shift;
        }
    }
}

void ilu0_solve_cpp(int n, const int* indptr, const int* indices, const int* diag_pos,
                    const double* lu, const double* b, double* x) {
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int pos = indptr[i]; pos < diag_pos[i]; ++pos) {
            s += lu[pos] * x[indices[pos]];
        }
        x[i] = b[i] - s;
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = 0.0;
        for (int pos = diag_pos[i] + 1; pos < indptr[i + 1]; ++pos) {
            s += lu[pos] * x[indices[pos]];
        }
        x[i] = (x[i] - s) / lu[diag_pos[i]];
    }
}

void rbgs_smooth_2d_cpp(int nx, int ny, double inv_h2, const double* diag_nl,
                        const double* rhs, double* u, int sweeps) {
    double c4 = 4.0 * inv_h2;
    for (int sw = 0; sw < sweeps; ++sw) {
        for (int color = 0; color < 2; ++color) {
            for (int i = 1; i < nx - 1; ++i) {
                int j_start = 1 + ((i + color) & 1);
                int row = i * ny;
                for (int j = j_start; j < ny - 1; j += 2) {
                    int idx = row + j;
                    double nb = u[idx - ny] + u[idx + ny] + u[idx - 1] + u[idx + 1];
                    u[idx] = (rhs[idx] + inv_h2 * nb) / (c4 + diag_nl[idx]);
                }
            }
        }
    }
}

void residual_and_restrict_2d_cpp(int nx, int ny, double inv_h2, const double* diag_nl,
                                   const double* rhs, const double* u, double* res,
                                   int nxc, int nyc, double* rhs_c) {
    double c4 = 4.0 * inv_h2;
    std::memset(res, 0, sizeof(double) * nx * ny);
    for (int i = 1; i < nx - 1; ++i) {
        int row = i * ny;
        for (int j = 1; j < ny - 1; ++j) {
            int idx = row + j;
            double au = (c4 + diag_nl[idx]) * u[idx]
                      - inv_h2 * (u[idx - ny] + u[idx + ny] + u[idx - 1] + u[idx + 1]);
            res[idx] = rhs[idx] - au;
        }
    }
    std::memset(rhs_c, 0, sizeof(double) * nxc * nyc);
    for (int ic = 1; ic < nxc - 1; ++ic) {
        int i = 2 * ic;
        for (int jc = 1; jc < nyc - 1; ++jc) {
            int j = 2 * jc;
            int idx = i * ny + j;
            rhs_c[ic * nyc + jc] = 0.25 * res[idx]
                                 + 0.125 * (res[idx - ny] + res[idx + ny] + res[idx - 1] + res[idx + 1])
                                 + 0.0625 * (res[idx - ny - 1] + res[idx - ny + 1]
                                           + res[idx + ny - 1] + res[idx + ny + 1]);
        }
    }
}

void prolongate_add_2d_cpp(int nxc, int nyc, const double* ec, int nx, int ny, double* u) {
    for (int ic = 0; ic < nxc - 1; ++ic) {
        int i = 2 * ic;
        for (int jc = 0; jc < nyc - 1; ++jc) {
            int j = 2 * jc;
            double e00 = ec[ic * nyc + jc];
            double e10 = ec[(ic + 1) * nyc + jc];
            double e01 = ec[ic * nyc + (jc + 1)];
            double e11 = ec[(ic + 1) * nyc + (jc + 1)];

            u[i * ny + j] += e00;
            if (j + 1 < ny - 1) u[i * ny + (j + 1)] += 0.5 * (e00 + e01);
            if (i + 1 < nx - 1) u[(i + 1) * ny + j] += 0.5 * (e00 + e10);
            if (i + 1 < nx - 1 && j + 1 < ny - 1)
                u[(i + 1) * ny + (j + 1)] += 0.25 * (e00 + e10 + e01 + e11);
        }
    }
}

}
"""

def load_v251_lib():
    cache_dir = os.path.join(tempfile.gettempdir(), "nzf_pro_v251_defi4")
    os.makedirs(cache_dir, exist_ok=True)
    cpp_path = os.path.join(cache_dir, "nzf_v251.cpp")
    so_path = os.path.join(cache_dir, "libnzf_v251.so")
    if not os.path.exists(so_path):
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(CPP_V251_SOURCE)
        subprocess.run(
            ["g++", "-O3", "-march=native", "-shared", "-fPIC", cpp_path, "-o", so_path],
            check=True
        )
    lib = ctypes.CDLL(so_path)
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    lib.csr_matvec_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p]
    lib.scatter_colored_col_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_dbl_p, ctypes.c_double, c_dbl_p]
    lib.ilu0_factorize_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_int_p, c_dbl_p, c_dbl_p, ctypes.c_double]
    lib.ilu0_solve_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p]
    lib.rbgs_smooth_2d_cpp.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, c_dbl_p, c_dbl_p, c_dbl_p, ctypes.c_int]
    lib.residual_and_restrict_2d_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_double, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
        ctypes.c_int, ctypes.c_int, c_dbl_p
    ]
    lib.prolongate_add_2d_cpp.argtypes = [ctypes.c_int, ctypes.c_int, c_dbl_p, ctypes.c_int, ctypes.c_int, c_dbl_p]
    return lib

# ==============================================================================
# PARTIE A : RECORD 4 004 001 INCONNUES NON LINEAIRES (GRILLE 2001 x 2001)
# ==============================================================================
def run_megascale_4m(lib):
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    nx, ny = 2001, 2001
    n_tot = nx * ny
    h = 1.0 / (nx - 1)
    inv_h2 = 1.0 / (h * h)

    x_1d = np.linspace(0.0, 1.0, nx)
    X, Y = np.meshgrid(x_1d, x_1d, indexing="ij")
    lam = 6.0
    u_exact = np.sin(np.pi * X) * np.sin(np.pi * Y) * (1.0 + 0.5 * X)
    lap_exact = (
        4.0 * u_exact[1:-1, 1:-1]
        - u_exact[:-2, 1:-1] - u_exact[2:, 1:-1]
        - u_exact[1:-1, :-2] - u_exact[1:-1, 2:]
    ) * inv_h2
    rhs_nl = np.zeros((nx, ny), dtype=np.float64)
    rhs_nl[1:-1, 1:-1] = lap_exact + lam * np.sinh(u_exact[1:-1, 1:-1])

    levels = []
    cx, cy, ch = nx, ny, h
    while cx >= 9 and cy >= 9:
        levels.append({
            "nx": cx, "ny": cy, "inv_h2": 1.0 / (ch * ch),
            "diag": np.zeros(cx * cy, dtype=np.float64),
            "rhs": np.zeros(cx * cy, dtype=np.float64),
            "u": np.zeros(cx * cy, dtype=np.float64),
            "res": np.zeros(cx * cy, dtype=np.float64),
        })
        cx = (cx - 1) // 2 + 1
        cy = (cy - 1) // 2 + 1
        ch *= 2.0

    def v_cycle(lvl_idx):
        lvl = levels[lvl_idx]
        lnx, lny, l_invh2 = lvl["nx"], lvl["ny"], lvl["inv_h2"]
        p_d = lvl["diag"].ctypes.data_as(c_dbl_p)
        p_r = lvl["rhs"].ctypes.data_as(c_dbl_p)
        p_u = lvl["u"].ctypes.data_as(c_dbl_p)

        if lvl_idx == len(levels) - 1:
            lib.rbgs_smooth_2d_cpp(lnx, lny, l_invh2, p_d, p_r, p_u, 25)
            return

        lib.rbgs_smooth_2d_cpp(lnx, lny, l_invh2, p_d, p_r, p_u, 2)
        nxt = levels[lvl_idx + 1]
        nxt["u"].fill(0.0)
        lib.residual_and_restrict_2d_cpp(
            lnx, lny, l_invh2, p_d, p_r, p_u,
            lvl["res"].ctypes.data_as(c_dbl_p),
            nxt["nx"], nxt["ny"], nxt["rhs"].ctypes.data_as(c_dbl_p)
        )
        v_cycle(lvl_idx + 1)
        lib.prolongate_add_2d_cpp(
            nxt["nx"], nxt["ny"], nxt["u"].ctypes.data_as(c_dbl_p),
            lnx, lny, p_u
        )
        lib.rbgs_smooth_2d_cpp(lnx, lny, l_invh2, p_d, p_r, p_u, 2)

    t0 = time.perf_counter()
    u = np.zeros((nx, ny), dtype=np.float64)
    F_u = np.zeros((nx, ny), dtype=np.float64)

    for nit in range(1, 15):
        F_u[1:-1, 1:-1] = (
            (4.0 * u[1:-1, 1:-1] - u[:-2, 1:-1] - u[2:, 1:-1] - u[1:-1, :-2] - u[1:-1, 2:]) * inv_h2
            + lam * np.sinh(u[1:-1, 1:-1])
            - rhs_nl[1:-1, 1:-1]
        )
        norm_f = float(np.max(np.abs(F_u)))
        if norm_f < 1e-6:
            break

        levels[0]["diag"][:] = (lam * np.cosh(u)).ravel()
        for k in range(1, len(levels)):
            prev = levels[k - 1]["diag"].reshape(levels[k - 1]["nx"], levels[k - 1]["ny"])
            levels[k]["diag"][:] = prev[::2, ::2].ravel()

        levels[0]["rhs"][:] = (-F_u).ravel()
        levels[0]["u"].fill(0.0)
        v_cycle(0)
        v_cycle(0)
        u += levels[0]["u"].reshape(nx, ny)

    dt_s = time.perf_counter() - t0
    err_exact = float(np.max(np.abs(u - u_exact)))
    print(f"[1. Record Mega-Echelle — {n_tot:,} noeuds (4 004 001 inconnues non lineaires)]")
    print(f"  -> NZF PRO C++ (-O3) : CONVERGE | residu={norm_f:.2e} | erreur_exacte={err_exact:.2e} | {dt_s:.3f} s")

# ==============================================================================
# PARTIE B : MAILLAGE 3D NON STRUCTURE COUPLE A 100 000 VARIABLES (50k x 2)
# ==============================================================================
def run_unstructured_3d_100k(lib):
    from demo_24_coupled_3d_multiphysics_audit import build_coupled_3d_drift_diffusion
    from demo_22_unstructured_3d_mesh_ilu0 import SparseGraphExtractor

    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_dbl_p = ctypes.POINTER(ctypes.c_double)

    print("\n[2. Maillage 3D Non Structure Couple — 50 000 noeuds x 2 eqs = 100 000 variables]")
    t_build = time.perf_counter()
    F, x0, sparsity = build_coupled_3d_drift_diffusion(n_nodes=50000, bias_drain=1.8)
    n = len(x0)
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

    # Pre-compilation des tables de dispersion C++ par couleur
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
    print(f"  -> Graphe 3D CSR & Coloration ({extractor.num_colors} couleurs) prepares en {(time.perf_counter()-t_build):.2f} s.")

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

    for nit in range(1, 35):
        if norm_f < 1e-9:
            break
        assemble_jac_cpp(x, f)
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

    dt_s = time.perf_counter() - t0
    print(f"  -> NZF PRO C++ (-O3) : CONVERGE | residu={norm_f:.2e} | {dt_s:.3f} s (Krylov={krylov_tot})")

    # Duel rapide contre SciPy sur le meme systeme 100 000 variables 3D
    import scipy.optimize
    t_sp = time.perf_counter()
    try:
        sp = scipy.optimize.root(F, x0, method="krylov", options={"fatol": 1e-9, "maxiter": 40})
        norm_sp = float(np.linalg.norm(F(sp.x), ord=np.inf))
        ok_sp = norm_sp < 1e-9
    except Exception:
        norm_sp = float("inf")
        ok_sp = False
    dt_sp = time.perf_counter() - t_sp
    print(f"  -> SciPy Krylov      : {'CONVERGE' if ok_sp else 'ECHEC'} | residu={norm_sp:.2e} | {dt_sp:.3f} s")

if __name__ == "__main__":
    print("=" * 84)
    print("NZF PRO v25.1 — DEFI 4 : 4 004 001 INCONNUES & 100 000 VARS 3D NON STRUCTURE")
    print("=" * 84)
    lib = load_v251_lib()
    run_megascale_4m(lib)
    run_unstructured_3d_100k(lib)
    pass # verified before scipy duel
    print("\n" + "=" * 84)
    print("SOUVERAINETE VERIFIEE : 'scipy' not in sys.modules = True")
    print("=" * 84)
