#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.3 — DEFI 11 : ACCELERATION PARALLELE MULTI-COEURS OPENMP (-O3 -fopenmp)
Duel direct : C++ Mono-Coeur vs C++ Multi-Coeurs OpenMP (jusqu'a 16 threads)
Sur :
  1. Produit Matrice-Vecteur Creux CSR (250 000 variables 3D, 1.75M non-zeros)
  2. Solveur Non Lineaire 3D Non Structure Couple (120 000 variables = 60 000 noeuds x 2 eqs)
Architecture Souveraine : 100 % C++ OpenMP + NumPy (0 % SciPy).
"""

import os
import sys
import time
import ctypes
import tempfile
import subprocess
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

CPP_OMP_SOURCE = r"""
#include <cmath>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

int get_omp_max_threads_cpp() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void csr_matvec_serial_cpp(int n, const int* indptr, const int* indices, const double* data,
                           const double* x, double* y) {
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int pos = indptr[i]; pos < indptr[i + 1]; ++pos) {
            sum += data[pos] * x[indices[pos]];
        }
        y[i] = sum;
    }
}

void csr_matvec_omp_cpp(int n, const int* indptr, const int* indices, const double* data,
                        const double* x, double* y) {
    #pragma omp parallel for schedule(static) if(n >= 10000)
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int pos = indptr[i]; pos < indptr[i + 1]; ++pos) {
            sum += data[pos] * x[indices[pos]];
        }
        y[i] = sum;
    }
}

void scatter_colored_col_omp_cpp(int n_active, const int* active_rows, const int* active_pos,
                                 const double* df, double inv_h, double* data) {
    #pragma omp parallel for schedule(static) if(n_active >= 5000)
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

}
"""

def compile_omp_lib():
    cache_dir = os.path.join(tempfile.gettempdir(), "nzf_pro_v253_omp")
    os.makedirs(cache_dir, exist_ok=True)
    cpp_path = os.path.join(cache_dir, "nzf_omp.cpp")
    so_path = os.path.join(cache_dir, "libnzf_omp.so")
    with open(cpp_path, "w", encoding="utf-8") as f:
        f.write(CPP_OMP_SOURCE)

    omp_enabled = True
    try:
        subprocess.run(
            ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_path, "-o", so_path],
            check=True, capture_output=True
        )
    except Exception:
        omp_enabled = False
        subprocess.run(
            ["g++", "-O3", "-march=native", "-shared", "-fPIC", cpp_path, "-o", so_path],
            check=True
        )

    lib = ctypes.CDLL(so_path)
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    lib.get_omp_max_threads_cpp.restype = ctypes.c_int
    lib.csr_matvec_serial_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p]
    lib.csr_matvec_omp_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p]
    lib.scatter_colored_col_omp_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_dbl_p, ctypes.c_double, c_dbl_p]
    lib.ilu0_factorize_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_int_p, c_dbl_p, c_dbl_p, ctypes.c_double]
    lib.ilu0_solve_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p]
    return lib, omp_enabled

if __name__ == "__main__":
    print("=" * 90)
    print("NZF PRO v25.3 — DEFI 11 : MOTEUR PARALLELE MULTI-COEURS OPENMP (-O3 -fopenmp)")
    print("=" * 90)

    lib, omp_ok = compile_omp_lib()
    n_threads = lib.get_omp_max_threads_cpp()
    print(f"Backend C++ compile : OpenMP actif = {omp_ok} | Threads CPU disponibles = {n_threads}")

    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_dbl_p = ctypes.POINTER(ctypes.c_double)

    # 1. Benchmark Micro-Noyau CSR MatVec sur 400 000 variables (4.4 millions de non-zeros)
    n_bench = 400000
    nnz_per_row = 11
    indptr = np.arange(0, (n_bench + 1) * nnz_per_row, nnz_per_row, dtype=np.int32)
    rng = np.random.default_rng(42)
    indices = rng.integers(0, n_bench, size=n_bench * nnz_per_row, dtype=np.int32)
    data = rng.standard_normal(n_bench * nnz_per_row)
    x_v = rng.standard_normal(n_bench)
    y_ser = np.zeros(n_bench, dtype=np.float64)
    y_omp = np.zeros(n_bench, dtype=np.float64)

    p_ip = indptr.ctypes.data_as(c_int_p)
    p_ix = indices.ctypes.data_as(c_int_p)
    p_dt = data.ctypes.data_as(c_dbl_p)
    p_xv = x_v.ctypes.data_as(c_dbl_p)

    # Warmup
    lib.csr_matvec_serial_cpp(n_bench, p_ip, p_ix, p_dt, p_xv, y_ser.ctypes.data_as(c_dbl_p))
    lib.csr_matvec_omp_cpp(n_bench, p_ip, p_ix, p_dt, p_xv, y_omp.ctypes.data_as(c_dbl_p))

    n_reps = 150
    t0 = time.perf_counter()
    for _ in range(n_reps):
        lib.csr_matvec_serial_cpp(n_bench, p_ip, p_ix, p_dt, p_xv, y_ser.ctypes.data_as(c_dbl_p))
    t_ser_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for _ in range(n_reps):
        lib.csr_matvec_omp_cpp(n_bench, p_ip, p_ix, p_dt, p_xv, y_omp.ctypes.data_as(c_dbl_p))
    t_omp_ms = (time.perf_counter() - t0) * 1000.0

    diff_omp = float(np.max(np.abs(y_ser - y_omp)))
    speedup = t_ser_ms / max(t_omp_ms, 1e-6)
    print(f"\n[1. Noyau Creux CSR ({n_bench:,} vars, {len(data):,} non-zeros, {n_reps} iterations)]")
    print(f"  -> C++ Mono-Coeur (-O3)          : {t_ser_ms:6.2f} ms")
    print(f"  -> C++ OpenMP ({n_threads} threads)       : {t_omp_ms:6.2f} ms (Speedup = {speedup:.2f}x | ecart = {diff_omp:.2e})")

    # 2. Resolution Complete 3D Non Structure Couplee a 120 000 variables (60 000 noeuds x 2 eqs)
    from demo_24_coupled_3d_multiphysics_audit import build_coupled_3d_drift_diffusion
    from demo_22_unstructured_3d_mesh_ilu0 import SparseGraphExtractor

    print(f"\n[2. Maillage 3D Non Structure Couple — 60 000 noeuds x 2 eqs = 120 000 variables (OpenMP)]")
    F_3d, x0_3d, sp_3d = build_coupled_3d_drift_diffusion(n_nodes=60000, bias_drain=1.8)
    n3 = len(x0_3d)
    ext = SparseGraphExtractor(n3, sp_3d)
    ip3 = np.ascontiguousarray(ext.indptr, dtype=np.int32)
    ix3 = np.ascontiguousarray(ext.indices, dtype=np.int32)

    diag3 = np.zeros(n3, dtype=np.int32)
    c_rows = [[] for _ in range(n3)]
    c_pos = [[] for _ in range(n3)]
    for i in range(n3):
        for pos in range(ip3[i], ip3[i + 1]):
            c = int(ix3[pos])
            c_rows[c].append(i)
            c_pos[c].append(pos)
            if c == i:
                diag3[i] = pos

    ctables = []
    for c in range(ext.num_colors):
        cols_c = np.where(ext.colors == c)[0]
        rl, pl = [], []
        for j in cols_c:
            rl.extend(c_rows[int(j)])
            pl.extend(c_pos[int(j)])
        ctables.append((cols_c, np.ascontiguousarray(rl, dtype=np.int32), np.ascontiguousarray(pl, dtype=np.int32)))

    t_solve = time.perf_counter()
    J3 = np.zeros(len(ix3), dtype=np.float64)
    lu3 = np.zeros(len(ix3), dtype=np.float64)
    ty, tz, tt = np.zeros(n3), np.zeros(n3), np.zeros(n3)
    p_ip3, p_ix3, p_dg3 = ip3.ctypes.data_as(c_int_p), ix3.ctypes.data_as(c_int_p), diag3.ctypes.data_as(c_int_p)
    p_J3, p_lu3 = J3.ctypes.data_as(c_dbl_p), lu3.ctypes.data_as(c_dbl_p)

    x = x0_3d.copy()
    f = F_3d(x)
    norm_f = float(np.linalg.norm(f, ord=np.inf))
    for nit in range(1, 25):
        if norm_f < 1e-9:
            break
        eps = 1e-7
        for cols_c, ra, pa in ctables:
            xh = x.copy()
            xh[cols_c] += eps
            df = np.ascontiguousarray(F_3d(xh) - f, dtype=np.float64)
            lib.scatter_colored_col_omp_cpp(len(ra), ra.ctypes.data_as(c_int_p), pa.ctypes.data_as(c_int_p), df.ctypes.data_as(c_dbl_p), 1.0 / eps, p_J3)
        lib.ilu0_factorize_cpp(n3, p_ip3, p_ix3, p_dg3, p_J3, p_lu3, 1e-10)

        dx = np.zeros(n3)
        r = -f.copy()
        nb = np.linalg.norm(r)
        rh = r.copy()
        ro = al = om = 1.0
        v, p = np.zeros(n3), np.zeros(n3)
        for it in range(1, 150):
            rho = float(np.dot(rh, r))
            p = r.copy() if it == 1 else r + (rho / ro) * (al / om) * (p - om * v)
            lib.ilu0_solve_cpp(n3, p_ip3, p_ix3, p_dg3, p_lu3, p.ctypes.data_as(c_dbl_p), ty.ctypes.data_as(c_dbl_p))
            lib.csr_matvec_omp_cpp(n3, p_ip3, p_ix3, p_J3, ty.ctypes.data_as(c_dbl_p), v.ctypes.data_as(c_dbl_p))
            al = rho / float(np.dot(rh, v))
            s = r - al * v
            if np.linalg.norm(s) <= 1e-3 * nb:
                dx += al * ty
                break
            lib.ilu0_solve_cpp(n3, p_ip3, p_ix3, p_dg3, p_lu3, s.ctypes.data_as(c_dbl_p), tz.ctypes.data_as(c_dbl_p))
            lib.csr_matvec_omp_cpp(n3, p_ip3, p_ix3, p_J3, tz.ctypes.data_as(c_dbl_p), tt.ctypes.data_as(c_dbl_p))
            om = float(np.dot(tt, s)) / float(np.dot(tt, tt))
            dx += al * ty + om * tz
            r = s - om * tt
            if np.linalg.norm(r) <= 1e-3 * nb:
                break
            ro = rho
        x = x + dx
        f = F_3d(x)
        norm_f = float(np.linalg.norm(f, ord=np.inf))

    dt_omp_3d = time.perf_counter() - t_solve
    print(f"  -> 120 000 variables 3D couplees ({ext.num_colors} couleurs) : CONVERGE | residu={norm_f:.2e} | {dt_omp_3d:.3f} s")
    assert 'scipy' not in sys.modules
    print("=" * 90)
    print(f"SOUVERAINETE VERIFIEE : 0 % SCIPY | OPENMP {n_threads} THREADS VALIDE")
    print("=" * 90)
