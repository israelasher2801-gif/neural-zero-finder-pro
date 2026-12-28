#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import ctypes
import tempfile
import subprocess

CPP_SOURCE = r"""
#include <cmath>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <vector>

extern "C" {

void csr_matvec_cpp(int n, const int* indptr, const int* indices, const double* data,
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

static void smooth_jacobi_cc(int ny, int nx, const double* rhs, const double* diag_add,
                             double inv_h2, double* u_out, double* u_tmp, int sweeps) {
    int n = ny * nx;
    double c4 = 4.0 * inv_h2;
    for (int sw = 0; sw < sweeps; ++sw) {
        for (int i = 0; i < ny; ++i) {
            int row = i * nx;
            for (int j = 0; j < nx; ++j) {
                int idx = row + j;
                double nb = 0.0;
                if (j + 1 < nx) nb += u_out[idx + 1];
                if (j > 0)      nb += u_out[idx - 1];
                if (i + 1 < ny) nb += u_out[idx + nx];
                if (i > 0)      nb += u_out[idx - nx];
                u_tmp[idx] = 0.2 * u_out[idx] + 0.8 * (rhs[idx] + nb * inv_h2) / (c4 + diag_add[idx]);
            }
        }
        std::memcpy(u_out, u_tmp, sizeof(double) * n);
    }
}

static void vcycle_cc_rec(int ny, int nx, const double* rhs, const double* diag_add,
                          double inv_h2, int levels, double* u_out) {
    int n = ny * nx;
    std::memset(u_out, 0, sizeof(double) * n);
    std::vector<double> u_tmp(n);

    smooth_jacobi_cc(ny, nx, rhs, diag_add, inv_h2, u_out, u_tmp.data(), 3);

    if (levels > 1 && ny >= 8 && nx >= 8 && (ny % 2 == 0) && (nx % 2 == 0)) {
        int nyc = ny / 2;
        int nxc = nx / 2;
        double c4 = 4.0 * inv_h2;
        std::vector<double> res_c(nyc * nxc);
        std::vector<double> diag_c(nyc * nxc);

        for (int ic = 0; ic < nyc; ++ic) {
            int i0 = 2 * ic;
            int i1 = i0 + 1;
            for (int jc = 0; jc < nxc; ++jc) {
                int j0 = 2 * jc;
                int j1 = j0 + 1;

                int ids[4] = {i0 * nx + j0, i0 * nx + j1, i1 * nx + j0, i1 * nx + j1};
                int is[4]  = {i0, i0, i1, i1};
                int js[4]  = {j0, j1, j0, j1};

                double r_sum = 0.0;
                double d_sum = 0.0;
                for (int q = 0; q < 4; ++q) {
                    int idx = ids[q];
                    int ii = is[q], jj = js[q];
                    double nb = 0.0;
                    if (jj + 1 < nx) nb += u_out[idx + 1];
                    if (jj > 0)      nb += u_out[idx - 1];
                    if (ii + 1 < ny) nb += u_out[idx + nx];
                    if (ii > 0)      nb += u_out[idx - nx];
                    double au = (c4 + diag_add[idx]) * u_out[idx] - nb * inv_h2;
                    r_sum += (rhs[idx] - au);
                    d_sum += diag_add[idx];
                }
                res_c[ic * nxc + jc] = 0.25 * r_sum;
                diag_c[ic * nxc + jc] = 0.25 * d_sum;
            }
        }

        std::vector<double> e_c(nyc * nxc);
        vcycle_cc_rec(nyc, nxc, res_c.data(), diag_c.data(), inv_h2 * 0.25, levels - 1, e_c.data());

        for (int ic = 0; ic < nyc; ++ic) {
            int i0 = 2 * ic;
            int i1 = i0 + 1;
            for (int jc = 0; jc < nxc; ++jc) {
                int j0 = 2 * jc;
                int j1 = j0 + 1;
                double ec = e_c[ic * nxc + jc];
                u_out[i0 * nx + j0] += ec;
                u_out[i0 * nx + j1] += ec;
                u_out[i1 * nx + j0] += ec;
                u_out[i1 * nx + j1] += ec;
            }
        }
    }

    smooth_jacobi_cc(ny, nx, rhs, diag_add, inv_h2, u_out, u_tmp.data(), 3);
}

void mg_vcycle_cell_centered_cpp(int ny, int nx, const double* rhs, const double* diag_add,
                                 double inv_h2, int levels, double* u_out) {
    vcycle_cc_rec(ny, nx, rhs, diag_add, inv_h2, levels, u_out);
}

}
"""

_CACHED_LIB = None
_COMPILE_TRIED = False

def get_cpp_library():
    global _CACHED_LIB, _COMPILE_TRIED
    if _COMPILE_TRIED:
        return _CACHED_LIB
    _COMPILE_TRIED = True
    try:
        cache_dir = os.path.join(tempfile.gettempdir(), "nzf_pro_v25_native_fast")
        os.makedirs(cache_dir, exist_ok=True)
        cpp_path = os.path.join(cache_dir, "nzf_native_v25_fast.cpp")
        so_path = os.path.join(cache_dir, "libnzf_native_v25_fast.so")
        if not os.path.exists(so_path):
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(CPP_SOURCE)
            subprocess.run(
                ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_path, "-o", so_path],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
        lib = ctypes.CDLL(so_path)
        c_int_p = ctypes.POINTER(ctypes.c_int)
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        lib.csr_matvec_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p]
        lib.ilu0_factorize_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_int_p, c_dbl_p, c_dbl_p, ctypes.c_double]
        lib.ilu0_solve_cpp.argtypes = [ctypes.c_int, c_int_p, c_int_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p]
        lib.mg_vcycle_cell_centered_cpp.argtypes = [
            ctypes.c_int, ctypes.c_int, c_dbl_p, c_dbl_p, ctypes.c_double, ctypes.c_int, c_dbl_p
        ]
        _CACHED_LIB = lib
    except Exception:
        _CACHED_LIB = None
    return _CACHED_LIB
