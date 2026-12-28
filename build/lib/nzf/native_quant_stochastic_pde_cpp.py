import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_QUANT_SOURCE = r"""
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

static void thomas_ld(int n, const double* dl, const double* d, const double* du,
                      const double* rhs, double* x) {
    std::vector<long double> cs(n, 0.0L), ds(n, 0.0L);
    long double d0 = (long double)d[0];
    if (fabsl(d0) < 1e-24L) d0 = (d0 >= 0.0L) ? 1e-24L : -1e-24L;
    cs[0] = (long double)du[0] / d0;
    ds[0] = (long double)rhs[0] / d0;
    for (int i = 1; i < n; ++i) {
        long double a = (long double)dl[i];
        long double b = (long double)d[i];
        long double den = b - a * cs[i - 1];
        if (fabsl(den) < 1e-24L) den = (den >= 0.0L) ? 1e-24L : -1e-24L;
        if (i < n - 1) cs[i] = (long double)du[i] / den;
        ds[i] = ((long double)rhs[i] - a * ds[i - 1]) / den;
    }
    std::vector<long double> xl(n, 0.0L);
    xl[n - 1] = ds[n - 1];
    for (int i = n - 2; i >= 0; --i) xl[i] = ds[i] - cs[i] * xl[i + 1];
    for (int i = 0; i < n; ++i) x[i] = (double)xl[i];
}

int solve_quant_stochastic_pde_cpp(int problem_id, int n, const double* params,
                                   double* V, double tol, int max_iter, int use_nzf,
                                   double* out_err) {
    if (!use_nzf) return 0;

    std::vector<double> dl(n, 0.0), d(n, 0.0), du(n, 0.0), rhs(n, 0.0), dV(n, 0.0);

    if (problem_id == 1) {
        // 1. EDP Black-Scholes Non-Lineaire de Leland (Homotopie 3 paliers sur leland_k)
        double r_dt     = params[0];
        double half_s2  = params[1];
        double leland_k = params[2];
        double alpha    = params[3];
        double inv_h2   = params[4];
        const double* src = params + 5;

        double stages[3] = {0.35, 0.70, 1.0};
        for (int st = 0; st < 3; ++st) {
            double lk = leland_k * stages[st];
            double st_tol = (st < 2) ? 1e-5 : tol;
            int st_it = (st < 2) ? 10 : max_iter;
            for (int k = 0; k < st_it; ++k) {
                double max_r = 0.0;
                for (int i = 0; i < n; ++i) {
                    double vl = (i > 0) ? V[i - 1] : 0.0;
                    double vr = (i + 1 < n) ? V[i + 1] : 0.0;
                    double vc = V[i];
                    double gam = (vr - 2.0 * vc + vl) * inv_h2;
                    double ag = std::max(-20.0, std::min(20.0, alpha * gam));
                    double th = std::tanh(ag);
                    double sech2 = 1.0 - th * th;

                    double vol_mult = 1.0 + lk * th;
                    double d_eff = half_s2 * (vol_mult + lk * alpha * gam * sech2);
                    if (d_eff < 0.08 * half_s2) d_eff = 0.08 * half_s2;

                    double fi = r_dt * vc - half_s2 * vol_mult * gam - src[i];
                    double diag = r_dt + 2.0 * d_eff * inv_h2;
                    double rn = std::fabs(fi) / std::max(1.0, diag);
                    if (rn > max_r) max_r = rn;

                    rhs[i] = -fi;
                    d[i]   = diag;
                    dl[i]  = (i > 0) ? (-d_eff * inv_h2) : 0.0;
                    du[i]  = (i + 1 < n) ? (-d_eff * inv_h2) : 0.0;
                }
                if (max_r <= st_tol) {
                    if (st == 2) { *out_err = max_r; return 1; }
                    break;
                }
                thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dV.data());
                for (int i = 0; i < n; ++i) V[i] += std::max(-0.4, std::min(0.4, dV[i]));
            }
        }
        return 0;

    } else if (problem_id == 2) {
        // 2. XVA / CVA Bilateral & Ajustement de Collatéral Non-Linéaire
        double r_dt    = params[0];
        double diff_c  = params[1];
        double lam_cva = params[2];
        double lam_dva = params[3];
        const double* src = params + 4;

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double vl = (i > 0) ? V[i - 1] : 0.0;
                double vr = (i + 1 < n) ? V[i + 1] : 0.0;
                double vc = V[i];
                double vp = (vc > 0.0) ? vc : 0.0;

                double fi = r_dt * vc + diff_c * (2.0 * vc - vl - vr) + lam_cva * vp * vp + lam_dva * vc * vc * vc - src[i];
                double diag = r_dt + 2.0 * diff_c + 2.0 * lam_cva * vp + 3.0 * lam_dva * vc * vc;
                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? -diff_c : 0.0;
                du[i]  = (i + 1 < n) ? -diff_c : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dV.data());
            for (int i = 0; i < n; ++i) V[i] += std::max(-0.5, std::min(0.5, dV[i]));
        }
        return 0;

    } else {
        // 3. Equation de Hamilton-Jacobi-Bellman (HJB) Schema Monotone de Viscosite Crandall-Lions
        double rho    = params[0];
        double diff_c = params[1];
        double c_hjb  = params[2];
        double alpha  = params[3];
        double inv_h  = params[4];
        const double* src = params + 5;

        double stages[3] = {0.25, 0.65, 1.0};
        for (int st = 0; st < 3; ++st) {
            double ch = c_hjb * stages[st];
            double st_tol = (st < 2) ? 1e-5 : tol;
            int st_it = (st < 2) ? 10 : max_iter;
            for (int k = 0; k < st_it; ++k) {
                double max_r = 0.0;
                for (int i = 0; i < n; ++i) {
                    double vl = (i > 0) ? V[i - 1] : 0.0;
                    double vr = (i + 1 < n) ? V[i + 1] : 0.0;
                    double vc = V[i];
                    double gl = (vc - vl) * inv_h;
                    double gr = (vr - vc) * inv_h;
                    double gl_p = (gl > 0.0) ? gl : 0.0;
                    double gr_m = (gr < 0.0) ? gr : 0.0;
                    double hjb_grad = gl_p * gl_p + gr_m * gr_m;

                    double av = std::max(-20.0, std::min(20.0, alpha * vc));
                    double fi = rho * vc + diff_c * (2.0 * vc - vl - vr) + ch * hjb_grad + 2.0 * std::sinh(av) - src[i];

                    double diag = rho + 2.0 * diff_c + 2.0 * ch * (gl_p - gr_m) * inv_h + 2.0 * alpha * std::cosh(av);
                    double l_v = -diff_c - 2.0 * ch * gl_p * inv_h;
                    double u_v = -diff_c + 2.0 * ch * gr_m * inv_h;
                    double rn = std::fabs(fi) / std::max(1.0, diag);
                    if (rn > max_r) max_r = rn;

                    rhs[i] = -fi;
                    d[i]   = diag;
                    dl[i]  = (i > 0) ? l_v : 0.0;
                    du[i]  = (i + 1 < n) ? u_v : 0.0;
                }
                if (max_r <= st_tol) {
                    if (st == 2) { *out_err = max_r; return 1; }
                    break;
                }
                thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dV.data());
                for (int i = 0; i < n; ++i) V[i] += std::max(-0.4, std::min(0.4, dV[i]));
            }
        }
        return 0;
    }
}

void run_batch_quant_cpp(int problem_id, int n_cases, int n, int stride_p,
                         const double* all_params, const double* all_v0, const double* all_vref,
                         double tol, int max_iter,
                         int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms) {
    #pragma omp parallel for schedule(dynamic, 32)
    for (int c = 0; c < n_cases; ++c) {
        const double* p_c = all_params + (size_t)c * stride_p;
        const double* v0_c = all_v0 + (size_t)c * n;
        const double* vr_c = all_vref + (size_t)c * n;

        std::vector<double> vs(v0_c, v0_c + n);
        double es = 1e30;
        out_std_ok[c] = solve_quant_stochastic_pde_cpp(problem_id, n, p_c, vs.data(), tol, 5, 0, &es);

        std::vector<double> vn(v0_c, v0_c + n);
        double en = 1e30;
        double t0 = omp_get_wtime();
        int ok = solve_quant_stochastic_pde_cpp(problem_id, n, p_c, vn.data(), tol, max_iter, 1, &en);
        double dt = (omp_get_wtime() - t0) * 1000.0;

        if (ok == 1) {
            double max_dv = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = std::fabs(vn[i] - vr_c[i]);
                if (d > max_dv) max_dv = d;
            }
            en = max_dv;
            ok = (max_dv < 1e-6) ? 1 : 0;
        }
        out_nzf_ok[c] = ok;
        out_err[c] = en;
        out_ms[c] = dt;
    }
}

} // extern "C"
"""

_LIB = None

def get_quant_stochastic_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_QUANT_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_quant_v118")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_quant_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_quant_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_QUANT_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_quant_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_quant_cpp.restype = None
    _LIB = lib
    return _LIB
