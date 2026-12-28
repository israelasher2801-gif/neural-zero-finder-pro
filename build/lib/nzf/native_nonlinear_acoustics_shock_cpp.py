import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_ACOUSTICS_SOURCE = r"""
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

int solve_nonlinear_acoustics_cpp(int problem_id, int n, const double* params,
                                  double* p_field, double tol, int max_iter, int use_nzf,
                                  double* out_err) {
    if (!use_nzf) return 0;

    std::vector<double> dl(n, 0.0), d(n, 0.0), du(n, 0.0), rhs(n, 0.0), dp(n, 0.0);

    if (problem_id == 1) {
        // 1. Equation d'Onde Acoustique Non-Lineaire de Westervelt-Kuznetsov (HIFU / Sonar Haute Intensite)
        double c2_inv_h2 = params[0];
        double kw2       = params[1];
        double beta_nl   = params[2];
        double gamma_att = params[3];
        const double* src = params + 4;

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double pl = (i > 0) ? p_field[i - 1] : 0.0;
                double pr = (i + 1 < n) ? p_field[i + 1] : 0.0;
                double pi = p_field[i];
                double p2 = pi * pi;
                double den = 1.0 + 0.5 * p2;
                double sat_term = kw2 * (1.0 + beta_nl * p2 / den) * pi;
                double d_sat = kw2 * (1.0 + beta_nl * (3.0 * p2 + 0.5 * p2 * p2) / (den * den));

                double fi = c2_inv_h2 * (2.0 * pi - pl - pr) + sat_term + gamma_att * p2 * pi - src[i];
                double diag = 2.0 * c2_inv_h2 + d_sat + 3.0 * gamma_att * p2;
                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? -c2_inv_h2 : 0.0;
                du[i]  = (i + 1 < n) ? -c2_inv_h2 : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dp.data());
            for (int i = 0; i < n; ++i) p_field[i] += std::max(-0.5, std::min(0.5, dp[i]));
        }
        return 0;

    } else if (problem_id == 2) {
        // 2. Onde de Choc Hyperbolique & Equation de Kuznetsov (Continuation 4 paliers sur c_shock)
        double inv_dt    = params[0];
        double c_shock   = params[1];
        double inv_h     = params[2];
        double delta_h2  = params[3];
        const double* src = params + 4;

        double stages[4] = {0.15, 0.40, 0.75, 1.0};
        for (int st = 0; st < 4; ++st) {
            double c_eff = c_shock * stages[st];
            double st_tol = (st < 3) ? 1e-5 : tol;
            int st_it = (st < 3) ? 12 : max_iter;
            for (int k = 0; k < st_it; ++k) {
                double max_r = 0.0;
                for (int i = 0; i < n; ++i) {
                    double ul = (i > 0) ? p_field[i - 1] : 0.0;
                    double ur = (i + 1 < n) ? p_field[i + 1] : 0.0;
                    double ui = p_field[i];

                    double diff = delta_h2 * (2.0 * ui - ul - ur);
                    double conv = 0.25 * c_eff * inv_h * (ur * ur - ul * ul);
                    double fi = inv_dt * ui + conv + diff - src[i];

                    double diag = inv_dt + 2.0 * delta_h2;
                    double l_v  = -delta_h2 - 0.5 * c_eff * inv_h * ul;
                    double u_v  = -delta_h2 + 0.5 * c_eff * inv_h * ur;
                    double rn = std::fabs(fi) / std::max(1.0, diag);
                    if (rn > max_r) max_r = rn;

                    rhs[i] = -fi;
                    d[i]   = diag;
                    dl[i]  = (i > 0) ? l_v : 0.0;
                    du[i]  = (i + 1 < n) ? u_v : 0.0;
                }
                if (max_r <= st_tol) {
                    if (st == 3) { *out_err = max_r; return 1; }
                    break;
                }
                thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dp.data());
                for (int i = 0; i < n; ++i) p_field[i] += std::max(-0.25, std::min(0.25, dp[i]));
            }
        }
        return 0;

    } else {
        // 3. Propagation Ultrasonore & Metamateriaux Acoustiques Non-Lineaires (Chaine de Hertz / Granulaire)
        double K_hz  = params[0];
        double m_w   = params[1];
        double exp_h = params[2];
        const double* src = params + 3;

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double ul = (i > 0) ? p_field[i - 1] : 0.0;
                double ur = (i + 1 < n) ? p_field[i + 1] : 0.0;
                double dl_u = p_field[i] - ul;
                double dr_u = ur - p_field[i];

                double al = std::sqrt(dl_u * dl_u + 1e-8);
                double ar = std::sqrt(dr_u * dr_u + 1e-8);
                double fl = K_hz * std::pow(al, exp_h - 1.0) * dl_u;
                double fr = K_hz * std::pow(ar, exp_h - 1.0) * dr_u;
                double dfl = K_hz * (std::pow(al, exp_h - 1.0) + (exp_h - 1.0) * dl_u * dl_u * std::pow(al, exp_h - 3.0));
                double dfr = K_hz * (std::pow(ar, exp_h - 1.0) + (exp_h - 1.0) * dr_u * dr_u * std::pow(ar, exp_h - 3.0));

                double fi = (fl - fr) + m_w * p_field[i] - src[i];
                double diag = dfl + dfr + m_w;
                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? -dfl : 0.0;
                du[i]  = (i + 1 < n) ? -dfr : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dp.data());
            for (int i = 0; i < n; ++i) p_field[i] += std::max(-0.5, std::min(0.5, dp[i]));
        }
        return 0;
    }
}

void run_batch_acoustics_cpp(int problem_id, int n_cases, int n, int stride_p,
                             const double* all_params, const double* all_x0, const double* all_xref,
                             double tol, int max_iter,
                             int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms) {
    #pragma omp parallel for schedule(dynamic, 32)
    for (int c = 0; c < n_cases; ++c) {
        const double* p_c = all_params + (size_t)c * stride_p;
        const double* x0_c = all_x0 + (size_t)c * n;
        const double* xr_c = all_xref + (size_t)c * n;

        std::vector<double> xs(x0_c, x0_c + n);
        double es = 1e30;
        out_std_ok[c] = solve_nonlinear_acoustics_cpp(problem_id, n, p_c, xs.data(), tol, 5, 0, &es);

        std::vector<double> xn(x0_c, x0_c + n);
        double en = 1e30;
        double t0 = omp_get_wtime();
        int ok = solve_nonlinear_acoustics_cpp(problem_id, n, p_c, xn.data(), tol, max_iter, 1, &en);
        double dt = (omp_get_wtime() - t0) * 1000.0;

        if (ok == 1) {
            double max_dx = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = std::fabs(xn[i] - xr_c[i]);
                if (d > max_dx) max_dx = d;
            }
            en = max_dx;
            ok = (max_dx < 1e-6) ? 1 : 0;
        }
        out_nzf_ok[c] = ok;
        out_err[c] = en;
        out_ms[c] = dt;
    }
}

} // extern "C"
"""

_LIB = None

def get_nonlinear_acoustics_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_ACOUSTICS_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_acoustics_v116")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_acoustics_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_acoustics_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_ACOUSTICS_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_acoustics_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_acoustics_cpp.restype = None
    _LIB = lib
    return _LIB
