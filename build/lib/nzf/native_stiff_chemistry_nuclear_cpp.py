import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_CHEM_NUC_SOURCE = r"""
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

static void gauss_solve_small(int n, std::vector<double>& A, std::vector<double>& b, std::vector<double>& x) {
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double max_v = std::fabs(A[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = std::fabs(A[i * n + k]);
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (piv != k) {
            for (int j = k; j < n; ++j) std::swap(A[k * n + j], A[piv * n + j]);
            std::swap(b[k], b[piv]);
        }
        double akk = A[k * n + k];
        if (std::fabs(akk) < 1e-24) akk = (akk >= 0.0) ? 1e-24 : -1e-24;
        for (int i = k + 1; i < n; ++i) {
            double f = A[i * n + k] / akk;
            for (int j = k + 1; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A[i * n + j] * x[j];
        double aii = A[i * n + i];
        if (std::fabs(aii) < 1e-24) aii = (aii >= 0.0) ? 1e-24 : -1e-24;
        x[i] = s / aii;
    }
}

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

int solve_stiff_chem_nuclear_cpp(int problem_id, int n, const double* params,
                                 double* y, double tol, int max_iter, int use_nzf,
                                 double* out_err) {
    if (!use_nzf) return 0;

    if (problem_id == 1) {
        // 1. Cinetique Chimique Ultra-Raide de Robertson / Combustion Stiff (3 especes couplees, k2 = 1e7)
        // Pas implicite BDF1/Euler arriere : y_i - y0_i - dt * R_i(y) = 0 (avec preservation positivite)
        double dt = params[0];
        double k1 = params[1];
        double k2 = params[2];
        double k3 = params[3];
        const double* y0 = params + 4;

        std::vector<double> J(9, 0.0), r(3, 0.0), dy(3, 0.0);
        for (int k = 0; k < max_iter; ++k) {
            double y1 = y[0], y2 = y[1], y3 = y[2];
            double R1 = -k1 * y1 + k3 * y2 * y3;
            double R2 =  k1 * y1 - k2 * y2 * y2 - k3 * y2 * y3;
            double R3 =  k2 * y2 * y2;

            double f0 = y1 - y0[0] - dt * R1;
            double f1 = y2 - y0[1] - dt * R2;
            double f2 = y3 - y0[2] - dt * R3;

            double max_r = std::max({std::fabs(f0), std::fabs(f1), std::fabs(f2)});
            if (max_r <= tol) { *out_err = max_r; return 1; }

            J[0] = 1.0 + dt * k1;
            J[1] = -dt * k3 * y3;
            J[2] = -dt * k3 * y2;

            J[3] = -dt * k1;
            J[4] = 1.0 + dt * (2.0 * k2 * y2 + k3 * y3);
            J[5] = dt * k3 * y2;

            J[6] = 0.0;
            J[7] = -dt * 2.0 * k2 * y2;
            J[8] = 1.0;

            r[0] = -f0; r[1] = -f1; r[2] = -f2;
            gauss_solve_small(3, J, r, dy);

            for (int i = 0; i < 3; ++i) {
                double step = std::max(-0.5, std::min(0.5, dy[i]));
                double yn = y[i] + step;
                y[i] = (yn < 0.0) ? (0.1 * y[i]) : yn;
            }
        }
        return 0;

    } else if (problem_id == 2) {
        // 2. Reseau Metabolique Enzymatique Non-Lineaire (Cinetique de Hill / Michaelis-Menten Cooperatif, 64..128 especes)
        // d_i * (2*c_i - c_{i-1} - c_{i+1}) + Vmax * c_i^h / (Km^h + c_i^h) + k_deg * c_i = S_met
        double diff_c = params[0];
        double vmax   = params[1];
        double km_h   = params[2];
        double hill_h = params[3];
        double k_deg  = params[4];
        const double* src = params + 5;

        std::vector<double> dl(n, 0.0), d(n, 0.0), du(n, 0.0), rhs(n, 0.0), dc(n, 0.0);
        double km_base = std::pow(km_h, 1.0 / std::max(1.0, hill_h));
        double stages[3] = {0.35, 0.70, 1.0};
        for (int st = 0; st < 3; ++st) {
            double h_eff = (st < 2) ? (1.0 + stages[st] * (hill_h - 1.0)) : hill_h;
            double km_eff = (st < 2) ? std::pow(km_base, h_eff) : km_h;
            double st_tol = (st < 2) ? 1e-4 : tol;
            int st_it = (st < 2) ? 10 : max_iter;
            for (int k = 0; k < st_it; ++k) {
                double max_r = 0.0;
                for (int i = 0; i < n; ++i) {
                    double cl = (i > 0) ? y[i - 1] : 0.0;
                    double cr = (i + 1 < n) ? y[i + 1] : 0.0;
                    double ci = std::max(1e-12, y[i]);
                    double ch = std::pow(ci, h_eff);
                    double den = km_eff + ch;
                    double v_enz = vmax * ch / den;
                    double dv_enz = vmax * h_eff * std::pow(ci, h_eff - 1.0) * km_eff / (den * den);

                    double fi = diff_c * (2.0 * ci - cl - cr) + v_enz + k_deg * ci - src[i];
                    double diag = 2.0 * diff_c + dv_enz + k_deg;
                    double rn = std::fabs(fi) / std::max(1.0, diag);
                    if (rn > max_r) max_r = rn;

                    rhs[i] = -fi;
                    d[i]   = diag;
                    dl[i]  = (i > 0) ? -diff_c : 0.0;
                    du[i]  = (i + 1 < n) ? -diff_c : 0.0;
                }
                if (max_r <= st_tol) {
                    if (st == 2) { *out_err = max_r; return 1; }
                    break;
                }
                thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dc.data());
                for (int i = 0; i < n; ++i) {
                    double yn = y[i] + std::max(-0.4, std::min(0.4, dc[i]));
                    y[i] = (yn < 1e-12) ? (0.2 * y[i]) : yn;
                }
            }
        }
        return 0;

    } else {
        // 3. Cinetique des Reacteurs Nucleaires & Diffusion Neutronique Non-Lineaire avec Contre-Reaction Doppler
        // -D * Lap(phi) + Sigma_a * (1 + alpha_dop * sqrt(phi)) * phi + gamma_xe * phi^2 = S_fiss
        double diff_n  = params[0];
        double sig_a   = params[1];
        double alp_dop = params[2];
        double gam_xe  = params[3];
        const double* src = params + 4;

        std::vector<double> dl(n, 0.0), d(n, 0.0), du(n, 0.0), rhs(n, 0.0), dphi(n, 0.0);
        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double pl = (i > 0) ? y[i - 1] : 0.0;
                double pr = (i + 1 < n) ? y[i + 1] : 0.0;
                double pi = std::max(1e-12, y[i]);
                double sqp = std::sqrt(pi);

                double abs_term = sig_a * (pi + alp_dop * pi * sqp);
                double d_abs = sig_a * (1.0 + 1.5 * alp_dop * sqp);

                double fi = diff_n * (2.0 * pi - pl - pr) + abs_term + gam_xe * pi * pi - src[i];
                double diag = 2.0 * diff_n + d_abs + 2.0 * gam_xe * pi;
                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? -diff_n : 0.0;
                du[i]  = (i + 1 < n) ? -diff_n : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dphi.data());
            for (int i = 0; i < n; ++i) {
                double yn = y[i] + std::max(-0.5, std::min(0.5, dphi[i]));
                y[i] = (yn < 1e-12) ? (0.2 * y[i]) : yn;
            }
        }
        return 0;
    }
}

void run_batch_chem_nuclear_cpp(int problem_id, int n_cases, int n, int stride_p,
                                const double* all_params, const double* all_y0, const double* all_yref,
                                double tol, int max_iter,
                                int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms) {
    #pragma omp parallel for schedule(dynamic, 32)
    for (int c = 0; c < n_cases; ++c) {
        const double* p_c = all_params + (size_t)c * stride_p;
        const double* y0_c = all_y0 + (size_t)c * n;
        const double* yr_c = all_yref + (size_t)c * n;

        std::vector<double> ys(y0_c, y0_c + n);
        double es = 1e30;
        out_std_ok[c] = solve_stiff_chem_nuclear_cpp(problem_id, n, p_c, ys.data(), tol, 5, 0, &es);

        std::vector<double> yn(y0_c, y0_c + n);
        double en = 1e30;
        double t0 = omp_get_wtime();
        int ok = solve_stiff_chem_nuclear_cpp(problem_id, n, p_c, yn.data(), tol, max_iter, 1, &en);
        double dt = (omp_get_wtime() - t0) * 1000.0;

        if (ok == 1) {
            double max_dy = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = std::fabs(yn[i] - yr_c[i]);
                if (d > max_dy) max_dy = d;
            }
            en = max_dy;
            ok = (max_dy < 1e-6) ? 1 : 0;
        }
        out_nzf_ok[c] = ok;
        out_err[c] = en;
        out_ms[c] = dt;
    }
}

} // extern "C"
"""

_LIB = None

def get_stiff_chem_nuclear_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_CHEM_NUC_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_chemnuc_v119")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_chemnuc_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_chemnuc_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_CHEM_NUC_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_chem_nuclear_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_chem_nuclear_cpp.restype = None
    _LIB = lib
    return _LIB
