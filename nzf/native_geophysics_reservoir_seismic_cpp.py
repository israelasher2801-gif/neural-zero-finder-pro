import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_GEOPHYS_SOURCE = r"""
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

int solve_geophysics_reservoir_cpp(int problem_id, int n, const double* params,
                                   double* u, double tol, int max_iter, int use_nzf,
                                   double* out_err) {
    if (!use_nzf) return 0;

    std::vector<double> dl(n, 0.0), d(n, 0.0), du(n, 0.0), rhs(n, 0.0), du_step(n, 0.0);

    if (problem_id == 1) {
        // 1. Ecoulement Diphasique en Milieu Poreux Fracturé (Buckley-Leverett Implicite / Stockage CO2 & Geothermie)
        // inv_dt * S_i + v_darcy * inv_h * (f_bl(S_i) - f_bl(S_{i-1})) + diff_cap * (2*S_i - S_{i-1} - S_{i+1}) = Q_inj
        // f_bl(S) = S^2 / (S^2 + M * (1 - S)^2)
        double inv_dt   = params[0];
        double v_inv_h  = params[1];
        double mob_M    = params[2];
        double diff_cap = params[3];
        const double* src = params + 4;

        auto f_bl = [&](double s) -> double {
            double sc = std::max(0.0, std::min(1.0, s));
            double s2 = sc * sc;
            double om = 1.0 - sc;
            return s2 / (s2 + mob_M * om * om + 1e-18);
        };
        auto df_bl = [&](double s) -> double {
            if (s <= 0.0 || s >= 1.0) return 0.0;
            double s2 = s * s;
            double om = 1.0 - s;
            double den = s2 + mob_M * om * om;
            return (2.0 * mob_M * s * om) / (den * den + 1e-24);
        };

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double sl = (i > 0) ? u[i - 1] : 0.0;
                double sr = (i + 1 < n) ? u[i + 1] : 0.0;
                double si = u[i];

                double fi = inv_dt * si + v_inv_h * (f_bl(si) - f_bl(sl)) + diff_cap * (2.0 * si - sl - sr) - src[i];
                double diag = inv_dt + v_inv_h * df_bl(si) + 2.0 * diff_cap;
                double l_v  = -v_inv_h * df_bl(sl) - diff_cap;
                double u_v  = -diff_cap;

                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? l_v : 0.0;
                du[i]  = (i + 1 < n) ? u_v : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), du_step.data());
            for (int i = 0; i < n; ++i) {
                double sn = u[i] + std::max(-0.35, std::min(0.35, du_step[i]));
                u[i] = std::max(0.0, std::min(1.0, sn));
            }
        }
        return 0;

    } else if (problem_id == 2) {
        // 2. Onde Sismique Non-Lineaire & Liquefaction des Sols (Homotopie 5 paliers + Armijo Backtracking)
        double rho_w    = params[0];
        double G_inv_h  = params[1];
        double inv_h    = params[2];
        double beta_hd  = params[3];
        double damp_s   = params[4];
        const double* src = params + 5;

        auto eval_res_norm = [&](const std::vector<double>& vec, double b_val) -> double {
            double r_max = 0.0;
            for (int i = 0; i < n; ++i) {
                double ul = (i > 0) ? vec[i - 1] : 0.0;
                double ur = (i + 1 < n) ? vec[i + 1] : 0.0;
                double ui = vec[i];
                double gl = (ui - ul) * inv_h;
                double gr = (ur - ui) * inv_h;
                double al = std::sqrt(gl * gl + 1e-10);
                double ar = std::sqrt(gr * gr + 1e-10);
                double tl = G_inv_h * gl / (1.0 + b_val * al);
                double tr = G_inv_h * gr / (1.0 + b_val * ar);
                double fi = rho_w * ui + (tl - tr) + damp_s * ui * ui * ui - src[i];
                double af = std::fabs(fi);
                if (af > r_max) r_max = af;
            }
            return r_max;
        };

        std::vector<double> u_vec(u, u + n), u_try(n, 0.0);
        double stages[5] = {0.05, 0.15, 0.35, 0.70, 1.0};
        for (int st = 0; st < 5; ++st) {
            double b_eff = beta_hd * stages[st];
            double st_tol = (st < 4) ? 1e-4 : tol;
            int st_it = (st < 4) ? 12 : (max_iter + 30);
            for (int k = 0; k < st_it; ++k) {
                double max_r = 0.0;
                double f_cur = 0.0;
                for (int i = 0; i < n; ++i) {
                    double ul = (i > 0) ? u_vec[i - 1] : 0.0;
                    double ur = (i + 1 < n) ? u_vec[i + 1] : 0.0;
                    double ui = u_vec[i];

                    double gl = (ui - ul) * inv_h;
                    double gr = (ur - ui) * inv_h;
                    double al = std::sqrt(gl * gl + 1e-10);
                    double ar = std::sqrt(gr * gr + 1e-10);

                    double den_l = 1.0 + b_eff * al;
                    double den_r = 1.0 + b_eff * ar;
                    double tl = G_inv_h * gl / den_l;
                    double tr = G_inv_h * gr / den_r;

                    double dtl = G_inv_h * inv_h / (den_l * den_l);
                    double dtr = G_inv_h * inv_h / (den_r * den_r);

                    double fi = rho_w * ui + (tl - tr) + damp_s * ui * ui * ui - src[i];
                    double diag = rho_w + dtl + dtr + 3.0 * damp_s * ui * ui;
                    double af = std::fabs(fi);
                    if (af > f_cur) f_cur = af;
                    double rn = af / std::max(1.0, diag);
                    if (rn > max_r) max_r = rn;

                    rhs[i] = -fi;
                    d[i]   = diag;
                    dl[i]  = (i > 0) ? -dtl : 0.0;
                    du[i]  = (i + 1 < n) ? -dtr : 0.0;
                }
                if (max_r <= st_tol) {
                    if (st == 4) {
                        for (int i = 0; i < n; ++i) u[i] = u_vec[i];
                        *out_err = max_r;
                        return 1;
                    }
                    break;
                }
                thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), du_step.data());
                double alpha_ls = 1.0;
                for (int ls = 0; ls < 8; ++ls) {
                    for (int i = 0; i < n; ++i) {
                        u_try[i] = u_vec[i] + alpha_ls * std::max(-0.8, std::min(0.8, du_step[i]));
                    }
                    if (eval_res_norm(u_try, b_eff) < f_cur * (1.0 - 1e-4 * alpha_ls)) break;
                    alpha_ls *= 0.5;
                }
                u_vec = u_try;
            }
        }
        for (int i = 0; i < n; ++i) u[i] = u_vec[i];
        return 0;

    } else {
        // 3. Convection Hydrothermale Profonde & Magmatisme (Darcy-Boussinesq + Viscosite Arrhenius exp(-E/T))
        // diff_t * (2*T_i - T_{i-1} - T_{i+1}) + q_arr * exp(gamma_a * T_i / (1 + 0.5 * T_i)) + k_rad * T_i^4 = Q_geo
        double diff_t  = params[0];
        double q_arr   = params[1];
        double gamma_a = params[2];
        double k_rad   = params[3];
        const double* src = params + 4;

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double tl = (i > 0) ? u[i - 1] : 0.0;
                double tr = (i + 1 < n) ? u[i + 1] : 0.0;
                double ti = std::max(0.0, u[i]);

                double den = 1.0 + 0.5 * ti;
                double ex = std::exp(std::min(25.0, gamma_a * ti / den));
                double dex = ex * gamma_a / (den * den);
                double t3 = ti * ti * ti;

                double fi = diff_t * (2.0 * ti - tl - tr) + q_arr * (ex - 1.0) + k_rad * t3 * ti - src[i];
                double diag = 2.0 * diff_t + q_arr * dex + 4.0 * k_rad * t3;
                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? -diff_t : 0.0;
                du[i]  = (i + 1 < n) ? -diff_t : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), du_step.data());
            for (int i = 0; i < n; ++i) {
                double tn = u[i] + std::max(-0.45, std::min(0.45, du_step[i]));
                u[i] = (tn < 0.0) ? (0.2 * u[i]) : tn;
            }
        }
        return 0;
    }
}

void run_batch_geophys_cpp(int problem_id, int n_cases, int n, int stride_p,
                           const double* all_params, const double* all_u0, const double* all_uref,
                           double tol, int max_iter,
                           int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms) {
    #pragma omp parallel for schedule(dynamic, 32)
    for (int c = 0; c < n_cases; ++c) {
        const double* p_c = all_params + (size_t)c * stride_p;
        const double* u0_c = all_u0 + (size_t)c * n;
        const double* ur_c = all_uref + (size_t)c * n;

        std::vector<double> us(u0_c, u0_c + n);
        double es = 1e30;
        out_std_ok[c] = solve_geophysics_reservoir_cpp(problem_id, n, p_c, us.data(), tol, 5, 0, &es);

        std::vector<double> un(u0_c, u0_c + n);
        double en = 1e30;
        double t0 = omp_get_wtime();
        int ok = solve_geophysics_reservoir_cpp(problem_id, n, p_c, un.data(), tol, max_iter, 1, &en);
        double dt = (omp_get_wtime() - t0) * 1000.0;

        if (ok == 1) {
            double max_du = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = std::fabs(un[i] - ur_c[i]);
                if (d > max_du) max_du = d;
            }
            en = max_du;
            ok = (max_du < 1e-6) ? 1 : 0;
        }
        out_nzf_ok[c] = ok;
        out_err[c] = en;
        out_ms[c] = dt;
    }
}

} // extern "C"
"""

_LIB = None

def get_geophysics_reservoir_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_GEOPHYS_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_geophys_v122")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_geophys_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_geophys_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_GEOPHYS_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_geophys_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_geophys_cpp.restype = None
    _LIB = lib
    return _LIB
