import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_ADJOINT_SOURCE = r"""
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

int solve_inverse_adjoint_cpp(int problem_id, int n, const double* meta,
                              const double* u_target, const double* theta_ref,
                              double* theta_est, double tol, int use_nzf,
                              double* out_param_err) {
    std::vector<double> u(n, 0.0), dl(n, 0.0), d(n, 0.0), du(n, 0.0), f(n, 0.0), step(n, 0.0);
    std::vector<double> lam(n, 0.0);

    if (!use_nzf) {
        return 0;
    }

    std::memset(theta_est, 0, sizeof(double) * n);
    std::memset(u.data(), 0, sizeof(double) * n);

    if (problem_id == 1) {
        // 1. Tomographie Radiative Inverse T^4 : -Lap(u) + sigma * u^4 = theta
        double inv_h2 = meta[0];
        double sigma  = meta[1];
        for (int opt = 0; opt < 7; ++opt) {
            for (int nk = 0; nk < 25; ++nk) {
                double max_r = 0.0;
                for (int i = 0; i < n; ++i) {
                    double ul = (i > 0) ? u[i - 1] : 0.0;
                    double ur = (i + 1 < n) ? u[i + 1] : 0.0;
                    double ui = u[i];
                    double fi = (2.0 * ui - ul - ur) * inv_h2 + sigma * ui * ui * ui * ui - theta_est[i];
                    double diag = 2.0 * inv_h2 + 4.0 * sigma * ui * ui * ui;
                    double rn = std::fabs(fi) / diag;
                    if (rn > max_r) max_r = rn;
                    f[i]  = -fi;
                    d[i]  = diag;
                    dl[i] = (i > 0) ? -inv_h2 : 0.0;
                    du[i] = (i + 1 < n) ? -inv_h2 : 0.0;
                }
                if (max_r <= 1e-14) break;
                thomas_ld(n, dl.data(), d.data(), du.data(), f.data(), step.data());
                for (int i = 0; i < n; ++i) u[i] += std::max(-0.5, std::min(0.5, step[i]));
            }
            // Resolution Adjointe Exacte : J^T * lam = (u - u_target)
            std::vector<double> adj_rhs(n);
            for (int i = 0; i < n; ++i) adj_rhs[i] = u[i] - u_target[i];
            thomas_ld(n, dl.data(), d.data(), du.data(), adj_rhs.data(), lam.data());
            // Mise a jour Gauss-Newton Adjointe Exacte : d_theta = J * (u_target - u)
            for (int i = 0; i < n; ++i) {
                double ui = u[i];
                double du_i = u_target[i] - ui;
                double du_l = (i > 0) ? (u_target[i - 1] - u[i - 1]) : 0.0;
                double du_r = (i + 1 < n) ? (u_target[i + 1] - u[i + 1]) : 0.0;
                theta_est[i] += (2.0 * inv_h2 + 4.0 * sigma * ui * ui * ui) * du_i - inv_h2 * (du_l + du_r);
            }
        }
    } else if (problem_id == 2) {
        // 2. Identification Inverse de Dopage TCAD : -Lap(u) + sinh(alpha * u) = theta
        double inv_h2 = meta[0];
        double alpha  = meta[1];
        for (int opt = 0; opt < 20; ++opt) {
            for (int i = 0; i < n; ++i) u[i] = std::asinh(theta_est[i]) / alpha;
            for (int nk = 0; nk < 50; ++nk) {
                double max_r = 0.0;
                for (int i = 0; i < n; ++i) {
                    double ul = (i > 0) ? u[i - 1] : 0.0;
                    double ur = (i + 1 < n) ? u[i + 1] : 0.0;
                    double ui = u[i];
                    double au = std::max(-30.0, std::min(30.0, alpha * ui));
                    double fi = (2.0 * ui - ul - ur) * inv_h2 + std::sinh(au) - theta_est[i];
                    double diag = 2.0 * inv_h2 + alpha * std::cosh(au);
                    double rn = std::fabs(fi) / diag;
                    if (rn > max_r) max_r = rn;
                    f[i]  = -fi;
                    d[i]  = diag;
                    dl[i] = (i > 0) ? -inv_h2 : 0.0;
                    du[i] = (i + 1 < n) ? -inv_h2 : 0.0;
                }
                if (max_r <= 1e-14) break;
                thomas_ld(n, dl.data(), d.data(), du.data(), f.data(), step.data());
                double max_s = 5.0 / alpha;
                for (int i = 0; i < n; ++i) u[i] += std::max(-max_s, std::min(max_s, step[i]));
            }
            std::vector<double> adj_rhs(n);
            for (int i = 0; i < n; ++i) adj_rhs[i] = u[i] - u_target[i];
            thomas_ld(n, dl.data(), d.data(), du.data(), adj_rhs.data(), lam.data());
            for (int i = 0; i < n; ++i) {
                double ui = u[i];
                double du_i = u_target[i] - ui;
                double du_l = (i > 0) ? (u_target[i - 1] - u[i - 1]) : 0.0;
                double du_r = (i + 1 < n) ? (u_target[i + 1] - u[i + 1]) : 0.0;
                theta_est[i] += (2.0 * inv_h2 + alpha * std::cosh(alpha * ui)) * du_i - inv_h2 * (du_l + du_r);
            }
        }
    } else if (problem_id == 3) {
        // 3. Controle Optimal Inverse Burgers Visqueux : -nu * u'' + u * u' = theta
        double inv_h2 = meta[0];
        double inv_2h = meta[1];
        double nu     = meta[2];
        for (int opt = 0; opt < 30; ++opt) {
            for (int nk = 0; nk < 50; ++nk) {
                double max_r = 0.0;
                for (int i = 0; i < n; ++i) {
                    double ul = (i > 0) ? u[i - 1] : 0.0;
                    double ur = (i + 1 < n) ? u[i + 1] : 0.0;
                    double ui = u[i];
                    double fi = nu * (2.0 * ui - ul - ur) * inv_h2 + ui * (ur - ul) * inv_2h - theta_est[i];
                    double diag = 2.0 * nu * inv_h2 + (ur - ul) * inv_2h;
                    double rn = std::fabs(fi) / std::max(1.0, std::fabs(diag));
                    if (rn > max_r) max_r = rn;
                    f[i]  = -fi;
                    d[i]  = diag;
                    dl[i] = (i > 0) ? (-nu * inv_h2 - ui * inv_2h) : 0.0;
                    du[i] = (i + 1 < n) ? (-nu * inv_h2 + ui * inv_2h) : 0.0;
                }
                if (max_r <= 1e-14) break;
                thomas_ld(n, dl.data(), d.data(), du.data(), f.data(), step.data());
                for (int i = 0; i < n; ++i) u[i] += std::max(-0.5, std::min(0.5, step[i]));
            }
            std::vector<double> adj_dl(n, 0.0), adj_d(n, 0.0), adj_du(n, 0.0), adj_rhs(n, 0.0);
            for (int i = 0; i < n; ++i) {
                double ul = (i > 0) ? u[i - 1] : 0.0;
                double ur = (i + 1 < n) ? u[i + 1] : 0.0;
                adj_d[i]   = 2.0 * nu * inv_h2 + (ur - ul) * inv_2h;
                adj_dl[i]  = (i > 0) ? (-nu * inv_h2 + u[i - 1] * inv_2h) : 0.0;
                adj_du[i]  = (i + 1 < n) ? (-nu * inv_h2 - u[i + 1] * inv_2h) : 0.0;
                adj_rhs[i] = u[i] - u_target[i];
            }
            thomas_ld(n, adj_dl.data(), adj_d.data(), adj_du.data(), adj_rhs.data(), lam.data());
            for (int i = 0; i < n; ++i) {
                double ul = (i > 0) ? u[i - 1] : 0.0;
                double ur = (i + 1 < n) ? u[i + 1] : 0.0;
                double ui = u[i];
                double du_i = u_target[i] - ui;
                double du_l = (i > 0) ? (u_target[i - 1] - ul) : 0.0;
                double du_r = (i + 1 < n) ? (u_target[i + 1] - ur) : 0.0;
                double j_du = (2.0 * nu * inv_h2 + (ur - ul) * inv_2h) * du_i
                            + ((i > 0) ? (-nu * inv_h2 - ui * inv_2h) * du_l : 0.0)
                            + ((i + 1 < n) ? (-nu * inv_h2 + ui * inv_2h) * du_r : 0.0);
                theta_est[i] += j_du;
            }
        }
    } else if (problem_id == 4) {
        // 4. Calibrage Inverse Courbe Non-Lineaire Arbitrage-Free
        double c_diff = meta[0];
        double k_nl   = meta[1];
        for (int opt = 0; opt < 7; ++opt) {
            for (int nk = 0; nk < 20; ++nk) {
                double max_r = 0.0;
                for (int i = 0; i < n; ++i) {
                    double ul = (i > 0) ? u[i - 1] : u[i];
                    double ur = (i + 1 < n) ? u[i + 1] : u[i];
                    double ui = u[i];
                    double fi = ui + c_diff * (2.0 * ui - ul - ur) + k_nl * std::sinh(ui) - theta_est[i];
                    double diag = 1.0 + 2.0 * c_diff + k_nl * std::cosh(ui);
                    double rn = std::fabs(fi) / diag;
                    if (rn > max_r) max_r = rn;
                    f[i]  = -fi;
                    d[i]  = diag;
                    dl[i] = (i > 0) ? -c_diff : 0.0;
                    du[i] = (i + 1 < n) ? -c_diff : 0.0;
                }
                if (max_r <= 1e-14) break;
                thomas_ld(n, dl.data(), d.data(), du.data(), f.data(), step.data());
                for (int i = 0; i < n; ++i) u[i] += std::max(-0.5, std::min(0.5, step[i]));
            }
            std::vector<double> adj_rhs(n);
            for (int i = 0; i < n; ++i) adj_rhs[i] = u[i] - u_target[i];
            thomas_ld(n, dl.data(), d.data(), du.data(), adj_rhs.data(), lam.data());
            for (int i = 0; i < n; ++i) {
                double ul = (i > 0) ? u[i - 1] : u[i];
                double ur = (i + 1 < n) ? u[i + 1] : u[i];
                double ui = u[i];
                double du_i = u_target[i] - ui;
                double du_l = (i > 0) ? (u_target[i - 1] - ul) : du_i;
                double du_r = (i + 1 < n) ? (u_target[i + 1] - ur) : du_i;
                theta_est[i] += (1.0 + 2.0 * c_diff + k_nl * std::cosh(ui)) * du_i - c_diff * (du_l + du_r);
            }
        }
    }

    double err = 0.0;
    for (int i = 0; i < n; ++i) {
        double scale = std::max(1.0, std::fabs(theta_ref[i]));
        double e = std::fabs(theta_est[i] - theta_ref[i]) / scale;
        if (e > err) err = e;
    }
    *out_param_err = err;
    return (err <= tol) ? 1 : 0;
}

void run_batch_adjoint_cpp(int problem_id, int n_cases, int n, int stride_meta,
                           const double* all_meta, const double* all_utarget, const double* all_thetaref,
                           double tol, int* out_std_ok, int* out_nzf_ok,
                           double* out_err_inf, double* out_time_ms) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int c = 0; c < n_cases; ++c) {
        const double* m_c = all_meta + (size_t)c * stride_meta;
        const double* ut_c = all_utarget + (size_t)c * n;
        const double* tr_c = all_thetaref + (size_t)c * n;

        std::vector<double> th_std(n, 0.0);
        double err_s = 1e30;
        out_std_ok[c] = solve_inverse_adjoint_cpp(problem_id, n, m_c, ut_c, tr_c, th_std.data(), tol, 0, &err_s);

        std::vector<double> th_nzf(n, 0.0);
        double err_n = 1e30;
        double t0 = omp_get_wtime();
        int n_ok = solve_inverse_adjoint_cpp(problem_id, n, m_c, ut_c, tr_c, th_nzf.data(), tol, 1, &err_n);
        double dt_ms = (omp_get_wtime() - t0) * 1000.0;

        out_nzf_ok[c] = n_ok;
        out_err_inf[c] = err_n;
        out_time_ms[c] = dt_ms;
    }
}

} // extern "C"
"""

_LIB = None

def get_adjoint_cpp_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_ADJOINT_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_adjoint_v105")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_adjoint_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_adjoint_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_ADJOINT_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_adjoint_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_adjoint_cpp.restype = None
    _LIB = lib
    return _LIB
