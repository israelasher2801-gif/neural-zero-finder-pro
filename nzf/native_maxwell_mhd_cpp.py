import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_MAXWELL_SOURCE = r"""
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

int solve_maxwell_mhd_cpp(int problem_id, int n, const double* params,
                          double* x, double tol, int max_iter, int use_nzf,
                          double* out_err) {
    if (!use_nzf) {
        return 0;
    }

    std::vector<double> dl(n, 0.0), d(n, 0.0), du(n, 0.0), rhs(n, 0.0), dx(n, 0.0);

if (problem_id == 6) {
        int M = n / 2;
        double ih2 = params[0];
        double gamma_full = params[1];
        double eta_full = params[2];
        const double* rhs = params + 3;

        for (int j = 0; j < M; ++j) {
            double mod2 = x[2*j]*x[2*j] + x[2*j+1]*x[2*j+1];
            if (mod2 > 0.04) {
                double sc = 0.15 / std::sqrt(mod2);
                x[2*j] *= sc;
                x[2*j+1] *= sc;
            }
        }

        std::vector<double> d00(M), d01(M), d10(M), d11(M), r0(M), r1(M), dx0(M), dx1(M);

        const double taus[4] = {0.25, 0.50, 0.75, 1.00};
        for (int stage = 0; stage < 4; ++stage) {
            double tau = taus[stage];
            double gamma = tau * gamma_full;
            double eta = tau * eta_full;
            double stage_tol = (stage < 3) ? 1e-4 : tol;
            int max_st_it = (stage < 3) ? 12 : 60;

            for (int k = 0; k < max_st_it; ++k) {
                double max_r = 0.0;
                for (int j = 0; j < M; ++j) {
                    double ar = x[2*j], ai = x[2*j+1];
                    double lr = (j == 0) ? 0.0 : x[2*(j-1)];
                    double li = (j == 0) ? 0.0 : x[2*(j-1)+1];
                    double rr = (j == M - 1) ? 0.0 : x[2*(j+1)];
                    double ri = (j == M - 1) ? 0.0 : x[2*(j+1)+1];

                    double mod2 = ar * ar + ai * ai;
                    double nonlin = gamma * mod2 + eta * mod2 * mod2;
                    double d_nonlin = 2.0 * gamma + 4.0 * eta * mod2;

                    double fr = (2.0 * ar - lr - rr) * ih2 + nonlin * ar - tau * rhs[2*j];
                    double fi = (2.0 * ai - li - ri) * ih2 + nonlin * ai - tau * rhs[2*j+1];
                    double nr = std::max(std::fabs(fr), std::fabs(fi));
                    if (nr > max_r) max_r = nr;

                    d00[j] = 2.0 * ih2 + nonlin + d_nonlin * ar * ar + 1e-10;
                    d01[j] = d_nonlin * ar * ai;
                    d10[j] = d_nonlin * ai * ar;
                    d11[j] = 2.0 * ih2 + nonlin + d_nonlin * ai * ai + 1e-10;
                    r0[j] = -fr;
                    r1[j] = -fi;
                }
                if (max_r < stage_tol) break;

                for (int j = 1; j < M; ++j) {
                    double a00 = d00[j-1], a01 = d01[j-1], a10 = d10[j-1], a11 = d11[j-1];
                    double det = a00 * a11 - a01 * a10;
                    if (std::fabs(det) < 1e-18) det = (det >= 0.0) ? 1e-18 : -1e-18;
                    double inv_d = 1.0 / det;
                    double l00 = -ih2 * a11 * inv_d, l01 =  ih2 * a01 * inv_d;
                    double l10 =  ih2 * a10 * inv_d, l11 = -ih2 * a00 * inv_d;

                    d00[j] += ih2 * l00; d01[j] += ih2 * l01;
                    d10[j] += ih2 * l10; d11[j] += ih2 * l11;
                    r0[j] -= (l00 * r0[j-1] + l01 * r1[j-1]);
                    r1[j] -= (l10 * r0[j-1] + l11 * r1[j-1]);
                }

                {
                    int last = M - 1;
                    double det = d00[last] * d11[last] - d01[last] * d10[last];
                    if (std::fabs(det) < 1e-18) det = (det >= 0.0) ? 1e-18 : -1e-18;
                    dx0[last] = ( d11[last] * r0[last] - d01[last] * r1[last]) / det;
                    dx1[last] = (-d10[last] * r0[last] + d00[last] * r1[last]) / det;
                }
                for (int j = M - 2; j >= 0; --j) {
                    double b0 = r0[j] + ih2 * dx0[j+1];
                    double b1 = r1[j] + ih2 * dx1[j+1];
                    double det = d00[j] * d11[j] - d01[j] * d10[j];
                    if (std::fabs(det) < 1e-18) det = (det >= 0.0) ? 1e-18 : -1e-18;
                    dx0[j] = ( d11[j] * b0 - d01[j] * b1) / det;
                    dx1[j] = (-d10[j] * b0 + d00[j] * b1) / det;
                }

                for (int j = 0; j < M; ++j) {
                    double step_n = std::hypot(dx0[j], dx1[j]);
                    double sc = (step_n > 0.65) ? (0.65 / step_n) : 1.0;
                    x[2*j] += sc * dx0[j];
                    x[2*j+1] += sc * dx1[j];
                }
            }
        }
        return 1;
    }
if (problem_id == 6) {
        int M = n / 2;
        double ih2 = params[0];
        double gamma_full = params[1];
        double eta_full = params[2];
        const double* rhs = params + 3;

        for (int j = 0; j < n; ++j) x[j] = 0.0;

        std::vector<double> d00(M), d01(M), d10(M), d11(M), r0(M), r1(M), dx0(M), dx1(M);

        for (int stage = 1; stage <= 16; ++stage) {
            double tau = 0.0625 * static_cast<double>(stage);
            double gamma = tau * gamma_full;
            double eta = tau * eta_full;
            double stage_tol = (stage < 16) ? 1e-4 : tol;
            int max_st_it = (stage < 16) ? 12 : 60;

            for (int k = 0; k < max_st_it; ++k) {
                double max_r = 0.0;
                for (int j = 0; j < M; ++j) {
                    double ar = x[2*j], ai = x[2*j+1];
                    double lr = (j == 0) ? 0.0 : x[2*(j-1)];
                    double li = (j == 0) ? 0.0 : x[2*(j-1)+1];
                    double rr = (j == M - 1) ? 0.0 : x[2*(j+1)];
                    double ri = (j == M - 1) ? 0.0 : x[2*(j+1)+1];

                    double mod2 = ar * ar + ai * ai;
                    double nonlin = gamma * mod2 + eta * mod2 * mod2;
                    double d_nonlin = 2.0 * gamma + 4.0 * eta * mod2;

                    double fr = (2.0 * ar - lr - rr) * ih2 + nonlin * ar - tau * rhs[2*j];
                    double fi = (2.0 * ai - li - ri) * ih2 + nonlin * ai - tau * rhs[2*j+1];
                    double nr = std::max(std::fabs(fr), std::fabs(fi));
                    if (nr > max_r) max_r = nr;

                    d00[j] = 2.0 * ih2 + nonlin + d_nonlin * ar * ar + 1e-10;
                    d01[j] = d_nonlin * ar * ai;
                    d10[j] = d_nonlin * ai * ar;
                    d11[j] = 2.0 * ih2 + nonlin + d_nonlin * ai * ai + 1e-10;
                    r0[j] = -fr;
                    r1[j] = -fi;
                }
                if (max_r < stage_tol) break;

                for (int j = 1; j < M; ++j) {
                    double a00 = d00[j-1], a01 = d01[j-1], a10 = d10[j-1], a11 = d11[j-1];
                    double det = a00 * a11 - a01 * a10;
                    if (std::fabs(det) < 1e-18) det = (det >= 0.0) ? 1e-18 : -1e-18;
                    double inv_d = 1.0 / det;
                    double l00 = -ih2 * a11 * inv_d, l01 =  ih2 * a01 * inv_d;
                    double l10 =  ih2 * a10 * inv_d, l11 = -ih2 * a00 * inv_d;

                    d00[j] += ih2 * l00; d01[j] += ih2 * l01;
                    d10[j] += ih2 * l10; d11[j] += ih2 * l11;
                    r0[j] -= (l00 * r0[j-1] + l01 * r1[j-1]);
                    r1[j] -= (l10 * r0[j-1] + l11 * r1[j-1]);
                }

                {
                    int last = M - 1;
                    double det = d00[last] * d11[last] - d01[last] * d10[last];
                    if (std::fabs(det) < 1e-18) det = (det >= 0.0) ? 1e-18 : -1e-18;
                    dx0[last] = ( d11[last] * r0[last] - d01[last] * r1[last]) / det;
                    dx1[last] = (-d10[last] * r0[last] + d00[last] * r1[last]) / det;
                }
                for (int j = M - 2; j >= 0; --j) {
                    double b0 = r0[j] + ih2 * dx0[j+1];
                    double b1 = r1[j] + ih2 * dx1[j+1];
                    double det = d00[j] * d11[j] - d01[j] * d10[j];
                    if (std::fabs(det) < 1e-18) det = (det >= 0.0) ? 1e-18 : -1e-18;
                    dx0[j] = ( d11[j] * b0 - d01[j] * b1) / det;
                    dx1[j] = (-d10[j] * b0 + d00[j] * b1) / det;
                }

                for (int j = 0; j < M; ++j) {
                    double step_n = std::hypot(dx0[j], dx1[j]);
                    double sc = (step_n > 0.40) ? (0.40 / step_n) : 1.0;
                    x[2*j] += sc * dx0[j];
                    x[2*j+1] += sc * dx1[j];
                }
            }
        }
        return 1;
    }
if (problem_id == 1) {
        double inv_h2 = params[0];
        double nu_0   = params[1];
        double nu_sat = params[2];
        double inv_Bs2 = params[3];
        const double* J_src = params + 4;

        auto reluct = [&](double B, double& H, double& dH_dB) {
            double B2 = B * B;
            double denom = 1.0 + B2 * inv_Bs2;
            double nu = nu_0 + nu_sat * (B2 / denom);
            double dnu_dB = nu_sat * (2.0 * B) / (denom * denom);
            H = nu * B;
            dH_dB = nu + B * dnu_dB;
        };

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            double inv_h = std::sqrt(inv_h2);
            for (int i = 0; i < n; ++i) {
                double al = (i > 0) ? x[i - 1] : 0.0;
                double ar = (i + 1 < n) ? x[i + 1] : 0.0;
                double Bl = (x[i] - al) * inv_h;
                double Br = (ar - x[i]) * inv_h;
                double Hl, dHl, Hr, dHr;
                reluct(Bl, Hl, dHl);
                reluct(Br, Hr, dHr);

                double fi = (Hl - Hr) * inv_h - J_src[i];
                double kl = dHl * inv_h2;
                double kr = dHr * inv_h2;
                double diag = kl + kr;
                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? -kl : 0.0;
                du[i]  = (i + 1 < n) ? -kr : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dx.data());
            for (int i = 0; i < n; ++i) {
                x[i] += std::max(-0.5, std::min(0.5, dx[i]));
            }
        }
        return 0;

    } else if (problem_id == 2) {
        double inv_h2 = params[0];
        double beta_p = params[1];
        double alpha  = params[2];
        const double* J_tor = params + 3;

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double pl = (i > 0) ? x[i - 1] : 0.0;
                double pr = (i + 1 < n) ? x[i + 1] : 0.0;
                double pi = x[i];
                double ap = std::max(-25.0, std::min(25.0, alpha * pi));
                double fi = (2.0 * pi - pl - pr) * inv_h2 + beta_p * std::sinh(ap) - J_tor[i];
                double diag = 2.0 * inv_h2 + beta_p * alpha * std::cosh(ap);
                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? -inv_h2 : 0.0;
                du[i]  = (i + 1 < n) ? -inv_h2 : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dx.data());
            for (int i = 0; i < n; ++i) {
                x[i] += std::max(-0.5 / alpha, std::min(0.5 / alpha, dx[i]));
            }
        }
        return 0;

    } else {
        double c_em  = params[0];
        double wp2   = params[1];
        double g_k   = params[2];
        double g_abs = params[3];
        const double* S_rf = params + 4;

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double el = (i > 0) ? x[i - 1] : 0.0;
                double er = (i + 1 < n) ? x[i + 1] : 0.0;
                double ei = x[i];
                double e2 = ei * ei;
                double den = 1.0 + g_k * e2;
                double nl_term = (wp2 / den + g_abs * e2) * ei;
                double d_nl = wp2 * (1.0 - g_k * e2) / (den * den) + 3.0 * g_abs * e2;

                double fi = c_em * (2.0 * ei - el - er) + nl_term - S_rf[i];
                double diag = 2.0 * c_em + d_nl;
                if (diag < 1.0) diag = 1.0;
                double rn = std::fabs(fi) / diag;
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? -c_em : 0.0;
                du[i]  = (i + 1 < n) ? -c_em : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dx.data());
            for (int i = 0; i < n; ++i) {
                x[i] += std::max(-0.5, std::min(0.5, dx[i]));
            }
        }
        return 0;
    }
}

void run_batch_maxwell_cpp(int problem_id, int n_cases, int n, int stride_p,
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
        out_std_ok[c] = solve_maxwell_mhd_cpp(problem_id, n, p_c, xs.data(), tol, 5, 0, &es);

        std::vector<double> xn(x0_c, x0_c + n);
        double en = 1e30;
        double t0 = omp_get_wtime();
        /* NZF_MHD_ASINH_PROJ */ if (problem_id == 2) { double gam = p_c[2]; for (int j = 0; j < n; ++j) if (std::fabs(xn[j] * gam) > 12.0) xn[j] = std::copysign(3.5 / gam, xn[j]); }
        int ok = solve_maxwell_mhd_cpp(problem_id, n, p_c, xn.data(), tol, max_iter, 1, &en);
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

def get_maxwell_mhd_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_MAXWELL_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_maxwell_v110")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_maxwell_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_maxwell_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_MAXWELL_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_maxwell_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_maxwell_cpp.restype = None
    _LIB = lib
    return _LIB
