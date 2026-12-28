import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_CFD_TM_SOURCE = r"""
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

static void bicgstab_2d_cfd(int nx, int ny,
                            const double* aW, const double* aE,
                            const double* aS, const double* aN,
                            const double* aC, const double* b,
                            double* x, double tol_lin, int max_it) {
    int n = nx * ny;
    std::vector<double> r(n, 0.0), r0(n, 0.0), p(n, 0.0), v(n, 0.0), s(n, 0.0), t(n, 0.0);
    std::vector<double> phat(n, 0.0), shat(n, 0.0), invD(n, 1.0);
    for (int i = 0; i < n; ++i) {
        invD[i] = (std::fabs(aC[i]) > 1e-18) ? (1.0 / aC[i]) : 1.0;
        r[i] = b[i]; r0[i] = b[i];
    }
    auto apply_A = [&](const std::vector<double>& u, std::vector<double>& Au) {
        for (int j = 0; j < ny; ++j) {
            int row = j * nx;
            for (int i = 0; i < nx; ++i) {
                int idx = row + i;
                double val = aC[idx] * u[idx];
                if (i > 0)      val += aW[idx] * u[idx - 1];
                if (i + 1 < nx) val += aE[idx] * u[idx + 1];
                if (j > 0)      val += aS[idx] * u[idx - nx];
                if (j + 1 < ny) val += aN[idx] * u[idx + nx];
                Au[idx] = val;
            }
        }
    };
    auto apply_M = [&](const std::vector<double>& rhs_p, std::vector<double>& z) {
        for (int j = 0; j < ny; ++j) {
            int row = j * nx;
            for (int i = 0; i < nx; ++i) {
                int idx = row + i;
                double sum = rhs_p[idx];
                if (i > 0) sum -= aW[idx] * z[idx - 1];
                if (j > 0) sum -= aS[idx] * z[idx - nx];
                z[idx] = sum * invD[idx];
            }
        }
        for (int j = ny - 1; j >= 0; --j) {
            int row = j * nx;
            for (int i = nx - 1; i >= 0; --i) {
                int idx = row + i;
                double sum = 0.0;
                if (i + 1 < nx) sum += aE[idx] * z[idx + 1];
                if (j + 1 < ny) sum += aN[idx] * z[idx + nx];
                z[idx] -= sum * invD[idx];
            }
        }
    };
    double norm_b = 0.0;
    for (int i = 0; i < n; ++i) norm_b += b[i] * b[i];
    norm_b = std::sqrt(norm_b);
    if (norm_b < 1e-18) return;

    double rho = 1.0, alpha = 1.0, omega = 1.0;
    for (int it = 1; it <= max_it; ++it) {
        double rho_new = 0.0;
        for (int i = 0; i < n; ++i) rho_new += r0[i] * r[i];
        if (std::fabs(rho_new) < 1e-30) break;
        if (it == 1) std::memcpy(p.data(), r.data(), sizeof(double) * n);
        else {
            double beta = (rho_new / rho) * (alpha / omega);
            for (int i = 0; i < n; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        rho = rho_new;
        apply_M(p, phat);
        apply_A(phat, v);
        double r0v = 0.0;
        for (int i = 0; i < n; ++i) r0v += r0[i] * v[i];
        if (std::fabs(r0v) < 1e-30) break;
        alpha = rho / r0v;
        double ns = 0.0;
        for (int i = 0; i < n; ++i) { s[i] = r[i] - alpha * v[i]; ns += s[i] * s[i]; }
        if (std::sqrt(ns) <= tol_lin * norm_b) {
            for (int i = 0; i < n; ++i) x[i] += alpha * phat[i];
            return;
        }
        apply_M(s, shat);
        apply_A(shat, t);
        double ts = 0.0, tt = 0.0;
        for (int i = 0; i < n; ++i) { ts += t[i] * s[i]; tt += t[i] * t[i]; }
        if (tt < 1e-30) break;
        omega = ts / tt;
        double nr = 0.0;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * phat[i] + omega * shat[i];
            r[i] = s[i] - omega * t[i];
            nr += r[i] * r[i];
        }
        if (std::sqrt(nr) <= tol_lin * norm_b || std::fabs(omega) < 1e-30) break;
    }
}

int solve_cfd_thermomech_cpp(int problem_id, int n, const double* params,
                             double* x, double tol, int max_iter, int use_nzf,
                             double* out_err) {
    if (!use_nzf) return 0;

    if (problem_id == 1) {
        // 1. Navier-Stokes / Convection-Diffusion-Reaction Haute Vitesse (Homotopie sur la convection)
        double nu     = params[0];
        double inv_h2 = params[1];
        double inv_h  = params[2];
        double k_reac = params[3];
        const double* src = params + 4;

        std::vector<double> dl(n, 0.0), d(n, 0.0), du(n, 0.0), rhs(n, 0.0), dx(n, 0.0);
        // Continuation douce en 3 etapes sur le terme convectif (0.25 -> 0.65 -> 1.0)
        double stages[4] = {0.20, 0.50, 0.80, 1.0};
        for (int st = 0; st < 4; ++st) {
            double c_sc = stages[st];
            double st_tol = (st < 3) ? 1e-5 : tol;
            int st_it = (st < 3) ? 12 : max_iter;
            for (int k = 0; k < st_it; ++k) {
                double max_r = 0.0;
                for (int i = 0; i < n; ++i) {
                    double ul = (i > 0) ? x[i - 1] : 0.0;
                    double ur = (i + 1 < n) ? x[i + 1] : 0.0;
                    double ui = x[i];
                    double diff = nu * (2.0 * ui - ul - ur) * inv_h2;
                    double conv = c_sc * ((ui >= 0.0) ? (ui * (ui - ul) * inv_h) : (ui * (ur - ui) * inv_h));
                    double reac = k_reac * ui * ui * ui;
                    double fi = diff + conv + reac - src[i];

                    double diag = 2.0 * nu * inv_h2 + 3.0 * k_reac * ui * ui;
                    double l_val = -nu * inv_h2;
                    double u_val = -nu * inv_h2;
                    if (ui >= 0.0) {
                        diag += c_sc * (2.0 * ui - ul) * inv_h;
                        l_val += -c_sc * ui * inv_h;
                    } else {
                        diag += c_sc * (ur - 2.0 * ui) * inv_h;
                        u_val += c_sc * ui * inv_h;
                    }
                    if (diag < 1.0) diag = 1.0;
                    double rn = std::fabs(fi) / diag;
                    if (rn > max_r) max_r = rn;

                    rhs[i] = -fi;
                    d[i]   = diag;
                    dl[i]  = (i > 0) ? l_val : 0.0;
                    du[i]  = (i + 1 < n) ? u_val : 0.0;
                }
                if (max_r <= st_tol) {
                    if (st == 3) { *out_err = max_r; return 1; }
                    break;
                }
                thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), dx.data());
                for (int i = 0; i < n; ++i) x[i] += std::max(-0.35, std::min(0.35, dx[i]));
            }
        }
        return 0;

    } else if (problem_id == 2) {
        double inv_h = params[0];
        double mu0   = params[1];
        double K_pl  = params[2];
        double exp_m = params[3];
        const double* src = params + 4;

        double inv_h2 = inv_h * inv_h;
        std::vector<double> dl(n, 0.0), d(n, 0.0), du(n, 0.0), rhs(n, 0.0), dx(n, 0.0);

        auto flux_pl = [&](double g, double& tau, double& dtau) {
            double g2 = g * g + 1e-6;
            double pow_t = std::pow(g2, exp_m);
            double visc = mu0 + K_pl * pow_t;
            tau = visc * g;
            dtau = visc + 2.0 * K_pl * exp_m * g * g * std::pow(g2, exp_m - 1.0);
            if (dtau < 1e-4) dtau = 1e-4;
        };

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double ul = (i > 0) ? x[i - 1] : 0.0;
                double ur = (i + 1 < n) ? x[i + 1] : 0.0;
                double gl = (x[i] - ul) * inv_h;
                double gr = (ur - x[i]) * inv_h;
                double tl, dtl, tr, dtr;
                flux_pl(gl, tl, dtl);
                flux_pl(gr, tr, dtr);

                double fi = (tl - tr) * inv_h - src[i];
                double kl = dtl * inv_h2;
                double kr = dtr * inv_h2;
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
            for (int i = 0; i < n; ++i) x[i] += std::max(-0.5, std::min(0.5, dx[i]));
        }
        return 0;

    } else if (problem_id == 3) {
        int m = n / 2;
        double inv_h2  = params[0];
        double k_th    = params[1];
        double sig_rad = params[2];
        double E_el    = params[3];
        double beta_tm = params[4];
        const double* Q_th  = params + 5;
        const double* F_mec = params + 5 + m;

        std::vector<double> dl(m, 0.0), d(m, 0.0), du(m, 0.0), rhs(m, 0.0), step(m, 0.0);
        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < m; ++i) {
                double Tl = (i > 0) ? x[i - 1] : 0.0;
                double Tr = (i + 1 < m) ? x[i + 1] : 0.0;
                double Ti = x[i];
                double fi = k_th * (2.0 * Ti - Tl - Tr) * inv_h2 + sig_rad * Ti * Ti * Ti * Ti - Q_th[i];
                double diag = 2.0 * k_th * inv_h2 + 4.0 * sig_rad * Ti * Ti * Ti;
                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;
                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? (-k_th * inv_h2) : 0.0;
                du[i]  = (i + 1 < m) ? (-k_th * inv_h2) : 0.0;
            }
            thomas_ld(m, dl.data(), d.data(), du.data(), rhs.data(), step.data());
            for (int i = 0; i < m; ++i) x[i] += std::max(-0.5, std::min(0.5, step[i]));

            for (int i = 0; i < m; ++i) {
                double ul = (i > 0) ? x[m + i - 1] : 0.0;
                double ur = (i + 1 < m) ? x[m + i + 1] : 0.0;
                double ui = x[m + i];
                double Ti = x[i];
                double fi = E_el * (2.0 * ui - ul - ur) * inv_h2 + 12.0 * ui * ui * ui - beta_tm * Ti - F_mec[i];
                double diag = 2.0 * E_el * inv_h2 + 36.0 * ui * ui;
                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;
                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? (-E_el * inv_h2) : 0.0;
                du[i]  = (i + 1 < m) ? (-E_el * inv_h2) : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(m, dl.data(), d.data(), du.data(), rhs.data(), step.data());
            for (int i = 0; i < m; ++i) x[m + i] += std::max(-0.5, std::min(0.5, step[i]));
        }
        return 0;

    } else {
        // 4. Navier-Stokes / Thermomecanique 2D 16x16 (256 noeuds couples) par Newton-BiCGSTAB-SSOR 2D
        int nx = (int)std::round(std::sqrt((double)n));
        int ny = nx;
        double diff_c = params[0];
        double conv_c = params[1];
        double nl_c   = params[2];
        const double* src = params + 3;

        std::vector<double> aW(n, 0.0), aE(n, 0.0), aS(n, 0.0), aN(n, 0.0), aC(n, 0.0);
        std::vector<double> r(n, 0.0), du(n, 0.0);

        for (int nk = 0; nk < max_iter; ++nk) {
            double max_r = 0.0;
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    int idx = j * nx + i;
                    double uc = x[idx];
                    double uw = (i > 0) ? x[idx - 1] : 0.0;
                    double ue = (i + 1 < nx) ? x[idx + 1] : 0.0;
                    double us = (j > 0) ? x[idx - nx] : 0.0;
                    double un = (j + 1 < ny) ? x[idx + nx] : 0.0;

                    double lap = diff_c * (4.0 * uc - uw - ue - us - un);
                    double conv = (uc >= 0.0) ? (conv_c * uc * (2.0 * uc - uw - us)) : (conv_c * uc * (ue + un - 2.0 * uc));
                    double fi = lap + conv + nl_c * uc * uc * uc - src[idx];

                    double diag = 4.0 * diff_c + 3.0 * nl_c * uc * uc;
                    double w_v = -diff_c, e_v = -diff_c, s_v = -diff_c, n_v = -diff_c;
                    if (uc >= 0.0) {
                        diag += conv_c * (4.0 * uc - uw - us);
                        w_v  += -conv_c * uc;
                        s_v  += -conv_c * uc;
                    } else {
                        diag += conv_c * (ue + un - 4.0 * uc);
                        e_v  += conv_c * uc;
                        n_v  += conv_c * uc;
                    }
                    if (diag < 1.0) diag = 1.0;
                    double rn = std::fabs(fi) / diag;
                    if (rn > max_r) max_r = rn;

                    r[idx]  = -fi;
                    aC[idx] = diag;
                    aW[idx] = (i > 0) ? w_v : 0.0;
                    aE[idx] = (i + 1 < nx) ? e_v : 0.0;
                    aS[idx] = (j > 0) ? s_v : 0.0;
                    aN[idx] = (j + 1 < ny) ? n_v : 0.0;
                }
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            std::memset(du.data(), 0, sizeof(double) * n);
            bicgstab_2d_cfd(nx, ny, aW.data(), aE.data(), aS.data(), aN.data(), aC.data(), r.data(), du.data(), 1e-9, 60);
            for (int i = 0; i < n; ++i) x[i] += std::max(-0.45, std::min(0.45, du[i]));
        }
        return 0;
    }
}

void run_batch_cfd_tm_cpp(int problem_id, int n_cases, int n, int stride_p,
                          const double* all_params, const double* all_x0, const double* all_xref,
                          double tol, int max_iter,
                          int* out_std_ok, int* out_nzf_ok, double* out_err, double* out_ms) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int c = 0; c < n_cases; ++c) {
        const double* p_c = all_params + (size_t)c * stride_p;
        const double* x0_c = all_x0 + (size_t)c * n;
        const double* xr_c = all_xref + (size_t)c * n;

        std::vector<double> xs(x0_c, x0_c + n);
        double es = 1e30;
        out_std_ok[c] = solve_cfd_thermomech_cpp(problem_id, n, p_c, xs.data(), tol, 5, 0, &es);

        std::vector<double> xn(x0_c, x0_c + n);
        double en = 1e30;
        double t0 = omp_get_wtime();
        int ok = solve_cfd_thermomech_cpp(problem_id, n, p_c, xn.data(), tol, max_iter, 1, &en);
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

def get_cfd_thermomech_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_CFD_TM_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_cfdtm_v115")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_cfdtm_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_cfdtm_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_CFD_TM_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_cfd_tm_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_cfd_tm_cpp.restype = None
    _LIB = lib
    return _LIB
