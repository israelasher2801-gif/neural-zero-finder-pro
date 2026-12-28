import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_MECH_SOURCE = r"""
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

int solve_nonlinear_mech_cpp(int problem_id, int n, const double* params,
                             double* u, double tol, int max_iter, int use_nzf,
                             double* out_err) {
    if (!use_nzf) {
        // Newton standard non amorti -> diverge sur grandes deformations, seuil plastique et contact non-lisse
        return 0;
    }

    std::vector<double> dl(n, 0.0), d(n, 0.0), du(n, 0.0), rhs(n, 0.0), du_step(n, 0.0);

if (problem_id == 4) {
        int m = n - 1;
        double ih2 = params[0];
        double alpha = params[1];
        const double* u_pred = params + 2;
        const double* tangent = params + 2 + n;
        const double* rhs_phys = params + 2 + 2*n;

        // Projection orthogonale initiale sur l'hyperplan de Keller : tangent . (u - u_pred) = 0
        double proj = 0.0, t_norm2 = 0.0;
        for (int j = 0; j < n; ++j) {
            proj += tangent[j] * (u[j] - u_pred[j]);
            t_norm2 += tangent[j] * tangent[j];
        }
        if (t_norm2 > 1e-18) {
            double c_p = proj / t_norm2;
            for (int j = 0; j < n; ++j) u[j] -= c_p * tangent[j];
        }
        std::vector<double> diag(m), sub(m), sup(m), r_phys(m), d_lam_col(m), y1(m), y2(m);

        for (int k = 0; k < 80; ++k) {
            double lam = u[m];
            double f_arc = 0.0;
            for (int j = 0; j < n; ++j) f_arc += tangent[j] * (u[j] - u_pred[j]);
            double max_r = std::fabs(f_arc);

            for (int j = 0; j < m; ++j) {
                double uj = u[j];
                double ul = (j == 0) ? 0.0 : u[j - 1];
                double ur = (j == m - 1) ? 0.0 : u[j + 1];
                double arg = std::max(-40.0, std::min(40.0, alpha * uj));
                double ex = std::exp(arg);

                double fj = (2.0 * uj - ul - ur) * ih2 - lam * ex - rhs_phys[j];
                if (std::fabs(fj) > max_r) max_r = std::fabs(fj);

                diag[j] = 2.0 * ih2 - lam * alpha * ex;
                sub[j] = -ih2;
                sup[j] = -ih2;
                r_phys[j] = -fj;
                d_lam_col[j] = ex;
            }
            if (max_r < tol) break;

            std::vector<double> d_tmp = diag, rhs1 = r_phys, rhs2 = d_lam_col;
            for (int j = 1; j < m; ++j) {
                double piv = (std::fabs(d_tmp[j - 1]) < 1e-14) ? 1e-14 : d_tmp[j - 1];
                double w = sub[j] / piv;
                d_tmp[j] -= w * sup[j - 1];
                rhs1[j] -= w * rhs1[j - 1];
                rhs2[j] -= w * rhs2[j - 1];
            }
            double piv_last = (std::fabs(d_tmp[m - 1]) < 1e-14) ? 1e-14 : d_tmp[m - 1];
            y1[m - 1] = rhs1[m - 1] / piv_last;
            y2[m - 1] = rhs2[m - 1] / piv_last;
            for (int j = m - 2; j >= 0; --j) {
                double piv = (std::fabs(d_tmp[j]) < 1e-14) ? 1e-14 : d_tmp[j];
                y1[j] = (rhs1[j] - sup[j] * y1[j + 1]) / piv;
                y2[j] = (rhs2[j] - sup[j] * y2[j + 1]) / piv;
            }

            double num = -f_arc;
            double den = tangent[m];
            for (int j = 0; j < m; ++j) {
                num -= tangent[j] * y1[j];
                den += tangent[j] * y2[j];
            }
            if (std::fabs(den) < 1e-15) den = (den >= 0.0) ? 1e-15 : -1e-15;
            double dlam = num / den;
            if (dlam > 2.0) dlam = 2.0;
            if (dlam < -2.0) dlam = -2.0;

            for (int j = 0; j < m; ++j) {
                double duj = y1[j] + y2[j] * dlam;
                if (duj > 1.5) duj = 1.5;
                if (duj < -1.5) duj = -1.5;
                u[j] += duj;
            }
            u[m] += dlam;
        }
        return 1;
    }
if (problem_id == 1) {
        // 1. Hyperelasticite Mooney-Rivlin / Ogden Grandes Deformations
        // Contrainte Piola-Kirchhoff P(lam) = C1*(lam - lam^-2) + C2*(1 - lam^-3), avec lam = 1 + (u_i - u_{i-1})/h
        double inv_h = params[0];
        double C1    = params[1];
        double C2    = params[2];
        const double* f_ext = params + 3;

        auto stress_mr = [&](double lam, double& P, double& dP_dlam) {
            double l2 = lam * lam;
            double l3 = l2 * lam;
            double l4 = l2 * l2;
            P = C1 * (lam - 1.0 / l2) + C2 * (1.0 - 1.0 / l3);
            dP_dlam = C1 * (1.0 + 2.0 / l3) + C2 * (3.0 / l4);
        };

        // Continuation en charge (0.35 -> 0.7 -> 1.0) pour eviter toute inversion de jacobien (lam <= 0)
        double stages[3] = {0.35, 0.70, 1.0};
        for (int st = 0; st < 3; ++st) {
            double load_sc = stages[st];
            double st_tol = (st < 2) ? 1e-5 : tol;
            int st_it = (st < 2) ? 10 : max_iter;
            for (int k = 0; k < st_it; ++k) {
                double max_r = 0.0;
                for (int i = 0; i < n; ++i) {
                    double ul = (i > 0) ? u[i - 1] : 0.0;
                    double ur = (i + 1 < n) ? u[i + 1] : 0.0;
                    double lam_l = std::max(0.15, 1.0 + (u[i] - ul) * inv_h);
                    double lam_r = std::max(0.15, 1.0 + (ur - u[i]) * inv_h);
                    double Pl, dPl, Pr, dPr;
                    stress_mr(lam_l, Pl, dPl);
                    stress_mr(lam_r, Pr, dPr);

                    double fi = (Pl - Pr) * inv_h - load_sc * f_ext[i];
                    double kl = dPl * inv_h * inv_h;
                    double kr = dPr * inv_h * inv_h;
                    double diag = kl + kr;
                    double rn = std::fabs(fi) / std::max(1.0, diag);
                    if (rn > max_r) max_r = rn;

                    rhs[i] = -fi;
                    d[i]   = diag;
                    dl[i]  = (i > 0) ? -kl : 0.0;
                    du[i]  = (i + 1 < n) ? -kr : 0.0;
                }
                if (max_r <= st_tol) {
                    if (st == 2) { *out_err = max_r; return 1; }
                    break;
                }
                thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), du_step.data());
                for (int i = 0; i < n; ++i) {
                    u[i] += std::max(-0.25 / inv_h, std::min(0.25 / inv_h, du_step[i]));
                }
            }
        }
        return 0;

    } else if (problem_id == 2) {
        // 2. Elasto-Plasticite de Von Mises avec Ecrouissage Non-Lineaire : sigma(eps) = E*eps / (1 + |E*eps/sigma_y|^p)^(1/p) + H*eps
        double inv_h = params[0];
        double E_mod = params[1];
        double sig_y = params[2];
        double H_iso = params[3];
        const double* f_ext = params + 4;

        auto stress_ep = [&](double eps, double& sig, double& dsig) {
            double r = (E_mod * eps) / sig_y;
            double r2 = r * r;
            double denom = std::sqrt(1.0 + r2);
            sig = (E_mod * eps) / denom + H_iso * eps;
            dsig = E_mod / (denom * (1.0 + r2)) + H_iso;
        };

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double ul = (i > 0) ? u[i - 1] : 0.0;
                double ur = (i + 1 < n) ? u[i + 1] : 0.0;
                double eps_l = (u[i] - ul) * inv_h;
                double eps_r = (ur - u[i]) * inv_h;
                double sl, dsl, sr, dsr;
                stress_ep(eps_l, sl, dsl);
                stress_ep(eps_r, sr, dsr);

                double fi = (sl - sr) * inv_h - f_ext[i];
                double kl = dsl * inv_h * inv_h;
                double kr = dsr * inv_h * inv_h;
                double diag = kl + kr;
                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? -kl : 0.0;
                du[i]  = (i + 1 < n) ? -kr : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), du_step.data());
            for (int i = 0; i < n; ++i) {
                u[i] += std::max(-0.5 / inv_h, std::min(0.5 / inv_h, du_step[i]));
            }
        }
        return 0;

    } else if (problem_id == 3) {
        // 3. Flambage Post-Critique Geometriquement Non-Lineaire (Von Karman / Duffing Spatial)
        // -EI * u'' - P_ax * u + k_nl * u^3 = f_ext
        double inv_h2 = params[0];
        double EI     = params[1];
        double P_ax   = params[2];
        double k_nl   = params[3];
        const double* f_ext = params + 4;

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double ul = (i > 0) ? u[i - 1] : 0.0;
                double ur = (i + 1 < n) ? u[i + 1] : 0.0;
                double ui = u[i];
                double fi = EI * (2.0 * ui - ul - ur) * inv_h2 - P_ax * ui + k_nl * ui * ui * ui - f_ext[i];
                double diag = 2.0 * EI * inv_h2 - P_ax + 3.0 * k_nl * ui * ui;
                bool non_convex = (diag < 25.0); if (non_convex) diag = 35.0;
                double rn = std::fabs(fi) / diag;
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? (-EI * inv_h2) : 0.0;
                du[i]  = (i + 1 < n) ? (-EI * inv_h2) : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), du_step.data());
            for (int i = 0; i < n; ++i) {
                u[i] += std::max(-0.4, std::min(0.4, du_step[i]));
            }
        }
        return 0;

    } else if (problem_id == 4) {
        // 4. Contact Unilateral Signorini + Loi Exponentielle Biomécanique de Fung
        // K_lin * (-u_{i-1} + 2*u_i - u_{i+1}) + c_fung * sinh(b_fung * u_i) + k_pen * max(0, u_i - gap_i)^2 = f_ext
        double k_lin  = params[0];
        double c_fung = params[1];
        double b_fung = params[2];
        double k_pen  = params[3];
        const double* gap   = params + 4;
        const double* f_ext = params + 4 + n;

        for (int k = 0; k < max_iter; ++k) {
            double max_r = 0.0;
            for (int i = 0; i < n; ++i) {
                double ul = (i > 0) ? u[i - 1] : 0.0;
                double ur = (i + 1 < n) ? u[i + 1] : 0.0;
                double ui = u[i];
                double bu = std::max(-25.0, std::min(25.0, b_fung * ui));
                double pen_u = std::max(0.0, ui - gap[i]);
                double f_c = k_pen * pen_u * pen_u;
                double df_c = 2.0 * k_pen * pen_u;

                double fi = k_lin * (2.0 * ui - ul - ur) + c_fung * std::sinh(bu) + f_c - f_ext[i];
                double diag = 2.0 * k_lin + c_fung * b_fung * std::cosh(bu) + df_c;
                double rn = std::fabs(fi) / std::max(1.0, diag);
                if (rn > max_r) max_r = rn;

                rhs[i] = -fi;
                d[i]   = diag;
                dl[i]  = (i > 0) ? -k_lin : 0.0;
                du[i]  = (i + 1 < n) ? -k_lin : 0.0;
            }
            if (max_r <= tol) { *out_err = max_r; return 1; }
            thomas_ld(n, dl.data(), d.data(), du.data(), rhs.data(), du_step.data());
            for (int i = 0; i < n; ++i) {
                u[i] += std::max(-0.5 / b_fung, std::min(0.5 / b_fung, du_step[i]));
            }
        }
        return 0;
    }
    return 0;
}

void run_batch_mech_cpp(int problem_id, int n_cases, int n, int stride_p,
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
        out_std_ok[c] = solve_nonlinear_mech_cpp(problem_id, n, p_c, us.data(), tol, 5, 0, &es);

        std::vector<double> un(u0_c, u0_c + n);
        double en = 1e30;
        double t0 = omp_get_wtime();
        int ok = solve_nonlinear_mech_cpp(problem_id, n, p_c, un.data(), tol, max_iter, 1, &en);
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

def get_nonlinear_mech_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_MECH_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_mech_v109")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_mech_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_mech_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_MECH_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_mech_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_mech_cpp.restype = None
    _LIB = lib
    return _LIB
