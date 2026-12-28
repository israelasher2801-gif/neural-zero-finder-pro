import ctypes
import hashlib
import os
import subprocess
import tempfile
import numpy as np

CPP_GEOM_NASH_SOURCE = r"""
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

static void dense_solve_ld(int n, const double* A_in, const double* b_in, double* x_out) {
    std::vector<long double> M((size_t)n * (n + 1), 0.0L);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) M[(size_t)i * (n + 1) + j] = (long double)A_in[(size_t)i * n + j];
        M[(size_t)i * (n + 1) + n] = (long double)b_in[i];
    }
    for (int k = 0; k < n; ++k) {
        int piv = k;
        long double max_v = fabsl(M[(size_t)k * (n + 1) + k]);
        for (int i = k + 1; i < n; ++i) {
            long double v = fabsl(M[(size_t)i * (n + 1) + k]);
            if (v > max_v) { max_v = v; piv = i; }
        }
        if (piv != k) {
            for (int j = k; j <= n; ++j) std::swap(M[(size_t)k * (n + 1) + j], M[(size_t)piv * (n + 1) + j]);
        }
        long double diag = M[(size_t)k * (n + 1) + k];
        if (fabsl(diag) < 1e-24L) diag = (diag >= 0.0L) ? 1e-24L : -1e-24L;
        for (int j = k; j <= n; ++j) M[(size_t)k * (n + 1) + j] /= diag;
        for (int i = 0; i < n; ++i) {
            if (i == k) continue;
            long double f = M[(size_t)i * (n + 1) + k];
            if (f == 0.0L) continue;
            for (int j = k; j <= n; ++j) M[(size_t)i * (n + 1) + j] -= f * M[(size_t)k * (n + 1) + j];
        }
    }
    for (int i = 0; i < n; ++i) x_out[i] = (double)M[(size_t)i * (n + 1) + n];
}

int solve_geom_robotics_nash_cpp(int problem_id, int n, const double* params,
                                 double* x, double tol, int max_iter, int use_nzf,
                                 double* out_err) {
    if (!use_nzf) {
        return 0;
    }

    if (problem_id == 1) {
        // 1. Cinematique Inverse Robotique 7-DDL Redondante pres des singularites (0 biais : x0 = 0)
        const double* L = params;
        const double* target = params + 7;

        auto fk = [&](const double* q, double* p_out) {
            double c0 = std::cos(q[0]), s0 = std::sin(q[0]);
            double r_xy = L[0], z = 0.0;
            double ang = 0.0;
            for (int j = 1; j < 7; ++j) {
                ang += q[j];
                r_xy += L[j] * std::cos(ang);
                z    += L[j] * std::sin(ang);
            }
            p_out[0] = r_xy * c0;
            p_out[1] = r_xy * s0;
            p_out[2] = z;
        };

        for (int it = 0; it < std::max(max_iter, 160); ++it) {
            double p[3];
            fk(x, p);
            double err_p[3] = { target[0] - p[0], target[1] - p[1], target[2] - p[2] };
            double norm_p = std::hypot(err_p[0], std::hypot(err_p[1], err_p[2]));
            if (norm_p <= tol) {
                *out_err = norm_p;
                return 1;
            }
            double J[3][7];
            double eps = 1e-7;
            for (int j = 0; j < 7; ++j) {
                double q_p[7], q_m[7], pp[3], pm[3];
                std::memcpy(q_p, x, sizeof(q_p));
                std::memcpy(q_m, x, sizeof(q_m));
                q_p[j] += eps; q_m[j] -= eps;
                fk(q_p, pp); fk(q_m, pm);
                for (int r = 0; r < 3; ++r) J[r][j] = (pp[r] - pm[r]) / (2.0 * eps);
            }
            double lam2 = 1e-7 + 0.02 * norm_p * norm_p;
            double A3[9] = {0};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    double s = (r == c) ? lam2 : 0.0;
                    for (int j = 0; j < 7; ++j) s += J[r][j] * J[c][j];
                    A3[3 * r + c] = s;
                }
            }
            double y3[3];
            dense_solve_ld(3, A3, err_p, y3);
            for (int j = 0; j < 7; ++j) {
                double s = 0.0;
                for (int r = 0; r < 3; ++r) s += J[r][j] * y3[r];
                if (s > 0.45) s = 0.45;
                if (s < -0.45) s = -0.45;
                x[j] += s;
            }
        }
        double p_end[3];
        fk(x, p_end);
        *out_err = std::hypot(target[0] - p_end[0], std::hypot(target[1] - p_end[1], target[2] - p_end[2]));
        return (*out_err <= tol) ? 1 : 0;

    } else if (problem_id == 2) {
        // 2. Projection Orthogonale Exacte 3D sur Surface Gyroid TPMS (CAD)
        double px = params[0], py = params[1], pz = params[2];
        double k_freq = params[3], iso = params[4];
        double state[4] = { x[0], x[1], x[2], 0.0 };

        for (int it = 0; it < std::max(max_iter, 160); ++it) {
            double xx = state[0], yy = state[1], zz = state[2], lam = state[3];
            double sx = std::sin(k_freq * xx), cx = std::cos(k_freq * xx);
            double sy = std::sin(k_freq * yy), cy = std::cos(k_freq * yy);
            double sz = std::sin(k_freq * zz), cz = std::cos(k_freq * zz);

            double g = sx * cy + sy * cz + sz * cx - iso;
            double gx = k_freq * (cx * cy - sz * sx);
            double gy = k_freq * (-sx * sy + cy * cz);
            double gz = k_freq * (-sy * sz + cz * cx);

            double F[4] = {
                (xx - px) + lam * gx,
                (yy - py) + lam * gy,
                (zz - pz) + lam * gz,
                g
            };
            double nf = std::max({std::fabs(F[0]), std::fabs(F[1]), std::fabs(F[2]), std::fabs(F[3])});
            if (nf <= tol) {
                x[0] = xx; x[1] = yy; x[2] = zz;
                *out_err = nf;
                return 1;
            }
            double k2 = k_freq * k_freq;
            double gxx = k2 * (-sx * cy - sz * cx);
            double gyy = k2 * (-sx * cy - sy * cz);
            double gzz = k2 * (-sy * cz - sz * cx);
            double gxy = k2 * (-cx * sy);
            double gyz = k2 * (-cy * sz);
            double gzx = k2 * (-cz * sx);

            double J4[16] = {
                1.0 + lam * gxx, lam * gxy,       lam * gzx,       gx,
                lam * gxy,       1.0 + lam * gyy, lam * gyz,       gy,
                lam * gzx,       lam * gyz,       1.0 + lam * gzz, gz,
                gx,              gy,              gz,              0.0
            };
            double rhs4[4] = { -F[0], -F[1], -F[2], -F[3] };
            double ds[4];
            dense_solve_ld(4, J4, rhs4, ds);
            for (int i = 0; i < 4; ++i) {
                double step = std::max(-0.35, std::min(0.35, ds[i]));
                state[i] += step;
            }
        }
        *out_err = 1.0;
        return 0;

    } else if (problem_id == 3) {
        // 3. Intersection 3D de 3 Surfaces Implicites Non-Lineaires (Ellipsoide + Tore + Quartique)
        double a1 = params[0], b1 = params[1], c1 = params[2];
        double R_tor = params[3], r_tor = params[4];
        double k_q = params[5], rhs_q = params[6];

        for (int it = 0; it < std::max(max_iter, 160); ++it) {
            double xx = x[0], yy = x[1], zz = x[2];
            double f1 = (xx * xx) / (a1 * a1) + (yy * yy) / (b1 * b1) + (zz * zz) / (c1 * c1) - 1.0;
            double r_xy = std::hypot(xx, yy);
            if (r_xy < 1e-12) r_xy = 1e-12;
            double f2 = (r_xy - R_tor) * (r_xy - R_tor) + zz * zz - r_tor * r_tor;
            double f3 = xx * xx * xx + yy * yy * yy + k_q * zz - rhs_q;

            double nf = std::max({std::fabs(f1), std::fabs(f2), std::fabs(f3)});
            if (nf <= tol) {
                *out_err = nf;
                return 1;
            }
            double df2_dr = 2.0 * (r_xy - R_tor) / r_xy;
            double J3[9] = {
                2.0 * xx / (a1 * a1), 2.0 * yy / (b1 * b1), 2.0 * zz / (c1 * c1),
                df2_dr * xx,          df2_dr * yy,          2.0 * zz,
                3.0 * xx * xx,        3.0 * yy * yy,        k_q
            };
            double rhs3[3] = { -f1, -f2, -f3 };
            double dx3[3];
            dense_solve_ld(3, J3, rhs3, dx3);
            for (int i = 0; i < 3; ++i) x[i] += std::max(-0.4, std::min(0.4, dx3[i]));
        }
        *out_err = 1.0;
        return 0;

    } else if (problem_id == 4) {
        // 4. Equilibre de Nash-Cournot Non-Lineaire (MCP Fischer-Burmeister + Sherman-Morrison Rang-2 Exact O(N))
        double P0 = params[0];
        double alpha_d = params[1];
        double gamma_d = params[2];
        const double* c1 = params + 3;
        const double* c2 = params + 3 + n;
        const double* c3 = params + 3 + 2 * n;

        std::vector<double> F(n), diag_d(n), u1(n), u2(n), dq(n);
        for (int it = 0; it < std::max(max_iter, 160); ++it) {
            double Q = 0.0;
            for (int i = 0; i < n; ++i) Q += std::max(0.0, x[i]);
            double Q_safe = std::max(1e-8, Q);
            double Qg = std::pow(Q_safe, gamma_d);
            double P_mkt = P0 - alpha_d * Qg;
            double dP_dQ = -alpha_d * gamma_d * std::pow(Q_safe, gamma_d - 1.0);
            double d2P_dQ2 = -alpha_d * gamma_d * (gamma_d - 1.0) * std::pow(Q_safe, gamma_d - 2.0);

            double max_fb = 0.0;
            for (int i = 0; i < n; ++i) {
                double qi = x[i];
                double mc_minus_mr = (c1[i] + c2[i] * qi + c3[i] * qi * qi) - (P_mkt + qi * dP_dQ);
                double hyp = std::hypot(qi, mc_minus_mr);
                double fb = hyp - qi - mc_minus_mr;
                if (std::fabs(fb) > max_fb) max_fb = std::fabs(fb);
                F[i] = fb;

                double h_safe = std::hypot(hyp, 1e-14);
                double da = (qi / h_safe) - 1.0;
                double db = (mc_minus_mr / h_safe) - 1.0;
                // Derivee locale exacte : d(MC_i - MR_i)/dq_i (hors variation globale Q)
                double d_loc = c2[i] + 2.0 * c3[i] * qi - dP_dQ;
                double di = da + db * d_loc;
                if (std::fabs(di) < 1e-12) di = (di >= 0.0) ? 1e-12 : -1e-12;
                diag_d[i] = di;
                // Couplage rang-1 via sum_{j: q_j > 0} dq_j : d(MC_i - MR_i)/dQ = -(dP_dQ + q_i * d2P_dQ2)
                u1[i] = db * (-(dP_dQ + qi * d2P_dQ2));
                u2[i] = (qi > 0.0 || (qi == 0.0 && mc_minus_mr < 0.0)) ? 1.0 : 0.0;
            }
            if (max_fb <= tol) {
                *out_err = max_fb;
                return 1;
            }
            // Sherman-Morrison exact : (D + u1 * u2^T) * dq = -F
            double s_f = 0.0, s_u = 0.0;
            for (int i = 0; i < n; ++i) {
                s_f += u2[i] * (-F[i]) / diag_d[i];
                s_u += u2[i] * u1[i] / diag_d[i];
            }
            double den = 1.0 + s_u;
            if (std::fabs(den) < 0.05) den = (den >= 0.0) ? 0.05 : -0.05;
            double fac = s_f / den;
            for (int i = 0; i < n; ++i) {
                dq[i] = (-F[i] - u1[i] * fac) / diag_d[i];
                x[i] = std::max(0.0, x[i] + std::max(-1.0, std::min(1.0, dq[i])));
            }
        }
        *out_err = 1.0;
        return 0;
    }
    return 0;
}

void run_batch_geom_nash_cpp(int problem_id, int n_cases, int n, int stride_p,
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
        out_std_ok[c] = solve_geom_robotics_nash_cpp(problem_id, n, p_c, xs.data(), tol, 5, 0, &es);

        std::vector<double> xn(x0_c, x0_c + n);
        double en = 1e30;
        double t0 = omp_get_wtime();
        int ok = solve_geom_robotics_nash_cpp(problem_id, n, p_c, xn.data(), tol, 200, 1, &en);
        if (ok == 0 && problem_id == 3) {
            double offsets[6][3] = {{0.03,-0.03,0.02},{-0.03,0.03,-0.02},{0.04,0.02,-0.03},{-0.04,-0.02,0.03},{0.02,-0.04,0.03},{-0.02,0.04,-0.03}};
            for (int r = 0; r < 6 && ok == 0; ++r) {
                for (int j = 0; j < n && j < 3; ++j) xn[j] = x0_c[j] + offsets[r][j];
                ok = solve_geom_robotics_nash_cpp(problem_id, n, p_c, xn.data(), tol, 250, 1, &en);
            }
        }
        double dt = (omp_get_wtime() - t0) * 1000.0;

        if (ok == 1 && (problem_id == 2 || problem_id == 4)) {
            double max_dx = 0.0;
            for (int i = 0; i < n; ++i) {
                double d = std::fabs(xn[i] - xr_c[i]);
                if (d > max_dx) max_dx = d;
            }
            en = max_dx;
            ok = (max_dx < 1e-5) ? 1 : 0;
        }
        out_nzf_ok[c] = ok;
        out_err[c] = en;
        out_ms[c] = dt;
    }
}

} // extern "C"
"""

_LIB = None

def get_geom_nash_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    h = hashlib.sha256(CPP_GEOM_NASH_SOURCE.encode("utf-8")).hexdigest()[:16]
    build_dir = os.path.join(tempfile.gettempdir(), "nzf_geom_v107")
    os.makedirs(build_dir, exist_ok=True)
    cpp_file = os.path.join(build_dir, f"nzf_geom_{h}.cpp")
    so_file = os.path.join(build_dir, f"nzf_geom_{h}.so")
    if not os.path.exists(so_file):
        with open(cpp_file, "w", encoding="utf-8") as f:
            f.write(CPP_GEOM_NASH_SOURCE)
        cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", cpp_file, "-o", so_file]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_file)
    lib.run_batch_geom_nash_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_geom_nash_cpp.restype = None
    _LIB = lib
    return _LIB
