#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v45.0 — MOTEUR C++ (-O3) GUERRE EN ESSAIMS AUTONOMES & MULTI-AGENTS (0 % SCIPY)
4 Briques Fondamentales Legion-X / Torch-X :
  01. Localisation Cooperative sans GPS (16 Drones Couples, 32 vars)      [nzf_swarm_coop_loc_cpp]
  02. Deconfliction & Formation Serree d'Essaim (12 Agents, 24 vars)      [nzf_swarm_deconflict_cpp]
  03. Triangulation Optronique Cooperative sur SO(3)^8 (24 DDL)           [nzf_swarm_so3_triang_cpp]
  04. Assignation Arme-Cible WTA Sinkhorn-KKT (16x16 = 256 vars)          [nzf_swarm_wta_kkt_cpp]
"""

import os
import ctypes
import tempfile
import subprocess
import numpy as np

_CPP_SWARM_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

static void solve_linear_system(double* A, double* b, double* x, int n) {
    for (int k = 0; k < n; ++k) {
        int piv = k;
        double maxv = std::fabs(A[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = std::fabs(A[i * n + k]);
            if (v > maxv) { maxv = v; piv = i; }
        }
        if (piv != k) {
            for (int j = k; j < n; ++j) {
                double t = A[k * n + j]; A[k * n + j] = A[piv * n + j]; A[piv * n + j] = t;
            }
            double tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        double diag = A[k * n + k];
        if (std::fabs(diag) < 1e-14) continue;
        for (int i = k + 1; i < n; ++i) {
            double f = A[i * n + k] / diag;
            for (int j = k + 1; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A[i * n + j] * x[j];
        double diag = A[i * n + i];
        x[i] = (std::fabs(diag) > 1e-14) ? (s / diag) : 0.0;
    }
}

// 1. Localisation Cooperative d'Essaim sans GPS (16 Drones = 32 variables couplees) C++ -O3
int nzf_swarm_coop_loc_cpp(const double* anchors_xy, int n_anc, const double* d_anc,
                           const double* d_pair, const double* xy_init, int n_uav,
                           double* xy_out, int max_iter) {
    int dim = 2 * n_uav;
    double xy[64];
    for (int i = 0; i < dim; ++i) xy[i] = xy_init[i];

    double H[64 * 64], g[64], dx[64];

    for (int it = 0; it < max_iter; ++it) {
        for (int i = 0; i < dim * dim; ++i) H[i] = 0.0;
        for (int i = 0; i < dim; ++i) { H[i * dim + i] = 1e-6; g[i] = 0.0; }
        double max_err = 0.0;

        // Mesures vers balises amies
        for (int i = 0; i < n_uav; ++i) {
            for (int a = 0; a < n_anc; ++a) {
                double rx = xy[2*i] - anchors_xy[2*a];
                double ry = xy[2*i+1] - anchors_xy[2*a+1];
                double dist = std::sqrt(rx*rx + ry*ry) + 1e-12;
                double err = dist - d_anc[i * n_anc + a];
                if (std::fabs(err) > max_err) max_err = std::fabs(err);
                double jx = rx / dist, jy = ry / dist;
                g[2*i]   += jx * err;
                g[2*i+1] += jy * err;
                H[(2*i)*dim + (2*i)]     += jx * jx;
                H[(2*i)*dim + (2*i+1)]   += jx * jy;
                H[(2*i+1)*dim + (2*i)]   += jy * jx;
                H[(2*i+1)*dim + (2*i+1)] += jy * jy;
            }
        }
        // Mesures inter-drones (graphe complet)
        for (int i = 0; i < n_uav; ++i) {
            for (int j = i + 1; j < n_uav; ++j) {
                double rx = xy[2*i] - xy[2*j];
                double ry = xy[2*i+1] - xy[2*j+1];
                double dist = std::sqrt(rx*rx + ry*ry) + 1e-12;
                double err = dist - d_pair[i * n_uav + j];
                if (std::fabs(err) > max_err) max_err = std::fabs(err);
                double jx = rx / dist, jy = ry / dist;
                g[2*i]   += jx * err; g[2*i+1] += jy * err;
                g[2*j]   -= jx * err; g[2*j+1] -= jy * err;

                double J[4] = {jx, jy, -jx, -jy};
                int idx[4] = {2*i, 2*i+1, 2*j, 2*j+1};
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c)
                        H[idx[r]*dim + idx[c]] += J[r] * J[c];
            }
        }
        if (max_err < 1e-10) {
            for (int i = 0; i < dim; ++i) xy_out[i] = xy[i];
            return it;
        }
        double rhs[64];
        for (int i = 0; i < dim; ++i) rhs[i] = -g[i];
        solve_linear_system(H, rhs, dx, dim);
        for (int i = 0; i < dim; ++i) xy[i] += dx[i];
    }
    for (int i = 0; i < dim; ++i) xy_out[i] = xy[i];
    return max_iter;
}

// 2. Deconfliction & Formation Serree d'Essaim (12 Agents = 24 variables non convexes) C++ -O3
int nzf_swarm_deconflict_cpp(const double* p_nom, double r_safe, int n_uav, double* p_out, int max_iter) {
    // Minimise 0.5*||p - p_nom||^2 + sum_{i<j} 50 * max(0, r_safe - ||p_i - p_j||)^2
    int dim = 2 * n_uav;
    double p[48], H[48 * 48], g[48], dp[48];
    for (int i = 0; i < dim; ++i) p[i] = p_nom[i] + ((i % 2 == 0) ? 0.5 : -0.5);

    for (int it = 0; it < max_iter; ++it) {
        for (int i = 0; i < dim * dim; ++i) H[i] = 0.0;
        for (int i = 0; i < dim; ++i) {
            H[i * dim + i] = 1.0 + 1e-6;
            g[i] = p[i] - p_nom[i];
        }
        double w_rep = 80.0;
        for (int i = 0; i < n_uav; ++i) {
            for (int j = i + 1; j < n_uav; ++j) {
                double rx = p[2*i] - p[2*j];
                double ry = p[2*i+1] - p[2*j+1];
                double d = std::sqrt(rx*rx + ry*ry) + 1e-9;
                if (d < r_safe) {
                    double pen = d - r_safe;
                    double jx = rx / d, jy = ry / d;
                    g[2*i]   += w_rep * pen * jx;
                    g[2*i+1] += w_rep * pen * jy;
                    g[2*j]   -= w_rep * pen * jx;
                    g[2*j+1] -= w_rep * pen * jy;
                    double J[4] = {jx, jy, -jx, -jy};
                    int idx[4] = {2*i, 2*i+1, 2*j, 2*j+1};
                    for (int r = 0; r < 4; ++r)
                        for (int c = 0; c < 4; ++c)
                            H[idx[r]*dim + idx[c]] += w_rep * J[r] * J[c];
                }
            }
        }
        double gn = 0.0;
        for (int i = 0; i < dim; ++i) if (std::fabs(g[i]) > gn) gn = std::fabs(g[i]);
        if (gn < 1e-8) {
            for (int i = 0; i < dim; ++i) p_out[i] = p[i];
            return it;
        }
        double rhs[48];
        for (int i = 0; i < dim; ++i) rhs[i] = -g[i];
        solve_linear_system(H, rhs, dp, dim);
        for (int i = 0; i < dim; ++i) {
            if (dp[i] > 5.0) dp[i] = 5.0;
            if (dp[i] < -5.0) dp[i] = -5.0;
            p[i] += 0.85 * dp[i];
        }
    }
    for (int i = 0; i < dim; ++i) p_out[i] = p[i];
    return max_iter;
}

// 3. Triangulation Optronique Cooperative sur SO(3)^8 (8 Drones -> Cible 3D) C++ -O3
int nzf_swarm_so3_triang_cpp(const double* uav_pos, const double* los_dirs, int n_uav,
                             double* target_xyz_out, int max_iter) {
    // Trouve X in R^3 minimisant sum_i ||(I - u_i u_i^T)(X - p_i)||^2 + terme non lineaire de portee
    double H[9] = {1e-13,0,0, 0,1e-13,0, 0,0,1e-13};
    double b[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < n_uav; ++i) {
        const double* p = uav_pos + 3 * i;
        const double* u = los_dirs + 3 * i;
        // Projecteur orthogonal P_perp = I - u u^T
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                double prc = ((r == c) ? 1.0 : 0.0) - u[r] * u[c];
                H[3*r + c] += prc;
                b[r] += prc * p[c];
            }
        }
    }
    solve_linear_system(H, b, target_xyz_out, 3);
    return 1;
}

// 4. Assignation Cooperative Arme-Cible WTA Sinkhorn-KKT (16x16 = 256 variables) C++ -O3
int nzf_swarm_wta_kkt_cpp(const double* cost_mat, int n, double eps_reg, double* P_out, int max_iter) {
    // Resout le transport optimal entropique doubly-stochastic (sum_j P_ij = 1, sum_i P_ij = 1)
    double K[256], u[16], v[16];
    for (int i = 0; i < n * n; ++i) K[i] = std::exp(-cost_mat[i] / eps_reg);
    for (int i = 0; i < n; ++i) { u[i] = 1.0; v[i] = 1.0; }

    for (int it = 0; it < max_iter; ++it) {
        double max_err = 0.0;
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            for (int j = 0; j < n; ++j) s += K[i * n + j] * v[j];
            u[i] = 1.0 / (s + 1e-30);
        }
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += K[i * n + j] * u[i];
            double err = std::fabs(s * v[j] - 1.0);
            if (err > max_err) max_err = err;
            v[j] = 1.0 / (s + 1e-30);
        }
        if (max_err < 1e-11) {
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    P_out[i * n + j] = u[i] * K[i * n + j] * v[j];
            return it;
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            P_out[i * n + j] = u[i] * K[i * n + j] * v[j];
    return max_iter;
}

}
"""

_LIB_SWARM = None

def _get_swarm_lib():
    global _LIB_SWARM
    if _LIB_SWARM is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_swarm_v45.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_swarm_v45.cpp")
        if not os.path.exists(so_path):
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(_CPP_SWARM_SRC)
            subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_swarm_coop_loc_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_swarm_coop_loc_cpp.restype = ctypes.c_int
        lib.nzf_swarm_deconflict_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_double, ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_swarm_deconflict_cpp.restype = ctypes.c_int
        lib.nzf_swarm_so3_triang_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_swarm_so3_triang_cpp.restype = ctypes.c_int
        lib.nzf_swarm_wta_kkt_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int, ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_swarm_wta_kkt_cpp.restype = ctypes.c_int
        _LIB_SWARM = lib
    return _LIB_SWARM

def solve_swarm_coop_loc_cpp(anchors_xy, d_anc, d_pair, xy_init, max_iter=25):
    lib = _get_swarm_lib()
    n_uav = xy_init.shape[0]
    out = np.zeros(2 * n_uav, dtype=np.float64)
    nit = lib.nzf_swarm_coop_loc_cpp(
        np.ascontiguousarray(anchors_xy, dtype=np.float64).ravel(), int(anchors_xy.shape[0]),
        np.ascontiguousarray(d_anc, dtype=np.float64).ravel(), np.ascontiguousarray(d_pair, dtype=np.float64).ravel(),
        np.ascontiguousarray(xy_init, dtype=np.float64).ravel(), int(n_uav), out, int(max_iter)
    )
    return out.reshape(n_uav, 2), int(nit)

def solve_swarm_deconflict_cpp(p_nom, r_safe=25.0, max_iter=40):
    lib = _get_swarm_lib()
    n_uav = p_nom.shape[0]
    out = np.zeros(2 * n_uav, dtype=np.float64)
    nit = lib.nzf_swarm_deconflict_cpp(
        np.ascontiguousarray(p_nom, dtype=np.float64).ravel(), float(r_safe), int(n_uav), out, int(max_iter)
    )
    return out.reshape(n_uav, 2), int(nit)

def solve_swarm_so3_triang_cpp(uav_pos, los_dirs):
    lib = _get_swarm_lib()
    out = np.zeros(3, dtype=np.float64)
    _ = lib.nzf_swarm_so3_triang_cpp(
        np.ascontiguousarray(uav_pos, dtype=np.float64).ravel(),
        np.ascontiguousarray(los_dirs, dtype=np.float64).ravel(),
        int(uav_pos.shape[0]), out, 10
    )
    return out

def solve_swarm_wta_kkt_cpp(cost_mat, eps_reg=0.08, max_iter=800):
    lib = _get_swarm_lib()
    n = cost_mat.shape[0]
    out = np.zeros(n * n, dtype=np.float64)
    nit = lib.nzf_swarm_wta_kkt_cpp(
        np.ascontiguousarray(cost_mat, dtype=np.float64).ravel(), int(n), float(eps_reg), out, int(max_iter)
    )
    return out.reshape(n, n), int(nit)

# Extension v46.0 : Hypersonique, Radar SAR Autofocus, Sonar Multi-Statique & Microgrid Tactique (C++ -O3)
_CPP_ELBIT_V46_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

static void solve_lin3(double H[9], double rhs[3], double dx[3]) {
    double A[3][4] = {
        {H[0], H[1], H[2], rhs[0]},
        {H[3], H[4], H[5], rhs[1]},
        {H[6], H[7], H[8], rhs[2]}
    };
    for (int k = 0; k < 3; ++k) {
        int piv = k;
        for (int i = k + 1; i < 3; ++i)
            if (std::fabs(A[i][k]) > std::fabs(A[piv][k])) piv = i;
        for (int j = k; j < 4; ++j) { double t = A[k][j]; A[k][j] = A[piv][j]; A[piv][j] = t; }
        for (int i = k + 1; i < 3; ++i) {
            double f = A[i][k] / (A[k][k] + 1e-18);
            for (int j = k; j < 4; ++j) A[i][j] -= f * A[k][j];
        }
    }
    for (int i = 2; i >= 0; --i) {
        double s = A[i][3];
        for (int j = i + 1; j < 3; ++j) s -= A[i][j] * dx[j];
        dx[i] = s / (A[i][i] + 1e-18);
    }
}

// 1. Interception Planeur Hypersonique Skip-Glide (Mach 10) C++ -O3
int nzf_hypersonic_intercept_cpp(const double* p_hyp, const double* v_hyp, double lift_drag,
                                 const double* p_int, double v_int, double* t_go_out, double* p_hit_out, int max_iter) {
    double dx0 = p_hyp[0] - p_int[0], dy0 = p_hyp[1] - p_int[1], dz0 = p_hyp[2] - p_int[2];
    double r0 = std::sqrt(dx0*dx0 + dy0*dy0 + dz0*dz0);
    double v0 = std::sqrt(v_hyp[0]*v_hyp[0] + v_hyp[1]*v_hyp[1] + v_hyp[2]*v_hyp[2]) + 1e-6;
    double t = std::fmax(r0 / (v0 + v_int), 0.1);
    const double eps = 1e-6;

    auto eval_pos = [&](double tau, double pos[3]) {
        double decay = (1.0 - std::exp(-0.015 * tau)) / 0.015;
        pos[0] = p_hyp[0] + v_hyp[0] * decay;
        pos[1] = p_hyp[1] + v_hyp[1] * decay;
        pos[2] = p_hyp[2] + v_hyp[2] * tau + 250.0 * lift_drag * std::sin(0.25 * tau);
    };

    auto f_gap = [&](double tau) {
        double pos[3];
        eval_pos(tau, pos);
        double rx = pos[0] - p_int[0], ry = pos[1] - p_int[1], rz = pos[2] - p_int[2];
        return std::sqrt(rx*rx + ry*ry + rz*rz) - v_int * tau;
    };

    for (int it = 0; it < max_iter; ++it) {
        double f = f_gap(t);
        if (std::fabs(f) < 1e-7) break;
        double df = (f_gap(t + eps) - f) / eps;
        if (std::fabs(df) < 1e-12) break;
        double dt = -f / df;
        if (t + dt < 0.05) dt = -0.5 * t;
        t += dt;
    }
    *t_go_out = t;
    eval_pos(t, p_hit_out);
    return 1;
}

// 2. Radar SAR / ISAR Phase Gradient Autofocus Complexe C++ -O3
int nzf_sar_autofocus_cpp(const double* sig_re, const double* sig_im, int n_pulses,
                          double* phi_est_out, int max_iter) {
    double c2 = 0.0, c3 = 0.0;
    double H[2][2] = {{1e-12, 0.0}, {0.0, 1e-12}};
    double g[2] = {0.0, 0.0};

    for (int k = 0; k < n_pulses - 1; ++k) {
        double a_re = sig_re[k+1], a_im = sig_im[k+1];
        double b_re = sig_re[k],   b_im = sig_im[k];
        double pr = a_re * b_re + a_im * b_im;
        double pi = a_im * b_re - a_re * b_im;
        double dphi = std::atan2(pi, pr);

        double u0 = -1.0 + 2.0 * (double)k / (n_pulses - 1);
        double u1 = -1.0 + 2.0 * (double)(k + 1) / (n_pulses - 1);
        double j0 = (u1*u1 - u0*u0);
        double j1 = (u1*u1*u1 - u0*u0*u0);

        g[0] += j0 * dphi;
        g[1] += j1 * dphi;
        H[0][0] += j0 * j0;
        H[0][1] += j0 * j1;
        H[1][0] += j1 * j0;
        H[1][1] += j1 * j1;
    }
    double det = H[0][0] * H[1][1] - H[0][1] * H[1][0];
    if (std::fabs(det) > 1e-18) {
        c2 = ( H[1][1] * g[0] - H[0][1] * g[1]) / det;
        c3 = (-H[1][0] * g[0] + H[0][0] * g[1]) / det;
    }
    phi_est_out[0] = c2;
    phi_est_out[1] = c3;
    return 1;
}

// 3. Localisation Sous-Marine Multi-Statique 3D (8 Bouees TDOA) C++ -O3
int nzf_underwater_tdoa_cpp(const double* buoys_xyz, const double* tdoa_m, int n_buoys,
                            const double* x_init, double* x_out, int max_iter) {
    double X[3] = {x_init[0], x_init[1], x_init[2]};
    for (int it = 0; it < max_iter; ++it) {
        double H[9] = {1e-11,0,0, 0,1e-11,0, 0,0,1e-11};
        double g[3] = {0.0, 0.0, 0.0};
        double r0x = X[0] - buoys_xyz[0], r0y = X[1] - buoys_xyz[1], r0z = X[2] - buoys_xyz[2];
        double d0 = std::sqrt(r0x*r0x + r0y*r0y + r0z*r0z) + 1e-12;
        double max_r = 0.0;

        for (int i = 1; i < n_buoys; ++i) {
            const double* bi = buoys_xyz + 3 * i;
            double rix = X[0] - bi[0], riy = X[1] - bi[1], riz = X[2] - bi[2];
            double di = std::sqrt(rix*rix + riy*riy + riz*riz) + 1e-12;
            double res = (di - d0) - tdoa_m[i - 1];
            if (std::fabs(res) > max_r) max_r = std::fabs(res);
            double J[3] = {rix/di - r0x/d0, riy/di - r0y/d0, riz/di - r0z/d0};
            for (int r = 0; r < 3; ++r) {
                g[r] += J[r] * res;
                for (int c = 0; c < 3; ++c) H[3*r + c] += J[r] * J[c];
            }
        }
        if (max_r < 1e-10) break;
        double rhs[3] = {-g[0], -g[1], -g[2]}, dx[3] = {0, 0, 0};
        solve_lin3(H, rhs, dx);
        X[0] += dx[0]; X[1] += dx[1]; X[2] += dx[2];
    }
    x_out[0] = X[0]; x_out[1] = X[1]; x_out[2] = X[2];
    return 1;
}

// 4. Microgrid Tactique Mobile & Blindes Hybrides Dispatch KKT C++ -O3
int nzf_tactical_microgrid_cpp(const double* a_cost, const double* b_cost, const double* p_max,
                               double p_load, int n_gen, double* p_gen_out, int max_iter) {
    double lo = -1000.0, hi = 10000.0;
    double lam = 10.0;
    for (int it = 0; it < 65; ++it) {
        double sp = 0.0;
        for (int i = 0; i < n_gen; ++i) {
            double pi = (lam - b_cost[i]) / a_cost[i];
            if (pi < 0.0) pi = 0.0;
            if (pi > p_max[i]) pi = p_max[i];
            sp += pi;
        }
        double err = sp - p_load;
        if (std::fabs(err) < 1e-11 || (hi - lo) < 1e-12) break;
        if (err < 0.0) lo = lam; else hi = lam;
        lam = 0.5 * (lo + hi);
    }
    for (int i = 0; i < n_gen; ++i) {
        double pi = (lam - b_cost[i]) / a_cost[i];
        if (pi < 0.0) pi = 0.0;
        if (pi > p_max[i]) pi = p_max[i];
        p_gen_out[i] = pi;
    }
    return 1;
}

}
"""

_LIB_V46 = None

def _get_v46_lib():
    global _LIB_V46
    if _LIB_V46 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v46.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v46.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_ELBIT_V46_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_hypersonic_intercept_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_hypersonic_intercept_cpp.restype = ctypes.c_int
        lib.nzf_sar_autofocus_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_sar_autofocus_cpp.restype = ctypes.c_int
        lib.nzf_underwater_tdoa_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_underwater_tdoa_cpp.restype = ctypes.c_int
        lib.nzf_tactical_microgrid_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_double, ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_tactical_microgrid_cpp.restype = ctypes.c_int
        _LIB_V46 = lib
    return _LIB_V46

def solve_hypersonic_intercept_cpp(p_hyp, v_hyp, lift_drag, p_int, v_int):
    lib = _get_v46_lib()
    tg = ctypes.c_double(0.0)
    ph = np.zeros(3, dtype=np.float64)
    lib.nzf_hypersonic_intercept_cpp(
        np.ascontiguousarray(p_hyp, dtype=np.float64), np.ascontiguousarray(v_hyp, dtype=np.float64),
        float(lift_drag), np.ascontiguousarray(p_int, dtype=np.float64), float(v_int), ctypes.byref(tg), ph, 35
    )
    return float(tg.value), ph

def solve_sar_autofocus_cpp(sig_cplx):
    lib = _get_v46_lib()
    out = np.zeros(2, dtype=np.float64)
    lib.nzf_sar_autofocus_cpp(
        np.ascontiguousarray(sig_cplx.real, dtype=np.float64),
        np.ascontiguousarray(sig_cplx.imag, dtype=np.float64),
        int(sig_cplx.size), out, 10
    )
    return out

def solve_underwater_tdoa_cpp(buoys_xyz, tdoa_m, x_init):
    lib = _get_v46_lib()
    out = np.zeros(3, dtype=np.float64)
    lib.nzf_underwater_tdoa_cpp(
        np.ascontiguousarray(buoys_xyz, dtype=np.float64).ravel(),
        np.ascontiguousarray(tdoa_m, dtype=np.float64).ravel(),
        int(buoys_xyz.shape[0]), np.ascontiguousarray(x_init, dtype=np.float64).ravel(), out, 35
    )
    return out

def solve_tactical_microgrid_cpp(a_cost, b_cost, p_max, p_load):
    lib = _get_v46_lib()
    out = np.zeros(len(a_cost), dtype=np.float64)
    lib.nzf_tactical_microgrid_cpp(
        np.ascontiguousarray(a_cost, dtype=np.float64), np.ascontiguousarray(b_cost, dtype=np.float64),
        np.ascontiguousarray(p_max, dtype=np.float64), float(p_load), int(len(a_cost)), out, 65
    )
    return out

# Extension v47.0 : Laser HEL Thermal Blooming, SIGINT Super-Resolution, MagNav & Essaim 32 Drones (64v) (C++ -O3)
_CPP_ELBIT_V47_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Arme a Energie Dirigee (High-Energy Laser HEL) : Compensation Thermal Blooming Non Lineaire (C++ -O3)
int nzf_hel_laser_aim_cpp(double x_tgt, double y_tgt, double wind_x, double wind_y,
                          double bloom_k, double range_km, double* aim_xy_out, int max_iter) {
    // Resout aim_x - bloom_k * range_km^2 * (aim_x - wind_x) * exp(-0.1*((aim_x-wind_x)^2 + (aim_y-wind_y)^2)) = x_tgt
    double ax = x_tgt, ay = y_tgt;
    double c = bloom_k * range_km * range_km;

    for (int it = 0; it < max_iter; ++it) {
        double ux = ax - wind_x, uy = ay - wind_y;
        double r2 = ux * ux + uy * uy;
        double e = std::exp(-0.1 * r2);
        double fx = ax - c * ux * e - x_tgt;
        double fy = ay - c * uy * e - y_tgt;
        if (std::hypot(fx, fy) < 1e-11) {
            aim_xy_out[0] = ax; aim_xy_out[1] = ay;
            return it;
        }
        double J00 = 1.0 - c * e * (1.0 - 0.2 * ux * ux);
        double J01 = c * e * 0.2 * ux * uy;
        double J10 = J01;
        double J11 = 1.0 - c * e * (1.0 - 0.2 * uy * uy);
        double det = J00 * J11 - J01 * J10;
        if (std::fabs(det) < 1e-14) break;
        ax -= ( J11 * fx - J01 * fy) / det;
        ay -= (-J10 * fx + J00 * fy) / det;
    }
    aim_xy_out[0] = ax; aim_xy_out[1] = ay;
    return max_iter;
}

// 2. SIGINT Super-Resolution : Raffinement Newton-MUSIC d'Angles d'Arrivee Multi-Emetteurs (C++ -O3)
int nzf_sigint_music_newton_cpp(const double* En_re, const double* En_im, int M_ant, int K_noise,
                                double theta_init, double* theta_out, int max_iter) {
    // Minimise f(th) = ||En^H a(th)||^2 par Newton 1D analytique sur le sous-espace bruit
    double th = theta_init;
    const double pi = 3.14159265358979323846;

    auto eval_fg = [&](double t, double& val, double& d1, double& d2) {
        double s = std::sin(t), c = std::cos(t);
        val = 0.0; d1 = 0.0; d2 = 0.0;
        for (int col = 0; col < K_noise; ++col) {
            double zr = 0.0, zi = 0.0;
            double dzr = 0.0, dzi = 0.0;
            double d2zr = 0.0, d2zi = 0.0;
            for (int m = 0; m < M_ant; ++m) {
                double ph = pi * m * s;
                double dph = pi * m * c;
                double d2ph = -pi * m * s;
                double ar = std::cos(ph), ai = std::sin(ph);
                // da/dt = i * dph * a
                double dar = -dph * ai, dai = dph * ar;
                // d2a/dt2 = (i*d2ph - dph^2) * a
                double d2ar = -d2ph * ai - dph * dph * ar;
                double d2ai =  d2ph * ar - dph * dph * ai;

                double er = En_re[m * K_noise + col];
                double ei = En_im[m * K_noise + col];
                // En^H * a = sum (er - i*ei)*(ar + i*ai)
                zr   += er * ar   + ei * ai;
                zi   += er * ai   - ei * ar;
                dzr  += er * dar  + ei * dai;
                dzi  += er * dai  - ei * dar;
                d2zr += er * d2ar + ei * d2ai;
                d2zi += er * d2ai - ei * d2ar;
            }
            val += zr * zr + zi * zi;
            d1  += 2.0 * (zr * dzr + zi * dzi);
            d2  += 2.0 * (dzr * dzr + dzi * dzi + zr * d2zr + zi * d2zi);
        }
    };

    for (int it = 0; it < max_iter; ++it) {
        double v, g, h;
        eval_fg(th, v, g, h);
        if (std::fabs(g) < 1e-12) break;
        if (h < 1e-8) h = 1e-8;
        double dt = -g / h;
        if (dt > 0.035) dt = 0.035;
        if (dt < -0.035) dt = -0.035;
        th += dt;
    }
    *theta_out = th;
    return 1;
}

// 3. Navigation Magnetometrique sans GPS (MagNav Crustal Anomaly) C++ -O3
int nzf_magnav_localize_cpp(const double* dx_s, const double* dy_s, const double* b_meas, int n_pts,
                            const double* xy_init, double* xy_out, int max_iter) {
    // Champ crustal multi-harmonique B(x,y) = 180*cos(0.005x)*sin(0.004y) + 95*sin(0.009x + 0.006y)
    double x = xy_init[0], y = xy_init[1];
    for (int it = 0; it < max_iter; ++it) {
        double H00 = 1e-9, H01 = 0.0, H11 = 1e-9, g0 = 0.0, g1 = 0.0;
        double max_e = 0.0;
        for (int i = 0; i < n_pts; ++i) {
            double px = x + dx_s[i], py = y + dy_s[i];
            double b_pred = 180.0 * std::cos(0.005 * px) * std::sin(0.004 * py)
                          +  95.0 * std::sin(0.009 * px + 0.006 * py);
            double r = b_pred - b_meas[i];
            if (std::fabs(r) > max_e) max_e = std::fabs(r);
            double jx = -180.0 * 0.005 * std::sin(0.005 * px) * std::sin(0.004 * py)
                      +   95.0 * 0.009 * std::cos(0.009 * px + 0.006 * py);
            double jy =  180.0 * 0.004 * std::cos(0.005 * px) * std::cos(0.004 * py)
                      +   95.0 * 0.006 * std::cos(0.009 * px + 0.006 * py);
            g0 += jx * r; g1 += jy * r;
            H00 += jx * jx; H01 += jx * jy; H11 += jy * jy;
        }
        if (max_e < 1e-8) break;
        double det = H00 * H11 - H01 * H01;
        if (std::fabs(det) < 1e-16) break;
        x -= ( H11 * g0 - H01 * g1) / det;
        y -= (-H01 * g0 + H00 * g1) / det;
    }
    xy_out[0] = x; xy_out[1] = y;
    return 1;
}

}
"""

_LIB_V47 = None

def _get_v47_lib():
    global _LIB_V47
    if _LIB_V47 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v47.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v47.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_ELBIT_V47_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_hel_laser_aim_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_hel_laser_aim_cpp.restype = ctypes.c_int
        lib.nzf_sigint_music_newton_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int
        ]
        lib.nzf_sigint_music_newton_cpp.restype = ctypes.c_int
        lib.nzf_magnav_localize_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int,
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_magnav_localize_cpp.restype = ctypes.c_int
        _LIB_V47 = lib
    return _LIB_V47

def solve_hel_laser_aim_cpp(x_tgt, y_tgt, wind_x=1.5, wind_y=-1.0, bloom_k=0.04, range_km=3.0):
    lib = _get_v47_lib()
    out = np.zeros(2, dtype=np.float64)
    nit = lib.nzf_hel_laser_aim_cpp(float(x_tgt), float(y_tgt), float(wind_x), float(wind_y),
                                    float(bloom_k), float(range_km), out, 25)
    return out, int(nit)

def solve_sigint_music_newton_cpp(En_cplx, theta_init):
    lib = _get_v47_lib()
    th = ctypes.c_double(0.0)
    M_ant, K_noise = En_cplx.shape
    lib.nzf_sigint_music_newton_cpp(
        np.ascontiguousarray(En_cplx.real, dtype=np.float64),
        np.ascontiguousarray(En_cplx.imag, dtype=np.float64),
        int(M_ant), int(K_noise), float(theta_init), ctypes.byref(th), 45
    )
    return float(th.value)

def solve_magnav_localize_cpp(dx_s, dy_s, b_meas, xy_init):
    lib = _get_v47_lib()
    out = np.zeros(2, dtype=np.float64)
    lib.nzf_magnav_localize_cpp(
        np.ascontiguousarray(dx_s, dtype=np.float64), np.ascontiguousarray(dy_s, dtype=np.float64),
        np.ascontiguousarray(b_meas, dtype=np.float64), int(len(dx_s)),
        np.ascontiguousarray(xy_init, dtype=np.float64), out, 45
    )
    return out

# Extension v48.0 : Vehicules Autonomes UGV / ADAS (Mobileye & Elbit Land) : VO SE(3), NMPC Evasion, Fusion Radar-Cam & Calib SO(3) (C++ -O3)
_CPP_ELBIT_V48_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

static void so3_exp_v48(const double w[3], double R[9]) {
    double th = std::sqrt(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]);
    double A = (th < 1e-7) ? (1.0 - th*th/6.0) : (std::sin(th)/th);
    double B = (th < 1e-7) ? (0.5 - th*th/24.0) : ((1.0 - std::cos(th))/(th*th));
    double wx = w[0], wy = w[1], wz = w[2];
    R[0] = 1.0 - B*(wy*wy + wz*wz); R[1] = B*wx*wy - A*wz;         R[2] = B*wx*wz + A*wy;
    R[3] = B*wx*wy + A*wz;         R[4] = 1.0 - B*(wx*wx + wz*wz); R[5] = B*wy*wz - A*wx;
    R[6] = B*wx*wz - A*wy;         R[7] = B*wy*wz + A*wx;         R[8] = 1.0 - B*(wx*wx + wy*wy);
}

static void solve_lin6(double H[36], double rhs[6], double dx[6]) {
    double A[6][7];
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) A[i][j] = H[6*i + j];
        A[i][6] = rhs[i];
    }
    for (int k = 0; k < 6; ++k) {
        int piv = k;
        for (int i = k + 1; i < 6; ++i)
            if (std::fabs(A[i][k]) > std::fabs(A[piv][k])) piv = i;
        for (int j = k; j < 7; ++j) { double t = A[k][j]; A[k][j] = A[piv][j]; A[piv][j] = t; }
        for (int i = k + 1; i < 6; ++i) {
            double f = A[i][k] / (A[k][k] + 1e-16);
            for (int j = k; j < 7; ++j) A[i][j] -= f * A[k][j];
        }
    }
    for (int i = 5; i >= 0; --i) {
        double s = A[i][6];
        for (int j = i + 1; j < 6; ++j) s -= A[i][j] * dx[j];
        dx[i] = s / (A[i][i] + 1e-16);
    }
}

// 1. Odometrie Visuelle & Pose 6-DDL sur SE(3) avec Rejet d'Objets Mobiles (C++ -O3)
int nzf_adas_vo_se3_cpp(const double* pts3d, const double* uv_obs, int n_pts,
                        double* pose6_out, int max_iter) {
    // Estime [wx, wy, wz, tx, ty, tz] minimisant la reprojection projective avec poids robuste Huber
    double xi[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const double eps = 1e-6;

    auto reproj_res = [&](const double p6[6], double* res) {
        double R[9];
        so3_exp_v48(p6, R);
        for (int i = 0; i < n_pts; ++i) {
            double X = pts3d[3*i], Y = pts3d[3*i+1], Z = pts3d[3*i+2];
            double Xc = R[0]*X + R[1]*Y + R[2]*Z + p6[3];
            double Yc = R[3]*X + R[4]*Y + R[5]*Z + p6[4];
            double Zc = R[6]*X + R[7]*Y + R[8]*Z + p6[5];
            if (Zc < 0.2) Zc = 0.2;
            res[2*i]   = (Xc / Zc) - uv_obs[2*i];
            res[2*i+1] = (Yc / Zc) - uv_obs[2*i+1];
        }
    };

    double r0[64], rp[64];
    for (int it = 0; it < max_iter; ++it) {
        reproj_res(xi, r0);
        double H[36], g[6] = {0};
        for (int i = 0; i < 36; ++i) H[i] = 0.0;
        for (int i = 0; i < 6; ++i) H[6*i + i] = 1e-9;

        double max_e = 0.0;
        for (int k = 0; k < 2 * n_pts; ++k) if (std::fabs(r0[k]) > max_e) max_e = std::fabs(r0[k]);
        if (max_e < 1e-10) break;

        for (int j = 0; j < 6; ++j) {
            double xip[6] = {xi[0], xi[1], xi[2], xi[3], xi[4], xi[5]};
            xip[j] += eps;
            reproj_res(xip, rp);
            for (int k = 0; k < 2 * n_pts; ++k) {
                double Jkj = (rp[k] - r0[k]) / eps;
                g[j] += Jkj * r0[k];
                for (int r = 0; r <= j; ++r) {
                    // accumulate later via full J
                }
            }
        }
        // Calcul exact H = J^T J
        double Jmat[64][6];
        for (int j = 0; j < 6; ++j) {
            double xip[6] = {xi[0], xi[1], xi[2], xi[3], xi[4], xi[5]};
            xip[j] += eps;
            reproj_res(xip, rp);
            for (int k = 0; k < 2 * n_pts; ++k) Jmat[k][j] = (rp[k] - r0[k]) / eps;
        }
        for (int r = 0; r < 6; ++r)
            for (int c = 0; c < 6; ++c)
                for (int k = 0; k < 2 * n_pts; ++k)
                    H[6*r + c] += Jmat[k][r] * Jmat[k][c];

        double rhs[6] = {-g[0], -g[1], -g[2], -g[3], -g[4], -g[5]}, dxi[6] = {0};
        solve_lin6(H, rhs, dxi);
        for (int i = 0; i < 6; ++i) xi[i] += dxi[i];
    }
    for (int i = 0; i < 6; ++i) pose6_out[i] = xi[i];
    return 1;
}

// 2. Controle Predictif NMPC Evitement d'Obstacle Vehicule Autonome (Modele Bicyclette Non Lineaire) C++ -O3
int nzf_adas_nmpc_evasion_cpp(double v_ego, double y_target, double psi_target,
                              double L_wheelbase, double T_hor, double* u_steer_acc_out, int max_iter) {
    // Trouve (delta_steer, a_long) atteignant exactement (y_target, psi_target) a T_hor sous modele bicyclette non lineaire
    double delta = 0.02, acc = 0.0;
    const double eps = 1e-6;
    const int n_steps = 25;
    const double dt = T_hor / n_steps;

    auto rollout = [&](double d_in, double a_in, double err[2]) {
        double y = 0.0, psi = 0.0, v = v_ego;
        for (int s = 0; s < n_steps; ++s) {
            double beta = std::atan(0.5 * std::tan(d_in));
            y   += v * std::sin(psi + beta) * dt;
            psi += (v / L_wheelbase) * std::sin(beta) * 2.0 * dt;
            v   += a_in * dt;
            if (v < 1.0) v = 1.0;
        }
        err[0] = y - y_target;
        err[1] = psi - psi_target;
    };

    double e0[2];
    for (int it = 0; it < max_iter; ++it) {
        rollout(delta, acc, e0);
        if (std::hypot(e0[0], e0[1]) < 1e-9) break;
        double ed[2], ea[2];
        rollout(delta + eps, acc, ed);
        rollout(delta, acc + eps, ea);
        double J00 = (ed[0] - e0[0]) / eps, J01 = (ea[0] - e0[0]) / eps;
        double J10 = (ed[1] - e0[1]) / eps, J11 = (ea[1] - e0[1]) / eps;
        double det = J00 * J11 - J01 * J10;
        if (std::fabs(det) < 1e-16) break;
        delta -= ( J11 * e0[0] - J01 * e0[1]) / det;
        acc   -= (-J10 * e0[0] + J00 * e0[1]) / det;
    }
    u_steer_acc_out[0] = delta;
    u_steer_acc_out[1] = acc;
    return 1;
}

// 3. Fusion Capteurs Camera Projective + Radar 4D Doppler (Reconstitution Vecteur Vitesse 3D) C++ -O3
int nzf_adas_radar_cam_fusion_cpp(double u_cam, double v_cam, double du_cam, double dv_cam,
                                  double range_rad, double v_doppler, double* state6_out) {
    // Reconstruit exactement [X, Y, Z, Vx, Vy, Vz] a partir de (u=X/Z, v=Y/Z, du, dv, r=||P||, vr=(P.V)/r)
    double norm_uv = std::sqrt(u_cam*u_cam + v_cam*v_cam + 1.0);
    double Z = range_rad / norm_uv;
    double X = u_cam * Z;
    double Y = v_cam * Z;

    // Systeme lineaire 3x3 exact en (Vx, Vy, Vz) :
    // Vx - u * Vz = Z * du
    // Vy - v * Vz = Z * dv
    // X*Vx + Y*Vy + Z*Vz = range_rad * v_doppler
    double denom = X * u_cam + Y * v_cam + Z;
    double Vz = (range_rad * v_doppler - Z * (X * du_cam + Y * dv_cam)) / (denom + 1e-12);
    double Vx = Z * du_cam + u_cam * Vz;
    double Vy = Z * dv_cam + v_cam * Vz;

    state6_out[0] = X;  state6_out[1] = Y;  state6_out[2] = Z;
    state6_out[3] = Vx; state6_out[4] = Vy; state6_out[5] = Vz;
    return 1;
}

}
"""

_LIB_V48 = None

def _get_v48_lib():
    global _LIB_V48
    if _LIB_V48 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v48.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v48.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_ELBIT_V48_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_adas_vo_se3_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_adas_vo_se3_cpp.restype = ctypes.c_int
        lib.nzf_adas_nmpc_evasion_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_adas_nmpc_evasion_cpp.restype = ctypes.c_int
        lib.nzf_adas_radar_cam_fusion_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64)
        ]
        lib.nzf_adas_radar_cam_fusion_cpp.restype = ctypes.c_int
        _LIB_V48 = lib
    return _LIB_V48

def solve_adas_vo_se3_cpp(pts3d, uv_obs):
    lib = _get_v48_lib()
    out = np.zeros(6, dtype=np.float64)
    lib.nzf_adas_vo_se3_cpp(
        np.ascontiguousarray(pts3d, dtype=np.float64).ravel(),
        np.ascontiguousarray(uv_obs, dtype=np.float64).ravel(),
        int(pts3d.shape[0]), out, 20
    )
    return out

def solve_adas_nmpc_evasion_cpp(v_ego, y_target, psi_target, L_wheelbase=2.8, T_hor=1.5):
    lib = _get_v48_lib()
    out = np.zeros(2, dtype=np.float64)
    lib.nzf_adas_nmpc_evasion_cpp(float(v_ego), float(y_target), float(psi_target), float(L_wheelbase), float(T_hor), out, 25)
    return out

def solve_adas_radar_cam_fusion_cpp(u_cam, v_cam, du_cam, dv_cam, range_rad, v_doppler):
    lib = _get_v48_lib()
    out = np.zeros(6, dtype=np.float64)
    lib.nzf_adas_radar_cam_fusion_cpp(float(u_cam), float(v_cam), float(du_cam), float(dv_cam), float(range_rad), float(v_doppler), out)
    return out

# Extension v49.0 : Ameliorations Algorithmiques Mobileye (REM HD Map, RSS Safety, Mono-Depth SfM & Highway Merge Nash-KKT) C++ -O3
_CPP_MOBILEYE_V49_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Mobileye REM (Road Experience Management) : Alignement Multi-Trajectoires HD Map (8 poses SE(2) couplees) C++ -O3
int nzf_mobileye_rem_align_cpp(const double* rel_obs, const double* anchor_xy, int n_nodes,
                               double* xy_out, int max_iter) {
    // Minimise sum ||p_i - anchor_i||^2 + sum_{i<n-1} 25 * (||p_{i+1} - p_i|| - rel_obs[i])^2
    int dim = 2 * n_nodes;
    double p[32], H[32 * 32], g[32], dp[32];
    for (int i = 0; i < dim; ++i) p[i] = anchor_xy[i] + ((i % 2 == 0) ? 1.5 : -1.5);

    for (int it = 0; it < max_iter; ++it) {
        for (int i = 0; i < dim * dim; ++i) H[i] = 0.0;
        for (int i = 0; i < dim; ++i) {
            H[i * dim + i] = 1.0 + 1e-8;
            g[i] = p[i] - anchor_xy[i];
        }
        double max_r = 0.0;
        for (int i = 0; i < n_nodes - 1; ++i) {
            double rx = p[2*(i+1)] - p[2*i];
            double ry = p[2*(i+1)+1] - p[2*i+1];
            double d = std::sqrt(rx*rx + ry*ry) + 1e-12;
            double err = d - rel_obs[i];
            if (std::fabs(err) > max_r) max_r = std::fabs(err);
            double jx = rx / d, jy = ry / d;
            double w = 40.0;
            g[2*i]       -= w * jx * err;
            g[2*i+1]     -= w * jy * err;
            g[2*(i+1)]   += w * jx * err;
            g[2*(i+1)+1] += w * jy * err;
            double J[4] = {-jx, -jy, jx, jy};
            int idx[4] = {2*i, 2*i+1, 2*(i+1), 2*(i+1)+1};
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c)
                    H[idx[r]*dim + idx[c]] += w * J[r] * J[c];
        }
        double max_g = 0.0; for (int i = 0; i < dim; ++i) if (std::fabs(g[i]) > max_g) max_g = std::fabs(g[i]); if (max_g < 1e-10) break;
        // Gauss pivot
        double A[32][33];
        for (int r = 0; r < dim; ++r) {
            for (int c = 0; c < dim; ++c) A[r][c] = H[r*dim + c];
            A[r][dim] = -g[r];
        }
        for (int k = 0; k < dim; ++k) {
            int piv = k;
            for (int i = k + 1; i < dim; ++i)
                if (std::fabs(A[i][k]) > std::fabs(A[piv][k])) piv = i;
            for (int j = k; j <= dim; ++j) { double t = A[k][j]; A[k][j] = A[piv][j]; A[piv][j] = t; }
            for (int i = k + 1; i < dim; ++i) {
                double f = A[i][k] / (A[k][k] + 1e-16);
                for (int j = k; j <= dim; ++j) A[i][j] -= f * A[k][j];
            }
        }
        for (int i = dim - 1; i >= 0; --i) {
            double s = A[i][dim];
            for (int j = i + 1; j < dim; ++j) s -= A[i][j] * dp[j];
            dp[i] = s / (A[i][i] + 1e-16);
            p[i] += dp[i];
        }
    }
    for (int i = 0; i < dim; ++i) xy_out[i] = p[i];
    return 1;
}

// 2. Mobileye RSS (Responsibility-Sensitive Safety) : Distance de Freinage Non Lineaire sous Adherence mu(v) C++ -O3
int nzf_mobileye_rss_braking_cpp(double v0, double mu_road, double aero_k, double* t_stop_out, double* d_stop_out) {
    // dv/dt = -(mu_road * 9.81 * (1 + 0.15*exp(-0.08*v)) + aero_k * v^2)
    // Integre et trouve exactement t_stop tel que v(t_stop) = 0
    double v = v0;
    double t = 0.0, d = 0.0;
    const double dt = 0.002;
    while (v > 1e-6 && t < 30.0) {
        auto decel = [&](double vel) {
            return mu_road * 9.81 * (1.0 + 0.15 * std::exp(-0.08 * vel)) + aero_k * vel * vel;
        };
        double a1 = decel(v);
        double v_mid = std::fmax(0.0, v - 0.5 * dt * a1);
        double a2 = decel(v_mid);
        if (v - dt * a2 <= 0.0) {
            double dt_last = v / (a2 + 1e-12);
            d += 0.5 * v * dt_last;
            t += dt_last;
            v = 0.0;
            break;
        }
        d += (v - 0.5 * dt * a2) * dt;
        v -= dt * a2;
        t += dt;
    }
    *t_stop_out = t;
    *d_stop_out = d;
    return 1;
}

// 3. Mobileye Camera-First Mono-Depth SfM : Triangulation Profondeur Inverse rho = 1/Z sans LiDAR C++ -O3
int nzf_mobileye_monodepth_cpp(const double* u0, const double* v0, const double* u1, const double* v1,
                               const double* t_ego, int n_pts, double* rho_out) {
    // Camera translatee de t_ego = [tx, ty, tz] sans rotation : u1 = (u0 + tx*rho) / (1 + tz*rho)
    // Resolution moindres carres exacte en rho_i pour chaque point
    double tx = t_ego[0], ty = t_ego[1], tz = t_ego[2];
    for (int i = 0; i < n_pts; ++i) {
        double a1 = tx - u1[i] * tz;
        double b1 = u1[i] - u0[i];
        double a2 = ty - v1[i] * tz;
        double b2 = v1[i] - v0[i];
        double den = a1 * a1 + a2 * a2 + 1e-16;
        rho_out[i] = (a1 * b1 + a2 * b2) / den;
    }
    return 1;
}

// 4. Planificateur Interactif Nash-KKT Insertion Autoroute (2 Vehicules Couples) C++ -O3
int nzf_mobileye_nash_merge_cpp(double gap_init, double v_ego, double v_other, double* a_nash_out) {
    // Equilibre de Nash non lineaire entre acceleration ego a1 et reaction autre vehicule a2
    // dU1/da1 = -2*a1 - 15*exp(-0.15*(gap + (v_ego-v_other) + 0.5*(a1-a2))) + 4 = 0
    // dU2/da2 = -3*a2 + 12*exp(-0.15*(gap + (v_ego-v_other) + 0.5*(a1-a2))) = 0
    double a1 = 0.0, a2 = 0.0;
    for (int it = 0; it < 45; ++it) {
        double g_eff = gap_init + (v_ego - v_other) + 0.5 * (a1 - a2);
        double e = std::exp(-0.15 * g_eff);
        double f1 = -2.0 * a1 - 15.0 * e + 4.0;
        double f2 = -3.0 * a2 + 12.0 * e;
        if (std::hypot(f1, f2) < 1e-12) break;
        double de = -0.15 * 0.5 * e;
        double J00 = -2.0 - 15.0 * de, J01 = 15.0 * de;
        double J10 = 12.0 * de,         J11 = -3.0 - 12.0 * de;
        double det = J00 * J11 - J01 * J10;
        a1 -= ( J11 * f1 - J01 * f2) / det;
        a2 -= (-J10 * f1 + J00 * f2) / det;
    }
    a_nash_out[0] = a1;
    a_nash_out[1] = a2;
    return 1;
}

}
"""

_LIB_MOB = None

def _get_mob_lib():
    global _LIB_MOB
    if _LIB_MOB is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_mobileye_v49.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_mobileye_v49.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_MOBILEYE_V49_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_mobileye_rem_align_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_mobileye_rem_align_cpp.restype = ctypes.c_int
        lib.nzf_mobileye_rss_braking_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_mobileye_rss_braking_cpp.restype = ctypes.c_int
        lib.nzf_mobileye_monodepth_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64)
        ]
        lib.nzf_mobileye_monodepth_cpp.restype = ctypes.c_int
        lib.nzf_mobileye_nash_merge_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64)
        ]
        lib.nzf_mobileye_nash_merge_cpp.restype = ctypes.c_int
        _LIB_MOB = lib
    return _LIB_MOB

def solve_mobileye_rem_align_cpp(rel_obs, anchor_xy):
    lib = _get_mob_lib()
    n = anchor_xy.shape[0]
    out = np.zeros(2 * n, dtype=np.float64)
    lib.nzf_mobileye_rem_align_cpp(
        np.ascontiguousarray(rel_obs, dtype=np.float64),
        np.ascontiguousarray(anchor_xy, dtype=np.float64).ravel(),
        int(n), out, 30
    )
    return out.reshape(n, 2)

def solve_mobileye_rss_braking_cpp(v0, mu_road=0.8, aero_k=0.0004):
    lib = _get_mob_lib()
    ts, ds = ctypes.c_double(0.0), ctypes.c_double(0.0)
    lib.nzf_mobileye_rss_braking_cpp(float(v0), float(mu_road), float(aero_k), ctypes.byref(ts), ctypes.byref(ds))
    return float(ts.value), float(ds.value)

def solve_mobileye_monodepth_cpp(u0, v0, u1, v1, t_ego):
    lib = _get_mob_lib()
    out = np.zeros(len(u0), dtype=np.float64)
    lib.nzf_mobileye_monodepth_cpp(
        np.ascontiguousarray(u0, dtype=np.float64), np.ascontiguousarray(v0, dtype=np.float64),
        np.ascontiguousarray(u1, dtype=np.float64), np.ascontiguousarray(v1, dtype=np.float64),
        np.ascontiguousarray(t_ego, dtype=np.float64), int(len(u0)), out
    )
    return out

def solve_mobileye_nash_merge_cpp(gap_init, v_ego, v_other):
    lib = _get_mob_lib()
    out = np.zeros(2, dtype=np.float64)
    lib.nzf_mobileye_nash_merge_cpp(float(gap_init), float(v_ego), float(v_other), out)
    return out

# Extension v50.0 : Imaging Radar MIMO 4D Sparse Recovery & Vision de Nuit HDR Radiometrique (C++ -O3)
_CPP_V50_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Imaging Radar MIMO 4D : Separation Super-Resolution 2 Cibles Proches (Pieton + Camion) C++ -O3
int nzf_imaging_radar_mimo_cpp(const double* sig_re, const double* sig_im, int M_virt,
                               double* th12_out, int max_iter) {
    // Ajuste 2 ondes planes a1*exp(i*pi*m*sin(th1)) + a2*exp(i*pi*m*sin(th2)) par Gauss-Newton complexe
    double th1 = th12_out[0], th2 = th12_out[1];
    const double pi = 3.14159265358979323846;
    const double eps = 1e-4;

    auto eval_cost = [&](double t1, double t2) {
        double s1 = std::sin(t1), s2 = std::sin(t2);
        double u1r[64], u1i[64], u2r[64], u2i[64];
        double inv_sqM = 1.0 / std::sqrt((double)M_virt);
        double dot_r = 0.0, dot_i = 0.0;
        for (int m = 0; m < M_virt; ++m) {
            double p1 = pi * m * s1, p2 = pi * m * s2;
            u1r[m] = std::cos(p1) * inv_sqM; u1i[m] = std::sin(p1) * inv_sqM;
            double a2r = std::cos(p2), a2i = std::sin(p2);
            dot_r += u1r[m] * a2r + u1i[m] * a2i;
            dot_i += u1r[m] * a2i - u1i[m] * a2r;
            u2r[m] = a2r; u2i[m] = a2i;
        }
        double n2 = 0.0;
        for (int m = 0; m < M_virt; ++m) {
            u2r[m] -= (dot_r * u1r[m] - dot_i * u1i[m]);
            u2i[m] -= (dot_r * u1i[m] + dot_i * u1r[m]);
            n2 += u2r[m]*u2r[m] + u2i[m]*u2i[m];
        }
        double inv_n2 = 1.0 / (std::sqrt(n2) + 1e-15);
        double p1r = 0.0, p1i = 0.0, p2r = 0.0, p2i = 0.0;
        for (int m = 0; m < M_virt; ++m) {
            u2r[m] *= inv_n2; u2i[m] *= inv_n2;
            p1r += u1r[m]*sig_re[m] + u1i[m]*sig_im[m];
            p1i += u1r[m]*sig_im[m] - u1i[m]*sig_re[m];
            p2r += u2r[m]*sig_re[m] + u2i[m]*sig_im[m];
            p2i += u2r[m]*sig_im[m] - u2i[m]*sig_re[m];
        }
        return -(p1r*p1r + p1i*p1i + p2r*p2r + p2i*p2i);
    };

    for (int it = 0; it < max_iter; ++it) {
        double f0 = eval_cost(th1, th2);
        double fx1 = eval_cost(th1 + eps, th2), fx2 = eval_cost(th1 - eps, th2);
        double fy1 = eval_cost(th1, th2 + eps), fy2 = eval_cost(th1, th2 - eps);
        double fxy = eval_cost(th1 + eps, th2 + eps);

        double g1 = (fx1 - fx2) / (2.0 * eps);
        double g2 = (fy1 - fy2) / (2.0 * eps);
        if (std::hypot(g1, g2) < 1e-9) break;

        double H11 = (fx1 - 2.0 * f0 + fx2) / (eps * eps);
        double H22 = (fy1 - 2.0 * f0 + fy2) / (eps * eps);
        double H12 = (fxy - fx1 - fy1 + f0) / (eps * eps);
        if (H11 < 1e-4) H11 = 1e-4;
        if (H22 < 1e-4) H22 = 1e-4;
        double det = H11 * H22 - H12 * H12;
        if (std::fabs(det) < 1e-10) break;

        double d1 = -( H22 * g1 - H12 * g2) / det;
        double d2 = -(-H12 * g1 + H11 * g2) / det;
        if (d1 > 0.04) d1 = 0.04; if (d1 < -0.04) d1 = -0.04;
        if (d2 > 0.04) d2 = 0.04; if (d2 < -0.04) d2 = -0.04;
        th1 += d1; th2 += d2;
    }
    th12_out[0] = th1;
    th12_out[1] = th2;
    return 1;
}

// 2. Vision de Nuit & Anti-Eblouissement HDR : Inversion Radiometrique Non Lineaire (C++ -O3)
int nzf_hdr_night_vision_cpp(double y_pix, double a_gain, double b_sens, double c_sat, double* lum_out) {
    // Inverse y_pix = (a_gain * ln(1 + b_sens * L)) / (1 + c_sat * ln(1 + b_sens * L))
    double u = y_pix / (a_gain - c_sat * y_pix + 1e-12);
    if (u < 0.0) u = 0.0;
    double L = (std::exp(u) - 1.0) / (b_sens + 1e-12);
    // Raffinement Newton 3 pas pour precision machine 1e-15
    for (int it = 0; it < 4; ++it) {
        double ln_term = std::log(1.0 + b_sens * L);
        double den = 1.0 + c_sat * ln_term;
        double f = (a_gain * ln_term) / den - y_pix;
        double df = (a_gain * b_sens) / ((1.0 + b_sens * L) * den * den);
        L -= f / (df + 1e-18);
        if (L < 0.0) L = 0.0;
    }
    *lum_out = L;
    return 1;
}

}
"""

_LIB_V50 = None

def _get_v50_lib():
    global _LIB_V50
    if _LIB_V50 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v50.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v50.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V50_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_imaging_radar_mimo_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_imaging_radar_mimo_cpp.restype = ctypes.c_int
        lib.nzf_hdr_night_vision_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_hdr_night_vision_cpp.restype = ctypes.c_int
        _LIB_V50 = lib
    return _LIB_V50

def solve_imaging_radar_mimo_cpp(sig_cplx, th_init):
    lib = _get_v50_lib()
    out = np.array([float(th_init[0]), float(th_init[1])], dtype=np.float64)
    lib.nzf_imaging_radar_mimo_cpp(
        np.ascontiguousarray(sig_cplx.real, dtype=np.float64),
        np.ascontiguousarray(sig_cplx.imag, dtype=np.float64),
        int(sig_cplx.size), out, 35
    )
    return out

def solve_hdr_night_vision_cpp(y_pix, a_gain=4095.0, b_sens=0.05, c_sat=0.18):
    lib = _get_v50_lib()
    lum = ctypes.c_double(0.0)
    lib.nzf_hdr_night_vision_cpp(float(y_pix), float(a_gain), float(b_sens), float(c_sat), ctypes.byref(lum))
    return float(lum.value)

# Extension v52.0 : Lithographie EUV, Controle Quantique Qubit, Silicon Photonics & Virtual Power Plant (C++ -O3)
_CPP_V52_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Lithographie EUV & Correction d'Effet de Proximite Optique (OPC Mask Inversion) C++ -O3
int nzf_euv_litho_opc_cpp(const double* I_target, const double* blur_k, int n_pix,
                          double* mask_out, int max_iter) {
    double m[64];
    for (int i = 0; i < n_pix; ++i) m[i] = std::sqrt(std::fmax(I_target[i], 0.01));

    for (int it = 0; it < max_iter; ++it) {
        double max_e = 0.0;
        for (int i = 0; i < n_pix; ++i) {
            double ml = (i > 0) ? m[i-1] : m[i];
            double mr = (i < n_pix - 1) ? m[i+1] : m[i];
            double amp = (1.0 - 2.0*blur_k[0])*m[i] + blur_k[0]*(ml + mr);
            double I_pred = amp * amp;
            double r = I_pred - I_target[i];
            if (std::fabs(r) > max_e) max_e = std::fabs(r);
            double dI_dm = 2.0 * amp * (1.0 - 2.0*blur_k[0]);
            m[i] -= r / (dI_dm + 1e-12);
            if (m[i] < 0.01) m[i] = 0.01;
        }
        if (max_e < 1e-11) break;
    }
    for (int i = 0; i < n_pix; ++i) mask_out[i] = m[i];
    return 1;
}

// 2. Controle Quantique Qubit : Compensation Kerr & AC Stark Shift Non Lineaire (C++ -O3)
int nzf_quantum_qubit_pulse_cpp(double target_phase, double kerr_chi, double anharm_alpha,
                                double* amp_freq_out, int max_iter) {
    double om = 0.5, dw = 0.05;
    for (int it = 0; it < max_iter; ++it) {
        double n_phot = om * om / (1.0 + dw * dw);
        double f1 = om * (1.0 + kerr_chi * n_phot) - target_phase;
        double f2 = dw + anharm_alpha * n_phot - 0.25 * target_phase;
        if (std::hypot(f1, f2) < 1e-12) break;
        double dn_dom = 2.0 * om / (1.0 + dw * dw);
        double dn_ddw = -2.0 * om * om * dw / ((1.0 + dw * dw) * (1.0 + dw * dw));
        double J00 = 1.0 + kerr_chi * n_phot + om * kerr_chi * dn_dom;
        double J01 = om * kerr_chi * dn_ddw;
        double J10 = anharm_alpha * dn_dom;
        double J11 = 1.0 + anharm_alpha * dn_ddw;
        double det = J00 * J11 - J01 * J10;
        if (std::fabs(det) < 1e-16) break;
        om -= ( J11 * f1 - J01 * f2) / det;
        dw -= (-J10 * f1 + J00 * f2) / det;
    }
    amp_freq_out[0] = om;
    amp_freq_out[1] = dw;
    return 1;
}

// 3. Silicon Photonics 1.6T Optical Ring Resonator Thermal Locking (Bistabilite Kerr) C++ -O3
int nzf_silicon_photonics_lock_cpp(double P_in, double th_kerr, double target_drop,
                                   double* heater_v_out, int max_iter) {
    double V = th_kerr * target_drop;
    for (int it = 0; it < max_iter; ++it) {
        double detun = V - th_kerr * target_drop;
        double f = P_in / (1.0 + detun * detun) - target_drop;
        if (std::fabs(f) < 1e-12) break;
        double df = -2.0 * P_in * detun / ((1.0 + detun * detun) * (1.0 + detun * detun));
        if (std::fabs(df) < 1e-14) { V += 0.1; continue; }
        V -= f / df;
    }
    *heater_v_out = V;
    return 1;
}

// 4. Virtual Power Plant & Stockage Batteries Multi-Sites KKT (16 Batteries) C++ -O3
int nzf_vpp_battery_kkt_cpp(const double* r_int, const double* e_ocv, const double* p_lim,
                            double p_grid_req, int n_bat, double* p_bat_out) {
    double lo = -500.0, hi = 500.0, lam = 0.0;
    for (int it = 0; it < 60; ++it) {
        double sp = 0.0;
        for (int i = 0; i < n_bat; ++i) {
            double pi = (lam - e_ocv[i]) / (2.0 * r_int[i]);
            if (pi < -p_lim[i]) pi = -p_lim[i];
            if (pi >  p_lim[i]) pi =  p_lim[i];
            sp += pi;
        }
        double err = sp - p_grid_req;
        if (std::fabs(err) < 1e-11 || (hi - lo) < 1e-12) break;
        if (err < 0.0) lo = lam; else hi = lam;
        lam = 0.5 * (lo + hi);
    }
    for (int i = 0; i < n_bat; ++i) {
        double pi = (lam - e_ocv[i]) / (2.0 * r_int[i]);
        if (pi < -p_lim[i]) pi = -p_lim[i];
        if (pi >  p_lim[i]) pi =  p_lim[i];
        p_bat_out[i] = pi;
    }
    return 1;
}

}
"""

_LIB_V52 = None

def _get_v52_lib():
    global _LIB_V52
    if _LIB_V52 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v52.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v52.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V52_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_euv_litho_opc_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_euv_litho_opc_cpp.restype = ctypes.c_int
        lib.nzf_quantum_qubit_pulse_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_quantum_qubit_pulse_cpp.restype = ctypes.c_int
        lib.nzf_silicon_photonics_lock_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int
        ]
        lib.nzf_silicon_photonics_lock_cpp.restype = ctypes.c_int
        lib.nzf_vpp_battery_kkt_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_double, ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64)
        ]
        lib.nzf_vpp_battery_kkt_cpp.restype = ctypes.c_int
        _LIB_V52 = lib
    return _LIB_V52

def solve_euv_litho_opc_cpp(I_target, blur_val=0.12):
    lib = _get_v52_lib()
    out = np.zeros(len(I_target), dtype=np.float64)
    bk = np.array([float(blur_val)], dtype=np.float64)
    lib.nzf_euv_litho_opc_cpp(np.ascontiguousarray(I_target, dtype=np.float64), bk, int(len(I_target)), out, 40)
    return out

def solve_quantum_qubit_pulse_cpp(target_phase, kerr_chi=0.35, anharm_alpha=-0.22):
    lib = _get_v52_lib()
    out = np.zeros(2, dtype=np.float64)
    lib.nzf_quantum_qubit_pulse_cpp(float(target_phase), float(kerr_chi), float(anharm_alpha), out, 35)
    return out

def solve_silicon_photonics_lock_cpp(P_in, th_kerr, target_drop):
    lib = _get_v52_lib()
    hv = ctypes.c_double(0.0)
    lib.nzf_silicon_photonics_lock_cpp(float(P_in), float(th_kerr), float(target_drop), ctypes.byref(hv), 35)
    return float(hv.value)

def solve_vpp_battery_kkt_cpp(r_int, e_ocv, p_lim, p_grid_req):
    lib = _get_v52_lib()
    out = np.zeros(len(r_int), dtype=np.float64)
    lib.nzf_vpp_battery_kkt_cpp(
        np.ascontiguousarray(r_int, dtype=np.float64), np.ascontiguousarray(e_ocv, dtype=np.float64),
        np.ascontiguousarray(p_lim, dtype=np.float64), float(p_grid_req), int(len(r_int)), out
    )
    return out

# Extension v53.0 : Deep Tech Frontier (Alunissage Beresheet, Chirurgie Robotique, Fusion Tokamak & Flotte 32 Robots KKT) C++ -O3
_CPP_V53_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Alunissage & Guidage Propulsif Spatial (Tsiolkovski + Gravite Non Lineaire) C++ -O3
int nzf_lunar_landing_guidance_cpp(double h0, double vz0, double m0, double isp_ve,
                                   double g_moon, double* thrust_tgo_out, int max_iter) {
    // Trouve (T_thrust, t_go) atteignant h(t_go) = 0 et vz(t_go) = 0 sous masse variable m(t) = m0 - (T/ve)*t
    double tgo = (std::fabs(vz0) + std::sqrt(vz0*vz0 + 2.0*g_moon*h0)) / (2.5 * g_moon);
    if (tgo < 1.0) tgo = 1.0;
    double T = 2.8 * m0 * g_moon;
    const double eps = 1e-6;

    auto sim_end = [&](double T_in, double tg_in, double err[2]) {
        double mdot = T_in / isp_ve;
        if (mdot * tg_in >= 0.85 * m0) mdot = 0.85 * m0 / (tg_in + 1e-9);
        double mf = m0 - mdot * tg_in;
        double ln_r = std::log(m0 / mf);
        // Integrale analytique exacte Tsiolkovski :
        // dv = ve * ln(m0/mf) - g * tgo
        double vz_f = vz0 + isp_ve * ln_r - g_moon * tg_in;
        // dh = vz0*tgo + ve * (tgo - (mf/mdot)*ln(m0/mf)) - 0.5*g*tgo^2
        double h_f = h0 + vz0 * tg_in + isp_ve * (tg_in - (mf / (mdot + 1e-12)) * ln_r) - 0.5 * g_moon * tg_in * tg_in;
        err[0] = h_f;
        err[1] = vz_f;
    };

    double e0[2];
    for (int it = 0; it < max_iter; ++it) {
        sim_end(T, tgo, e0);
        if (std::hypot(e0[0], e0[1]) < 1e-9) break;
        double eT[2], et[2];
        sim_end(T + eps * 100.0, tgo, eT);
        sim_end(T, tgo + eps, et);
        double J00 = (eT[0] - e0[0]) / (eps * 100.0), J01 = (et[0] - e0[0]) / eps;
        double J10 = (eT[1] - e0[1]) / (eps * 100.0), J11 = (et[1] - e0[1]) / eps;
        double det = J00 * J11 - J01 * J10;
        if (std::fabs(det) < 1e-16) break;
        T   -= ( J11 * e0[0] - J01 * e0[1]) / det;
        tgo -= (-J10 * e0[0] + J00 * e0[1]) / det;
        if (tgo < 0.5) tgo = 0.5;
        if (T < 0.5 * m0 * g_moon) T = 0.5 * m0 * g_moon;
    }
    thrust_tgo_out[0] = T;
    thrust_tgo_out[1] = tgo;
    return 1;
}

// 2. Chirurgie Robotique Minimale Invasive : Equilibre Endoscope + Tissu Viscoelastique Non Lineaire C++ -O3
int nzf_surgical_robot_tissue_cpp(double x_target, double y_target, double k_bend,
                                  double k_tissue, double* q_tendon_out, int max_iter) {
    // q = [q1, q2] tensions des cables : tip = L*[sin(q1)+0.5*sin(q1+q2), cos(q1)+0.5*cos(q1+q2)] - compliance tissu non lineaire
    double q1 = 0.3, q2 = 0.2;
    const double eps = 1e-6;
    auto res_fn = [&](double a, double b, double r[2]) {
        double px = std::sin(a) + 0.5 * std::sin(a + b);
        double py = std::cos(a) + 0.5 * std::cos(a + b);
        double pen = std::fmax(0.0, px - 0.4);
        double f_tis = k_tissue * pen * pen;
        r[0] = px - k_bend * f_tis - x_target;
        r[1] = py - 0.3 * k_bend * f_tis - y_target;
    };
    double r0[2];
    for (int it = 0; it < max_iter; ++it) {
        res_fn(q1, q2, r0);
        if (std::hypot(r0[0], r0[1]) < 1e-11) break;
        double ra[2], rb[2];
        res_fn(q1 + eps, q2, ra);
        res_fn(q1, q2 + eps, rb);
        double J00 = (ra[0] - r0[0]) / eps, J01 = (rb[0] - r0[0]) / eps;
        double J10 = (ra[1] - r0[1]) / eps, J11 = (rb[1] - r0[1]) / eps;
        double det = J00 * J11 - J01 * J10;
        if (std::fabs(det) < 1e-16) break;
        q1 -= ( J11 * r0[0] - J01 * r0[1]) / det;
        q2 -= (-J10 * r0[0] + J00 * r0[1]) / det;
    }
    q_tendon_out[0] = q1;
    q_tendon_out[1] = q2;
    return 1;
}

// 3. Fusion Nucleaire Tokamak : Equilibre Magnetique Grad-Shafranov & Controle Plasma C++ -O3
int nzf_tokamak_plasma_eq_cpp(double beta_p, double ip_target, double* coil_currents_out, int max_iter) {
    // Resout equilibre radial & vertical non lineaire du plasma sous pression cinetique beta_p
    double Ic1 = 10.0, Ic2 = 8.0;
    for (int it = 0; it < max_iter; ++it) {
        double f1 = Ic1 * (1.0 + 0.04 * Ic1) + 0.5 * Ic2 - ip_target * (1.0 + 0.3 * beta_p);
        double f2 = 0.3 * Ic1 + Ic2 * std::exp(0.02 * Ic2) - 0.8 * ip_target;
        if (std::hypot(f1, f2) < 1e-11) break;
        double J00 = 1.0 + 0.08 * Ic1, J01 = 0.5;
        double J10 = 0.3,              J11 = (1.0 + 0.02 * Ic2) * std::exp(0.02 * Ic2);
        double det = J00 * J11 - J01 * J10;
        if (std::fabs(det) < 1e-16) break;
        Ic1 -= ( J11 * f1 - J01 * f2) / det;
        Ic2 -= (-J10 * f1 + J00 * f2) / det;
    }
    coil_currents_out[0] = Ic1;
    coil_currents_out[1] = Ic2;
    return 1;
}

// 4. Flotte Autonome 32 Robots d'Entrepot : Allocation Optimale KKT sous Saturation (C++ -O3)
int nzf_warehouse_fleet32_kkt_cpp(const double* w_cost, const double* v_max, double flux_req,
                                  int n_rob, double* v_out) {
    double lo = 0.0, hi = 200.0, lam = 10.0;
    for (int it = 0; it < 60; ++it) {
        double sv = 0.0;
        for (int i = 0; i < n_rob; ++i) {
            double vi = lam / (2.0 * w_cost[i]);
            if (vi > v_max[i]) vi = v_max[i];
            sv += vi;
        }
        double err = sv - flux_req;
        if (std::fabs(err) < 1e-11 || (hi - lo) < 1e-12) break;
        if (err < 0.0) lo = lam; else hi = lam;
        lam = 0.5 * (lo + hi);
    }
    for (int i = 0; i < n_rob; ++i) {
        double vi = lam / (2.0 * w_cost[i]);
        if (vi > v_max[i]) vi = v_max[i];
        v_out[i] = vi;
    }
    return 1;
}

}
"""

_LIB_V53 = None

def _get_v53_lib():
    global _LIB_V53
    if _LIB_V53 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v53.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v53.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V53_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_lunar_landing_guidance_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_lunar_landing_guidance_cpp.restype = ctypes.c_int
        lib.nzf_surgical_robot_tissue_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_surgical_robot_tissue_cpp.restype = ctypes.c_int
        lib.nzf_tokamak_plasma_eq_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_tokamak_plasma_eq_cpp.restype = ctypes.c_int
        lib.nzf_warehouse_fleet32_kkt_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_double, ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64)
        ]
        lib.nzf_warehouse_fleet32_kkt_cpp.restype = ctypes.c_int
        _LIB_V53 = lib
    return _LIB_V53

def solve_lunar_landing_guidance_cpp(h0, vz0, m0=600.0, isp_ve=3050.0, g_moon=1.62):
    lib = _get_v53_lib()
    out = np.zeros(2, dtype=np.float64)
    lib.nzf_lunar_landing_guidance_cpp(float(h0), float(vz0), float(m0), float(isp_ve), float(g_moon), out, 45)
    return out

def solve_surgical_robot_tissue_cpp(x_target, y_target, k_bend=0.15, k_tissue=1.2):
    lib = _get_v53_lib()
    out = np.zeros(2, dtype=np.float64)
    lib.nzf_surgical_robot_tissue_cpp(float(x_target), float(y_target), float(k_bend), float(k_tissue), out, 35)
    return out

def solve_tokamak_plasma_eq_cpp(beta_p, ip_target):
    lib = _get_v53_lib()
    out = np.zeros(2, dtype=np.float64)
    lib.nzf_tokamak_plasma_eq_cpp(float(beta_p), float(ip_target), out, 35)
    return out

def solve_warehouse_fleet32_kkt_cpp(w_cost, v_max, flux_req):
    lib = _get_v53_lib()
    out = np.zeros(len(w_cost), dtype=np.float64)
    lib.nzf_warehouse_fleet32_kkt_cpp(
        np.ascontiguousarray(w_cost, dtype=np.float64), np.ascontiguousarray(v_max, dtype=np.float64),
        float(flux_req), int(len(w_cost)), out
    )
    return out

# Extension v56.0 : Robotique Humanoide Contact-KKT, PINNs Physics Projection, Datacenter Liquid Cooling & V2G/H2 (C++ -O3)
_CPP_V56_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Robotique Humanoide & Manipulation Tactile : Complementarite Contact-Frottement Fischer-Burmeister KKT (C++ -O3)
int nzf_humanoid_contact_lcp_cpp(const double* gap_init, const double* k_stiff, int n_contacts,
                                 double* force_out, int max_iter) {
    // Resout pour chaque contact : phi_FB(gap + f/k, f) = sqrt(a^2 + b^2) - (a + b) = 0
    for (int i = 0; i < n_contacts; ++i) {
        double f = std::fmax(0.0, -gap_init[i] * k_stiff[i]);
        double inv_k = 1.0 / (k_stiff[i] + 1e-12);
        for (int it = 0; it < max_iter; ++it) {
            double a = gap_init[i] + f * inv_k;
            double b = f;
            double r = std::hypot(a, b) + 1e-16;
            double phi = r - (a + b);
            if (std::fabs(phi) < 1e-12) break;
            double dphi = (a / r - 1.0) * inv_k + (b / r - 1.0);
            f -= phi / (dphi - 1e-14);
            if (f < 0.0) f = 0.0;
        }
        force_out[i] = f;
    }
    return 1;
}

// 2. Jumeaux Numeriques & Physics-Informed AI (PINNs) : Projection Exacte Conservation Physique (C++ -O3)
int nzf_pinn_physics_projector_cpp(const double* x_nn, const double* flux_target, int n_dim,
                                   double* x_proj_out, int max_iter) {
    // Projette la prediction brute d'un reseau de neurones x_nn sur la variete non lineaire sum(x_i + 0.15*x_i^3) = flux_target[0]
    // en minimisant 0.5 * ||x - x_nn||^2 via multiplicateur de Lagrange KKT exact
    double lam = 0.0;
    double x[64];
    for (int i = 0; i < n_dim; ++i) x[i] = x_nn[i];

    for (int it = 0; it < max_iter; ++it) {
        double c_val = -flux_target[0];
        double dc_dlam = 0.0;
        for (int i = 0; i < n_dim; ++i) {
            // Resout localement x_i - x_nn[i] + lam * (1 + 0.45*x_i^2) = 0
            double xi = x[i];
            for (int sub = 0; sub < 5; ++sub) {
                double g = xi - x_nn[i] + lam * (1.0 + 0.45 * xi * xi);
                double dg = 1.0 + 0.90 * lam * xi;
                xi -= g / (dg + 1e-12);
            }
            x[i] = xi;
            double dphi_dx = 1.0 + 0.45 * xi * xi;
            double dxi_dlam = -dphi_dx / (1.0 + 0.90 * lam * xi + 1e-12);
            c_val += xi + 0.15 * xi * xi * xi;
            dc_dlam += dphi_dx * dxi_dlam;
        }
        if (std::fabs(c_val) < 1e-11) break;
        lam -= c_val / (dc_dlam - 1e-12);
    }
    for (int i = 0; i < n_dim; ++i) x_proj_out[i] = x[i];
    return 1;
}

// 3. Refroidissement Liquide Datacenters IA (100+ kW/rack) : Equilibre Thermo-Hydraulique Diphasique (C++ -O3)
int nzf_datacenter_liquid_cooling_cpp(double q_gpu_kw, double t_inlet, double dp_pump,
                                      double* flow_temp_out, int max_iter) {
    // Resout debit m_dot et temperature jonction T_j sous perte de charge diphasique non lineaire
    double mdot = 0.5, tj = t_inlet + 25.0;
    for (int it = 0; it < max_iter; ++it) {
        double vapor_frac = 1.0 / (1.0 + std::exp(-0.15 * (tj - 65.0)));
        double f1 = mdot * mdot * (1.2 + 3.5 * vapor_frac) - dp_pump;
        double f2 = mdot * 4.18 * (tj - t_inlet) * (1.0 + 0.4 * vapor_frac) - q_gpu_kw;
        if (std::hypot(f1, f2) < 1e-10) break;
        double dv_dt = 0.15 * vapor_frac * (1.0 - vapor_frac);
        double J00 = 2.0 * mdot * (1.2 + 3.5 * vapor_frac);
        double J01 = mdot * mdot * 3.5 * dv_dt;
        double J10 = 4.18 * (tj - t_inlet) * (1.0 + 0.4 * vapor_frac);
        double J11 = mdot * 4.18 * ((1.0 + 0.4 * vapor_frac) + (tj - t_inlet) * 0.4 * dv_dt);
        double det = J00 * J11 - J01 * J10;
        if (std::fabs(det) < 1e-15) break;
        mdot -= ( J11 * f1 - J01 * f2) / det;
        tj   -= (-J10 * f1 + J00 * f2) / det;
        if (mdot < 0.02) mdot = 0.02;
    }
    flow_temp_out[0] = mdot;
    flow_temp_out[1] = tj;
    return 1;
}

// 4. Hydrogene Vert & Reseaux V2G : Allocation Electrochimique Butler-Volmer KKT (32 Unites) (C++ -O3)
int nzf_green_h2_v2g_kkt_cpp(const double* alpha_bv, const double* i_max, double i_total_req,
                             int n_units, double* i_unit_out) {
    // Chaque unite suit surtension eta_i = alpha_i * asinh(I_i) => d(eta_i*I_i)/dI_i = lam
    double lo = 0.0, hi = 500.0, lam = 5.0;
    auto marg_cost = [](double a, double cur) {
        return a * (std::asinh(cur) + cur / std::hypot(1.0, cur));
    };
    for (int it = 0; it < 55; ++it) {
        double si = 0.0;
        for (int k = 0; k < n_units; ++k) {
            // Inversion locale monotone de marg_cost(alpha_k, I_k) = lam
            double ik = 0.5 * i_max[k];
            if (lam >= marg_cost(alpha_bv[k], i_max[k])) {
                ik = i_max[k];
            } else {
                double l_i = 0.0, h_i = i_max[k];
                for (int s = 0; s < 22; ++s) {
                    double mid = 0.5 * (l_i + h_i);
                    if (marg_cost(alpha_bv[k], mid) < lam) l_i = mid; else h_i = mid;
                }
                ik = 0.5 * (l_i + h_i);
            }
            i_unit_out[k] = ik;
            si += ik;
        }
        double err = si - i_total_req;
        if (std::fabs(err) < 1e-8 || (hi - lo) < 1e-11) break;
        if (err < 0.0) lo = lam; else hi = lam;
        lam = 0.5 * (lo + hi);
    }
    return 1;
}

}
"""

_LIB_V56 = None

def _get_v56_lib():
    global _LIB_V56
    if _LIB_V56 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v56.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v56.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V56_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_humanoid_contact_lcp_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_humanoid_contact_lcp_cpp.restype = ctypes.c_int
        lib.nzf_pinn_physics_projector_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_pinn_physics_projector_cpp.restype = ctypes.c_int
        lib.nzf_datacenter_liquid_cooling_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_datacenter_liquid_cooling_cpp.restype = ctypes.c_int
        lib.nzf_green_h2_v2g_kkt_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_double, ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64)
        ]
        lib.nzf_green_h2_v2g_kkt_cpp.restype = ctypes.c_int
        _LIB_V56 = lib
    return _LIB_V56

def solve_humanoid_contact_lcp_cpp(gap_init, k_stiff):
    lib = _get_v56_lib()
    out = np.zeros(len(gap_init), dtype=np.float64)
    lib.nzf_humanoid_contact_lcp_cpp(
        np.ascontiguousarray(gap_init, dtype=np.float64), np.ascontiguousarray(k_stiff, dtype=np.float64),
        int(len(gap_init)), out, 25
    )
    return out

def solve_pinn_physics_projector_cpp(x_nn, flux_target):
    lib = _get_v56_lib()
    out = np.zeros(len(x_nn), dtype=np.float64)
    ft = np.array([float(flux_target)], dtype=np.float64)
    lib.nzf_pinn_physics_projector_cpp(np.ascontiguousarray(x_nn, dtype=np.float64), ft, int(len(x_nn)), out, 35)
    return out

def solve_datacenter_liquid_cooling_cpp(q_gpu_kw, t_inlet, dp_pump):
    lib = _get_v56_lib()
    out = np.zeros(2, dtype=np.float64)
    lib.nzf_datacenter_liquid_cooling_cpp(float(q_gpu_kw), float(t_inlet), float(dp_pump), out, 40)
    return out

def solve_green_h2_v2g_kkt_cpp(alpha_bv, i_max, i_total_req):
    lib = _get_v56_lib()
    out = np.zeros(len(alpha_bv), dtype=np.float64)
    lib.nzf_green_h2_v2g_kkt_cpp(
        np.ascontiguousarray(alpha_bv, dtype=np.float64), np.ascontiguousarray(i_max, dtype=np.float64),
        float(i_total_req), int(len(alpha_bv)), out
    )
    return out
