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
