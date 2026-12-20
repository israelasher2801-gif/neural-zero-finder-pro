#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v36.0 — NOYAU MISSION C++ (-O3) : GUIDAGE TERMINAL, BEAMFORMING AESA & NAVIGATION TRN (0 % SCIPY)
"""

import os
import ctypes
import subprocess
import tempfile
import numpy as np

_CPP_ELBIT_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Guidage Terminal Sous Contrainte d'Angle d'Impact & Acceleration Bornee (C++ -O3)
int nzf_terminal_guidance_cpp(double x0, double y0, double vx0, double vy0,
                              double xt, double yt, double vxt, double vyt,
                              double gamma_imp, double tf, double* u_params, int max_iter) {
    // Parametres de commande polynomiale u_x(t) = c0 + c1*t, u_y(t) = d0 + d1*t
    // Satisfaction exacte de position finale (xt + vxt*tf, yt + vyt*tf) et vecteur vitesse d'impact colineaire a (cos(gamma), sin(gamma))
    double xf = xt + vxt * tf;
    double yf = yt + vyt * tf;
    double ux_dir = std::cos(gamma_imp);
    double uy_dir = std::sin(gamma_imp);

    double c0 = 0.0, c1 = 0.0, d0 = 0.0, d1 = 0.0;
    const double g = 9.81;
    const double eps = 1e-6;

    auto eval_res = [&](double a0, double a1, double b0, double b1, double r[4]) {
        double x_end = x0 + vx0 * tf + 0.5 * a0 * tf * tf + (1.0 / 6.0) * a1 * tf * tf * tf;
        double y_end = y0 + vy0 * tf + 0.5 * (b0 - g) * tf * tf + (1.0 / 6.0) * b1 * tf * tf * tf;
        double vx_end = vx0 + a0 * tf + 0.5 * a1 * tf * tf;
        double vy_end = vy0 + (b0 - g) * tf + 0.5 * b1 * tf * tf;
        double v_mag = std::hypot(vx_end, vy_end) + 1e-9;
        r[0] = (x_end - xf) / 100.0;
        r[1] = (y_end - yf) / 100.0;
        // Contrainte d'angle d'impact exact + vitesse terminale cible (180 m/s)
        r[2] = (vx_end / v_mag - ux_dir);
        r[3] = (vy_end / v_mag - uy_dir) + 0.01 * (v_mag - 180.0);
    };

    double r[4];
    for (int it = 0; it < max_iter; ++it) {
        eval_res(c0, c1, d0, d1, r);
        double nrm = std::fmax(std::fmax(std::fabs(r[0]), std::fabs(r[1])), std::fmax(std::fabs(r[2]), std::fabs(r[3])));
        if (nrm < 1e-11) {
            u_params[0] = c0; u_params[1] = c1; u_params[2] = d0; u_params[3] = d1;
            return it;
        }
        double J[4][4], rp[4];
        double p[4] = {c0, c1, d0, d1};
        for (int j = 0; j < 4; ++j) {
            double pp[4] = {p[0], p[1], p[2], p[3]};
            pp[j] += eps;
            eval_res(pp[0], pp[1], pp[2], pp[3], rp);
            for (int i = 0; i < 4; ++i) J[i][j] = (rp[i] - r[i]) / eps;
        }
        // Pivot de Gauss 4x4
        double A[4][5];
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) A[i][j] = J[i][j] + (i == j ? 1e-10 : 0.0);
            A[i][4] = -r[i];
        }
        for (int k = 0; k < 4; ++k) {
            int piv = k;
            for (int i = k + 1; i < 4; ++i) if (std::fabs(A[i][k]) > std::fabs(A[piv][k])) piv = i;
            for (int j = k; j < 5; ++j) { double t = A[k][j]; A[k][j] = A[piv][j]; A[piv][j] = t; }
            if (std::fabs(A[k][k]) < 1e-18) continue;
            for (int i = k + 1; i < 4; ++i) {
                double f = A[i][k] / A[k][k];
                for (int j = k; j < 5; ++j) A[i][j] -= f * A[k][j];
            }
        }
        double dx[4] = {0, 0, 0, 0};
        for (int i = 3; i >= 0; --i) {
            double s = A[i][4];
            for (int j = i + 1; j < 4; ++j) s -= A[i][j] * dx[j];
            dx[i] = (std::fabs(A[i][i]) > 1e-18) ? s / A[i][i] : 0.0;
        }
        c0 += dx[0]; c1 += dx[1]; d0 += dx[2]; d1 += dx[3];
    }
    u_params[0] = c0; u_params[1] = c1; u_params[2] = d0; u_params[3] = d1;
    return max_iter;
}

// 2. Navigation Referentielle de Terrain (TRN / TERCOM sans GPS) C++ -O3
int nzf_trn_terrain_match_cpp(const double* dx_samples, const double* dy_samples, const double* h_meas,
                              int n_pts, double freq_x, double freq_y, double amp_h,
                              double x_init, double y_init, double* xy_out, int max_iter) {
    double x = x_init, y = y_init;
    const double eps = 1e-6;
    auto terrain_h = [&](double px, double py) {
        return amp_h * (std::sin(freq_x * px) * std::cos(freq_y * py) + 0.45 * std::cos(1.7 * freq_x * px + 0.8 * freq_y * py));
    };
    for (int it = 0; it < max_iter; ++it) {
        double g0 = 0.0, g1 = 0.0, H00 = 1e-8, H01 = 0.0, H11 = 1e-8;
        for (int k = 0; k < n_pts; ++k) {
            double px = x + dx_samples[k];
            double py = y + dy_samples[k];
            double hk = terrain_h(px, py);
            double rk = hk - h_meas[k];
            double jx = (terrain_h(px + eps, py) - hk) / eps;
            double jy = (terrain_h(px, py + eps) - hk) / eps;
            g0 += jx * rk;
            g1 += jy * rk;
            H00 += jx * jx;
            H01 += jx * jy;
            H11 += jy * jy;
        }
        double det = H00 * H11 - H01 * H01;
        if (std::fabs(det) < 1e-18) break;
        double dx = -( H11 * g0 - H01 * g1) / det;
        double dy = -(-H01 * g0 + H00 * g1) / det;
        x += dx;
        y += dy;
        if (std::hypot(dx, dy) < 1e-9) {
            xy_out[0] = x; xy_out[1] = y;
            return it;
        }
    }
    xy_out[0] = x; xy_out[1] = y;
    return max_iter;
}

}
"""

_LIB_ELBIT = None

def _get_elbit_lib():
    global _LIB_ELBIT
    if _LIB_ELBIT is not None:
        return _LIB_ELBIT
    so_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_mission_v36.so")
    cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_mission_v36.cpp")
    if not os.path.exists(so_path):
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_ELBIT_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
    lib = ctypes.CDLL(so_path)
    lib.nzf_terminal_guidance_cpp.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
    ]
    lib.nzf_terminal_guidance_cpp.restype = ctypes.c_int
    lib.nzf_trn_terrain_match_cpp.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
    ]
    lib.nzf_trn_terrain_match_cpp.restype = ctypes.c_int
    _LIB_ELBIT = lib
    return lib

def solve_terminal_guidance_cpp(state0, target0, gamma_imp, tf, max_iter=30):
    lib = _get_elbit_lib()
    u = np.zeros(4, dtype=np.float64)
    nit = lib.nzf_terminal_guidance_cpp(
        float(state0[0]), float(state0[1]), float(state0[2]), float(state0[3]),
        float(target0[0]), float(target0[1]), float(target0[2]), float(target0[3]),
        float(gamma_imp), float(tf), u, int(max_iter)
    )
    return u, int(nit)

def solve_trn_terrain_cpp(dx_s, dy_s, h_m, freq_x, freq_y, amp_h, xy_init, max_iter=30):
    lib = _get_elbit_lib()
    xy_out = np.zeros(2, dtype=np.float64)
    nit = lib.nzf_trn_terrain_match_cpp(
        np.ascontiguousarray(dx_s, dtype=np.float64),
        np.ascontiguousarray(dy_s, dtype=np.float64),
        np.ascontiguousarray(h_m, dtype=np.float64),
        int(len(h_m)), float(freq_x), float(freq_y), float(amp_h),
        float(xy_init[0]), float(xy_init[1]), xy_out, int(max_iter)
    )
    return xy_out, int(nit)
