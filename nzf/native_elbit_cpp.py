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

# Extension v37.0 : Beamforming Adaptatif Anti-Brouillage AESA 16 Elements en C++ pur (-O3)
_CPP_AESA_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// Resolution directe systeme complexe Hermitian (R_int + load * I) * w = a_sig (16x16 -> 32x32 reel)
int nzf_aesa_mvdr_cpp(const double* R_re, const double* R_im, const double* a_re, const double* a_im,
                      int n, double max_norm_sq, double* w_re, double* w_im) {
    // Recherche dichotomique/Newton sur le chargement diagonal 'load' pour ||w||^2 <= max_norm_sq
    double load = 0.05;
    double A[32][33];
    double sol[32];

    for (int outer = 0; outer < 6; ++outer) {
        int m = 2 * n;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double re = R_re[i * n + j] + (i == j ? load : 0.0);
                double im = R_im[i * n + j];
                A[i][j] = re;
                A[i][j + n] = -im;
                A[i + n][j] = im;
                A[i + n][j + n] = re;
            }
            A[i][m] = a_re[i];
            A[i + n][m] = a_im[i];
        }
        // Pivot de Gauss 32x32
        for (int k = 0; k < m; ++k) {
            int piv = k;
            double maxv = std::fabs(A[k][k]);
            for (int i = k + 1; i < m; ++i) {
                double v = std::fabs(A[i][k]);
                if (v > maxv) { maxv = v; piv = i; }
            }
            if (piv != k) {
                for (int j = k; j <= m; ++j) { double t = A[k][j]; A[k][j] = A[piv][j]; A[piv][j] = t; }
            }
            if (std::fabs(A[k][k]) < 1e-18) continue;
            for (int i = k + 1; i < m; ++i) {
                double f = A[i][k] / A[k][k];
                for (int j = k; j <= m; ++j) A[i][j] -= f * A[k][j];
            }
        }
        for (int i = m - 1; i >= 0; --i) {
            double s = A[i][m];
            for (int j = i + 1; j < m; ++j) s -= A[i][j] * sol[j];
            sol[i] = (std::fabs(A[i][i]) > 1e-18) ? s / A[i][i] : 0.0;
        }
        // Normalisation gain unitaire a^H w = 1
        double dot_re = 0.0, dot_im = 0.0;
        for (int i = 0; i < n; ++i) {
            dot_re += a_re[i] * sol[i] + a_im[i] * sol[i + n];
            dot_im += a_re[i] * sol[i + n] - a_im[i] * sol[i];
        }
        double denom = dot_re * dot_re + dot_im * dot_im + 1e-24;
        double norm_sq = 0.0;
        for (int i = 0; i < n; ++i) {
            w_re[i] = (sol[i] * dot_re + sol[i + n] * dot_im) / denom;
            w_im[i] = (sol[i + n] * dot_re - sol[i] * dot_im) / denom;
            norm_sq += w_re[i] * w_re[i] + w_im[i] * w_im[i];
        }
        if (norm_sq <= max_norm_sq) return outer + 1;
        load *= 3.5;
    }
    return 6;
}

}
"""

_LIB_AESA = None

def solve_aesa_mvdr_cpp(R_int: np.ndarray, a_sig: np.ndarray, max_norm_sq: float = 3.0):
    global _LIB_AESA
    if _LIB_AESA is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_aesa_mvdr_v37.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_aesa_mvdr_v37.cpp")
        if not os.path.exists(so_path):
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(_CPP_AESA_SRC)
            subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_aesa_mvdr_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
        ]
        lib.nzf_aesa_mvdr_cpp.restype = ctypes.c_int
        _LIB_AESA = lib
    n = a_sig.size
    R_re = np.ascontiguousarray(R_int.real, dtype=np.float64).ravel()
    R_im = np.ascontiguousarray(R_int.imag, dtype=np.float64).ravel()
    a_re = np.ascontiguousarray(a_sig.real, dtype=np.float64).ravel()
    a_im = np.ascontiguousarray(a_sig.imag, dtype=np.float64).ravel()
    w_re = np.zeros(n, dtype=np.float64)
    w_im = np.zeros(n, dtype=np.float64)
    iters = _LIB_AESA.nzf_aesa_mvdr_cpp(R_re, R_im, a_re, a_im, n, float(max_norm_sq), w_re, w_im)
    return w_re + 1j * w_im, int(iters)

# Extension v38.0 : Ballistique Exterieure Non Lineaire & Alignement Boresight SO(3) en C++ pur (-O3)
_CPP_ELBIT_V38_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Ballistique Exterieure 3D (Trainee quadratique + densite atmospherique exponentielle + vent) C++ -O3
int nzf_ballistics_fire_cpp(double xt, double yt, double zt, double v0, double kd0,
                            double wx, double wz, double* angles_out, int max_iter) {
    // angles_out[0] = elevation theta (rad), angles_out[1] = azimut psi (rad)
    double psi = std::atan2(zt, xt);
    double r_horiz = std::hypot(xt, zt);
    double theta = 0.35; // Estimation initiale tir tendu
    const double g = 9.81;
    const double dt = 0.05;
    const double eps = 1e-6;

    auto simulate_miss = [&](double th, double az, double miss[2]) {
        double x = 0.0, y = 0.0, z = 0.0;
        double vx = v0 * std::cos(th) * std::cos(az);
        double vy = v0 * std::sin(th);
        double vz = v0 * std::cos(th) * std::sin(az);
        double x_prev = 0.0, y_prev = 0.0, z_prev = 0.0;

        for (int step = 0; step < 3000; ++step) {
            x_prev = x; y_prev = y; z_prev = z;
            double rho = std::exp(-std::fmax(y, 0.0) / 8500.0);
            double vrx = vx - wx, vry = vy, vrz = vz - wz;
            double vrel = std::sqrt(vrx*vrx + vry*vry + vrz*vrz) + 1e-12;
            double drag = kd0 * rho * vrel;
            double ax = -drag * vrx;
            double ay = -g - drag * vry;
            double az_acc = -drag * vrz;
            vx += ax * dt; vy += ay * dt; vz += az_acc * dt;
            x += vx * dt; y += vy * dt; z += vz * dt;
            if (step > 2 && y <= yt && vy < 0.0) {
                double alpha = (yt - y_prev) / (y - y_prev - 1e-15);
                double x_imp = x_prev + alpha * (x - x_prev);
                double z_imp = z_prev + alpha * (z - z_prev);
                miss[0] = x_imp - xt;
                miss[1] = z_imp - zt;
                return;
            }
        }
        miss[0] = x - xt;
        miss[1] = z - zt;
    };

    double m0[2];
    for (int it = 0; it < max_iter; ++it) {
        simulate_miss(theta, psi, m0);
        if (std::hypot(m0[0], m0[1]) < 1e-4) {
            angles_out[0] = theta; angles_out[1] = psi;
            return it;
        }
        double m_th[2], m_ps[2];
        simulate_miss(theta + eps, psi, m_th);
        simulate_miss(theta, psi + eps, m_ps);
        double J00 = (m_th[0] - m0[0]) / eps, J01 = (m_ps[0] - m0[0]) / eps;
        double J10 = (m_th[1] - m0[1]) / eps, J11 = (m_ps[1] - m0[1]) / eps;
        double det = J00 * J11 - J01 * J10;
        if (std::fabs(det) < 1e-18) break;
        double dth = -( J11 * m0[0] - J01 * m0[1]) / det;
        double dps = -(-J10 * m0[0] + J00 * m0[1]) / det;
        if (dth > 0.15) dth = 0.15;
        if (dth < -0.15) dth = -0.15;
        theta += dth;
        psi += dps;
    }
    angles_out[0] = theta; angles_out[1] = psi;
    return max_iter;
}

// 2. Alignement Boresight Camera IR / IMU sur Variete de Lie SO(3) (Gauss-Newton Geodesique C++ -O3)
int nzf_boresight_so3_cpp(const double* u_imu, const double* u_cam, int n_pts, double* w_so3_out, int max_iter) {
    // Trouve w in so(3) tel que exp(w) * u_imu_k = u_cam_k
    double w[3] = {0.0, 0.0, 0.0};
    const double eps = 1e-7;

    auto exp_rot_vec = [](const double om[3], const double v[3], double out[3]) {
        double th = std::sqrt(om[0]*om[0] + om[1]*om[1] + om[2]*om[2]);
        double cx = om[1]*v[2] - om[2]*v[1];
        double cy = om[2]*v[0] - om[0]*v[2];
        double cz = om[0]*v[1] - om[1]*v[0];
        double ccx = om[1]*cz - om[2]*cy;
        double ccy = om[2]*cx - om[0]*cz;
        double ccz = om[0]*cy - om[1]*cx;
        double a = (th < 1e-8) ? (1.0 - th*th/6.0) : (std::sin(th)/th);
        double b = (th < 1e-8) ? (0.5 - th*th/24.0) : ((1.0 - std::cos(th))/(th*th));
        out[0] = v[0] + a * cx + b * ccx;
        out[1] = v[1] + a * cy + b * ccy;
        out[2] = v[2] + a * cz + b * ccz;
    };

    for (int it = 0; it < max_iter; ++it) {
        double H[3][3] = {{1e-10,0,0},{0,1e-10,0},{0,0,1e-10}};
        double g[3] = {0.0, 0.0, 0.0};
        double max_r = 0.0;

        for (int k = 0; k < n_pts; ++k) {
            const double* ui = u_imu + 3 * k;
            const double* uc = u_cam + 3 * k;
            double pred[3];
            exp_rot_vec(w, ui, pred);
            double r[3] = {pred[0] - uc[0], pred[1] - uc[1], pred[2] - uc[2]};
            for (int a = 0; a < 3; ++a) if (std::fabs(r[a]) > max_r) max_r = std::fabs(r[a]);

            double J[3][3];
            for (int col = 0; col < 3; ++col) {
                double wp[3] = {w[0], w[1], w[2]};
                wp[col] += eps;
                double pp[3];
                exp_rot_vec(wp, ui, pp);
                for (int row = 0; row < 3; ++row) J[row][col] = (pp[row] - pred[row]) / eps;
            }
            for (int i = 0; i < 3; ++i) {
                for (int row = 0; row < 3; ++row) g[i] += J[row][i] * r[row];
                for (int j = 0; j < 3; ++j)
                    for (int row = 0; row < 3; ++row) H[i][j] += J[row][i] * J[row][j];
            }
        }
        if (max_r < 1e-12) {
            w_so3_out[0] = w[0]; w_so3_out[1] = w[1]; w_so3_out[2] = w[2];
            return it;
        }
        // Pivot de Gauss 3x3
        double A[3][4] = {
            {H[0][0], H[0][1], H[0][2], -g[0]},
            {H[1][0], H[1][1], H[1][2], -g[1]},
            {H[2][0], H[2][1], H[2][2], -g[2]}
        };
        for (int p = 0; p < 3; ++p) {
            int piv = p;
            for (int row = p + 1; row < 3; ++row) if (std::fabs(A[row][p]) > std::fabs(A[piv][p])) piv = row;
            for (int col = p; col < 4; ++col) { double t = A[p][col]; A[p][col] = A[piv][col]; A[piv][col] = t; }
            for (int row = p + 1; row < 3; ++row) {
                double f = A[row][p] / A[p][p];
                for (int col = p; col < 4; ++col) A[row][col] -= f * A[p][col];
            }
        }
        double dw[3] = {0, 0, 0};
        for (int row = 2; row >= 0; --row) {
            double s = A[row][3];
            for (int col = row + 1; col < 3; ++col) s -= A[row][col] * dw[col];
            dw[row] = s / A[row][row];
        }
        w[0] += dw[0]; w[1] += dw[1]; w[2] += dw[2];
    }
    w_so3_out[0] = w[0]; w_so3_out[1] = w[1]; w_so3_out[2] = w[2];
    return max_iter;
}

}
"""

_LIB_ELBIT_V38 = None

def _get_elbit_v38_lib():
    global _LIB_ELBIT_V38
    if _LIB_ELBIT_V38 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v38.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v38.cpp")
        if not os.path.exists(so_path):
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(_CPP_ELBIT_V38_SRC)
            subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_ballistics_fire_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_ballistics_fire_cpp.restype = ctypes.c_int
        lib.nzf_boresight_so3_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_boresight_so3_cpp.restype = ctypes.c_int
        _LIB_ELBIT_V38 = lib
    return _LIB_ELBIT_V38

def solve_ballistics_fire_cpp(target_xyz, v0=820.0, kd0=2.5e-5, wind_xz=(12.0, -8.0), max_iter=25):
    lib = _get_elbit_v38_lib()
    ang = np.zeros(2, dtype=np.float64)
    nit = lib.nzf_ballistics_fire_cpp(
        float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2]),
        float(v0), float(kd0), float(wind_xz[0]), float(wind_xz[1]), ang, int(max_iter)
    )
    return ang, int(nit)

def solve_boresight_so3_cpp(u_imu: np.ndarray, u_cam: np.ndarray, max_iter: int = 25):
    lib = _get_elbit_v38_lib()
    w_out = np.zeros(3, dtype=np.float64)
    nit = lib.nzf_boresight_so3_cpp(
        np.ascontiguousarray(u_imu, dtype=np.float64).ravel(),
        np.ascontiguousarray(u_cam, dtype=np.float64).ravel(),
        int(u_imu.shape[0]), w_out, int(max_iter)
    )
    return w_out, int(nit)
