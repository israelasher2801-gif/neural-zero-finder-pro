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

# Extension v39.0 : Sonar Acoustique Sous-Marin, Radio Tactique SDR DPD & Casque Avionique HMDS (C++ -O3)
_CPP_ELBIT_V39_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Acoustic Ray-Tracing Sous-Marin (Profil Thermocline de Munk) C++ -O3
int nzf_sonar_ray_cpp(double r_target, double z_source, double z_target, double* theta0_out, int max_iter) {
    // Resolution de l'angle de tir initial theta0 pour atteindre (r_target, z_target)
    const double eps = 1e-6;
    const int n_steps = 120;
    const double dr = r_target / n_steps;

    auto trace_z_err = [&](double ang) {
        double z = z_source;
        double dz_dr = std::tan(ang);
        for (int i = 0; i < n_steps; ++i) {
            double eta = 2.0 * (z - 350.0) / 350.0;
            double dc_dz = 1.5e-4 * (1.0 - std::exp(-std::fmax(std::fmin(eta, 5.0), -5.0)));
            double d2z = -dc_dz * (1.0 + dz_dr * dz_dr);
            dz_dr += d2z * dr;
            z += dz_dr * dr;
            if (z < 0.0) { z = -z; dz_dr = -dz_dr; }
            if (z > 600.0) { z = 1200.0 - z; dz_dr = -dz_dr; }
        }
        return z - z_target;
    };

    double th_base = std::atan2(z_target - z_source, r_target);
    double th = th_base;
    double best_e = 1e18;
    for (int b = -55; b <= 55; ++b) {
        double cand = th_base + 0.02 * b;
        double e = std::fabs(trace_z_err(cand));
        if (e < best_e) { best_e = e; th = cand; }
    }

    double a = th - 0.025, b = th + 0.025;
    double fa = trace_z_err(a), fb = trace_z_err(b);
    for (int it = 0; it < max_iter; ++it) {
        double mid = 0.5 * (a + b);
        double fm = trace_z_err(mid);
        if (std::fabs(fm) < 1e-3 || std::fabs(b - a) < 1e-8) {
            *theta0_out = mid;
            return it;
        }
        if (fa * fm <= 0.0) { b = mid; fb = fm; }
        else { a = mid; fa = fm; }
    }
    *theta0_out = 0.5 * (a + b);
    *theta0_out = th;
    return max_iter;
}

// 2. Pre-Distorsion Numerique Non Lineaire Radio Tactique SDR (Modele HPA Saleh Complexe) C++ -O3
int nzf_sdr_dpd_cpp(double y_re, double y_im, double alpha_a, double beta_a,
                    double alpha_p, double beta_p, double* x_re_out, double* x_im_out, int max_iter) {
    // Inverse exactement y = HPA(x) ou A(r) = alpha_a*r/(1 + beta_a*r^2), Phi(r) = alpha_p*r^2/(1 + beta_p*r^2)
    double xr = y_re, xi = y_im;
    const double eps = 1e-7;

    auto hpa_fwd = [&](double ur, double ui, double& or_val, double& oi_val) {
        double r = std::hypot(ur, ui) + 1e-15;
        double r2 = r * r;
        double g_amp = (alpha_a * r) / (1.0 + beta_a * r2);
        double phi = (alpha_p * r2) / (1.0 + beta_p * r2);
        double cp = std::cos(phi), sp = std::sin(phi);
        double ux = ur / r, uy = ui / r;
        or_val = g_amp * (ux * cp - uy * sp);
        oi_val = g_amp * (ux * sp + uy * cp);
    };

    for (int it = 0; it < max_iter; ++it) {
        double fr, fi;
        hpa_fwd(xr, xi, fr, fi);
        fr -= y_re; fi -= y_im;
        if (std::hypot(fr, fi) < 1e-12) {
            *x_re_out = xr; *x_im_out = xi;
            return it;
        }
        double fr1, fi1, fr2, fi2;
        hpa_fwd(xr + eps, xi, fr1, fi1);
        hpa_fwd(xr, xi + eps, fr2, fi2);
        double J00 = (fr1 - eps * 0.0 - (fr + y_re)) / eps;
        double J10 = (fi1 - (fi + y_im)) / eps;
        double J01 = (fr2 - (fr + y_re)) / eps;
        double J11 = (fi2 - (fi + y_im)) / eps;
        double det = J00 * J11 - J01 * J10;
        if (std::fabs(det) < 1e-18) break;
        double dxr = ( J11 * fr - J01 * fi) / det;
        double dxi = (-J10 * fr + J00 * fi) / det;
        double nstep = std::hypot(dxr, dxi);
        if (nstep > 0.12) { dxr *= 0.12 / nstep; dxi *= 0.12 / nstep; }
        xr -= 0.85 * dxr;
        xi -= 0.85 * dxi;
    }
    *x_re_out = xr; *x_im_out = xi;
    return max_iter;
}

// 3. Tracking Casque Avionique HMDS 6-DDL sur SE(3) (Capteurs Cockpit) C++ -O3
int nzf_helmet_se3_cpp(const double* p_helmet, const double* p_cockpit, int n_leds, double* xi_out, int max_iter) {
    // xi_out[0..2] = rotation so(3), xi_out[3..5] = translation R^3
    double xi[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    const double eps = 1e-7;

    auto transform_pt = [](const double x[6], const double pt[3], double out[3]) {
        double th = std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
        double cx = x[1]*pt[2] - x[2]*pt[1];
        double cy = x[2]*pt[0] - x[0]*pt[2];
        double cz = x[0]*pt[1] - x[1]*pt[0];
        double ccx = x[1]*cz - x[2]*cy;
        double ccy = x[2]*cx - x[0]*cz;
        double ccz = x[0]*cy - x[1]*cx;
        double a = (th < 1e-8) ? (1.0 - th*th/6.0) : (std::sin(th)/th);
        double b = (th < 1e-8) ? (0.5 - th*th/24.0) : ((1.0 - std::cos(th))/(th*th));
        out[0] = pt[0] + a * cx + b * ccx + x[3];
        out[1] = pt[1] + a * cy + b * ccy + x[4];
        out[2] = pt[2] + a * cz + b * ccz + x[5];
    };

    for (int it = 0; it < max_iter; ++it) {
        double H[6][6], g[6];
        for (int i = 0; i < 6; ++i) {
            g[i] = 0.0;
            for (int j = 0; j < 6; ++j) H[i][j] = (i == j ? 1e-10 : 0.0);
        }
        double max_r = 0.0;
        for (int k = 0; k < n_leds; ++k) {
            const double* ph = p_helmet + 3 * k;
            const double* pc = p_cockpit + 3 * k;
            double pr[3];
            transform_pt(xi, ph, pr);
            double r[3] = {pr[0] - pc[0], pr[1] - pc[1], pr[2] - pc[2]};
            for (int a = 0; a < 3; ++a) if (std::fabs(r[a]) > max_r) max_r = std::fabs(r[a]);

            double J[3][6];
            for (int col = 0; col < 6; ++col) {
                double xp[6] = {xi[0], xi[1], xi[2], xi[3], xi[4], xi[5]};
                xp[col] += eps;
                double pp[3];
                transform_pt(xp, ph, pp);
                for (int row = 0; row < 3; ++row) J[row][col] = (pp[row] - pr[row]) / eps;
            }
            for (int i = 0; i < 6; ++i) {
                for (int row = 0; row < 3; ++row) g[i] += J[row][i] * r[row];
                for (int j = 0; j < 6; ++j)
                    for (int row = 0; row < 3; ++row) H[i][j] += J[row][i] * J[row][j];
            }
        }
        if (max_r < 1e-11) {
            for (int i = 0; i < 6; ++i) xi_out[i] = xi[i];
            return it;
        }
        double A[6][7];
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) A[i][j] = H[i][j];
            A[i][6] = -g[i];
        }
        for (int p = 0; p < 6; ++p) {
            int piv = p;
            for (int row = p + 1; row < 6; ++row) if (std::fabs(A[row][p]) > std::fabs(A[piv][p])) piv = row;
            for (int col = p; col < 7; ++col) { double t = A[p][col]; A[p][col] = A[piv][col]; A[piv][col] = t; }
            for (int row = p + 1; row < 6; ++row) {
                double f = A[row][p] / A[p][p];
                for (int col = p; col < 7; ++col) A[row][col] -= f * A[p][col];
            }
        }
        double dx[6] = {0};
        for (int row = 5; row >= 0; --row) {
            double s = A[row][6];
            for (int col = row + 1; col < 6; ++col) s -= A[row][col] * dx[col];
            dx[row] = s / A[row][row];
        }
        for (int i = 0; i < 6; ++i) xi[i] += dx[i];
    }
    for (int i = 0; i < 6; ++i) xi_out[i] = xi[i];
    return max_iter;
}

}
"""

_LIB_ELBIT_V39 = None

def _get_elbit_v39_lib():
    global _LIB_ELBIT_V39
    if _LIB_ELBIT_V39 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v39.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v39.cpp")
        if not os.path.exists(so_path):
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(_CPP_ELBIT_V39_SRC)
            subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_sonar_ray_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        lib.nzf_sonar_ray_cpp.restype = ctypes.c_int
        lib.nzf_sdr_dpd_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int
        ]
        lib.nzf_sdr_dpd_cpp.restype = ctypes.c_int
        lib.nzf_helmet_se3_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_helmet_se3_cpp.restype = ctypes.c_int
        _LIB_ELBIT_V39 = lib
    return _LIB_ELBIT_V39

def solve_sonar_ray_cpp(r_target, z_source, z_target, max_iter=25):
    lib = _get_elbit_v39_lib()
    th = ctypes.c_double(0.0)
    nit = lib.nzf_sonar_ray_cpp(float(r_target), float(z_source), float(z_target), ctypes.byref(th), int(max_iter))
    return float(th.value), int(nit)

def solve_sdr_dpd_cpp(y_cplx, alpha_a=2.15, beta_a=1.15, alpha_p=1.2, beta_p=0.9, max_iter=25):
    lib = _get_elbit_v39_lib()
    xr, xi = ctypes.c_double(0.0), ctypes.c_double(0.0)
    nit = lib.nzf_sdr_dpd_cpp(float(y_cplx.real), float(y_cplx.imag), float(alpha_a), float(beta_a),
                              float(alpha_p), float(beta_p), ctypes.byref(xr), ctypes.byref(xi), int(max_iter))
    return complex(xr.value, xi.value), int(nit)

def solve_helmet_se3_cpp(p_helmet: np.ndarray, p_cockpit: np.ndarray, max_iter: int = 25):
    lib = _get_elbit_v39_lib()
    xi = np.zeros(6, dtype=np.float64)
    nit = lib.nzf_helmet_se3_cpp(
        np.ascontiguousarray(p_helmet, dtype=np.float64).ravel(),
        np.ascontiguousarray(p_cockpit, dtype=np.float64).ravel(),
        int(p_helmet.shape[0]), xi, int(max_iter)
    )
    return xi, int(nit)

# Extension v41.0 : Guerre Electronique DF/RWR, Anti-Drones C-UAS & Water-Filling ECCM (C++ -O3)
_CPP_ELBIT_V41_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Guerre Electronique RWR/DF : Goniometrie Interferometrique Multi-Bases avec Lever d'Ambiguite 2*pi (C++ -O3)
int nzf_ew_df_interferometer_cpp(const double* baselines_lam, const double* dphi_meas, int n_ant,
                                 double* theta_out, int max_iter) {
    // Recherche grossiere sur [-pi/2, pi/2] (65 hypotheses) pour lever l'ambiguite modulo 2*pi, puis Gauss-Newton C++
    const double two_pi = 6.28318530717958647692;
    auto wrap_pi = [&](double x) {
        x = std::fmod(x + 3.14159265358979323846, two_pi);
        if (x < 0.0) x += two_pi;
        return x - 3.14159265358979323846;
    };

    double best_th = 0.0;
    double best_cost = 1e18;
    for (int g = -32; g <= 32; ++g) {
        double cand = (g / 32.0) * 1.48; // [-85 deg, +85 deg]
        double s = std::sin(cand);
        double cost = 0.0;
        for (int k = 0; k < n_ant; ++k) {
            double r = wrap_pi(two_pi * baselines_lam[k] * s - dphi_meas[k]);
            cost += r * r;
        }
        if (cost < best_cost) { best_cost = cost; best_th = cand; }
    }

    double th = best_th;
    for (int it = 0; it < max_iter; ++it) {
        double s = std::sin(th), c = std::cos(th);
        double num = 0.0, den = 1e-12;
        for (int k = 0; k < n_ant; ++k) {
            double r = wrap_pi(two_pi * baselines_lam[k] * s - dphi_meas[k]);
            double j = two_pi * baselines_lam[k] * c;
            num += j * r;
            den += j * j;
        }
        double dth = -num / den;
        th += dth;
        if (std::fabs(dth) < 1e-11) {
            *theta_out = th;
            return it;
        }
    }
    *theta_out = th;
    return max_iter;
}

// 2. Defense Anti-Drones (C-UAS / ReDron) : Calcul d'Interception Cinetique 3D Non Lineaire (C++ -O3)
int nzf_cuas_intercept_cpp(const double* p_int, double v_int, const double* p_uav,
                           const double* v_uav, const double* a_uav, double* t_go_out, double* p_hit_out, int max_iter) {
    // Resout ||p_uav + v_uav*t + 0.5*a_uav*t^2 - p_int||^2 - (v_int * t)^2 = 0
    double dx0 = p_uav[0] - p_int[0], dy0 = p_uav[1] - p_int[1], dz0 = p_uav[2] - p_int[2];
    double t = std::sqrt(dx0*dx0 + dy0*dy0 + dz0*dz0) / (v_int + 1e-6);
    if (t < 0.05) t = 0.05;

    for (int it = 0; it < max_iter; ++it) {
        double rx = dx0 + v_uav[0]*t + 0.5*a_uav[0]*t*t;
        double ry = dy0 + v_uav[1]*t + 0.5*a_uav[1]*t*t;
        double rz = dz0 + v_uav[2]*t + 0.5*a_uav[2]*t*t;
        double vx = v_uav[0] + a_uav[0]*t;
        double vy = v_uav[1] + a_uav[1]*t;
        double vz = v_uav[2] + a_uav[2]*t;

        double f = (rx*rx + ry*ry + rz*rz) - (v_int*v_int*t*t);
        double df = 2.0*(rx*vx + ry*vy + rz*vz) - 2.0*(v_int*v_int*t);
        if (std::fabs(f) < 1e-8) {
            *t_go_out = t;
            p_hit_out[0] = p_int[0] + rx;
            p_hit_out[1] = p_int[1] + ry;
            p_hit_out[2] = p_int[2] + rz;
            return it;
        }
        if (std::fabs(df) < 1e-12) break;
        double dt = -f / df;
        if (t + dt < 0.01) dt = -0.5 * t;
        t += dt;
    }
    *t_go_out = t;
    p_hit_out[0] = p_uav[0] + v_uav[0]*t + 0.5*a_uav[0]*t*t;
    p_hit_out[1] = p_uav[1] + v_uav[1]*t + 0.5*a_uav[1]*t*t;
    p_hit_out[2] = p_uav[2] + v_uav[2]*t + 0.5*a_uav[2]*t*t;
    return max_iter;
}

// 3. Guerre Electronique Cognitive ECCM : Water-Filling Non Lineaire KKT sur 8 Sous-Bandes (C++ -O3)
int nzf_eccm_waterfill_cpp(const double* noise_jam, double p_total, int n_ch, double* p_alloc, int max_iter) {
    // Resout sum_i max(0, 1/lambda - noise_jam[i]) = p_total par Newton-KKT exact
    double mu = p_total / n_ch + noise_jam[0]; // mu = 1 / lambda
    for (int it = 0; it < max_iter; ++it) {
        double sum_p = 0.0;
        int active = 0;
        for (int i = 0; i < n_ch; ++i) {
            double pi = mu - noise_jam[i];
            if (pi > 0.0) { sum_p += pi; active++; }
        }
        double res = sum_p - p_total;
        if (std::fabs(res) < 1e-12) {
            for (int i = 0; i < n_ch; ++i) p_alloc[i] = (mu > noise_jam[i]) ? (mu - noise_jam[i]) : 0.0;
            return it;
        }
        if (active == 0) { mu += 0.5 * p_total; continue; }
        mu -= res / (double)active;
    }
    for (int i = 0; i < n_ch; ++i) p_alloc[i] = (mu > noise_jam[i]) ? (mu - noise_jam[i]) : 0.0;
    return max_iter;
}

}
"""

_LIB_ELBIT_V41 = None

def _get_elbit_v41_lib():
    global _LIB_ELBIT_V41
    if _LIB_ELBIT_V41 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v41.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v41.cpp")
        if not os.path.exists(so_path):
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(_CPP_ELBIT_V41_SRC)
            subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_ew_df_interferometer_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int
        ]
        lib.nzf_ew_df_interferometer_cpp.restype = ctypes.c_int
        lib.nzf_cuas_intercept_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.POINTER(ctypes.c_double),
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_cuas_intercept_cpp.restype = ctypes.c_int
        lib.nzf_eccm_waterfill_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_double,
            ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_eccm_waterfill_cpp.restype = ctypes.c_int
        _LIB_ELBIT_V41 = lib
    return _LIB_ELBIT_V41

def solve_ew_df_cpp(baselines_lam: np.ndarray, dphi_meas: np.ndarray, max_iter: int = 20):
    lib = _get_elbit_v41_lib()
    th = ctypes.c_double(0.0)
    nit = lib.nzf_ew_df_interferometer_cpp(
        np.ascontiguousarray(baselines_lam, dtype=np.float64),
        np.ascontiguousarray(dphi_meas, dtype=np.float64),
        int(len(baselines_lam)), ctypes.byref(th), int(max_iter)
    )
    return float(th.value), int(nit)

def solve_cuas_intercept_cpp(p_int, v_int, p_uav, v_uav, a_uav, max_iter: int = 25):
    lib = _get_elbit_v41_lib()
    t_go = ctypes.c_double(0.0)
    p_hit = np.zeros(3, dtype=np.float64)
    nit = lib.nzf_cuas_intercept_cpp(
        np.ascontiguousarray(p_int, dtype=np.float64), float(v_int),
        np.ascontiguousarray(p_uav, dtype=np.float64), np.ascontiguousarray(v_uav, dtype=np.float64),
        np.ascontiguousarray(a_uav, dtype=np.float64), ctypes.byref(t_go), p_hit, int(max_iter)
    )
    return float(t_go.value), p_hit, int(nit)

def solve_eccm_waterfill_cpp(noise_jam: np.ndarray, p_total: float, max_iter: int = 25):
    lib = _get_elbit_v41_lib()
    p_alloc = np.zeros(len(noise_jam), dtype=np.float64)
    nit = lib.nzf_eccm_waterfill_cpp(
        np.ascontiguousarray(noise_jam, dtype=np.float64), float(p_total),
        int(len(noise_jam)), p_alloc, int(max_iter)
    )
    return p_alloc, int(nit)

# Extension v42.0 : Ravitaillement en Vol AAR, Protection Active APS Iron Fist & Calibration IR SCD (C++ -O3)
_CPP_ELBIT_V42_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Ravitaillement en Vol Automatique AAR : Guidage relatif sous effet de sillage non lineaire (C++ -O3)
int nzf_aar_docking_cpp(double dx0, double dy0, double vx0, double vy0,
                        double bow_strength, double tf, double* u_ctrl, int max_iter) {
    // Trouve l'acceleration constante (ux, uy) compensant la repulsion aerodynamique bow_strength * exp(-r^2)
    double ux = 0.0, uy = 0.0;
    const double eps = 1e-6;
    const int n_steps = 40;
    const double dt = tf / n_steps;

    auto terminal_err = [&](double ax_c, double ay_c, double err[2]) {
        double x = dx0, y = dy0, vx = vx0, vy = vy0;
        for (int s = 0; s < n_steps; ++s) {
            double r2 = x * x + y * y;
            double f_bow = bow_strength * std::exp(-0.25 * r2);
            double ax = ax_c - f_bow * (x / (std::sqrt(r2) + 0.5));
            double ay = ay_c - 0.5 * f_bow * (y / (std::sqrt(r2) + 0.5));
            vx += ax * dt; vy += ay * dt;
            x += vx * dt; y += vy * dt;
        }
        err[0] = x;
        err[1] = y;
    };

    double e0[2];
    for (int it = 0; it < max_iter; ++it) {
        terminal_err(ux, uy, e0);
        if (std::hypot(e0[0], e0[1]) < 1e-8) {
            u_ctrl[0] = ux; u_ctrl[1] = uy;
            return it;
        }
        double ex[2], ey[2];
        terminal_err(ux + eps, uy, ex);
        terminal_err(ux, uy + eps, ey);
        double J00 = (ex[0] - e0[0]) / eps, J01 = (ey[0] - e0[0]) / eps;
        double J10 = (ex[1] - e0[1]) / eps, J11 = (ey[1] - e0[1]) / eps;
        double det = J00 * J11 - J01 * J10;
        if (std::fabs(det) < 1e-18) break;
        ux -= ( J11 * e0[0] - J01 * e0[1]) / det;
        uy -= (-J10 * e0[0] + J00 * e0[1]) / det;
    }
    u_ctrl[0] = ux; u_ctrl[1] = uy;
    return max_iter;
}

// 2. Protection Active Blindes APS (Iron Fist) : Declenchement contre-mesure hyper-rapide (C++ -O3)
int nzf_aps_ironfist_cpp(const double* p_threat, const double* v_threat, double drag_k,
                         double v_cm, double r_kill, double* t_fire_out, double* az_el_out, int max_iter) {
    // Resout ||p_threat(t)|| = r_kill + v_cm * t ou p_threat(t) = p0 + v0 * (1 - exp(-k*t))/k
    double r0 = std::sqrt(p_threat[0]*p_threat[0] + p_threat[1]*p_threat[1] + p_threat[2]*p_threat[2]);
    double v0 = std::sqrt(v_threat[0]*v_threat[0] + v_threat[1]*v_threat[1] + v_threat[2]*v_threat[2]) + 1e-6;
    double t = std::fmax((r0 - r_kill) / (v0 + v_cm), 0.005);
    const double eps = 1e-7;

    auto f_gap = [&](double tau) {
        double scale = (drag_k > 1e-8) ? ((1.0 - std::exp(-drag_k * tau)) / drag_k) : tau;
        double px = p_threat[0] + v_threat[0] * scale;
        double py = p_threat[1] + v_threat[1] * scale;
        double pz = p_threat[2] + v_threat[2] * scale;
        return std::sqrt(px*px + py*py + pz*pz) - (r_kill + v_cm * tau);
    };

    for (int it = 0; it < max_iter; ++it) {
        double f = f_gap(t);
        if (std::fabs(f) < 1e-8) break;
        double df = (f_gap(t + eps) - f) / eps;
        if (std::fabs(df) < 1e-12) break;
        double dt = -f / df;
        if (t + dt < 0.001) dt = -0.5 * t;
        t += dt;
    }
    double scale = (drag_k > 1e-8) ? ((1.0 - std::exp(-drag_k * t)) / drag_k) : t;
    double ix = p_threat[0] + v_threat[0] * scale;
    double iy = p_threat[1] + v_threat[1] * scale;
    double iz = p_threat[2] + v_threat[2] * scale;
    *t_fire_out = t;
    az_el_out[0] = std::atan2(iy, ix);
    az_el_out[1] = std::atan2(iz, std::hypot(ix, iy) + 1e-9);
    return 1;
}

// 3. Calibration Radiometrique Non Lineaire Detecteurs IR Refroidis (SCD NUC) C++ -O3
int nzf_ir_nuc_inverse_cpp(double y_adu, double g1, double g2, double g3, double offset,
                           double* flux_out, int max_iter) {
    // Inverse y_adu = offset + g1*Phi + g2*Phi^2 + g3*(1 - exp(-2.5*Phi))
    double phi = std::fmax((y_adu - offset) / (g1 + 1e-6), 0.0);
    for (int it = 0; it < max_iter; ++it) {
        double e_term = std::exp(-2.5 * phi);
        double f = offset + g1 * phi + g2 * phi * phi + g3 * (1.0 - e_term) - y_adu;
        if (std::fabs(f) < 1e-12) {
            *flux_out = phi;
            return it;
        }
        double df = g1 + 2.0 * g2 * phi + 2.5 * g3 * e_term;
        if (std::fabs(df) < 1e-12) break;
        phi -= f / df;
        if (phi < 0.0) phi = 0.0;
    }
    *flux_out = phi;
    return max_iter;
}

}
"""

_LIB_ELBIT_V42 = None

def _get_elbit_v42_lib():
    global _LIB_ELBIT_V42
    if _LIB_ELBIT_V42 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v42.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v42.cpp")
        if not os.path.exists(so_path):
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(_CPP_ELBIT_V42_SRC)
            subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_aar_docking_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_aar_docking_cpp.restype = ctypes.c_int
        lib.nzf_aps_ironfist_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_aps_ironfist_cpp.restype = ctypes.c_int
        lib.nzf_ir_nuc_inverse_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int
        ]
        lib.nzf_ir_nuc_inverse_cpp.restype = ctypes.c_int
        _LIB_ELBIT_V42 = lib
    return _LIB_ELBIT_V42

def solve_aar_docking_cpp(dx0, dy0, vx0, vy0, bow_strength=2.5, tf=6.0, max_iter=25):
    lib = _get_elbit_v42_lib()
    u = np.zeros(2, dtype=np.float64)
    nit = lib.nzf_aar_docking_cpp(float(dx0), float(dy0), float(vx0), float(vy0),
                                  float(bow_strength), float(tf), u, int(max_iter))
    return u, int(nit)

def solve_aps_ironfist_cpp(p_threat, v_threat, drag_k=0.15, v_cm=250.0, r_kill=8.0, max_iter=25):
    lib = _get_elbit_v42_lib()
    tf = ctypes.c_double(0.0)
    az_el = np.zeros(2, dtype=np.float64)
    _ = lib.nzf_aps_ironfist_cpp(
        np.ascontiguousarray(p_threat, dtype=np.float64),
        np.ascontiguousarray(v_threat, dtype=np.float64),
        float(drag_k), float(v_cm), float(r_kill), ctypes.byref(tf), az_el, int(max_iter)
    )
    return float(tf.value), az_el

def solve_ir_nuc_inverse_cpp(y_adu, g1=1200.0, g2=-45.0, g3=320.0, offset=150.0, max_iter=25):
    lib = _get_elbit_v42_lib()
    phi = ctypes.c_double(0.0)
    nit = lib.nzf_ir_nuc_inverse_cpp(float(y_adu), float(g1), float(g2), float(g3), float(offset), ctypes.byref(phi), int(max_iter))
    return float(phi.value), int(nit)

# Extension v43.0 : Espace/Satellites (Kepler/Stumpff), C4I Routage Wardrop-KKT & Trim Vol 6-DDL (C++ -O3)
_CPP_ELBIT_V43_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Espace & Satellites (Ofek LEO) : Resolution Universelle de Kepler / Manœuvre Orbitale (C++ -O3)
int nzf_space_kepler_cpp(double M_anom, double ecc, double* E_out, int max_iter) {
    // Resout E - ecc * sin(E) = M_anom jusqu'a ecc = 0.995 (quasi-parabolique) sans divergence
    double E = (ecc > 0.8) ? ((M_anom > 0.0) ? 3.141592653589793 : -3.141592653589793) : (M_anom + ecc * std::sin(M_anom));
    for (int it = 0; it < max_iter; ++it) {
        double s = std::sin(E), c = std::cos(E);
        double f = E - ecc * s - M_anom;
        if (std::fabs(f) < 1e-13) {
            *E_out = E;
            return it;
        }
        double fp = 1.0 - ecc * c;
        double fpp = ecc * s;
        // Methode de Halley cubique (ordre 3) pour robustesse aux excentricites extremes
        double dE = -f / (fp - 0.5 * f * fpp / fp);
        E += dE;
    }
    *E_out = E;
    return max_iter;
}

// 2. C4I & Cyber (TORCH-X) : Equilibre de Flux Tactique Wardrop-KKT sous Congestion/Brouillage (C++ -O3)
int nzf_c4i_wardrop_cpp(const double* t0, const double* cap, double demand_tot, int n_paths, double* flows_out, int max_iter) {
    // Latence non lineaire BPR : L_i(f_i) = t0[i] * (1 + 0.15 * (f_i / cap[i])^4)
    // Trouve le cout d'equilibre lambda tel que sum_i f_i(lambda) = demand_tot et f_i >= 0
    double lam = t0[0] + 0.1;
    for (int it = 0; it < max_iter; ++it) {
        double sum_f = 0.0, dsum_dlam = 0.0;
        for (int i = 0; i < n_paths; ++i) {
            if (lam > t0[i]) {
                double ratio = (lam - t0[i]) / (0.15 * t0[i]);
                double fi = cap[i] * std::pow(ratio, 0.25);
                double dfi = cap[i] * 0.25 * std::pow(ratio, -0.75) / (0.15 * t0[i]);
                sum_f += fi;
                dsum_dlam += dfi;
            }
        }
        double res = sum_f - demand_tot;
        if (std::fabs(res) < 1e-11) {
            for (int i = 0; i < n_paths; ++i)
                flows_out[i] = (lam > t0[i]) ? cap[i] * std::pow((lam - t0[i]) / (0.15 * t0[i]), 0.25) : 0.0;
            return it;
        }
        if (dsum_dlam < 1e-14) { lam += 0.5; continue; }
        double dlam = -res / dsum_dlam;
        if (lam + dlam < 0.01) dlam = -0.5 * lam;
        lam += dlam;
    }
    for (int i = 0; i < n_paths; ++i)
        flows_out[i] = (lam > t0[i]) ? cap[i] * std::pow((lam - t0[i]) / (0.15 * t0[i]), 0.25) : 0.0;
    return max_iter;
}

// 3. Simulateurs de Vol Mission (F-16 / F-35) : Trim Aerodynamique Non Lineaire Temps Reel (C++ -O3)
int nzf_flight_trim_cpp(double q_dyn, double S_ref, double weight, double gamma_path,
                        double* trim_out, int max_iter) {
    // Trouve [alpha (rad), delta_e (rad), Thrust (N)] t.q. Fx = 0, Fz = 0, My = 0
    double alpha = 0.06, de = -0.02, T = 0.35 * weight;
    const double eps = 1e-7;

    auto aero_res = [&](double a, double d, double thr, double r[3]) {
        // Polaire non lineaire avec decrochage doux sin/cos et couplage profondeur
        double CL = 4.6 * a + 0.45 * d + 0.8 * std::sin(2.0 * a);
        double CD = 0.022 + 0.065 * CL * CL + 0.015 * d * d;
        double Cm = 0.04 - 0.65 * a - 1.35 * d - 0.12 * a * a * a;
        double L = q_dyn * S_ref * CL;
        double D = q_dyn * S_ref * CD;
        r[0] = (thr * std::cos(a) - D - weight * std::sin(gamma_path)) / weight;
        r[1] = (thr * std::sin(a) + L - weight * std::cos(gamma_path)) / weight;
        r[2] = Cm;
    };

    double r0[3];
    for (int it = 0; it < max_iter; ++it) {
        aero_res(alpha, de, T, r0);
        double nrm = std::fmax(std::fabs(r0[0]), std::fmax(std::fabs(r0[1]), std::fabs(r0[2])));
        if (nrm < 1e-12) {
            trim_out[0] = alpha; trim_out[1] = de; trim_out[2] = T;
            return it;
        }
        double J[3][3], rp[3];
        double p[3] = {alpha, de, T};
        double steps[3] = {eps, eps, 10.0};
        for (int j = 0; j < 3; ++j) {
            double pp[3] = {p[0], p[1], p[2]};
            pp[j] += steps[j];
            aero_res(pp[0], pp[1], pp[2], rp);
            for (int i = 0; i < 3; ++i) J[i][j] = (rp[i] - r0[i]) / steps[j];
        }
        double A[3][4] = {
            {J[0][0], J[0][1], J[0][2], -r0[0]},
            {J[1][0], J[1][1], J[1][2], -r0[1]},
            {J[2][0], J[2][1], J[2][2], -r0[2]}
        };
        for (int k = 0; k < 3; ++k) {
            int piv = k;
            for (int i = k + 1; i < 3; ++i) if (std::fabs(A[i][k]) > std::fabs(A[piv][k])) piv = i;
            for (int j = k; j < 4; ++j) { double t = A[k][j]; A[k][j] = A[piv][j]; A[piv][j] = t; }
            for (int i = k + 1; i < 3; ++i) {
                double f = A[i][k] / A[k][k];
                for (int j = k; j < 4; ++j) A[i][j] -= f * A[k][j];
            }
        }
        double dx[3] = {0};
        for (int i = 2; i >= 0; --i) {
            double s = A[i][3];
            for (int j = i + 1; j < 3; ++j) s -= A[i][j] * dx[j];
            dx[i] = s / A[i][i];
        }
        alpha += dx[0]; de += dx[1]; T += dx[2];
    }
    trim_out[0] = alpha; trim_out[1] = de; trim_out[2] = T;
    return max_iter;
}

}
"""

_LIB_ELBIT_V43 = None

def _get_elbit_v43_lib():
    global _LIB_ELBIT_V43
    if _LIB_ELBIT_V43 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v43.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_elbit_v43.cpp")
        if not os.path.exists(so_path):
            with open(cpp_path, "w", encoding="utf-8") as f:
                f.write(_CPP_ELBIT_V43_SRC)
            subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_space_kepler_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
        lib.nzf_space_kepler_cpp.restype = ctypes.c_int
        lib.nzf_c4i_wardrop_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_double, ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_c4i_wardrop_cpp.restype = ctypes.c_int
        lib.nzf_flight_trim_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.c_int
        ]
        lib.nzf_flight_trim_cpp.restype = ctypes.c_int
        _LIB_ELBIT_V43 = lib
    return _LIB_ELBIT_V43

def solve_space_kepler_cpp(M_anom, ecc, max_iter=25):
    lib = _get_elbit_v43_lib()
    E = ctypes.c_double(0.0)
    nit = lib.nzf_space_kepler_cpp(float(M_anom), float(ecc), ctypes.byref(E), int(max_iter))
    return float(E.value), int(nit)

def solve_c4i_wardrop_cpp(t0: np.ndarray, cap: np.ndarray, demand_tot: float, max_iter: int = 30):
    lib = _get_elbit_v43_lib()
    flows = np.zeros(len(t0), dtype=np.float64)
    nit = lib.nzf_c4i_wardrop_cpp(
        np.ascontiguousarray(t0, dtype=np.float64), np.ascontiguousarray(cap, dtype=np.float64),
        float(demand_tot), int(len(t0)), flows, int(max_iter)
    )
    return flows, int(nit)

def solve_flight_trim_cpp(q_dyn=14000.0, S_ref=28.0, weight=120000.0, gamma_path=0.05, max_iter=25):
    lib = _get_elbit_v43_lib()
    out = np.zeros(3, dtype=np.float64)
    nit = lib.nzf_flight_trim_cpp(float(q_dyn), float(S_ref), float(weight), float(gamma_path), out, int(max_iter))
    return out, int(nit)
