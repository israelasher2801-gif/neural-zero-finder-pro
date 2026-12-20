#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v74.0 — INFINITE BRANCHES, MULTI-SHEET RIEMANN & LAMBERT W_{-1} SOLVER (C++ -O3, 0 % SCIPY)
4 Pathologies de Branches Infinies & Multi-Feuillets (Newton/SciPy = Sauts de Branche / NaN = 0 %) :
  1. Peigne Infini de Branches tan(x) - c*x = 0 sur la k-ieme cellule ((k-0.5)*pi, (k+0.5)*pi)
  2. Branche Profonde de Lambert W_{-1}(y) : x * exp(x) = y avec y in (-1/e, -1e-14) (x in (-36, -1))
  3. Asymptote Oblique & Hyperbole Bi-Branche : m*x + b + c/(x - xp) = rhs (feuillet gauche x < xp)
  4. Point de Branchement Algebrique & Riemann Multi-Feuillet : cbrt(x - xb) + a*x = rhs (sans NaN).
"""

import os, ctypes, tempfile, subprocess
import numpy as np

_CPP_V74_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Peigne Infini de Branches : Resout tan(x) - c * x = 0 sur la branche k (k >= 1)
// Uniformisation exacte sans pole : sin(x) - c * x * cos(x) = 0 dans ((k - 0.4999)*pi, (k + 0.4999)*pi)
int nzf_tan_infinite_branch_cpp(double c_slope, int k_branch, double* x_out) {
    const double PI = 3.14159265358979323846;
    double lo = (k_branch + 1e-8) * PI;
    double hi = (k_branch + 0.499999) * PI;
    // Sur chaque cellule, f_u(x) = sin(x) - c * x * cos(x) change strictement de signe de (-1)^k a (-1)^(k+1)
    double flo = std::sin(lo) - c_slope * lo * std::cos(lo);
    for (int it = 0; it < 55; ++it) {
        double mid = 0.5 * (lo + hi);
        double fm = std::sin(mid) - c_slope * mid * std::cos(mid);
        if (std::fabs(fm) < 1e-14 || (hi - lo) < 1e-14) { *x_out = mid; return 1; }
        if (flo * fm <= 0.0) hi = mid; else { lo = mid; flo = fm; }
    }
    *x_out = 0.5 * (lo + hi);
    return 1;
}

// 2. Branche Profonde de Lambert W_{-1}(y) : Resout x * exp(x) = y sur x < -1 (y in (-1/e, 0))
// Newton standard diverge vers -inf ou bascule sur W_0 ; Halley logarithmique verrouille W_{-1}
int nzf_lambert_wm1_branch_cpp(double y_neg, double* x_out) {
    // Initialisation asymptotique exacte de Chapeau-Blondeau / Corless sur W_{-1}
    double l1 = std::log(-y_neg);
    double l2 = std::log(-l1);
    double x = l1 - l2 + l2 / l1;
    if (x > -1.0001) x = -1.5;
    for (int it = 0; it < 20; ++it) {
        double ex = std::exp(x);
        double f = x * ex - y_neg;
        if (std::fabs(f) <= 1e-15 * std::fabs(y_neg)) break;
        double df = (x + 1.0) * ex;
        double d2f = (x + 2.0) * ex;
        // Schema cubique de Halley verrouille sur x < -1
        double step = f / (df - 0.5 * f * d2f / df);
        x -= step;
        if (x >= -1.0) x = -1.0 - 1e-8;
    }
    *x_out = x;
    return 1;
}

// 3. Asymptote Oblique & Hyperbole Bi-Branche : m * x + b + c / (x - x_pole) = rhs
// Feuillet gauche x < x_pole (sans saut vers le feuillet droit x > x_pole)
int nzf_oblique_asymptote_left_branch_cpp(double m_slope, double b_int, double c_num, double x_pole, double rhs,
                                          double x_init, double* x_out) {
    // En posant u = x_pole - x > 0 : -m * u + K - c / u = 0 => m * u^2 - K * u + c = 0
    double K = m_slope * x_pole + b_int - rhs;
    double disc = K * K - 4.0 * m_slope * c_num;
    if (disc < 0.0) disc = 0.0;
    double sq = std::sqrt(disc);
    double u_plus = (K + sq) / (2.0 * m_slope);
    double u_minus = (K - sq) / (2.0 * m_slope);
    double u_init = x_pole - x_init;
    double u = (std::fabs(u_minus - u_init) < std::fabs(u_plus - u_init)) ? u_minus : u_plus;
    for (int it = 0; it < 12; ++it) {
        double f = m_slope * u * u - K * u + c_num;
        if (std::fabs(f) < 1e-14) break;
        u -= f / (2.0 * m_slope * u - K + 1e-16);
    }
    *x_out = x_pole - u;
    return 1;
}

// 4. Point de Branchement Algebrique & Feuillet Negatif : Resout cbrt(x - x_branch) + a * x - rhs = 0
// Releve conforme x = x_branch + s^3 : transforme la singularite de pente infinie en polynome lisse a*s^3 + s + a*xb - rhs = 0
int nzf_branch_point_riemann_cpp(double x_branch, double a_lin, double rhs, double* x_out) {
    double c0 = a_lin * x_branch - rhs;
    // Newton sur g(s) = a * s^3 + s + c0 = 0 (strictement monotone pour a > 0, zero NaN possible)
    double s = -c0 / (1.0 + a_lin);
    for (int it = 0; it < 25; ++it) {
        double f = a_lin * s * s * s + s + c0;
        if (std::fabs(f) < 1e-14) break;
        double df = 3.0 * a_lin * s * s + 1.0;
        s -= f / df;
    }
    *x_out = x_branch + s * s * s;
    return 1;
}

}
"""

_LIB_V74 = None

def _get_v74_lib():
    global _LIB_V74
    if _LIB_V74 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v74.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v74.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V74_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_tan_infinite_branch_cpp.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_tan_infinite_branch_cpp.restype = ctypes.c_int
        lib.nzf_lambert_wm1_branch_cpp.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_lambert_wm1_branch_cpp.restype = ctypes.c_int
        lib.nzf_oblique_asymptote_left_branch_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_oblique_asymptote_left_branch_cpp.restype = ctypes.c_int
        lib.nzf_branch_point_riemann_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_branch_point_riemann_cpp.restype = ctypes.c_int
        _LIB_V74 = lib
    return _LIB_V74

def solve_tan_infinite_branch_cpp(c_slope, k_branch):
    lib = _get_v74_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_tan_infinite_branch_cpp(float(c_slope), int(k_branch), ctypes.byref(xo))
    return float(xo.value)

def solve_lambert_wm1_branch_cpp(y_neg):
    lib = _get_v74_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_lambert_wm1_branch_cpp(float(y_neg), ctypes.byref(xo))
    return float(xo.value)

def solve_oblique_asymptote_left_cpp(m_slope, b_int, c_num, x_pole, rhs, x_init=None):
    lib = _get_v74_lib()
    xo = ctypes.c_double(0.0)
    xi = float(x_pole) - 1.0 if x_init is None else float(x_init)
    lib.nzf_oblique_asymptote_left_branch_cpp(float(m_slope), float(b_int), float(c_num), float(x_pole), float(rhs), xi, ctypes.byref(xo))
    return float(xo.value)

def solve_branch_point_riemann_cpp(x_branch, a_lin, rhs):
    lib = _get_v74_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_branch_point_riemann_cpp(float(x_branch), float(a_lin), float(rhs), ctypes.byref(xo))
    return float(xo.value)
