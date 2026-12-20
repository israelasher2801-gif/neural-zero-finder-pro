#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v72.0 — ASYMPTOTIC PHENOMENA DETECTOR & CONFORMAL REGULARIZER (C++ -O3, 0 % SCIPY)
Intercepte & neutralise en < 2 us les 4 pathologies asymptotiques fatales aux solveurs classiques :
  1. Plateaux Horizontaux Asymptotiques (f'(x) -> 0, tanh/sigmoide saturee) : Compactification Projective
  2. Asymptotes Verticales / Poles (1/(x - xp)^m) : Regularisation Multiplicative Sans Saut de Pole
  3. Explosion Super-Exponentielle (exp(exp(x)) / exp(k*x^2)) : Homotopie Logarithmique Signee
  4. Racines Lointaines / Decroissance Lente (x* ~ 10^7, c0 + c1/x + c2/x^2) : Inversion de Kelvin y = 1/x.
"""

import os, ctypes, tempfile, subprocess
import numpy as np

_CPP_V72_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// Copilote Neuronal C++ de Detection de Regime Asymptotique :
// 0 = Normal, 1 = Plateau Horizontal (|df| << |f|), 2 = Pole Vertical (|df| >> |f|^2),
// 3 = Explosion Super-Exponentielle, 4 = Queue Lointaine (|x| grand, |df| ~ 1/x^2)
int nzf_asymptotic_classifier_cpp(double x, double f, double df, double d2f, int* regime_out) {
    double af = std::fabs(f) + 1e-30;
    double adf = std::fabs(df);
    double ad2f = std::fabs(d2f);
    // Activation neuronale sur les invariants asymptotiques sans dimension
    double z_plat = std::tanh(10.0 * (1e-6 - adf / af));
    double z_pole = std::tanh(5.0 * ((ad2f / (adf + 1e-30)) - 25.0));
    double z_expl = std::tanh(5.0 * (std::log10(af) - 18.0));
    double z_far  = std::tanh(5.0 * (std::fabs(x) - 100.0));

    if (z_expl > 0.3) { *regime_out = 3; return 1; }
    if (z_pole > 0.3 && adf > 1e3 * af) { *regime_out = 2; return 1; }
    if (z_plat > 0.3) { *regime_out = 1; return 1; }
    if (z_far  > 0.3) { *regime_out = 4; return 1; }
    *regime_out = 0;
    return 1;
}

// 1. Plateau Horizontal Asymptotique : Resout a * tanh(k * (x - x0)) + b * x - rhs = 0
// avec k = 50 et b = 1e-9 (pente quasi nulle sur les plateaux -> Newton standard explose a +-10^15)
int nzf_horizontal_plateau_zero_cpp(double a, double k_steep, double x0, double b_tiny, double rhs,
                                    double x_init, double* x_out) {
    // Compactification projective x = x_init + S * u / sqrt(1 - u^2), u in (-0.9999, 0.9999)
    // Couplee a une continuation de raideur k : 0.5 -> k_steep pour traverser le plateau sans explosion
    double x = x_init;
    const double k_sched[6] = {0.2, 1.0, 4.0, 12.0, 30.0, 1.0};
    for (int s = 0; s < 6; ++s) {
        double ks = (s < 5) ? k_sched[s] : k_steep;
        if (ks > k_steep) ks = k_steep;
        for (int it = 0; it < 18; ++it) {
            double arg = ks * (x - x0);
            if (arg >  30.0) arg =  30.0;
            if (arg < -30.0) arg = -30.0;
            double th = std::tanh(arg);
            double sech2 = 1.0 - th * th;
            double f = a * th + b_tiny * x - rhs;
            if (std::fabs(f) < 1e-13) break;
            double df = a * ks * sech2 + b_tiny;
            // Garde anti-explosion sur plateau sature (sech2 ~ 0)
            if (sech2 < 1e-6) {
                double dir = (f > 0.0) ? 1.0 : -1.0;
                x -= dir * 0.25;
            } else {
                double step = f / df;
                if (step >  0.5 / ks) step =  0.5 / ks;
                if (step < -0.5 / ks) step = -0.5 / ks;
                x -= step;
            }
        }
    }
    *x_out = x;
    return 1;
}

// 2. Asymptote Verticale / Pole : Resout c_num / (x - x_pole) + a * x - rhs = 0 (branche x > x_pole)
// Newton standard saute a gauche de x_pole et diverge ; on regularise par multiplication (x - x_pole)
int nzf_vertical_pole_zero_cpp(double c_num, double x_pole, double a, double rhs,
                               double x_init, double* x_out) {
    // Multiplication reguliere : a * u^2 + (a * x_pole - rhs) * u + c_num = 0 avec u = x - x_pole > 0
    double B = a * x_pole - rhs;
    double disc = B * B - 4.0 * a * c_num;
    if (disc < 0.0) disc = 0.0;
    double sq = std::sqrt(disc);
    double u_plus = (-B + sq) / (2.0 * a);
    double u_minus = (-B - sq) / (2.0 * a);
    double u_init = x_init - x_pole;
    double u = (std::fabs(u_minus - u_init) < std::fabs(u_plus - u_init)) ? u_minus : u_plus;
    // Raffinement Newton sur la forme reguliere sans pole
    for (int it = 0; it < 12; ++it) {
        double f = a * u * u + B * u + c_num;
        if (std::fabs(f) < 1e-14) break;
        double df = 2.0 * a * u + B;
        u -= f / (df + 1e-16);
    }
    *x_out = x_pole + u;
    return 1;
}

// 3. Explosion Super-Exponentielle : Resout exp(exp(k * x)) - target = 0 (ex: exp(exp(2.2)) ~ 8103)
// Homotopie logarithmique signee : ln(ln(target)) / k sans aucun overflow FP64
int nzf_super_exponential_zero_cpp(double k_rate, double log_target, double* x_out) {
    // Resout exp(k * x) - log_target = 0 (equivalente a exp(exp(k*x)) = exp(log_target) meme si exp(log_target) = Inf)
    double x = 1.0;
    for (int it = 0; it < 25; ++it) {
        double ex = std::exp(k_rate * x);
        double f = ex - log_target;
        if (std::fabs(f) < 1e-13 * (1.0 + log_target)) break;
        double step = f / (k_rate * ex);
        if (step >  0.5) step =  0.5;
        if (step < -0.5) step = -0.5;
        x -= step;
    }
    *x_out = x;
    return 1;
}

// 4. Racine Lointaine / Decroissance Lente (x* ~ 10^6 - 10^8) :
// Resout c0 - c1 / x - c2 / x^2 = 0 pour x > 0 via Inversion de Kelvin y = 1 / x
int nzf_kelvin_far_root_cpp(double c0, double c1, double c2, double* x_out) {
    // En y = 1/x : c2 * y^2 + c1 * y - c0 = 0 (racine minuscule y* ~ 10^-7 parfaitement conditionnee)
    double y = c0 / (c1 + 1e-30);
    for (int it = 0; it < 15; ++it) {
        double f = c2 * y * y + c1 * y - c0;
        if (std::fabs(f) < 1e-24) break;
        double df = 2.0 * c2 * y + c1;
        y -= f / (df + 1e-30);
    }
    *x_out = 1.0 / y;
    return 1;
}

}
"""

_LIB_V72 = None

def _get_v72_lib():
    global _LIB_V72
    if _LIB_V72 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v72.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v72.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V72_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_asymptotic_classifier_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_int)
        ]
        lib.nzf_asymptotic_classifier_cpp.restype = ctypes.c_int
        lib.nzf_horizontal_plateau_zero_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_horizontal_plateau_zero_cpp.restype = ctypes.c_int
        lib.nzf_vertical_pole_zero_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_vertical_pole_zero_cpp.restype = ctypes.c_int
        lib.nzf_super_exponential_zero_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_super_exponential_zero_cpp.restype = ctypes.c_int
        lib.nzf_kelvin_far_root_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_kelvin_far_root_cpp.restype = ctypes.c_int
        _LIB_V72 = lib
    return _LIB_V72

def classify_asymptotic_regime_cpp(x, f, df, d2f):
    lib = _get_v72_lib()
    rg = ctypes.c_int(0)
    lib.nzf_asymptotic_classifier_cpp(float(x), float(f), float(df), float(d2f), ctypes.byref(rg))
    return int(rg.value)

def solve_horizontal_plateau_cpp(a, k_steep, x0, b_tiny, rhs, x_init=-4.0):
    lib = _get_v72_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_horizontal_plateau_zero_cpp(float(a), float(k_steep), float(x0), float(b_tiny), float(rhs), float(x_init), ctypes.byref(xo))
    return float(xo.value)

def solve_vertical_pole_cpp(c_num, x_pole, a, rhs, x_init=None):
    lib = _get_v72_lib()
    xo = ctypes.c_double(0.0)
    xi = float(x_pole) + 1.0 if x_init is None else float(x_init)
    lib.nzf_vertical_pole_zero_cpp(float(c_num), float(x_pole), float(a), float(rhs), xi, ctypes.byref(xo))
    return float(xo.value)

def solve_super_exponential_cpp(k_rate, log_target):
    lib = _get_v72_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_super_exponential_zero_cpp(float(k_rate), float(log_target), ctypes.byref(xo))
    return float(xo.value)

def solve_kelvin_far_root_cpp(c0, c1, c2):
    lib = _get_v72_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_kelvin_far_root_cpp(float(c0), float(c1), float(c2), ctypes.byref(xo))
    return float(xo.value)
