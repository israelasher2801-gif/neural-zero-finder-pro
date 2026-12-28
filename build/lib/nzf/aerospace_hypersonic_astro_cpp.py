#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v94.0 — AEROSPACE, HYPERSONIC PROPULSION & ASTRODYNAMICS SOLVER (C++ -O3, 80-BIT, 0 % SCIPY)
"""

import os, ctypes, tempfile, subprocess

_CPP_V94_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

int nzf_aero_hyperbolic_kepler_cpp(double ecc, double M_anom, double* H_out) {
    long double eL = (long double)ecc;
    long double ML = (long double)M_anom;
    auto fL = [&](long double H) -> long double {
        return eL * std::sinhl(H) - H - ML;
    };
    long double lo = 0.0L, hi = std::asinhl(ML / eL) + 2.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *H_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_aero_laval_nozzle_supersonic_cpp(double gamma_gas, double area_ratio, double* M_out) {
    long double g = (long double)gamma_gas;
    long double ar = (long double)area_ratio;
    long double gp1 = g + 1.0L;
    long double gm1 = g - 1.0L;
    long double expo = gp1 / (2.0L * gm1);
    auto fL = [&](long double M) -> long double {
        long double base = (2.0L / gp1) * (1.0L + 0.5L * gm1 * M * M);
        return std::pow(base, expo) / M - ar;
    };
    long double lo = 1.0L + 1e-9L, hi = 25.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *M_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_aero_oblique_shock_beta_cpp(double M1, double gamma_gas, double theta_rad, double* beta_out) {
    long double M = (long double)M1;
    long double g = (long double)gamma_gas;
    long double tan_th = std::tanl((long double)theta_rad);
    long double mu_mach = std::asinl(1.0L / M);
    auto fL = [&](long double beta) -> long double {
        long double sb = std::sinl(beta);
        long double cb = std::cosl(beta);
        long double num = 2.0L * (cb / sb) * (M * M * sb * sb - 1.0L);
        long double den = M * M * (g + std::cosl(2.0L * beta)) + 2.0L;
        return num / den - tan_th;
    };
    long double lo = mu_mach + 1e-9L, hi = 1.15L;
    for (int it = 0; it < 85; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    *beta_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_aero_reentry_wall_temp_cpp(double eps_rad, double h_conv, double T_aw, double q_aero, double* Tw_out) {
    long double sig_eps = 5.670374419e-8L * (long double)eps_rad;
    long double hc = (long double)h_conv;
    long double Taw = (long double)T_aw;
    long double qa = (long double)q_aero;
    auto fL = [&](long double T) -> long double {
        long double T2 = T * T;
        return sig_eps * T2 * T2 + hc * (T - Taw) - qa;
    };
    long double lo = 100.0L, hi = 6000.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-16L * hi) break;
    }
    *Tw_out = (double)(0.5L * (lo + hi));
    return 1;
}

}
"""

_LIB_V94 = None

def _get_v94_lib():
    global _LIB_V94
    if _LIB_V94 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v94.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v94.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V94_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_aero_hyperbolic_kepler_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_aero_hyperbolic_kepler_cpp.restype = ctypes.c_int
        lib.nzf_aero_laval_nozzle_supersonic_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_aero_laval_nozzle_supersonic_cpp.restype = ctypes.c_int
        lib.nzf_aero_oblique_shock_beta_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_aero_oblique_shock_beta_cpp.restype = ctypes.c_int
        lib.nzf_aero_reentry_wall_temp_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_aero_reentry_wall_temp_cpp.restype = ctypes.c_int
        _LIB_V94 = lib
    return _LIB_V94

def solve_aero_hyperbolic_kepler_cpp(ecc, M_anom):
    lib = _get_v94_lib()
    ho = ctypes.c_double(0.0)
    lib.nzf_aero_hyperbolic_kepler_cpp(float(ecc), float(M_anom), ctypes.byref(ho))
    return float(ho.value)

def solve_aero_laval_nozzle_cpp(gamma_gas, area_ratio):
    lib = _get_v94_lib()
    mo = ctypes.c_double(0.0)
    lib.nzf_aero_laval_nozzle_supersonic_cpp(float(gamma_gas), float(area_ratio), ctypes.byref(mo))
    return float(mo.value)

def solve_aero_oblique_shock_cpp(M1, gamma_gas, theta_rad):
    lib = _get_v94_lib()
    bo = ctypes.c_double(0.0)
    lib.nzf_aero_oblique_shock_beta_cpp(float(M1), float(gamma_gas), float(theta_rad), ctypes.byref(bo))
    return float(bo.value)

def solve_aero_reentry_wall_cpp(eps_rad, h_conv, T_aw, q_aero):
    lib = _get_v94_lib()
    to = ctypes.c_double(0.0)
    lib.nzf_aero_reentry_wall_temp_cpp(float(eps_rad), float(h_conv), float(T_aw), float(q_aero), ctypes.byref(to))
    return float(to.value)
