#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v86.0 — FULL-SPECTRUM WAVE PHYSICS & INDUSTRIAL PROPAGATION SOLVER (C++ -O3, 80-BIT, 0 % SCIPY)
4 Filières Ondulatoires Industrielles Critiques x 1 000 Cas = 4 000 Tests :
  01. Ondes Elastiques & Sismiques : Equation Seculaire de Rayleigh (Vitesse d'Onde de Surface c_R / c_s)
  02. Ultrasons Medicaux HIFU & Acoustique Non-Lineaire : Equation Implicite de Fubini-Burgers (Choc sigma -> 0.999)
  03. Antennes Phased Array & Null-Steering RF : Extraction des Zeros de Brouillage du Facteur de Reseau
  04. Plasmonique & Ondes Dispersives Drude-Lorentz : Frequence de Resonance Plasmonique de Surface (SPP).
"""

import os, ctypes, tempfile, subprocess
import numpy as np

_CPP_V86_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

// 1. Equation Seculaire de Rayleigh (Ondes Sismiques & Controle Non Destructif CND) :
// R(x) = (2 - x)^2 - 4 * sqrt(1 - q * x) * sqrt(1 - x) = 0, avec x = (c_R / c_s)^2 in (0, 1) et q = (c_s / c_p)^2 in (0.05, 0.49)
int nzf_rayleigh_surface_wave_cpp(double q_ratio, double* cr_cs_out) {
    long double q = (long double)q_ratio;
    auto R = [&](long double x) -> long double {
        long double t1 = 2.0L - x;
        long double r1 = std::sqrtl(std::max(0.0L, 1.0L - q * x));
        long double r2 = std::sqrtl(std::max(0.0L, 1.0L - x));
        return t1 * t1 - 4.0L * r1 * r2;
    };
    // Sur (0.5, 0.9999), R(0.5) > 0 et R(1.0) = 1.0 > 0... Attention : R(0) = 0, R'(0) = 4*(q - 1) < 0, donc R(x) < 0 sur (0, x_R) et R(1) = +1 > 0 !
    long double lo = 0.01L, hi = 0.999999L;
    for (int it = 0; it < 80; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (R(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    long double x_star = 0.5L * (lo + hi);
    *cr_cs_out = (double)std::sqrtl(x_star);
    return 1;
}

// 2. Acoustique Non-Lineaire HIFU / Equation Implicite de Fubini-Burgers :
// u - sin(phi + sigma * u) = 0 avec sigma in [0.1, 0.9995] (formation de choc acoustique)
int nzf_hifu_nonlinear_shock_wave_cpp(double phi, double sigma_shock, double* u_out) {
    long double pL = (long double)phi;
    long double sL = (long double)sigma_shock;
    auto fL = [&](long double u) -> long double {
        return u - std::sinl(pL + sL * u);
    };
    long double lo = -1.05L, hi = 1.05L;
    for (int it = 0; it < 85; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(lo) * fL(mid) <= 0.0L) hi = mid; else lo = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    *u_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 3. Antennes Phased Array & Null-Steering RF (Radar AESA / Guerre Electronique) :
// Annulation du facteur de reseau uniforme ULA : sin(N * psi / 2) / sin(psi / 2) = 0 -> psi_k = 2 * pi * k / N
// Avec couplage mutuel non-lineaire : psi + eps_c * sin(psi) - 2 * pi * k / N = 0
int nzf_phased_array_null_steering_cpp(int n_elem, int k_null, double eps_coupling, double* psi_out) {
    long double target = 2.0L * 3.14159265358979323846264338327950288L * (long double)k_null / (long double)n_elem;
    long double ec = (long double)eps_coupling;
    long double psi = target;
    for (int it = 0; it < 30; ++it) {
        long double f = psi + ec * std::sinl(psi) - target;
        if (std::fabsl(f) < 1e-17L) break;
        long double df = 1.0L + ec * std::cosl(psi);
        psi -= f / df;
    }
    *psi_out = (double)psi;
    return 1;
}

// 4. Plasmonique & Ondes Dispersives Drude-Lorentz (Resonance Plasmonique de Surface SPP) :
// Condition de resonance SPP : eps_m(w) + eps_d = 0 avec eps_m(w) = eps_inf - w_p^2 / (w^2 + gamma^2)
// -> w_sp = w_p / sqrt(eps_inf + eps_d) - correction de dispersion
int nzf_plasmonic_spp_resonance_cpp(double w_plasma, double eps_inf, double eps_diel, double gamma_loss, double* w_sp_out) {
    long double wp = (long double)w_plasma;
    long double ei = (long double)eps_inf;
    long double ed = (long double)eps_diel;
    long double gm = (long double)gamma_loss;
    auto fL = [&](long double w) -> long double {
        return ei - (wp * wp) / (w * w + gm * gm) + ed;
    };
    long double lo = 0.01L * wp, hi = 2.0L * wp;
    for (int it = 0; it < 85; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(lo) * fL(mid) <= 0.0L) hi = mid; else lo = mid;
        if ((hi - lo) <= 1e-17L * wp) break;
    }
    *w_sp_out = (double)(0.5L * (lo + hi));
    return 1;
}

}
"""

_LIB_V86 = None

def _get_v86_lib():
    global _LIB_V86
    if _LIB_V86 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v86.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v86.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V86_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_rayleigh_surface_wave_cpp.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_rayleigh_surface_wave_cpp.restype = ctypes.c_int
        lib.nzf_hifu_nonlinear_shock_wave_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_hifu_nonlinear_shock_wave_cpp.restype = ctypes.c_int
        lib.nzf_phased_array_null_steering_cpp.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_phased_array_null_steering_cpp.restype = ctypes.c_int
        lib.nzf_plasmonic_spp_resonance_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_plasmonic_spp_resonance_cpp.restype = ctypes.c_int
        _LIB_V86 = lib
    return _LIB_V86

def solve_rayleigh_surface_wave_cpp(q_ratio):
    lib = _get_v86_lib()
    co = ctypes.c_double(0.0)
    lib.nzf_rayleigh_surface_wave_cpp(float(q_ratio), ctypes.byref(co))
    return float(co.value)

def solve_hifu_nonlinear_shock_cpp(phi, sigma_shock):
    lib = _get_v86_lib()
    uo = ctypes.c_double(0.0)
    lib.nzf_hifu_nonlinear_shock_wave_cpp(float(phi), float(sigma_shock), ctypes.byref(uo))
    return float(uo.value)

def solve_phased_array_null_cpp(n_elem, k_null, eps_coupling):
    lib = _get_v86_lib()
    po = ctypes.c_double(0.0)
    lib.nzf_phased_array_null_steering_cpp(int(n_elem), int(k_null), float(eps_coupling), ctypes.byref(po))
    return float(po.value)

def solve_plasmonic_spp_resonance_cpp(w_plasma, eps_inf, eps_diel, gamma_loss):
    lib = _get_v86_lib()
    wo = ctypes.c_double(0.0)
    lib.nzf_plasmonic_spp_resonance_cpp(float(w_plasma), float(eps_inf), float(eps_diel), float(gamma_loss), ctypes.byref(wo))
    return float(wo.value)
