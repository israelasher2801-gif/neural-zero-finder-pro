#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v99.0 — PLASMA PHYSICS, MAGNETIC FUSION (TOKAMAK) & RELATIVISTIC ASTROPHYSICS SOLVER (C++ -O3, 80-BIT, 0 % SCIPY)
"""

import os, ctypes, tempfile, subprocess

_CPP_V99_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

// 1. Equation d'Ionisation de Saha (Equilibre Plasma Multi-Etats sur 12 Ordres de Temperature) :
// alpha^2 / (1 - alpha) = K_saha(T, n_e) = C_s * T^1.5 * exp(-E_ion / T) -> fraction ionisee alpha in (0, 1)
int nzf_plasma_saha_ionization_cpp(double C_s, double E_ion, double T_eV, double* alpha_out) {
    long double Cs = (long double)C_s;
    long double Ei = (long double)E_ion;
    long double TL = (long double)T_eV;
    long double arg = -Ei / TL;
    if (arg < -120.0L) { *alpha_out = 0.0; return 1; }
    long double K = Cs * std::pow(TL, 1.5L) * std::expl(arg);
    // Resolution exacte sans annulation catastrophique (pour K petit ou K grand) :
    // alpha = 2*K / (K + sqrt(K^2 + 4*K))
    long double al = (2.0L * K) / (K + std::sqrtl(K * K + 4.0L * K));
    *alpha_out = (double)al;
    return 1;
}

// 2. Equilibre de Puissance Fusion Tokamak (Lawson Ignition : Chauffage Alpha vs Bremsstrahlung + Conduction) :
// c_alpha * n^2 * T^2 * exp(-B_gamow / T^(1/3)) - c_brem * n^2 * sqrt(T) - c_cond * n * T = 0 -> T_ign (keV)
int nzf_plasma_tokamak_ignition_cpp(double c_alpha, double B_gamow, double c_brem, double c_cond, double n_dens, double* T_out) {
    long double ca = (long double)c_alpha;
    long double Bg = (long double)B_gamow;
    long double cb = (long double)c_brem;
    long double cc = (long double)c_cond;
    long double nL = (long double)n_dens;
    auto powL = [&](long double T) -> long double {
        long double T13 = std::cbrtl(T);
        return ca * nL * nL * T * T * std::expl(-Bg / T13) - cb * nL * nL * std::sqrtl(T) - cc * nL * T;
    };
    // Recherche de la branche basse d'ignition (entre 2 keV et 45 keV)
    long double lo = 1.5L, hi = 45.0L;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (powL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * hi) break;
    }
    *T_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 3. Gaine de Plasma de Langmuir / Bohm (Potentiel Flottant V_f avec Emission Secondaire) :
// exp(e * Vf / Te) - sqrt(m_i / (2*pi*m_e)) * (1 - gamma_see) * (1 - c_sheath * Vf) = 0 -> Vf
int nzf_plasma_langmuir_sheath_cpp(double mass_ratio, double gamma_see, double c_sheath, double* Vf_out) {
    long double mr = (long double)mass_ratio;
    long double gs = (long double)gamma_see;
    long double cs = (long double)c_sheath;
    const long double two_pi = 6.283185307179586476925286766559005768L;
    long double coeff = std::sqrtl(mr / two_pi) * (1.0L - gs);
    auto fL = [&](long double V) -> long double {
        return std::expl(-V) - (1.0L / coeff) * (1.0L + cs * V);
    };
    long double lo = 0.0L, hi = 25.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    *Vf_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 4. Astrophysique Relativiste : Loi de Wien / Inversion Corps Noir de Planck (x = h*nu / (k*T)) :
// x^3 / (exp(x) - 1) = I_norm (sur branche haute frequence x > 2.8214) -> x
int nzf_astro_planck_blackbody_wien_cpp(double I_norm, double* x_out) {
    long double IL = (long double)I_norm;
    auto fL = [&](long double x) -> long double {
        return (x * x * x) / std::expm1l(x) - IL;
    };
    long double lo = 2.821439372122078893403191330294485195L;
    long double hi = 60.0L;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * hi) break;
    }
    *x_out = (double)(0.5L * (lo + hi));
    return 1;
}

}
"""

_LIB_V99 = None

def _get_v99_lib():
    global _LIB_V99
    if _LIB_V99 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v99.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v99.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V99_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_plasma_saha_ionization_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_plasma_saha_ionization_cpp.restype = ctypes.c_int
        lib.nzf_plasma_tokamak_ignition_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_plasma_tokamak_ignition_cpp.restype = ctypes.c_int
        lib.nzf_plasma_langmuir_sheath_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_plasma_langmuir_sheath_cpp.restype = ctypes.c_int
        lib.nzf_astro_planck_blackbody_wien_cpp.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_astro_planck_blackbody_wien_cpp.restype = ctypes.c_int
        _LIB_V99 = lib
    return _LIB_V99

def solve_plasma_saha_cpp(C_s, E_ion, T_eV):
    lib = _get_v99_lib()
    ao = ctypes.c_double(0.0)
    lib.nzf_plasma_saha_ionization_cpp(float(C_s), float(E_ion), float(T_eV), ctypes.byref(ao))
    return float(ao.value)

def solve_plasma_tokamak_ignition_cpp(c_alpha, B_gamow, c_brem, c_cond, n_dens):
    lib = _get_v99_lib()
    to = ctypes.c_double(0.0)
    lib.nzf_plasma_tokamak_ignition_cpp(float(c_alpha), float(B_gamow), float(c_brem), float(c_cond), float(n_dens), ctypes.byref(to))
    return float(to.value)

def solve_plasma_langmuir_sheath_cpp(mass_ratio, gamma_see, c_sheath):
    lib = _get_v99_lib()
    vo = ctypes.c_double(0.0)
    lib.nzf_plasma_langmuir_sheath_cpp(float(mass_ratio), float(gamma_see), float(c_sheath), ctypes.byref(vo))
    return float(vo.value)

def solve_astro_planck_wien_cpp(I_norm):
    lib = _get_v99_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_astro_planck_blackbody_wien_cpp(float(I_norm), ctypes.byref(xo))
    return float(xo.value)
