#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v91.0 — BIOTECH, PHARMACOKINETICS (PK/PD) & STIFF SYSTEMS BIOLOGY SOLVER (C++ -O3, 80-BIT, 0 % SCIPY)
"""

import os, ctypes, tempfile, subprocess

_CPP_V91_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

// 1. Cinetique Enzymatique de Hill a Cooperativite Extreme (n_H = 12) :
// Vmax * S^n / (K^n + S^n) - k_cl * S = 0 -> racine positive non-triviale S* > 0
int nzf_bio_hill_cooperativity_cpp(double Vmax, double K50, double n_hill, double k_cl, double* S_out) {
    long double Vm = (long double)Vmax;
    long double K = (long double)K50;
    long double n = (long double)n_hill;
    long double kc = (long double)k_cl;
    auto fL = [&](long double S) -> long double {
        long double r = std::pow(S / K, n);
        return Vm * (r / (1.0L + r)) - kc * S;
    };
    // Le maximum de Vmax*r/(1+r) - kc*S est proche de S_peak ~ K * ((n-1)*Vm/(kc*K))^(1/n)
    long double lo = K * 0.8L;
    long double hi = std::max(2.0L * K, Vm / kc + K);
    // Ajustement de lo sur le sommet positif si necessaire
    long double best_s = lo, best_f = fL(lo);
    for (int i = 0; i <= 1000; ++i) {
        long double s = 0.1L * K + 2.5L * K * (long double)i / 1000.0L;
        long double fv = fL(s);
        if (fv > best_f) { best_f = fv; best_s = s; }
    }
    lo = best_s;
    for (int it = 0; it < 85; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-16L * (mid + 1.0L)) break;
    }
    *S_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 2. PK/PD Absorption Saturable Michaelis-Menten Multi-Echelle (10^-6 a 10^+2 mg/L) :
// Dose_rate - k_lin * C - Vm * C / (Km + C) = 0 -> C*
int nzf_bio_pkpd_michaelis_menten_cpp(double dose_rate, double k_lin, double Vm, double Km, double* C_out) {
    long double D = (long double)dose_rate;
    long double kl = (long double)k_lin;
    long double V = (long double)Vm;
    long double K = (long double)Km;
    auto fL = [&](long double C) -> long double {
        return D - kl * C - (V * C) / (K + C);
    };
    long double lo = 0.0L, hi = D / kl + 1.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (mid + 1e-12L)) break;
    }
    *C_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 3. Bascule Genetique Bistable (Gardner Toggle Switch) :
// alpha / (1 + (alpha / (1 + u^n))^n) - u = 0 -> extraction de l'etat haut stable u_high
int nzf_bio_genetic_toggle_switch_cpp(double alpha, double n_hill, double* u_high_out) {
    long double al = (long double)alpha;
    long double n = (long double)n_hill;
    auto fL = [&](long double u) -> long double {
        long double v = al / (1.0L + std::pow(u, n));
        return al / (1.0L + std::pow(v, n)) - u;
    };
    long double lo = 0.5L * al, hi = al + 1.0L;
    for (int it = 0; it < 85; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-16L * (al + 1.0L)) break;
    }
    *u_high_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 4. Dynamique Virale / Immunitaire Pres du Seuil R0 -> 1.0001 :
// beta * V / (1 + c_imm * V) - delta * V = 0 -> equilibre endemique V* = (beta/delta - 1) / c_imm
int nzf_bio_viral_threshold_equilibrium_cpp(double beta_inf, double delta_cl, double c_imm, double* V_out) {
    long double b = (long double)beta_inf;
    long double d = (long double)delta_cl;
    long double c = (long double)c_imm;
    long double lo = 1e-12L, hi = (b / d) / c + 1.0L;
    auto fL = [&](long double V) -> long double {
        return b / (1.0L + c * V) - d;
    };
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (mid + 1e-12L)) break;
    }
    *V_out = (double)(0.5L * (lo + hi));
    return 1;
}

}
"""

_LIB_V91 = None

def _get_v91_lib():
    global _LIB_V91
    if _LIB_V91 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v91.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v91.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V91_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_bio_hill_cooperativity_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_bio_hill_cooperativity_cpp.restype = ctypes.c_int
        lib.nzf_bio_pkpd_michaelis_menten_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_bio_pkpd_michaelis_menten_cpp.restype = ctypes.c_int
        lib.nzf_bio_genetic_toggle_switch_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_bio_genetic_toggle_switch_cpp.restype = ctypes.c_int
        lib.nzf_bio_viral_threshold_equilibrium_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_bio_viral_threshold_equilibrium_cpp.restype = ctypes.c_int
        _LIB_V91 = lib
    return _LIB_V91

def solve_bio_hill_cooperativity_cpp(Vmax, K50, n_hill, k_cl):
    lib = _get_v91_lib()
    so = ctypes.c_double(0.0)
    lib.nzf_bio_hill_cooperativity_cpp(float(Vmax), float(K50), float(n_hill), float(k_cl), ctypes.byref(so))
    return float(so.value)

def solve_bio_pkpd_mm_cpp(dose_rate, k_lin, Vm, Km):
    lib = _get_v91_lib()
    co = ctypes.c_double(0.0)
    lib.nzf_bio_pkpd_michaelis_menten_cpp(float(dose_rate), float(k_lin), float(Vm), float(Km), ctypes.byref(co))
    return float(co.value)

def solve_bio_toggle_switch_cpp(alpha, n_hill):
    lib = _get_v91_lib()
    uo = ctypes.c_double(0.0)
    lib.nzf_bio_genetic_toggle_switch_cpp(float(alpha), float(n_hill), ctypes.byref(uo))
    return float(uo.value)

def solve_bio_viral_threshold_cpp(beta_inf, delta_cl, c_imm):
    lib = _get_v91_lib()
    vo = ctypes.c_double(0.0)
    lib.nzf_bio_viral_threshold_equilibrium_cpp(float(beta_inf), float(delta_cl), float(c_imm), ctypes.byref(vo))
    return float(vo.value)
