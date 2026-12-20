#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v93.0 — ELECTROCHEMISTRY, SOLID-STATE BATTERIES (10C / -30 C) & GREEN HYDROGEN PEM/SOEC SOLVER (C++ -O3, 80-BIT, 0 % SCIPY)
"""

import os, ctypes, tempfile, subprocess

_CPP_V93_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

// 1. Cinetique de Butler-Volmer Asymetrique Charge Ultra-Rapide (10C a -30 C) :
// i0 * (exp(alpha_a * f * eta) - exp(-alpha_c * f * eta)) = J_app, avec f = F / (R*T) ~ 47.7 V^-1
int nzf_echem_butler_volmer_10c_cpp(double i0, double alpha_a, double alpha_c, double f_thermal, double J_app, double* eta_out) {
    long double i0L = (long double)i0;
    long double aa = (long double)alpha_a;
    long double ac = (long double)alpha_c;
    long double fT = (long double)f_thermal;
    long double J = (long double)J_app;
    auto bvL = [&](long double eta) -> long double {
        long double a1 = std::min(60.0L, std::max(-60.0L, aa * fT * eta));
        long double a2 = std::min(60.0L, std::max(-60.0L, -ac * fT * eta));
        return i0L * (std::expl(a1) - std::expl(a2)) - J;
    };
    long double lo = -1.2L, hi = 1.2L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (bvL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    *eta_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 2. Inversion OCV LFP / Silicium a Plateau Ultra-Plat (theta in (1e-9, 1 - 1e-9)) :
// U_ocv(theta) = U0 - (1/f)*log(theta/(1-theta)) - omega*(1 - 2*theta) - d_step*tanh(40*(theta - 0.5)) = V_target
int nzf_echem_lfp_flat_ocv_soc_cpp(double U0, double f_thermal, double omega_int, double d_step, double V_target, double* theta_out) {
    long double U = (long double)U0;
    long double inv_f = 1.0L / (long double)f_thermal;
    long double om = (long double)omega_int;
    long double ds = (long double)d_step;
    long double Vt = (long double)V_target;
    auto uL = [&](long double th) -> long double {
        return U - inv_f * std::logl(th / (1.0L - th)) + om * (1.0L - 2.0L * th) - ds * std::tanhl(40.0L * (th - 0.5L)) - Vt;
    };
    long double lo = 1e-12L, hi = 1.0L - 1e-12L;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (uL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    *theta_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 3. Electrolyseur Hydrogene Vert PEM / SOEC a Surtension Diphasique (Bubble Blocking) :
// V_cell(j) = E_rev + r_ohm * j / (1 - k_bub * j)^1.5 + b_tafel * log(1 + j / j0) = V_supply
int nzf_echem_pem_bubble_electrolyzer_cpp(double E_rev, double r_ohm, double k_bub, double b_tafel, double j0, double V_supply, double* j_out) {
    long double Er = (long double)E_rev;
    long double ro = (long double)r_ohm;
    long double kb = (long double)k_bub;
    long double bt = (long double)b_tafel;
    long double j0L = (long double)j0;
    long double Vs = (long double)V_supply;
    auto vL = [&](long double j) -> long double {
        long double void_f = std::max(1e-12L, 1.0L - kb * j);
        return Er + ro * j / std::pow(void_f, 1.5L) + bt * std::log1pl(j / j0L) - Vs;
    };
    long double lo = 0.0L, hi = (1.0L - 1e-6L) / kb;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (vL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *j_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 4. Seuil Critique de Dendrite Lithium Solid-State (Couplage Surtension - Contrainte Elastique) :
// eta + c_mech * eta^3 + k_exp * (exp(alpha * eta) - 1) = eta_crit_drive
int nzf_echem_solid_state_dendrite_cpp(double c_mech, double k_exp, double alpha, double drive_rhs, double* eta_out) {
    long double cm = (long double)c_mech;
    long double ke = (long double)k_exp;
    long double al = (long double)alpha;
    long double rhs = (long double)drive_rhs;
    auto fL = [&](long double eta) -> long double {
        long double arg = std::min(50.0L, al * eta);
        return eta + cm * eta * eta * eta + ke * std::expm1l(arg) - rhs;
    };
    long double lo = 0.0L, hi = 2.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    *eta_out = (double)(0.5L * (lo + hi));
    return 1;
}

}
"""

_LIB_V93 = None

def _get_v93_lib():
    global _LIB_V93
    if _LIB_V93 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v93.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v93.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V93_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_echem_butler_volmer_10c_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_echem_butler_volmer_10c_cpp.restype = ctypes.c_int
        lib.nzf_echem_lfp_flat_ocv_soc_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_echem_lfp_flat_ocv_soc_cpp.restype = ctypes.c_int
        lib.nzf_echem_pem_bubble_electrolyzer_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_echem_pem_bubble_electrolyzer_cpp.restype = ctypes.c_int
        lib.nzf_echem_solid_state_dendrite_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_echem_solid_state_dendrite_cpp.restype = ctypes.c_int
        _LIB_V93 = lib
    return _LIB_V93

def solve_echem_butler_volmer_cpp(i0, alpha_a, alpha_c, f_thermal, J_app):
    lib = _get_v93_lib()
    eo = ctypes.c_double(0.0)
    lib.nzf_echem_butler_volmer_10c_cpp(float(i0), float(alpha_a), float(alpha_c), float(f_thermal), float(J_app), ctypes.byref(eo))
    return float(eo.value)

def solve_echem_lfp_ocv_cpp(U0, f_thermal, omega_int, d_step, V_target):
    lib = _get_v93_lib()
    to = ctypes.c_double(0.0)
    lib.nzf_echem_lfp_flat_ocv_soc_cpp(float(U0), float(f_thermal), float(omega_int), float(d_step), float(V_target), ctypes.byref(to))
    return float(to.value)

def solve_echem_pem_electrolyzer_cpp(E_rev, r_ohm, k_bub, b_tafel, j0, V_supply):
    lib = _get_v93_lib()
    jo = ctypes.c_double(0.0)
    lib.nzf_echem_pem_bubble_electrolyzer_cpp(float(E_rev), float(r_ohm), float(k_bub), float(b_tafel), float(j0), float(V_supply), ctypes.byref(jo))
    return float(jo.value)

def solve_echem_dendrite_cpp(c_mech, k_exp, alpha, drive_rhs):
    lib = _get_v93_lib()
    eo = ctypes.c_double(0.0)
    lib.nzf_echem_solid_state_dendrite_cpp(float(c_mech), float(k_exp), float(alpha), float(drive_rhs), ctypes.byref(eo))
    return float(eo.value)
