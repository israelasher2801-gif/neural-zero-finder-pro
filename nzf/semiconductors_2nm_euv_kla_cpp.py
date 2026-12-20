#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v100.0 CENTENNIAL EDITION — 2nm GAA-FET NANOSHEET, EUV LITHOGRAPHY & KLA OPTICAL SCATTEROMETRY SOLVER (C++ -O3, 80-BIT, 0 % SCIPY)
"""

import os, ctypes, tempfile, subprocess

_CPP_V100_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

// 1. Transistor 2 nm GAA-FET Nanosheet : Potentiel de Surface Quantique (Poisson-Schrodinger Couple) :
// Q_sc(psi_s) + C_ox * (psi_s - Vg_eff) = 0, avec Q_sc = q_0 * sqrt(exp(psi_s / Vt) - 1 + alpha_q * psi_s^1.5)
int nzf_semi_2nm_gaafet_surface_pot_cpp(double Vg_eff, double C_ox, double q_0, double Vt, double alpha_q, double* psis_out) {
    long double Vg = (long double)Vg_eff;
    long double Cox = (long double)C_ox;
    long double q0 = (long double)q_0;
    long double VtL = (long double)Vt;
    long double aq = (long double)alpha_q;
    auto fL = [&](long double ps) -> long double {
        long double arg = std::min(70.0L, ps / VtL);
        long double qsc = q0 * std::sqrtl(std::expm1l(arg) + aq * std::pow(std::max(0.0L, ps), 1.5L));
        return qsc + Cox * (ps - Vg);
    };
    long double lo = 0.0L, hi = std::max(0.5L, Vg + 1.0L);
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    *psis_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 2. Metrologie Optique KLA Scatterometry (Inversion Epaisseur Couche Mince Oxide/High-k par Phase Interferometrique) :
// R(d) = R0 + A * cos(4*pi*n*d / lambda) + k_abs * d = R_meas -> epaisseur d in [0, lambda/(4*n)]
int nzf_semi_kla_scatterometry_thickness_cpp(double R0, double amp, double n_idx, double lam_nm, double k_abs, double R_meas, double* d_out) {
    long double r0 = (long double)R0;
    long double aL = (long double)amp;
    long double nL = (long double)n_idx;
    long double lm = (long double)lam_nm;
    long double ka = (long double)k_abs;
    long double Rm = (long double)R_meas;
    const long double pi = 3.141592653589793238462643383279502884L;
    long double k_wave = 4.0L * pi * nL / lm;
    auto fL = [&](long double d) -> long double {
        return r0 + aL * std::cosl(k_wave * d) + ka * d - Rm;
    };
    long double lo = 0.0L, hi = lm / (4.0L * nL);
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *d_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 3. Lithographie EUV 13.5 nm (Dose Photoresist Dill-Mack Stochastique & Seuil de Developpement CD) :
// 1 - exp(-C_dill * Dose * exp(-alpha_euv * z)) + k_acid * Dose = Th_resist -> Dose EUV
int nzf_semi_euv_photoresist_dose_cpp(double C_dill, double alpha_euv, double z_nm, double k_acid, double Th_res, double* dose_out) {
    long double Cd = (long double)C_dill;
    long double att = std::expl(-(long double)alpha_euv * (long double)z_nm);
    long double ka = (long double)k_acid;
    long double Th = (long double)Th_res;
    auto fL = [&](long double D) -> long double {
        long double arg = std::min(60.0L, Cd * D * att);
        return -std::expm1l(-arg) + ka * D - Th;
    };
    long double lo = 0.0L, hi = Th / ka + 100.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *dose_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 4. Autochauffage Electro-Thermique FinFET / GAA-FET (Couplage Courant Subthreshold - Temperature Jonction Tj) :
// Tj - T_amb - R_th * Vds * I0 * exp((Vg - Vth0 + k_vt*(Tj - T_amb)) / (n_id * kB * Tj / q)) = 0 -> Tj
int nzf_semi_gaafet_self_heating_cpp(double T_amb, double R_th, double Vds, double I0, double Vov, double n_id, double* Tj_out) {
    long double Ta = (long double)T_amb;
    long double Rth = (long double)R_th;
    long double Vd = (long double)Vds;
    long double i0 = (long double)I0;
    long double Vo = (long double)Vov;
    long double nid = (long double)n_id;
    const long double kB_q = 8.617333262145e-5L;
    auto fL = [&](long double T) -> long double {
        long double arg = std::min(50.0L, (Vo + 0.001L * (T - Ta)) / (nid * kB_q * T));
        return T - Ta - Rth * Vd * i0 * std::expl(arg);
    };
    long double lo = Ta, hi = Ta + 300.0L;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-16L * hi) break;
    }
    *Tj_out = (double)(0.5L * (lo + hi));
    return 1;
}

}
"""

_LIB_V100 = None

def _get_v100_lib():
    global _LIB_V100
    if _LIB_V100 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v100.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v100.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V100_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_semi_2nm_gaafet_surface_pot_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_semi_2nm_gaafet_surface_pot_cpp.restype = ctypes.c_int
        lib.nzf_semi_kla_scatterometry_thickness_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_semi_kla_scatterometry_thickness_cpp.restype = ctypes.c_int
        lib.nzf_semi_euv_photoresist_dose_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_semi_euv_photoresist_dose_cpp.restype = ctypes.c_int
        lib.nzf_semi_gaafet_self_heating_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_semi_gaafet_self_heating_cpp.restype = ctypes.c_int
        _LIB_V100 = lib
    return _LIB_V100

def solve_semi_2nm_gaafet_cpp(Vg_eff, C_ox, q_0, Vt, alpha_q):
    lib = _get_v100_lib()
    po = ctypes.c_double(0.0)
    lib.nzf_semi_2nm_gaafet_surface_pot_cpp(float(Vg_eff), float(C_ox), float(q_0), float(Vt), float(alpha_q), ctypes.byref(po))
    return float(po.value)

def solve_semi_kla_scatterometry_cpp(R0, amp, n_idx, lam_nm, k_abs, R_meas):
    lib = _get_v100_lib()
    do = ctypes.c_double(0.0)
    lib.nzf_semi_kla_scatterometry_thickness_cpp(float(R0), float(amp), float(n_idx), float(lam_nm), float(k_abs), float(R_meas), ctypes.byref(do))
    return float(do.value)

def solve_semi_euv_dose_cpp(C_dill, alpha_euv, z_nm, k_acid, Th_res):
    lib = _get_v100_lib()
    do = ctypes.c_double(0.0)
    lib.nzf_semi_euv_photoresist_dose_cpp(float(C_dill), float(alpha_euv), float(z_nm), float(k_acid), float(Th_res), ctypes.byref(do))
    return float(do.value)

def solve_semi_gaafet_heating_cpp(T_amb, R_th, Vds, I0, Vov, n_id):
    lib = _get_v100_lib()
    to = ctypes.c_double(0.0)
    lib.nzf_semi_gaafet_self_heating_cpp(float(T_amb), float(R_th), float(Vds), float(I0), float(Vov), float(n_id), ctypes.byref(to))
    return float(to.value)
