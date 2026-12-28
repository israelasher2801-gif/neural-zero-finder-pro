#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v96.0 — ENERGY, AC POWER FLOW NOSE-CURVE, MULTI-PEAK PV MPPT & NUCLEAR INHOUR SOLVER (C++ -O3, 80-BIT, 0 % SCIPY)
"""

import os, ctypes, tempfile, subprocess

_CPP_V96_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

int nzf_energy_ac_powerflow_nose_cpp(double E_src, double X_line, double P_load, double Q_load, double* V_out) {
    long double E = (long double)E_src;
    long double X = (long double)X_line;
    long double P = (long double)P_load;
    long double Q = (long double)Q_load;
    long double b = 2.0L * Q * X - E * E;
    long double c = X * X * (P * P + Q * Q);
    long double disc = std::max(0.0L, b * b - 4.0L * c);
    long double V2 = 0.5L * (-b + std::sqrtl(disc));
    *V_out = (double)std::sqrtl(std::max(0.0L, V2));
    return 1;
}

int nzf_energy_pv_multipeak_mppt_cpp(double I1, double V1, double I2, double V2, double k_slope, double* Vmpp_out) {
    long double i1 = (long double)I1, v1 = (long double)V1;
    long double i2 = (long double)I2, v2 = (long double)V2;
    long double k = (long double)k_slope;
    auto powL = [&](long double V) -> long double {
        long double a1 = std::min(60.0L, std::max(-60.0L, k * (V - v1)));
        long double a2 = std::min(60.0L, std::max(-60.0L, k * (V - v2)));
        return V * (i1 / (1.0L + std::expl(a1)) + i2 / (1.0L + std::expl(a2)));
    };
    long double V_max = std::max(v1, v2) + 5.0L;
    long double best_V = 0.0L, best_P = -1.0L;
    for (int i = 0; i <= 1000; ++i) {
        long double V = V_max * (long double)i / 1000.0L;
        long double P = powL(V);
        if (P > best_P) { best_P = P; best_V = V; }
    }
    long double lo = std::max(0.0L, best_V - V_max / 500.0L);
    long double hi = std::min(V_max, best_V + V_max / 500.0L);
    const long double invphi = 0.618033988749894848204586834365638118L;
    for (int it = 0; it < 75; ++it) {
        long double c = hi - invphi * (hi - lo);
        long double d = lo + invphi * (hi - lo);
        if (powL(c) > powL(d)) hi = d; else lo = c;
    }
    *Vmpp_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_energy_nuclear_inhour_cpp(double rho_react, double Lambda_gen, double* s0_out) {
    static const long double beta[6] = {0.000215L, 0.001424L, 0.001274L, 0.002568L, 0.000748L, 0.000273L};
    static const long double lam[6]  = {0.0124L, 0.0305L, 0.111L, 0.301L, 1.14L, 3.01L};
    long double rho = (long double)rho_react;
    long double L = (long double)Lambda_gen;
    auto inhL = [&](long double s) -> long double {
        long double sum = L * s;
        for (int i = 0; i < 6; ++i) sum += beta[i] * s / (s + lam[i]);
        return sum - rho;
    };
    long double lo = -lam[0] + 1e-9L, hi = 1000.0L;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (inhL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (std::fabsl(mid) + 1.0L)) break;
    }
    *s0_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_energy_vdw_supercritical_eos_cpp(double P, double T, double a_vdw, double b_vdw, double R_gas, double* v_out) {
    long double PL = (long double)P;
    long double TL = (long double)T;
    long double aL = (long double)a_vdw;
    long double bL = (long double)b_vdw;
    long double RT = (long double)R_gas * TL;
    auto eosL = [&](long double v) -> long double {
        return (PL + aL / (v * v)) * (v - bL) - RT;
    };
    long double lo = bL + 1e-12L, hi = RT / PL + 5.0L * bL;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (eosL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *v_out = (double)(0.5L * (lo + hi));
    return 1;
}

}
"""

_LIB_V96 = None

def _get_v96_lib():
    global _LIB_V96
    if _LIB_V96 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v96.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v96.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V96_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_energy_ac_powerflow_nose_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_energy_ac_powerflow_nose_cpp.restype = ctypes.c_int
        lib.nzf_energy_pv_multipeak_mppt_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_energy_pv_multipeak_mppt_cpp.restype = ctypes.c_int
        lib.nzf_energy_nuclear_inhour_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_energy_nuclear_inhour_cpp.restype = ctypes.c_int
        lib.nzf_energy_vdw_supercritical_eos_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_energy_vdw_supercritical_eos_cpp.restype = ctypes.c_int
        _LIB_V96 = lib
    return _LIB_V96

def solve_energy_ac_powerflow_cpp(E_src, X_line, P_load, Q_load):
    lib = _get_v96_lib()
    vo = ctypes.c_double(0.0)
    lib.nzf_energy_ac_powerflow_nose_cpp(float(E_src), float(X_line), float(P_load), float(Q_load), ctypes.byref(vo))
    return float(vo.value)

def solve_energy_pv_mppt_cpp(I1, V1, I2, V2, k_slope):
    lib = _get_v96_lib()
    vo = ctypes.c_double(0.0)
    lib.nzf_energy_pv_multipeak_mppt_cpp(float(I1), float(V1), float(I2), float(V2), float(k_slope), ctypes.byref(vo))
    return float(vo.value)

def solve_energy_nuclear_inhour_cpp(rho_react, Lambda_gen):
    lib = _get_v96_lib()
    so = ctypes.c_double(0.0)
    lib.nzf_energy_nuclear_inhour_cpp(float(rho_react), float(Lambda_gen), ctypes.byref(so))
    return float(so.value)

def solve_energy_vdw_eos_cpp(P, T, a_vdw, b_vdw, R_gas):
    lib = _get_v96_lib()
    vo = ctypes.c_double(0.0)
    lib.nzf_energy_vdw_supercritical_eos_cpp(float(P), float(T), float(a_vdw), float(b_vdw), float(R_gas), ctypes.byref(vo))
    return float(vo.value)
