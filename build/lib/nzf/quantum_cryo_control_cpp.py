#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v90.0 — QUANTUM COMPUTING, CRYOGENICS (10 mK) & QUBIT PULSE CONTROL SOLVER (C++ -O3, 80-BIT, 0 % SCIPY)
"""

import os, ctypes, tempfile, subprocess

_CPP_V90_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

int nzf_quantum_transmon_pulse_cpp(double tau, double beta_kerr, double gamma_sat, double theta_target, double* omega_out) {
    long double tL = (long double)tau;
    long double bL = (long double)beta_kerr;
    long double gL = (long double)gamma_sat;
    long double th = (long double)theta_target;
    auto fL = [&](long double w) -> long double {
        long double w2 = w * w;
        return w * (tL + w2 * (bL - gL * w2)) - th;
    };
    long double lo = 0.0L, hi = 2.0L * th / tL + 1.0L;
    for (int it = 0; it < 85; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (mid + 1.0L)) break;
    }
    *omega_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_quantum_cryo_thermometry_cpp(double R0, double T0, double p_exp, double log_R_meas, double* T_out) {
    long double lR0 = std::logl((long double)R0);
    long double t0L = (long double)T0;
    long double pL = (long double)p_exp;
    long double lRm = (long double)log_R_meas;
    long double ratio = std::max(1e-30L, lRm - lR0);
    long double T_val = t0L / std::pow(ratio, 1.0L / pL);
    for (int it = 0; it < 15; ++it) {
        long double u = std::pow(t0L / T_val, pL);
        long double f = lR0 + u - lRm;
        if (std::fabsl(f) < 1e-18L) break;
        long double df = -pL * u / T_val;
        T_val -= f / df;
    }
    *T_out = (double)T_val;
    return 1;
}

int nzf_quantum_pdh_laser_lock_cpp(double amp, double gamma_cav, double eps_target, double* df_out) {
    long double AL = (long double)amp;
    long double gL = (long double)gamma_cav;
    long double et = (long double)eps_target;
    auto fL = [&](long double df) -> long double {
        long double u = df / gL;
        long double denom = 1.0L + u * u;
        return -AL * df / (denom * denom) - et;
    };
    long double lo = -0.55L * gL, hi = 0.55L * gL;
    for (int it = 0; it < 85; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * gL) break;
    }
    *df_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_quantum_vqe_barren_plateau_cpp(double J_coupling, double k_bp, double theta_star, double* theta_out) {
    long double th_s = (long double)theta_star;
    long double kL = (long double)k_bp;
    long double best_th = 0.0L, min_E = 1e300L;
    for (int i = 0; i <= 400; ++i) {
        long double th = -3.14159265358979323846L + 6.28318530717958647692L * (long double)i / 400.0L;
        long double d = th - th_s;
        long double E = -((long double)J_coupling) * std::expl(-kL * d * d);
        if (E < min_E) { min_E = E; best_th = th; }
    }
    long double th = best_th;
    for (int it = 0; it < 20; ++it) {
        long double d = th - th_s;
        long double g_log = 2.0L * kL * d;
        if (std::fabsl(g_log) < 1e-17L) break;
        th -= g_log / (2.0L * kL);
    }
    *theta_out = (double)th;
    return 1;
}

}
"""

_LIB_V90 = None

def _get_v90_lib():
    global _LIB_V90
    if _LIB_V90 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v90.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v90.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V90_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_quantum_transmon_pulse_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_quantum_transmon_pulse_cpp.restype = ctypes.c_int
        lib.nzf_quantum_cryo_thermometry_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_quantum_cryo_thermometry_cpp.restype = ctypes.c_int
        lib.nzf_quantum_pdh_laser_lock_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_quantum_pdh_laser_lock_cpp.restype = ctypes.c_int
        lib.nzf_quantum_vqe_barren_plateau_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_quantum_vqe_barren_plateau_cpp.restype = ctypes.c_int
        _LIB_V90 = lib
    return _LIB_V90

def solve_quantum_transmon_pulse_cpp(tau, beta_kerr, gamma_sat, theta_target):
    lib = _get_v90_lib()
    wo = ctypes.c_double(0.0)
    lib.nzf_quantum_transmon_pulse_cpp(float(tau), float(beta_kerr), float(gamma_sat), float(theta_target), ctypes.byref(wo))
    return float(wo.value)

def solve_quantum_cryo_thermometry_cpp(R0, T0, p_exp, log_R_meas):
    lib = _get_v90_lib()
    to = ctypes.c_double(0.0)
    lib.nzf_quantum_cryo_thermometry_cpp(float(R0), float(T0), float(p_exp), float(log_R_meas), ctypes.byref(to))
    return float(to.value)

def solve_quantum_pdh_lock_cpp(amp, gamma_cav, eps_target):
    lib = _get_v90_lib()
    dfo = ctypes.c_double(0.0)
    lib.nzf_quantum_pdh_laser_lock_cpp(float(amp), float(gamma_cav), float(eps_target), ctypes.byref(dfo))
    return float(dfo.value)

def solve_quantum_vqe_barren_cpp(J_coupling, k_bp, theta_star):
    lib = _get_v90_lib()
    tho = ctypes.c_double(0.0)
    lib.nzf_quantum_vqe_barren_plateau_cpp(float(J_coupling), float(k_bp), float(theta_star), ctypes.byref(tho))
    return float(tho.value)
