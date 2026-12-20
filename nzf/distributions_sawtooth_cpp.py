#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v66.1 — DIRAC DELTA, DELTA-PRIME DOUBLETS, NARROW PULSES & SAWTOOTH ENGINE (C++ -O3, 0 % SCIPY)
"""

import os, ctypes, tempfile, subprocess
import numpy as np

_CPP_V66_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Impulsion de Dirac delta_sigma(x - x0) : Bissection-Newton sur flanc montant du pic
int nzf_dirac_delta_solver_cpp(double a, double amp, double x0, double sigma_target, double rhs,
                               double* x_out) {
    // Encadrement sur le flanc montant [x0 - 6*sigma_target, x0]
    double lo = x0 - 6.0 * sigma_target;
    double hi = x0;
    for (int it = 0; it < 55; ++it) {
        double mid = 0.5 * (lo + hi);
        double z = (mid - x0) / sigma_target;
        double fm = a * mid + amp * std::exp(-0.5 * z * z) - rhs;
        if (std::fabs(fm) < 1e-14 || (hi - lo) < 1e-14) { *x_out = mid; return 1; }
        if (fm < 0.0) lo = mid; else hi = mid;
    }
    *x_out = 0.5 * (lo + hi);
    return 1;
}

// 2. Derivee de Dirac delta'_sigma(x - x0) (Doublet Antisymetrique)
int nzf_dirac_doublet_deriv_cpp(double a, double amp, double x0, double sigma_target,
                                double* x_out) {
    // Encadrement exact autour du changement de signe [x0 - 0.5*sigma_target, x0 + 0.5*sigma_target]
    double lo = x0 - 0.5 * sigma_target;
    double hi = x0 + 0.5 * sigma_target;
    double inv_s2 = 1.0 / (sigma_target * sigma_target);
    for (int it = 0; it < 55; ++it) {
        double mid = 0.5 * (lo + hi);
        double u = mid - x0;
        double fm = -amp * (u * inv_s2) * std::exp(-0.5 * u * u * inv_s2) + a * u;
        if (std::fabs(fm) < 1e-14 || (hi - lo) < 1e-14) { *x_out = mid; return 1; }
        if (fm > 0.0) lo = mid; else hi = mid;
    }
    *x_out = 0.5 * (lo + hi);
    return 1;
}

// 3. Impulsion Etroite / Creneau Pulse Pi_tau(x - x0) : Homotopie proportionnelle a tau
int nzf_narrow_pulse_solver_cpp(double a, double amp, double x0, double tau, double rhs,
                                double* x_out) {
    double x = x0 - 0.5 * tau;
    const double rel_eps[6] = {0.2, 0.05, 0.01, 1e-3, 1e-5, 1e-7};
    for (int s = 0; s < 6; ++s) {
        double eps = tau * rel_eps[s];
        for (int it = 0; it < 15; ++it) {
            double z1 = (x - (x0 - 0.5 * tau)) / eps;
            double z2 = (x - (x0 + 0.5 * tau)) / eps;
            if (z1 >  30.0) z1 =  30.0; if (z1 < -30.0) z1 = -30.0;
            if (z2 >  30.0) z2 =  30.0; if (z2 < -30.0) z2 = -30.0;
            double th1 = std::tanh(z1), th2 = std::tanh(z2);
            double p = 0.5 * (th1 - th2);
            double dp = 0.5 * ((1.0 - th1 * th1) - (1.0 - th2 * th2)) / eps;
            double f = a * x + amp * p - rhs;
            if (std::fabs(f) < 1e-13) break;
            double df = a + amp * dp;
            double step = f / (df + 1e-15);
            if (step >  0.3 * tau) step =  0.3 * tau;
            if (step < -0.3 * tau) step = -0.3 * tau;
            x -= step;
        }
    }
    *x_out = x;
    return 1;
}

// 4. Dent de Scie Periodique (Sawtooth / PWM)
int nzf_sawtooth_periodic_cpp(double a, double amp, double period_T, int tooth_idx, double rhs,
                              double* x_out) {
    double x = (rhs + amp * (double)tooth_idx) / (a + amp / period_T);
    for (int it = 0; it < 8; ++it) {
        double phase = x / period_T - (double)tooth_idx;
        double f = a * x + amp * phase - rhs;
        if (std::fabs(f) < 1e-14) break;
        x -= f / (a + amp / period_T);
    }
    *x_out = x;
    return 1;
}

}
"""

_LIB_V66 = None

def _get_v66_lib():
    global _LIB_V66
    if _LIB_V66 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v66.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v66.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V66_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_dirac_delta_solver_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_dirac_delta_solver_cpp.restype = ctypes.c_int
        lib.nzf_dirac_doublet_deriv_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_dirac_doublet_deriv_cpp.restype = ctypes.c_int
        lib.nzf_narrow_pulse_solver_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_narrow_pulse_solver_cpp.restype = ctypes.c_int
        lib.nzf_sawtooth_periodic_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_sawtooth_periodic_cpp.restype = ctypes.c_int
        _LIB_V66 = lib
    return _LIB_V66

def solve_dirac_delta_cpp(a, amp, x0, sigma_target, rhs):
    lib = _get_v66_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_dirac_delta_solver_cpp(float(a), float(amp), float(x0), float(sigma_target), float(rhs), ctypes.byref(xo))
    return float(xo.value)

def solve_dirac_doublet_deriv_cpp(a, amp, x0, sigma_target):
    lib = _get_v66_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_dirac_doublet_deriv_cpp(float(a), float(amp), float(x0), float(sigma_target), ctypes.byref(xo))
    return float(xo.value)

def solve_narrow_pulse_cpp(a, amp, x0, tau, rhs):
    lib = _get_v66_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_narrow_pulse_solver_cpp(float(a), float(amp), float(x0), float(tau), float(rhs), ctypes.byref(xo))
    return float(xo.value)

def solve_sawtooth_periodic_cpp(a, amp, period_T, tooth_idx, rhs):
    lib = _get_v66_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_sawtooth_periodic_cpp(float(a), float(amp), float(period_T), int(tooth_idx), float(rhs), ctypes.byref(xo))
    return float(xo.value)
