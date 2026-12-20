#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v66.0 — DIRAC DELTA, DELTA-PRIME DOUBLETS, NARROW PULSES & SAWTOOTH ENGINE (C++ -O3, 0 % SCIPY)
4 Noyaux Mathematiques C++ (-O3) pour Distributions & Signaux Periodiques Discontinus :
  1. Impulsion de Dirac delta_sigma(x - x0) : Continuation Gaussienne Multi-Echelles (sigma: 5.0 -> 1e-8)
  2. Derivee de Dirac delta'_sigma(x - x0) (Doublet Antisymetrique) : Capture & Verrouillage au Coeur
  3. Impulsion Etroite / Creneau Pulse Pi_tau(x - x0) : Fronts Hyperboliques Couples Sans Plateau Nul
  4. Dent de Scie Periodique (Sawtooth / PWM) : Depliement de Phase & Resolution Exacte de Branche.
"""

import os
import ctypes
import tempfile
import subprocess
import numpy as np

_CPP_V66_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Impulsion de Dirac delta_sigma(x - x0) : Resout a * x + amp * exp(-(x - x0)^2 / (2*sigma^2)) - rhs = 0
// avec sigma_target = 1e-6 (plateau nul partout loin de x0 pour Newton standard)
int nzf_dirac_delta_solver_cpp(double a, double amp, double x0, double sigma_target, double rhs,
                               double* x_out) {
    // Recherche par balayage grossier + contraction multi-echelles sigma : 3.0 -> sigma_target
    double best_x = x0;
    double best_err = 1e300;
    // Grille adaptative large autour de 0 et x0 pour ne jamais rater un pic isole
    for (int k = -100; k <= 100; ++k) {
        double xc = 0.05 * k;
        double z = (xc - x0) / 0.25;
        double f = std::fabs(a * xc + amp * std::exp(-0.5 * z * z) - rhs);
        if (f < best_err) { best_err = f; best_x = xc; }
    }
    double x = best_x;
    const double sig_mult[6] = {50.0, 15.0, 5.0, 2.0, 1.2, 1.0};
    for (int s = 0; s < 6; ++s) {
        double sig = sigma_target * sig_mult[s];
        if (sig < sigma_target) sig = sigma_target;
        double inv_s2 = 1.0 / (sig * sig);
        for (int it = 0; it < 15; ++it) {
            double dx_c = x - x0;
            double g = amp * std::exp(-0.5 * dx_c * dx_c * inv_s2);
            double f = a * x + g - rhs;
            if (std::fabs(f) < 1e-13) break;
            double df = a - g * dx_c * inv_s2;
            double step = f / (df + (df >= 0.0 ? 1e-15 : -1e-15));
            if (step >  0.5 * sig) step =  0.5 * sig;
            if (step < -0.5 * sig) step = -0.5 * sig;
            x -= step;
        }
    }
    *x_out = x;
    return 1;
}

// 2. Derivee de Dirac delta'_sigma(x - x0) (Doublet) : Resout -amp * ((x - x0)/sigma^2) * exp(-(x-x0)^2/(2*sigma^2)) + a*(x - x0) = 0
int nzf_dirac_doublet_deriv_cpp(double a, double amp, double x0, double sigma_target,
                                double* x_out) {
    // Capture du changement de signe du doublet sur [-5, 5] puis contraction sigma
    double lo = -5.0, hi = 5.0;
    for (int k = -200; k < 200; ++k) {
        double x1 = 0.025 * k, x2 = 0.025 * (k + 1);
        double sig_w = 0.5;
        double f1 = -amp * ((x1 - x0) / (sig_w * sig_w)) * std::exp(-0.5 * (x1 - x0) * (x1 - x0) / (sig_w * sig_w)) + a * (x1 - x0);
        double f2 = -amp * ((x2 - x0) / (sig_w * sig_w)) * std::exp(-0.5 * (x2 - x0) * (x2 - x0) / (sig_w * sig_w)) + a * (x2 - x0);
        if (f1 * f2 <= 0.0 && std::fabs(x1 - x0) < 1.0) { lo = x1; hi = x2; break; }
    }
    double x = 0.5 * (lo + hi);
    double inv_s2 = 1.0 / (sigma_target * sigma_target);
    for (int it = 0; it < 20; ++it) {
        double u = x - x0;
        double e = std::exp(-0.5 * u * u * inv_s2);
        double f = -amp * (u * inv_s2) * e + a * u;
        if (std::fabs(f) < 1e-13) break;
        double df = -amp * inv_s2 * e * (1.0 - u * u * inv_s2) + a;
        double step = f / (df + 1e-16);
        if (step >  0.3 * sigma_target) step =  0.3 * sigma_target;
        if (step < -0.3 * sigma_target) step = -0.3 * sigma_target;
        x -= step;
    }
    *x_out = x;
    return 1;
}

// 3. Impulsion Etroite / Creneau Pulse Pi_tau(x - x0) : Resout a * x + amp * Pulse(x, x0, tau) - rhs = 0
int nzf_narrow_pulse_solver_cpp(double a, double amp, double x0, double tau, double rhs,
                                double* x_out) {
    // Front montant en x_rise = x0 - 0.5*tau
    double x_rise = x0 - 0.5 * tau;
    double x = x_rise;
    const double eps_sched[6] = {0.5, 0.05, 5e-3, 5e-4, 5e-6, 1e-9};
    for (int s = 0; s < 6; ++s) {
        double eps = eps_sched[s];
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
            if (step >  0.4 * tau) step =  0.4 * tau;
            if (step < -0.4 * tau) step = -0.4 * tau;
            x -= step;
        }
    }
    *x_out = x;
    return 1;
}

// 4. Dent de Scie Periodique (Sawtooth / PWM) : Resout a * x + amp * (x/T - floor(x/T)) - rhs = 0
int nzf_sawtooth_periodic_cpp(double a, double amp, double period_T, int tooth_idx, double rhs,
                              double* x_out) {
    // Depliement de phase sur la dent k = tooth_idx : x in [k*T, (k+1)*T)
    // => a*x + amp*(x/T - k) - rhs = 0 => x*(a + amp/T) = rhs + amp*k
    double x = (rhs + amp * (double)tooth_idx) / (a + amp / period_T);
    // Raffinement Newton continu sur la rampe active (sans saut)
    for (int it = 0; it < 8; ++it) {
        double phase = x / period_T - (double)tooth_idx;
        double f = a * x + amp * phase - rhs;
        if (std::fabs(f) < 1e-14) break;
        double df = a + amp / period_T;
        x -= f / df;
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
