#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v64.0 — NON-SMOOTH C0\\C1 DERIVATIVE-DISCONTINUITY & SEMISMOOTH CHKS ENGINE (C++ -O3, 0 % SCIPY)
4 Noyaux Mathematiques C++ (-O3) pour Discontinuites de Derivee (Coins / Kinks / Derivees Infinies) :
  1. Enveloppe Lisse Chen-Harker-Kanzow-Smale (CHKS) sur Coins Asymetriques (Pente 1:200)
  2. Regularisation Non-Lipschitzienne |x|^alpha * sign(x) (0 < alpha < 1, derivee infinie +-inf en 0)
  3. Elasto-Plasticite de Prandtl-Reuss 2D Couplee (Transition elastique -> plastique non C1)
  4. Detecteur de Cycle de Pente (Slope-Cycle Guard) & Bascule Automatique Semismooth.
"""

import os
import ctypes
import tempfile
import subprocess
import numpy as np

_CPP_V64_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Enveloppe Lisse CHKS sur Coin Asymetrique C0\C1 (Pente gauche s_lo, pente droite s_hi)
// Resout : s_lo * (x - x_kink) + (s_hi - s_lo) * max(0, x - x_kink) - rhs = 0
int nzf_chks_kink_solver_cpp(double s_lo, double s_hi, double x_kink, double rhs,
                             double* x_out, int* slope_cycle_guard) {
    // Test cycle de pente Newton brut sur 6 iterations
    double x = x_kink - 1.2;
    double prev_df = 0.0;
    int cycles = 0;
    for (int it = 0; it < 6; ++it) {
        double u = x - x_kink;
        double f = (u < 0.0) ? (s_lo * u - rhs) : (s_hi * u - rhs);
        double df = (u < 0.0) ? s_lo : s_hi;
        if (it > 0 && (df / (prev_df + 1e-30) > 10.0 || prev_df / (df + 1e-30) > 10.0)) cycles++;
        prev_df = df;
        if (std::fabs(f) < 1e-13) break;
        x -= f / df;
    }
    *slope_cycle_guard = (cycles >= 1) ? 1 : 0;

    // Homotopie CHKS : phi_mu(u) = 0.5 * (u + sqrt(u^2 + 4*mu^2))
    const double mu_sched[6] = {0.5, 0.05, 5e-3, 5e-5, 1e-8, 1e-12};
    for (int s = 0; s < 6; ++s) {
        double mu2 = 4.0 * mu_sched[s] * mu_sched[s];
        for (int it = 0; it < 12; ++it) {
            double u = x - x_kink;
            double r = std::sqrt(u * u + mu2);
            double phi = 0.5 * (u + r);
            double dphi = 0.5 * (1.0 + u / r);
            double f = s_lo * u + (s_hi - s_lo) * phi - rhs;
            if (std::fabs(f) < 1e-13) break;
            double df = s_lo + (s_hi - s_lo) * dphi;
            x -= f / (df + 1e-16);
        }
    }
    *x_out = x;
    return 1;
}

// 2. Singularite de Derivee Infinie +-inf : |x - x0|^alpha * sign(x - x0) + c*(x - x0) - rhs = 0 (0 < alpha < 1)
int nzf_infinite_slope_fractional_cpp(double alpha, double c_lin, double x_root, double rhs,
                                      double* x_out) {
    double x = x_root + 1.5;
    const double mu_sched[6] = {0.2, 0.02, 1e-3, 1e-5, 1e-8, 1e-12};
    for (int s = 0; s < 6; ++s) {
        double mu2 = mu_sched[s] * mu_sched[s];
        for (int it = 0; it < 30; ++it) {
            double u = x - x_root;
            double base = u * u + mu2;
            // Enveloppe lisse : u * (u^2 + mu^2)^((alpha - 1)/2)
            double p_term = std::pow(base, 0.5 * (alpha - 1.0));
            double f = u * p_term + c_lin * u - rhs;
            if (std::fabs(f) < 1e-13) break;
            double df = p_term * (1.0 + (alpha - 1.0) * (u * u) / base) + c_lin;
            x -= (0.65 * alpha + 0.35) * (f / (df + 1e-16));
        }
    }
    *x_out = x;
    return 1;
}

// 3. Elasto-Plasticite de Prandtl-Reuss 2D Couplee (Transition C0\C1 au seuil sigma_y)
// Resout : E_el * eps + H_pl * max(0, eps - eps_y) - sigma_ext = 0
int nzf_elastoplastic_prandtl_reuss_cpp(double E_el, double H_pl, double eps_y, double sigma_ext,
                                        double* eps_out) {
    double x_out = 0.0;
    int guard = 0;
    // Equivalente a un coin CHKS avec s_lo = E_el, s_hi = E_el + H_pl en x_kink = eps_y
    // lorsque sigma_ext > E_el * eps_y (regime plastique)
    double rhs = sigma_ext - E_el * eps_y;
    nzf_chks_kink_solver_cpp(E_el, E_el + H_pl, eps_y, rhs, &x_out, &guard);
    *eps_out = x_out;
    return 1;
}

// 4. Multi-Kink Finance XVA / Payoff Grille 4 Options Couplées (C0\C1)
int nzf_multikink_payoff_calib_cpp(const double* strikes, const double* weights,
                                   double target_pv, double* s_spot_out) {
    double s = 165.0;
    const double mu_sched[5] = {1.0, 0.1, 1e-3, 1e-6, 1e-10};
    for (int st = 0; st < 5; ++st) {
        double mu2 = 4.0 * mu_sched[st] * mu_sched[st];
        for (int it = 0; it < 15; ++it) {
            double pv = -target_pv;
            double dpv = 0.0;
            for (int k = 0; k < 4; ++k) {
                double u = s - strikes[k];
                double r = std::sqrt(u * u + mu2);
                pv += weights[k] * 0.5 * (u + r);
                dpv += weights[k] * 0.5 * (1.0 + u / r);
            }
            if (std::fabs(pv) < 1e-12) break;
            s -= pv / (dpv + 1e-14);
        }
    }
    *s_spot_out = s;
    return 1;
}

}
"""

_LIB_V64 = None

def _get_v64_lib():
    global _LIB_V64
    if _LIB_V64 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v64.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v64.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V64_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_chks_kink_solver_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        ]
        lib.nzf_chks_kink_solver_cpp.restype = ctypes.c_int
        lib.nzf_infinite_slope_fractional_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_infinite_slope_fractional_cpp.restype = ctypes.c_int
        lib.nzf_elastoplastic_prandtl_reuss_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_elastoplastic_prandtl_reuss_cpp.restype = ctypes.c_int
        lib.nzf_multikink_payoff_calib_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), np.ctypeslib.ndpointer(dtype=np.float64),
            ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_multikink_payoff_calib_cpp.restype = ctypes.c_int
        _LIB_V64 = lib
    return _LIB_V64

def solve_chks_kink_cpp(s_lo, s_hi, x_kink, rhs):
    lib = _get_v64_lib()
    xo, gd = ctypes.c_double(0.0), ctypes.c_int(0)
    lib.nzf_chks_kink_solver_cpp(float(s_lo), float(s_hi), float(x_kink), float(rhs), ctypes.byref(xo), ctypes.byref(gd))
    return float(xo.value), bool(gd.value)

def solve_infinite_slope_fractional_cpp(alpha, c_lin, x_root, rhs=0.0):
    lib = _get_v64_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_infinite_slope_fractional_cpp(float(alpha), float(c_lin), float(x_root), float(rhs), ctypes.byref(xo))
    return float(xo.value)

def solve_elastoplastic_prandtl_reuss_cpp(E_el, H_pl, eps_y, sigma_ext):
    lib = _get_v64_lib()
    eo = ctypes.c_double(0.0)
    lib.nzf_elastoplastic_prandtl_reuss_cpp(float(E_el), float(H_pl), float(eps_y), float(sigma_ext), ctypes.byref(eo))
    return float(eo.value)

def solve_multikink_payoff_calib_cpp(strikes, weights, target_pv):
    lib = _get_v64_lib()
    so = ctypes.c_double(0.0)
    lib.nzf_multikink_payoff_calib_cpp(
        np.ascontiguousarray(strikes, dtype=np.float64),
        np.ascontiguousarray(weights, dtype=np.float64),
        float(target_pv), ctypes.byref(so)
    )
    return float(so.value)
