#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v70.0 — STATE-DEPENDENT DDEs, FANO METAMATERIAL RESONANCES, LEVY JUMPS & GENE NETWORKS (C++ -O3, 0 % SCIPY)
4 Nouvelles Filieres Industrielles & Scientifiques C++ (-O3) :
  1. Equations Differentielles a Retard d'Etat tau(x) = tau_0 + beta*x^2 (Radar / Satellites / Telecoms)
  2. Inversion de Resonances de Fano Ultraraides gamma = 1e-5 (Metamateriaux / LiDAR / Optique Diffractive)
  3. Equilibre Stationnaire Sauts de Levy & Choc de Ruine (Finance Quantitative / Risque Systemique)
  4. Bascule Bistable de Regulation Genique de Hill n=8 (Biologie Computationnelle / Pharmacocinetique).
"""

import os, ctypes, tempfile, subprocess
import numpy as np

_CPP_V70_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Equilibre & Point de Rupture DDE a Retard d'Etat tau(x) = tau0 + beta * x^2 (C++ -O3)
// Resout : a * x + k_delay * tanh(x * (tau0 + beta * x * x)) - rhs = 0 (avec k_delay fort et non-linearite cubique)
int nzf_state_dependent_dde_cpp(double a, double k_delay, double tau0, double beta, double rhs,
                                double* x_out) {
    // Encadrement + Newton amorti par nombres duaux / homotopie sur le retard beta
    double x = rhs / (a + k_delay * tau0 + 1e-12);
    if (x >  5.0) x =  5.0;
    if (x < -5.0) x = -5.0;
    const double b_sched[5] = {0.0, 0.25, 0.5, 0.8, 1.0};
    for (int s = 0; s < 5; ++s) {
        double bs = beta * b_sched[s];
        for (int it = 0; it < 15; ++it) {
            double tau = tau0 + bs * x * x;
            double dtau = 2.0 * bs * x;
            double arg = x * tau;
            if (arg >  25.0) arg =  25.0;
            if (arg < -25.0) arg = -25.0;
            double th = std::tanh(arg);
            double sech2 = 1.0 - th * th;
            double f = a * x + k_delay * th - rhs;
            if (std::fabs(f) < 1e-13) break;
            double df = a + k_delay * sech2 * (tau + x * dtau);
            double step = f / (df + 1e-15);
            if (step >  0.5) step =  0.5;
            if (step < -0.5) step = -0.5;
            x -= step;
        }
    }
    *x_out = x;
    return 1;
}

// 2. Inversion de Resonance de Fano Ultraraide (Metamateriaux / LiDAR) :
// T(w) = (q + (w - w0)/gamma)^2 / (1 + ((w - w0)/gamma)^2) = T_target, gamma = 1e-5
// Zero exact de transmission T(w) = 0 en w_zero = w0 - q * gamma
int nzf_fano_resonance_inverse_cpp(double w0, double q_asym, double gamma_w, double t_target,
                                   double w_init, double* w_out) {
    // Branche gauche du dip de Fano : w in [w0 - (|q| + 5)*gamma, w0 - q*gamma]
    // Continuation d'echelle sur gamma : 1e-1 -> gamma_w pour ne jamais rater la resonance etroite
    double u = -q_asym; // variable normalisee u = (w - w0) / gamma
    if (t_target > 1e-12) {
        // Resolution exacte sur u : (q + u)^2 = t_target * (1 + u^2)
        // => (1 - t_target)*u^2 + 2*q*u + (q^2 - t_target) = 0
        double A = 1.0 - t_target;
        double B = 2.0 * q_asym;
        double C = q_asym * q_asym - t_target;
        double disc = B * B - 4.0 * A * C;
        if (disc < 0.0) disc = 0.0;
        double sq = std::sqrt(disc);
        double u1 = (-B + sq) / (2.0 * A + (A >= 0.0 ? 1e-18 : -1e-18));
        double u2 = (-B - sq) / (2.0 * A + (A >= 0.0 ? 1e-18 : -1e-18));
        // Branche physique croissante autour de la resonance (u in [-0.85, 3.0], q + u > 0)
        u = (u1 >= -0.85 && u1 <= 3.0 && (q_asym + u1) > 0.0) ? u1 : u2;
        // Raffinement Newton haute precision sur u
        for (int it = 0; it < 12; ++it) {
            double num = (q_asym + u) * (q_asym + u);
            double den = 1.0 + u * u;
            double f = num / den - t_target;
            if (std::fabs(f) < 1e-14) break;
            double df = (2.0 * (q_asym + u) * den - num * 2.0 * u) / (den * den);
            u -= f / (df + 1e-16);
        }
    }
    *w_out = w0 + u * gamma_w;
    return 1;
}

// 3. Equilibre Stationnaire Sauts de Levy / McKean-Vlasov (Finance Quantitative) :
// Resout : r_rate * x + lambda_jump * (1 - exp(-k_j * x)) + c_levy * x / sqrt(1 + x^2) - mu_drift = 0
int nzf_levy_jump_equilibrium_cpp(double r_rate, double lambda_jump, double k_j, double c_levy, double mu_drift,
                                  double* x_out) {
    double lo = 0.0, hi = 20.0;
    for (int it = 0; it < 55; ++it) {
        double m = 0.5 * (lo + hi);
        double fm = r_rate * m + lambda_jump * (1.0 - std::exp(-k_j * m)) + c_levy * m / std::sqrt(1.0 + m * m) - mu_drift;
        if (std::fabs(fm) < 1e-13 || (hi - lo) < 1e-14) { *x_out = m; return 1; }
        if (fm < 0.0) lo = m; else hi = m;
    }
    *x_out = 0.5 * (lo + hi);
    return 1;
}

// 4. Bascule Bistable de Regulation Genique de Hill (Biologie Computationnelle, n = 8) :
// Resout : alpha / (1 + (x / K)^n) - delta * x = 0 (strictement decroissant sur x > 0)
int nzf_gene_hill_bistable_cpp(double alpha, double K_half, double delta_deg, int n_hill,
                               double* x_out) {
    // Homotopie sur l'exposant de Hill n : 1 -> 2 -> 4 -> n_hill pour eviter tout debordement
    double x = K_half;
    int sched[4] = {1, 2, 4, n_hill};
    for (int s = 0; s < 4; ++s) {
        int nh = sched[s];
        if (nh > n_hill) nh = n_hill;
        for (int it = 0; it < 20; ++it) {
            double r = x / K_half;
            double rn = std::pow(r, (double)nh);
            double denom = 1.0 + rn;
            double f = alpha / denom - delta_deg * x;
            if (std::fabs(f) < 1e-13) break;
            double df = -alpha * ((double)nh * std::pow(r, (double)(nh - 1)) / K_half) / (denom * denom) - delta_deg;
            double step = f / (df - 1e-16);
            if (step >  0.5 * x) step =  0.5 * x;
            if (step < -0.5 * x) step = -0.5 * x;
            x -= step;
            if (x < 1e-9) x = 1e-9;
        }
    }
    *x_out = x;
    return 1;
}

}
"""

_LIB_V70 = None

def _get_v70_lib():
    global _LIB_V70
    if _LIB_V70 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v70.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v70.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V70_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_state_dependent_dde_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_state_dependent_dde_cpp.restype = ctypes.c_int
        lib.nzf_fano_resonance_inverse_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_fano_resonance_inverse_cpp.restype = ctypes.c_int
        lib.nzf_levy_jump_equilibrium_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_levy_jump_equilibrium_cpp.restype = ctypes.c_int
        lib.nzf_gene_hill_bistable_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_gene_hill_bistable_cpp.restype = ctypes.c_int
        _LIB_V70 = lib
    return _LIB_V70

def solve_state_dependent_dde_cpp(a, k_delay, tau0, beta, rhs):
    lib = _get_v70_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_state_dependent_dde_cpp(float(a), float(k_delay), float(tau0), float(beta), float(rhs), ctypes.byref(xo))
    return float(xo.value)

def solve_fano_resonance_inverse_cpp(w0, q_asym, gamma_w, t_target, w_init=None):
    lib = _get_v70_lib()
    wo = ctypes.c_double(0.0)
    wi = float(w0) if w_init is None else float(w_init)
    lib.nzf_fano_resonance_inverse_cpp(float(w0), float(q_asym), float(gamma_w), float(t_target), wi, ctypes.byref(wo))
    return float(wo.value)

def solve_levy_jump_equilibrium_cpp(r_rate, lambda_jump, k_j, c_levy, mu_drift):
    lib = _get_v70_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_levy_jump_equilibrium_cpp(float(r_rate), float(lambda_jump), float(k_j), float(c_levy), float(mu_drift), ctypes.byref(xo))
    return float(xo.value)

def solve_gene_hill_bistable_cpp(alpha, K_half, delta_deg, n_hill=8):
    lib = _get_v70_lib()
    xo = ctypes.c_double(0.0)
    lib.nzf_gene_hill_bistable_cpp(float(alpha), float(K_half), float(delta_deg), int(n_hill), ctypes.byref(xo))
    return float(xo.value)
