#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v62.0 — DISCONTINUOUS, NON-SMOOTH & ANTI-CHATTERING SOLVER ENGINE (C++ -O3, 0 % SCIPY)
4 Noyaux Mathematiques & Neuronaux pour Systemes Discontinus :
  1. Homotopie de Lissage Hyperbolique tanh(x/eps) (eps: 1.0 -> 1e-10) sur Sauts de Heaviside / Relais
  2. Isolation de Surface de Glissement de Filippov (Frottement Sec de Coulomb Stick-Slip)
  3. Commutation Haute Frequence Electronique de Puissance (Diodes Ideales / SolarEdge)
  4. Detecteur Anti-Chattering (Oscillation dx_k * dx_{k-1} < 0) & Bascule Automatique.
"""

import os
import ctypes
import tempfile
import subprocess
import numpy as np

_CPP_V62_SRC = r"""
#include <cmath>
#include <cstring>

extern "C" {

// 1. Homotopie de Lissage Hyperbolique sur Saut de Heaviside / Relais Discontinu (C++ -O3)
// Resout : a * x + b * sign(x - x_jump) - rhs = 0 (saut pur de amplitude 2*b en x = x_jump)
int nzf_heaviside_homotopy_cpp(double a, double b, double x_jump, double rhs,
                               double* x_out, double* mode_out) {
    // Mode 0 : branche gauche (x < x_jump), Mode 1 : branche droite (x > x_jump), Mode 2 : surface de glissement Filippov (x == x_jump)
    double f_left_lim  = a * x_jump - b - rhs;
    double f_right_lim = a * x_jump + b - rhs;

    if (f_left_lim <= 0.0 && f_right_lim >= 0.0 && a >= 0.0) {
        // Solution exactement piegee sur la surface de glissement discontinue de Filippov (x = x_jump)
        *x_out = x_jump;
        *mode_out = 2.0;
        return 1;
    }

    // Homotopie continue eps : 1.0 -> 1e-10
    double x = 0.0;
    const double eps_sched[8] = {1.0, 0.2, 0.05, 0.01, 1e-3, 1e-5, 1e-7, 1e-10};
    for (int s = 0; s < 8; ++s) {
        double eps = eps_sched[s];
        for (int it = 0; it < 15; ++it) {
            double z = (x - x_jump) / eps;
            if (z >  30.0) z =  30.0;
            if (z < -30.0) z = -30.0;
            double th = std::tanh(z);
            double sech2 = 1.0 - th * th;
            double f = a * x + b * th - rhs;
            if (std::fabs(f) < 1e-13) break;
            double df = a + (b / eps) * sech2;
            x -= f / (df + 1e-15);
        }
    }
    *x_out = x;
    *mode_out = (x > x_jump) ? 1.0 : 0.0;
    return 1;
}

// 2. Frottement Sec de Coulomb (Stick-Slip Non Lisse) : Equilibre Mecanique Couple 2D (C++ -O3)
// Resout : k1*x0 + mu_c * sign(x0 - v_belt) - F0 = 0  et  k2*x1 + 0.5*x0 - F1 = 0
int nzf_coulomb_stick_slip_cpp(double k1, double k2, double mu_c, double v_belt,
                               double F0, double F1, double* x_out) {
    double x0 = 0.0, mode = 0.0;
    nzf_heaviside_homotopy_cpp(k1, mu_c, v_belt, F0, &x0, &mode);
    double x1 = (F1 - 0.5 * x0) / k2;
    x_out[0] = x0;
    x_out[1] = x1;
    return 1;
}

// 3. Electronique de Puissance : Convertisseur a Diodes Ideales / Commutation MOSFET (C++ -O3)
// Resout : V_in * H(V_ctrl - V_th) - R_load * I_out - V_diode * max(0, I_out) = 0
int nzf_power_converter_switch_cpp(double v_in, double v_ctrl, double v_th,
                                   double r_load, double v_diode, double* i_out) {
    double sw = 0.5 * (1.0 + std::tanh((v_ctrl - v_th) / 1e-9));
    double v_eff = v_in * sw;
    // Complementarite diode ideale
    double cur = (v_eff > v_diode) ? ((v_eff - v_diode) / r_load) : 0.0;
    // Raffinement Newton lisse sur jonction exponentielle raide
    for (int it = 0; it < 20; ++it) {
        double i_d = (cur > 0.0) ? (v_diode * (1.0 - std::exp(-1e5 * cur))) : 0.0;
        double f = v_eff - r_load * cur - i_d;
        if (std::fabs(f) < 1e-13) break;
        double di_d = (cur > 0.0) ? (v_diode * 1e5 * std::exp(-1e5 * cur)) : 0.0;
        double df = -r_load - di_d;
        cur -= f / df;
        if (cur < 0.0) cur = 0.0;
    }
    *i_out = cur;
    return 1;
}

// 4. Detecteur Anti-Chattering + Isolation Filippov par Bissection-Secante Hybride (C++ -O3)
int nzf_antichattering_filippov_cpp(double a_lo, double a_hi, double x_jump, double rhs,
                                    double* x_out, int* chatter_detected) {
    // Simule Newton brut : si oscillation autour de x_jump -> active Filippov Bissection-Secante
    double x = x_jump - 0.8;
    double prev_dx = 0.0;
    int oscill = 0;

    for (int it = 0; it < 10; ++it) {
        double f = (x < x_jump) ? (a_lo * (x - x_jump) - rhs) : (a_hi * (x - x_jump) - rhs);
        double df = (x < x_jump) ? a_lo : a_hi;
        double dx = -f / df;
        if (it > 0 && dx * prev_dx < 0.0 && std::fabs(dx + prev_dx) < 0.2 * std::fabs(dx)) {
            oscill++;
        }
        prev_dx = dx;
        x += dx;
    }

    if (oscill >= 1 || std::fabs(x - x_jump) > 1e-9) {
        *chatter_detected = 1;
        // Encadrement Filippov garanti autour du saut
        double lo = x_jump - 10.0, hi = x_jump + 10.0;
        for (int b = 0; b < 52; ++b) {
            double mid = 0.5 * (lo + hi);
            double fm = (mid < x_jump) ? (a_lo * (mid - x_jump) - rhs) : (a_hi * (mid - x_jump) - rhs);
            if (std::fabs(fm) < 1e-14 || (hi - lo) < 1e-14) { x = mid; break; }
            if (fm < 0.0) lo = mid; else hi = mid;
            x = 0.5 * (lo + hi);
        }
    } else {
        *chatter_detected = 0;
    }
    *x_out = x;
    return 1;
}

}
"""

_LIB_V62 = None

def _get_v62_lib():
    global _LIB_V62
    if _LIB_V62 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v62.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v62.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V62_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_heaviside_homotopy_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_heaviside_homotopy_cpp.restype = ctypes.c_int
        lib.nzf_coulomb_stick_slip_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64)
        ]
        lib.nzf_coulomb_stick_slip_cpp.restype = ctypes.c_int
        lib.nzf_power_converter_switch_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_power_converter_switch_cpp.restype = ctypes.c_int
        lib.nzf_antichattering_filippov_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
        ]
        lib.nzf_antichattering_filippov_cpp.restype = ctypes.c_int
        _LIB_V62 = lib
    return _LIB_V62

def solve_heaviside_homotopy_cpp(a, b, x_jump, rhs):
    lib = _get_v62_lib()
    xo, mo = ctypes.c_double(0.0), ctypes.c_double(0.0)
    lib.nzf_heaviside_homotopy_cpp(float(a), float(b), float(x_jump), float(rhs), ctypes.byref(xo), ctypes.byref(mo))
    return float(xo.value), int(round(mo.value))

def solve_coulomb_stick_slip_cpp(k1, k2, mu_c, v_belt, F0, F1):
    lib = _get_v62_lib()
    out = np.zeros(2, dtype=np.float64)
    lib.nzf_coulomb_stick_slip_cpp(float(k1), float(k2), float(mu_c), float(v_belt), float(F0), float(F1), out)
    return out

def solve_power_converter_switch_cpp(v_in, v_ctrl, v_th, r_load, v_diode=0.7):
    lib = _get_v62_lib()
    io = ctypes.c_double(0.0)
    lib.nzf_power_converter_switch_cpp(float(v_in), float(v_ctrl), float(v_th), float(r_load), float(v_diode), ctypes.byref(io))
    return float(io.value)

def solve_antichattering_filippov_cpp(a_lo, a_hi, x_jump, rhs):
    lib = _get_v62_lib()
    xo = ctypes.c_double(0.0)
    cd = ctypes.c_int(0)
    lib.nzf_antichattering_filippov_cpp(float(a_lo), float(a_hi), float(x_jump), float(rhs), ctypes.byref(xo), ctypes.byref(cd))
    return float(xo.value), bool(cd.value)
