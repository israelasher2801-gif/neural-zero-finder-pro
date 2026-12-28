#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v101.0 — NONLINEAR MECHANICS, POST-BUCKLING, SIGNORINI KKT CONTACT, PLASTICITY & TRANSONIC FLOW SOLVER (C++ -O3, 80-BIT, 0 % SCIPY)
"""

import os, ctypes, tempfile, subprocess

_CPP_V101_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

int nzf_mech_euler_post_buckling_cpp(double lambda_load, double* theta_out) {
    long double lam = (long double)lambda_load;
    auto fL = [&](long double th) -> long double {
        return std::sinl(th) - lam * th * std::cosl(th);
    };
    long double lo = 1e-9L, hi = 1.570796326794896619231321691639751442L - 1e-9L;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    *theta_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_mech_signorini_contact_kkt_cpp(double k1, double k3, double F_ext, double g0, double* u_out) {
    long double c1 = (long double)k1;
    long double c3 = (long double)k3;
    long double Fe = (long double)F_ext;
    long double gL = (long double)g0;
    auto fFree = [&](long double u) -> long double {
        return c1 * u + c3 * u * u * u - Fe;
    };
    if (fFree(gL) >= 0.0L) {
        *u_out = (double)gL;
        return 1;
    }
    long double lo = gL, hi = std::max(gL + 1.0L, std::cbrtl(std::fabsl(Fe) / c3) + std::fabsl(Fe) / c1 + 2.0L);
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fFree(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *u_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_mech_von_mises_plasticity_cpp(double sig_trial, double G_mod, double sig_y0, double Q_inf, double b_voce, double* dp_out) {
    long double st = (long double)sig_trial;
    long double G3 = 3.0L * (long double)G_mod;
    long double sy = (long double)sig_y0;
    long double Qi = (long double)Q_inf;
    long double bv = (long double)b_voce;
    if (st <= sy) { *dp_out = 0.0; return 1; }
    auto fL = [&](long double dp) -> long double {
        long double arg = std::min(60.0L, bv * dp);
        return st - G3 * dp - sy - Qi * (-std::expm1l(-arg));
    };
    long double lo = 0.0L, hi = (st - sy) / G3 + 1e-9L;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *dp_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_aero_normal_shock_mach_cpp(double gamma_gas, double P2_P1, double* M1_out) {
    long double g = (long double)gamma_gas;
    long double pr = (long double)P2_P1;
    auto fL = [&](long double M) -> long double {
        return 1.0L + (2.0L * g / (g + 1.0L)) * (M * M - 1.0L) - pr;
    };
    long double lo = 1.0L, hi = std::sqrtl((pr - 1.0L) * (g + 1.0L) / (2.0L * g) + 1.0L) + 1.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * hi) break;
    }
    *M1_out = (double)(0.5L * (lo + hi));
    return 1;
}

}
"""

_LIB_V101 = None

def _get_v101_lib():
    global _LIB_V101
    if _LIB_V101 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v101.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v101.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V101_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_mech_euler_post_buckling_cpp.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_mech_euler_post_buckling_cpp.restype = ctypes.c_int
        lib.nzf_mech_signorini_contact_kkt_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_mech_signorini_contact_kkt_cpp.restype = ctypes.c_int
        lib.nzf_mech_von_mises_plasticity_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_mech_von_mises_plasticity_cpp.restype = ctypes.c_int
        lib.nzf_aero_normal_shock_mach_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_aero_normal_shock_mach_cpp.restype = ctypes.c_int
        _LIB_V101 = lib
    return _LIB_V101

def solve_mech_euler_buckling_cpp(lambda_load):
    lib = _get_v101_lib()
    to = ctypes.c_double(0.0)
    lib.nzf_mech_euler_post_buckling_cpp(float(lambda_load), ctypes.byref(to))
    return float(to.value)

def solve_mech_signorini_kkt_cpp(k1, k3, F_ext, g0):
    lib = _get_v101_lib()
    uo = ctypes.c_double(0.0)
    lib.nzf_mech_signorini_contact_kkt_cpp(float(k1), float(k3), float(F_ext), float(g0), ctypes.byref(uo))
    return float(uo.value)

def solve_mech_von_mises_cpp(sig_trial, G_mod, sig_y0, Q_inf, b_voce):
    lib = _get_v101_lib()
    do = ctypes.c_double(0.0)
    lib.nzf_mech_von_mises_plasticity_cpp(float(sig_trial), float(G_mod), float(sig_y0), float(Q_inf), float(b_voce), ctypes.byref(do))
    return float(do.value)

def solve_aero_normal_shock_cpp(gamma_gas, P2_P1):
    lib = _get_v101_lib()
    mo = ctypes.c_double(0.0)
    lib.nzf_aero_normal_shock_mach_cpp(float(gamma_gas), float(P2_P1), ctypes.byref(mo))
    return float(mo.value)
