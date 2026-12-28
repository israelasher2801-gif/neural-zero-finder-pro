#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v98.0 — 6G TELECOMS, DESALINATION (IDE), PRECISION HYDRAULICS (NETAFIM), ZK-STARK & POLYMERS SOLVER (C++ -O3, 80-BIT, 0 % SCIPY)
"""

import os, ctypes, tempfile, subprocess

_CPP_V97_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

int nzf_tel_optical_kerr_soliton_cpp(double gamma_nl, double alpha_att, double L_km, double beta_sat, double dphi_target, double* P0_out) {
    long double gm = (long double)gamma_nl;
    long double al = (long double)alpha_att;
    long double LL = (long double)L_km;
    long double bs = (long double)beta_sat;
    long double dp = (long double)dphi_target;
    long double Leff = -std::expm1l(-al * LL) / al;
    auto fL = [&](long double P) -> long double {
        return gm * P * Leff + bs * P * P * P - dp;
    };
    long double lo = 0.0L, hi = dp / (gm * Leff) + 10.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *P0_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_tel_6g_rain_range_cpp(double alpha_rain, double G_link, double* R_out) {
    long double ar = (long double)alpha_rain;
    long double GL = (long double)G_link;
    auto fL = [&](long double R) -> long double {
        return 2.0L * std::logl(R) + ar * R - std::logl(GL);
    };
    long double lo = 1e-6L, hi = std::sqrtl(GL) + 100.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *R_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_desal_reverse_osmosis_cpp(double dP_hyd, double pi0, double km_mass, double Aw_perm, double* Jw_out) {
    long double dP = (long double)dP_hyd;
    long double pi = (long double)pi0;
    long double km = (long double)km_mass;
    long double Aw = (long double)Aw_perm;
    auto fL = [&](long double J) -> long double {
        long double arg = std::min(60.0L, J / km);
        return dP - pi * std::expl(arg) - J / Aw;
    };
    long double lo = 0.0L, hi = std::max(1e-6L, (dP - pi) * Aw + 1.0L);
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *Jw_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_hyd_colebrook_white_cpp(double eps_D, double Re, double* f_out) {
    long double eD = (long double)eps_D;
    long double ReL = (long double)Re;
    auto fL = [&](long double inv_sqrt_f) -> long double {
        return inv_sqrt_f + 2.0L * std::log10l(eD / 3.7L + 2.51L * inv_sqrt_f / ReL);
    };
    long double lo = 1.0L, hi = 50.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * hi) break;
    }
    long double isf = 0.5L * (lo + hi);
    *f_out = (double)(1.0L / (isf * isf));
    return 1;
}

int nzf_crypto_zkstark_queries_cpp(double N_trace, double c_hash, double B_bits, double* k_out) {
    long double NL = (long double)N_trace;
    long double ch = (long double)c_hash;
    long double BL = (long double)B_bits;
    auto fL = [&](long double k) -> long double {
        return k * std::log2l(NL / k) + ch * k * k - BL;
    };
    long double lo = 1.0L, hi = std::min(NL * 0.5L, std::sqrtl(BL / ch) + BL);
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * hi) break;
    }
    *k_out = (double)(0.5L * (lo + hi));
    return 1;
}

int nzf_mat_flory_huggins_cpp(double N_poly, double chi, double dmu_RT, double* phi_out) {
    long double cN = 1.0L - 1.0L / (long double)N_poly;
    long double ch = (long double)chi;
    long double dm = (long double)dmu_RT;
    auto fL = [&](long double phi) -> long double {
        long double om = 1.0L - phi;
        return std::logl(phi) + cN * om + ch * om * om - dm;
    };
    long double lo = 1e-15L, hi = 1.0L - 1e-15L;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (fL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    *phi_out = (double)(0.5L * (lo + hi));
    return 1;
}

}
"""

_LIB_V97 = None

def _get_v97_lib():
    global _LIB_V97
    if _LIB_V97 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v97.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v97.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V97_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_tel_optical_kerr_soliton_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_tel_optical_kerr_soliton_cpp.restype = ctypes.c_int
        lib.nzf_tel_6g_rain_range_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_tel_6g_rain_range_cpp.restype = ctypes.c_int
        lib.nzf_desal_reverse_osmosis_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_desal_reverse_osmosis_cpp.restype = ctypes.c_int
        lib.nzf_hyd_colebrook_white_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_hyd_colebrook_white_cpp.restype = ctypes.c_int
        lib.nzf_crypto_zkstark_queries_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_crypto_zkstark_queries_cpp.restype = ctypes.c_int
        lib.nzf_mat_flory_huggins_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_mat_flory_huggins_cpp.restype = ctypes.c_int
        _LIB_V97 = lib
    return _LIB_V97

def solve_tel_optical_kerr_cpp(gamma_nl, alpha_att, L_km, beta_sat, dphi_target):
    lib = _get_v97_lib()
    po = ctypes.c_double(0.0)
    lib.nzf_tel_optical_kerr_soliton_cpp(float(gamma_nl), float(alpha_att), float(L_km), float(beta_sat), float(dphi_target), ctypes.byref(po))
    return float(po.value)

def solve_tel_6g_rain_range_cpp(alpha_rain, G_link):
    lib = _get_v97_lib()
    ro = ctypes.c_double(0.0)
    lib.nzf_tel_6g_rain_range_cpp(float(alpha_rain), float(G_link), ctypes.byref(ro))
    return float(ro.value)

def solve_desal_ro_cpp(dP_hyd, pi0, km_mass, Aw_perm):
    lib = _get_v97_lib()
    jo = ctypes.c_double(0.0)
    lib.nzf_desal_reverse_osmosis_cpp(float(dP_hyd), float(pi0), float(km_mass), float(Aw_perm), ctypes.byref(jo))
    return float(jo.value)

def solve_hyd_colebrook_cpp(eps_D, Re):
    lib = _get_v97_lib()
    fo = ctypes.c_double(0.0)
    lib.nzf_hyd_colebrook_white_cpp(float(eps_D), float(Re), ctypes.byref(fo))
    return float(fo.value)

def solve_crypto_zkstark_cpp(N_trace, c_hash, B_bits):
    lib = _get_v97_lib()
    ko = ctypes.c_double(0.0)
    lib.nzf_crypto_zkstark_queries_cpp(float(N_trace), float(c_hash), float(B_bits), ctypes.byref(ko))
    return float(ko.value)

def solve_mat_flory_huggins_cpp(N_poly, chi, dmu_RT):
    lib = _get_v97_lib()
    po = ctypes.c_double(0.0)
    lib.nzf_mat_flory_huggins_cpp(float(N_poly), float(chi), float(dmu_RT), ctypes.byref(po))
    return float(po.value)
