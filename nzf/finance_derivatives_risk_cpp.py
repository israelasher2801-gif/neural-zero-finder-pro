#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v95.0 — QUANTITATIVE FINANCE, DEEP-OTM IMPLIED VOLATILITY, MERTON CREDIT & CVAR SOLVER (C++ -O3, 80-BIT, 0 % SCIPY)
"""

import os, ctypes, tempfile, subprocess

_CPP_V95_SRC = r"""
#include <cmath>
#include <algorithm>

extern "C" {

static inline long double norm_cdf_80(long double x) {
    return 0.5L * std::erfcl(-x * 0.707106781186547524400844362104849039L);
}

// 1. Volatilite Implicite Black-Scholes en Aile Profonde (Deep-OTM / Vega ~ 10^-16) :
// C_BS(sigma) = S*Phi(d1) - K*exp(-r*T)*Phi(d2) = C_mkt -> sigma in [1e-4, 8.0]
int nzf_fin_implied_vol_deep_otm_cpp(double S, double K, double r, double T, double C_mkt, double* sigma_out) {
    long double SL = (long double)S;
    long double KL = (long double)K;
    long double rL = (long double)r;
    long double TL = (long double)T;
    long double Cm = (long double)C_mkt;
    long double sqrtT = std::sqrtl(TL);
    long double discK = KL * std::expl(-rL * TL);
    long double logSK = std::logl(SL / KL);

    auto bsL = [&](long double sig) -> long double {
        long double s_sqT = sig * sqrtT;
        long double d1 = (logSK + (rL + 0.5L * sig * sig) * TL) / s_sqT;
        long double d2 = d1 - s_sqT;
        return SL * norm_cdf_80(d1) - discK * norm_cdf_80(d2) - Cm;
    };
    long double lo = 1e-5L, hi = 8.0L;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (bsL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *sigma_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 2. Taux Actuariel (YTM / IRR) sur Obligation Longue Maturite (N = 100 periodes, r in [-0.45, +5.0]) :
// sum_{t=1..N} coupon / (1+r)^t + face / (1+r)^N = price -> r
int nzf_fin_long_bond_ytm_cpp(double coupon, double face, int n_periods, double price, double* ytm_out) {
    long double cL = (long double)coupon;
    long double fL = (long double)face;
    long double pL = (long double)price;
    auto pvL = [&](long double r) -> long double {
        long double sum = 0.0L;
        long double inv1pr = 1.0L / (1.0L + r);
        long double disc = 1.0L;
        for (int t = 1; t <= n_periods; ++t) {
            disc *= inv1pr;
            sum += cL * disc;
        }
        sum += fL * disc;
        return sum - pL;
    };
    long double lo = -0.45L, hi = 5.0L;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (pvL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    *ytm_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 3. Modele Structurel de Credit de Merton (Valeur Actifs V_A pres du Seuil de Defaut D) :
// E = V_A * Phi(d1) - D * exp(-r*T) * Phi(d2) -> V_A
int nzf_fin_merton_credit_assets_cpp(double E_eq, double D_debt, double r, double T, double sigma_A, double* VA_out) {
    long double EL = (long double)E_eq;
    long double DL = (long double)D_debt;
    long double rL = (long double)r;
    long double TL = (long double)T;
    long double sig = (long double)sigma_A;
    long double sqrtT = std::sqrtl(TL);
    long double s_sqT = sig * sqrtT;
    long double discD = DL * std::expl(-rL * TL);

    auto eqL = [&](long double VA) -> long double {
        long double d1 = (std::logl(VA / DL) + (rL + 0.5L * sig * sig) * TL) / s_sqT;
        long double d2 = d1 - s_sqT;
        return VA * norm_cdf_80(d1) - discD * norm_cdf_80(d2) - EL;
    };
    long double lo = 1e-6L * DL, hi = EL + DL * 2.0L + 10.0L;
    for (int it = 0; it < 95; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (eqL(mid) < 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L * (hi + 1.0L)) break;
    }
    *VA_out = (double)(0.5L * (lo + hi));
    return 1;
}

// 4. Allocation Optimale sous Penalite de Queue Epaisse CVaR / Tail-Risk KKT :
// mu - gamma * w - kappa_tail * w^3 / sqrt(1 + w^2) = lambda_budget -> w_opt
int nzf_fin_cvar_tail_allocation_cpp(double mu_ret, double gamma_risk, double kappa_tail, double lambda_b, double* w_out) {
    long double mu = (long double)mu_ret;
    long double gm = (long double)gamma_risk;
    long double kp = (long double)kappa_tail;
    long double lb = (long double)lambda_b;
    auto kktL = [&](long double w) -> long double {
        return mu - gm * w - kp * (w * w * w) / std::sqrtl(1.0L + w * w) - lb;
    };
    long double lo = -20.0L, hi = 20.0L;
    for (int it = 0; it < 90; ++it) {
        long double mid = 0.5L * (lo + hi);
        if (kktL(mid) > 0.0L) lo = mid; else hi = mid;
        if ((hi - lo) <= 1e-17L) break;
    }
    *w_out = (double)(0.5L * (lo + hi));
    return 1;
}

}
"""

_LIB_V95 = None

def _get_v95_lib():
    global _LIB_V95
    if _LIB_V95 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v95.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v95.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V95_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_fin_implied_vol_deep_otm_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_fin_implied_vol_deep_otm_cpp.restype = ctypes.c_int
        lib.nzf_fin_long_bond_ytm_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_fin_long_bond_ytm_cpp.restype = ctypes.c_int
        lib.nzf_fin_merton_credit_assets_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_fin_merton_credit_assets_cpp.restype = ctypes.c_int
        lib.nzf_fin_cvar_tail_allocation_cpp.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_fin_cvar_tail_allocation_cpp.restype = ctypes.c_int
        _LIB_V95 = lib
    return _LIB_V95

def solve_fin_implied_vol_cpp(S, K, r, T, C_mkt):
    lib = _get_v95_lib()
    so = ctypes.c_double(0.0)
    lib.nzf_fin_implied_vol_deep_otm_cpp(float(S), float(K), float(r), float(T), float(C_mkt), ctypes.byref(so))
    return float(so.value)

def solve_fin_long_bond_ytm_cpp(coupon, face, n_periods, price):
    lib = _get_v95_lib()
    yo = ctypes.c_double(0.0)
    lib.nzf_fin_long_bond_ytm_cpp(float(coupon), float(face), int(n_periods), float(price), ctypes.byref(yo))
    return float(yo.value)

def solve_fin_merton_credit_cpp(E_eq, D_debt, r, T, sigma_A):
    lib = _get_v95_lib()
    vo = ctypes.c_double(0.0)
    lib.nzf_fin_merton_credit_assets_cpp(float(E_eq), float(D_debt), float(r), float(T), float(sigma_A), ctypes.byref(vo))
    return float(vo.value)

def solve_fin_cvar_allocation_cpp(mu_ret, gamma_risk, kappa_tail, lambda_b):
    lib = _get_v95_lib()
    wo = ctypes.c_double(0.0)
    lib.nzf_fin_cvar_tail_allocation_cpp(float(mu_ret), float(gamma_risk), float(kappa_tail), float(lambda_b), ctypes.byref(wo))
    return float(wo.value)
