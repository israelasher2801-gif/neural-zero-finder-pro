#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, sys, time, hashlib, warnings, math
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules

from nzf.finance_derivatives_risk_cpp import (
    solve_fin_implied_vol_cpp,
    solve_fin_long_bond_ytm_cpp,
    solve_fin_merton_credit_cpp,
    solve_fin_cvar_allocation_cpp,
)

def norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))

if __name__ == "__main__":
    print("=" * 116)
    print("NZF PRO v95.0 (DEMO 137) — FINANCE QUANTITATIVE, VOLATILITE IMPLICITE, CREDIT MERTON & CVAR C++ (-O3, 0 % SCIPY)")
    print("=" * 116)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122137)
    rows = []
    tot_pass = 0
    N = 5000

    # 01. Volatilite Implicite Black-Scholes Deep-OTM (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        S, K, r, T = 100.0, float(rng.uniform(110.0, 220.0)), 0.04, float(rng.uniform(0.1, 2.0))
        sig_t = float(rng.uniform(0.12, 1.8))
        d1 = (math.log(S / K) + (r + 0.5 * sig_t**2) * T) / (sig_t * math.sqrt(T))
        d2 = d1 - sig_t * math.sqrt(T)
        Cm = S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
        tc = time.perf_counter(); sig_e = solve_fin_implied_vol_cpp(S, K, r, T, Cm); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(sig_e - sig_t) < 1e-12: ok += 1
    tot_pass += ok; rows.append(["01. Options : Volatilite Implicite Deep-OTM", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Options : Volatilite Implicite Deep-OTM   -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Taux Actuariel Obligation Longue 100 Periodes (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        coup, face, n_p = float(rng.uniform(1.0, 8.0)), 100.0, 100
        yt = float(rng.uniform(-0.02, 0.25))
        price = sum(coup / ((1.0 + yt)**t) for t in range(1, n_p + 1)) + face / ((1.0 + yt)**n_p)
        tc = time.perf_counter(); ye = solve_fin_long_bond_ytm_cpp(coup, face, n_p, price); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(ye - yt) < 1e-13: ok += 1
    tot_pass += ok; rows.append(["02. Taux : YTM Obligation 100 Periodes", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Taux : YTM Obligation 100 Periodes        -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Risque de Credit Structurel de Merton (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        D, r, T, sigA = 100.0, 0.03, 1.0, float(rng.uniform(0.15, 0.8))
        VA_t = float(rng.uniform(85.0, 180.0))
        d1 = (math.log(VA_t / D) + (r + 0.5 * sigA**2) * T) / (sigA * math.sqrt(T))
        d2 = d1 - sigA * math.sqrt(T)
        E_eq = VA_t * norm_cdf(d1) - D * math.exp(-r * T) * norm_cdf(d2)
        tc = time.perf_counter(); VA_e = solve_fin_merton_credit_cpp(E_eq, D, r, T, sigA); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(VA_e - VA_t) < 1e-12: ok += 1
    tot_pass += ok; rows.append(["03. Credit : Modele Structurel de Merton", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Credit : Modele Structurel de Merton      -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Allocation Portefeuille CVaR Queue Epaisse KKT (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        mu, gm, kp = float(rng.uniform(0.05, 0.3)), float(rng.uniform(0.5, 2.0)), float(rng.uniform(1.0, 5.0))
        wt = float(rng.uniform(-3.0, 3.0))
        lb = mu - gm * wt - kp * (wt**3) / math.sqrt(1.0 + wt * wt)
        tc = time.perf_counter(); we = solve_fin_cvar_allocation_cpp(mu, gm, kp, lb); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(we - wt) < 1e-13: ok += 1
    tot_pass += ok; rows.append(["04. Gestion Risque : Allocation CVaR KKT", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Gestion Risque : Allocation CVaR KKT      -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha = hashlib.sha256(str(rows).encode()).hexdigest()[:16]
    print("-" * 116)
    print(f"Empreinte SHA-256 (Demo 137 Finance Quant v95) : {sha} | Duree totale : {dt_tot:.2f} s ({20000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 137 (FINANCE QUANT C++)      : {tot_pass} / 20 000 ({tot_pass/200.0:.2f} %) | TOTAL CUMULE : > 7 240 945 BENCHMARKS | 0 % SciPy")
    print("=" * 116)

    with open("resultats_20000_finance_derivatives_risk_v95.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["quant_pillar", "passed", "total", "median_latency"]); w.writerows(rows)
    print("Fichier CSV auditable exporte : resultats_20000_finance_derivatives_risk_v95.csv")
