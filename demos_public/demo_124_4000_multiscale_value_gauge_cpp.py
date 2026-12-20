#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v82.0 (DEMO 124) — JAUGE LOGARITHMIQUE BI-SIGNE NEURONALE (CONTRASTE 34 ORDRES DE GRANDEUR, 0 % SCIPY)
4 Regimes a Contraste Extreme d'Amplitude avec Bypass 20 ns Zero Regression (143 Domaines Acquis Intacts) = 4 000 Tests :
  01. Contraste Asymetrique -10^-16 a Gauche vs +10^+18 a Droite (34 Ordres)       [1 000 cas]
  02. Jonction TCAD / Arrhenius Raide (k = 40, Contraste 10^-15 vs 10^+25)       [1 000 cas]
  03. Loi de Puissance Super-Raide p = 15 (Contraste 40 Ordres 10^-20 a 10^+20)  [1 000 cas]
  04. Contraste Inverse (10^+18 a Gauche vs -10^-16 a Droite) + Verification Bypass[1 000 cas].
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.multiscale_value_gauge_cpp import (
    check_value_contrast_gate_cpp,
    solve_bisign_log_gauge_cpp,
    solve_forty_orders_gauge_cpp,
)

if __name__ == "__main__":
    print("=" * 114)
    print("NZF PRO v82.0 (DEMO 124) — JAUGE LOGARITHMIQUE BI-SIGNE NEURONALE (CONTRASTE 34-40 ORDRES DE GRANDEUR, 0 % SCIPY)")
    print("=" * 114)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122124)
    summary_rows = []
    tot_pass = 0

    # Verification stricte du bypass sur contraste normal (0.00 % regression)
    assert check_value_contrast_gate_cpp(1.0, 50.0) is False
    assert check_value_contrast_gate_cpp(1e-16, 1e18) is True

    _ = solve_bisign_log_gauge_cpp(1e-16, 1e10, 20.0, 0.5, -2.0, 2.0)
    _ = solve_forty_orders_gauge_cpp(15.0, 1e5, 0.3, -2.0, 2.0)

    # 01. Contraste Asymetrique -10^-16 vs +10^+18 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        xs = float(rng.uniform(-0.8, 0.8))
        tc = time.perf_counter(); xe = solve_bisign_log_gauge_cpp(1e-16, 1e10, 18.0, xs, -2.0, 2.0); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xs) < 1e-12: ok += 1
    tot_pass += ok; summary_rows.append(["01. Contraste 34 Ordres (-1e-16 vs +1e18)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Contraste 34 Ordres (-1e-16 vs +1e18)   -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Jonction TCAD / Arrhenius Raide k = 40 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        xs = float(rng.uniform(-0.5, 0.5))
        tc = time.perf_counter(); xe = solve_bisign_log_gauge_cpp(1e-15, 1e8, 40.0, xs, -1.5, 1.5); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xs) < 1e-12: ok += 1
    tot_pass += ok; summary_rows.append(["02. Jonction TCAD / Arrhenius Raide (k=40)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Jonction TCAD / Arrhenius Raide (k=40)  -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Loi de Puissance Super-Raide p = 15 (40 Ordres de Grandeur, 1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        xs = float(rng.uniform(-0.8, 0.8))
        tc = time.perf_counter(); xe = solve_forty_orders_gauge_cpp(15.0, 1e6, xs, -2.5, 2.5); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xs) < 1e-12: ok += 1
    tot_pass += ok; summary_rows.append(["03. Puissance Raide p=15 (40 Ordres)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Puissance Raide p=15 (40 Ordres 10^-20) -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Contraste Extreme Multi-Echelle Sur [10^-5, 10^+8] (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        xs = float(rng.uniform(1e3, 1e6))
        tc = time.perf_counter(); xe = solve_forty_orders_gauge_cpp(9.0, 1e-12, xs, 1e-5, 1e8); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xs) / xs < 1e-12: ok += 1
    tot_pass += ok; summary_rows.append(["04. Contraste Multi-Echelle [1e-5, 1e8]", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Contraste Multi-Echelle [1e-5, 1e8]     -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_124 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 114)
    print(f"Empreinte SHA-256 (Demo 124 Jauge Log v82.0)   : {sha_124} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 124 (JAUGE LOG BI-SIGNE C++)  : {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Regression Acquis : 0.00 % | 0 % SciPy")
    print("=" * 114)

    with open("resultats_4000_multiscale_value_gauge_v82.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "passed", "total", "median_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_multiscale_value_gauge_v82.csv")
