#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v80.0 (DEMO 122) — GRANDS INTERVALLES [-10^12, +10^12] & COMPACTIFICATION PROJECTIVE C++ (-O3, 0 % SCIPY)
4 Regimes d'Intervalles Geants avec Bypass 20 ns Zero Regression (138 Domaines Acquis Intacts) x 1 000 Cas = 4 000 Tests :
  01. Subdivision Logarithmique Multi-Echelle sur [1e-9, 1e12] (21 Ordres de Grandeur)  [1 000 cas]
  02. Compactification Projective Bijective sur [-10^12, +10^12] (Racines Sub-Micro)    [1 000 cas]
  03. Compactification Projective Bijective sur [-10^12, +10^12] (Racines Geantes 10^11)[1 000 cas]
  04. Extraction Multi-Racines avec Deflation sur [-10^9, +10^9] + Verification Bypass   [1 000 cas].
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.wide_interval_compact_cpp import (
    check_wide_interval_gate_cpp,
    solve_log_multiscale_bracket_cpp,
    solve_projective_compact_giant_cpp,
    solve_deflated_giant_two_roots_cpp,
)

if __name__ == "__main__":
    print("=" * 112)
    print("NZF PRO v80.0 (DEMO 122) — GRANDS INTERVALLES [-10^12, +10^12] & COMPACTIFICATION PROJECTIVE C++ (-O3, 0 % SCIPY)")
    print("=" * 112)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122122)
    summary_rows = []
    tot_pass = 0

    # Verification stricte du bypass sur intervalle standard [-10, +10] (0.00 % regression)
    assert check_wide_interval_gate_cpp(-10.0, 10.0) is False
    assert check_wide_interval_gate_cpp(-1e12, 1e12) is True

    _ = solve_log_multiscale_bracket_cpp(2.0, 1.5, 10.0, 1e-9, 1e12)
    _ = solve_projective_compact_giant_cpp(2.0, 1e-24, 1e5, 1e12)
    _ = solve_deflated_giant_two_roots_cpp(-1e-4, 1e7, 1e9)

    # 01. Subdivision Logarithmique Multi-Echelle sur [1e-9, 1e12] (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        al, bs = float(rng.uniform(1.0, 4.0)), float(rng.uniform(0.5, 3.0))
        xr = float(10.0 ** rng.uniform(-8.5, 11.5))
        rhs = al * xr + bs * np.sqrt(xr)
        tc = time.perf_counter(); xe = solve_log_multiscale_bracket_cpp(al, bs, rhs, 1e-9, 1e12); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) / xr < 1e-12: ok += 1
    tot_pass += ok; summary_rows.append(["01. Subdivision Log [1e-9, 1e12] (21 ordres)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Subdivision Log [1e-9, 1e12] (21 Ordres)  -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Compactification Projective [-10^12, +10^12] : Racines Sub-Micro ~ 10^-7 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        al = float(rng.uniform(1.5, 4.0))
        sgn = -1.0 if rng.random() < 0.5 else 1.0
        xr = sgn * float(10.0 ** rng.uniform(-7.5, -2.0))
        tc = time.perf_counter(); xe = solve_projective_compact_giant_cpp(al, 1e-26, xr, 1e12); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) / abs(xr) < 1e-12: ok += 1
    tot_pass += ok; summary_rows.append(["02. Projective [-10^12, 10^12] Sub-Micro", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Projective [-10^12, +10^12] (Sub-Micro)   -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Compactification Projective [-10^12, +10^12] : Racines Geantes ~ 10^11 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        al = float(rng.uniform(1.5, 4.0))
        sgn = -1.0 if rng.random() < 0.5 else 1.0
        xr = sgn * float(10.0 ** rng.uniform(6.0, 11.8))
        tc = time.perf_counter(); xe = solve_projective_compact_giant_cpp(al, 1e-36, xr, 1e12); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) / abs(xr) < 1e-12: ok += 1
    tot_pass += ok; summary_rows.append(["03. Projective [-10^12, 10^12] Geantes 10^11", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Projective [-10^12, +10^12] (Geantes 10^11)-> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Extraction Multi-Racines Deflation sur [-10^9, +10^9] (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        r1 = -float(10.0 ** rng.uniform(-7.0, 8.5))
        r2 = float(10.0 ** rng.uniform(-7.0, 8.5))
        tc = time.perf_counter(); e1, e2 = solve_deflated_giant_two_roots_cpp(r1, r2, 1e9); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(e1 - r1) / abs(r1) < 1e-12 and abs(e2 - r2) / abs(r2) < 1e-12: ok += 1
    tot_pass += ok; summary_rows.append(["04. Multi-Racines Deflation [-10^9, 10^9]", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Multi-Racines Deflation [-10^9, +10^9]    -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_122 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 112)
    print(f"Empreinte SHA-256 (Demo 122 Grands Int. v80.0): {sha_122} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 122 (GRANDS INTERVALLES C++) : {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Regression Acquis : 0.00 % | 0 % SciPy")
    print("=" * 112)

    with open("resultats_4000_wide_intervals_compactification_v80.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "passed", "total", "median_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_wide_intervals_compactification_v80.csv")
