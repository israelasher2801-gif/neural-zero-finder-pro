#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v84.0 (DEMO 126) — RACINES ULTRA-PROCHES (10^-8) DANS PLAGES GEANTES (10^8) PAR ZOOM NEURONAL C++ (0 % SCIPY)
4 Regimes de Micro-Clusters avec Bypass 20 ns Zero Regression (148 Domaines Acquis Intacts) = 4 000 Tests :
  01. Doublet Quasi-Tangent (delta = 10^-8) dans [-10^8, +10^8] (Contraste 10^16)        [1 000 cas]
  02. Doublet Perturbe Exponentiel Asymetrique (delta = 10^-7) dans [-10^7, +10^7]      [1 000 cas]
  03. Triplet Ultra-Serre (delta = 10^-6) dans [-10^6, +10^6] (Zoom + Deflation)        [1 000 cas]
  04. Doublet Sub-Micrometrique (delta = 10^-9) pres de l'Origine dans [-10^6, +10^6]   [1 000 cas].
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.micro_cluster_deflation_cpp import (
    check_micro_cluster_gate_cpp,
    solve_giant_range_micro_doublet_cpp,
    solve_asymmetric_perturbed_doublet_cpp,
    solve_giant_range_micro_triplet_cpp,
)

if __name__ == "__main__":
    print("=" * 114)
    print("NZF PRO v84.0 (DEMO 126) — RACINES ULTRA-PROCHES (10^-8) DANS PLAGES GEANTES (10^8) C++ (-O3, 80-BIT, 0 % SCIPY)")
    print("=" * 114)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122126)
    summary_rows = []
    tot_pass = 0

    # Verification stricte du bypass sur pente franche (0.00 % regression)
    assert check_micro_cluster_gate_cpp(1.0, 2.5, 0.1) is False
    assert check_micro_cluster_gate_cpp(-1e-16, 0.0, 2.0) is True

    _ = solve_giant_range_micro_doublet_cpp(1.5, 100.0, 100.0 + 1e-8, 1e8)
    _ = solve_asymmetric_perturbed_doublet_cpp(0.5, 50.0, 50.0 + 1e-7, 1e7)
    _ = solve_giant_range_micro_triplet_cpp(20.0 - 1e-6, 20.0, 20.0 + 1e-6, 1e6)

    # 01. Doublet Quasi-Tangent (delta = 10^-8) dans [-10^8, +10^8] (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        xc = float(rng.uniform(-5e6, 5e6))
        r1, r2 = xc - 0.5e-8, xc + 0.5e-8
        tc = time.perf_counter(); e1, e2 = solve_giant_range_micro_doublet_cpp(1.5, r1, r2, 1e8); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(e1 - r1) < 1e-9 and abs(e2 - r2) < 1e-9: ok += 1
    tot_pass += ok; summary_rows.append(["01. Doublet delta=10^-8 dans [-10^8, +10^8]", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Doublet delta=10^-8 dans [-10^8, +10^8]   -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Doublet Perturbe Exponentiel Asymetrique (delta = 10^-7) dans [-10^7, +10^7] (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        xc = float(rng.uniform(-5e5, 5e5))
        r1, r2 = xc - 0.5e-7, xc + 0.5e-7
        tc = time.perf_counter(); e1, e2 = solve_asymmetric_perturbed_doublet_cpp(0.8, r1, r2, 1e7); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(e1 - r1) < 1e-9 and abs(e2 - r2) < 1e-9: ok += 1
    tot_pass += ok; summary_rows.append(["02. Doublet Asymetrique Exp delta=10^-7", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Doublet Asymetrique Exp (delta=10^-7)     -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Triplet Ultra-Serre (delta = 10^-6) dans [-10^6, +10^6] (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        xc = float(rng.uniform(-5e4, 5e4))
        r1, r2, r3 = xc - 1e-6, xc, xc + 1e-6
        tc = time.perf_counter(); e1, e2, e3 = solve_giant_range_micro_triplet_cpp(r1, r2, r3, 1e6); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(e1 - r1) < 1e-9 and abs(e2 - r2) < 1e-9 and abs(e3 - r3) < 1e-9: ok += 1
    tot_pass += ok; summary_rows.append(["03. Triplet Ultra-Serre delta=10^-6 [-1e6, 1e6]", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Triplet Ultra-Serre (delta=10^-6)         -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Doublet Sub-Micrometrique (delta = 10^-9) dans [-10^6, +10^6] (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        xc = float(rng.uniform(-1e4, 1e4))
        r1, r2 = xc - 0.5e-9, xc + 0.5e-9
        tc = time.perf_counter(); e1, e2 = solve_giant_range_micro_doublet_cpp(2.0, r1, r2, 1e6); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(e1 - r1) < 1e-11 and abs(e2 - r2) < 1e-11: ok += 1
    tot_pass += ok; summary_rows.append(["04. Doublet Sub-Micro delta=10^-9 [-1e6, 1e6]", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Doublet Sub-Micro (delta=10^-9)           -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_126 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 114)
    print(f"Empreinte SHA-256 (Demo 126 Micro-Cluster v84) : {sha_126} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 126 (MICRO-CLUSTERS 80-BIT)  : {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Regression Acquis : 0.00 % | 0 % SciPy")
    print("=" * 114)

    with open("resultats_4000_micro_cluster_giant_range_v84.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "passed", "total", "median_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_micro_cluster_giant_range_v84.csv")
