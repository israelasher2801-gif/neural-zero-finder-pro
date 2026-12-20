#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v60.0-beta (DEMO 101) — COPILOTE NEURONAL QUANTIFIE C++ (-O3) ANTI-DIVERGENCE (4 000 TESTS, 0 % SCIPY)
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.hybrid_neural_cpp import infer_neural_singularity_pilot_cpp, solve_hybrid_neural_singular_cpp

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v60.0-beta (DEMO 101) — COPILOTE NEURONAL QUANTIFIE C++ (-O3) ANTI-DIVERGENCE (4 000 TESTS)")
    print("=" * 108)
    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122102)
    summary_rows, tot_pass = [], 0

    _ = infer_neural_singularity_pilot_cpp(np.zeros(6))
    _ = solve_hybrid_neural_singular_cpp(28.0, 1e16, 100.0, 1e16)

    # 01. Detection Precoce de Singularite par Copilote Neuronal C++ (2 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(2000):
        is_sing = bool(rng.integers(0, 2))
        if is_sing:
            feat = np.array([15.0, 15.0, 1e-7, 8.5, -0.9, 32.0])
        else:
            feat = np.array([0.5, 1.0, 0.8, 0.5, 0.9, 2.0])
        tc = time.perf_counter(); sp, _ = infer_neural_singularity_pilot_cpp(feat); us_l.append((time.perf_counter() - tc) * 1e6)
        if (sp > 0.5) == is_sing: ok += 1
    tot_pass += ok; summary_rows.append(["01. Neural Singularity Early-Warning", ok, 2000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/02] Detection Precoce Singularite (MLP C++) -> {ok:4d}/2000 ({ok/20.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Solveur Hybride Neuronal-ExactAD sur Chocs 10^17 & Raideur exp(34x) (2 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(2000):
        ks = float(rng.uniform(24.0, 34.0))
        cs = float(10.0 ** rng.uniform(13.0, 17.0))
        xr = np.array([rng.uniform(0.65, 0.92), rng.uniform(0.5, 4.0)])
        r0, r1 = np.exp(ks * xr[0]) - 1.0 + xr[1], cs * (xr[0]**2 + xr[1]**2)
        tc = time.perf_counter(); xe, sa = solve_hybrid_neural_singular_cpp(ks, cs, r0, r1); us_l.append((time.perf_counter() - tc) * 1e6)
        if np.linalg.norm(xe - xr) < 1e-10 and sa > 0.5: ok += 1
    tot_pass += ok; summary_rows.append(["02. Hybrid Neural-ExactAD Solver", ok, 2000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/02] Solveur Hybride Neuronal-ExactAD 10^17  -> {ok:4d}/2000 ({ok/20.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_101 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 108)
    print(f"Empreinte SHA-256 (Demo 101 v60.0-beta)         : {sha_101} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 101 (HYBRID NEURAL C++ -O3)   : {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)
    with open("resultats_4000_hybrid_neural_singularity_pilot_v60.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "passed", "total", "median_latency"]); w.writerows(summary_rows)
