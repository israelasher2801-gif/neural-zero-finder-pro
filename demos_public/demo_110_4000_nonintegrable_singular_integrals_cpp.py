#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v68.0 (DEMO 110) — EQUATIONS INTEGRALES NON INTEGRABLES (CAUCHY P.V., HADAMARD & NEURAL ORDER PILOT)
4 Familles Non Integrables (Quadratures Standard = NaN / Inf = 0 %) x 1 000 Cas Exacts = 4 000 Tests (0 % SciPy) :
  01. Copilote Neuronal C++ Classification Ordre Non Integrable (alpha >= 1) [1 000 cas]
  02. Equation Integrale Singuliere de Cauchy P.V. int_{-1}^1 phi(t)/(t-x) dt [1 000 cas]
  03. Partie Finie d'Hadamard int_0^1 f(t)/t^alpha dt (alpha in [1.2, 1.85])   [1 000 cas]
  04. Queue Infinie Non Integrable int_0^{+inf} (1+x*t)^(-p) dt + exp(k*x)  [1 000 cas].
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.singular_integrals_cpp import (
    classify_singular_integral_neural_cpp,
    solve_cauchy_pv_integral_cpp,
    solve_hadamard_finite_part_cpp,
    solve_nonintegrable_tail_cpp,
)

if __name__ == "__main__":
    print("=" * 110)
    print("NZF PRO v68.0 (DEMO 110) — EQUATIONS NON INTEGRABLES (CAUCHY P.V., HADAMARD & NEURAL PILOT C++ -O3, 0 % SCIPY)")
    print("=" * 110)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122110)
    summary_rows = []
    tot_pass = 0

    _ = classify_singular_integral_neural_cpp(1e6, 1e4, 10.0)
    _ = solve_cauchy_pv_integral_cpp(1.5, -2.0, 0.5)
    _ = solve_hadamard_finite_part_cpp(1.45, 2.0)
    _ = solve_nonintegrable_tail_cpp(0.6, 5.0, 10.0)

    # 01. Copilote Neuronal C++ Classification Ordre Singularite Non Integrable (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for k in range(1000):
        reg_true = k % 3
        if reg_true == 0:
            al = float(rng.uniform(0.2, 0.85))
        elif reg_true == 1:
            al = float(rng.uniform(0.96, 1.03))
        else:
            al = float(rng.uniform(1.15, 2.2))
        tc = time.perf_counter(); ae, rg = classify_singular_integral_neural_cpp(10.0**(4*al), 10.0**(3*al), 10.0); us_l.append((time.perf_counter() - tc) * 1e6)
        if rg == reg_true and abs(ae - al) < 1e-8: ok += 1
    tot_pass += ok; summary_rows.append(["01. Neural Singularity Order Pilot", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Copilote Neuronal Ordre Singularite       -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Equation Integrale Singuliere de Cauchy P.V. (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        cc = float(rng.uniform(0.5, 3.0))
        knl = float(rng.uniform(-4.0, -0.5))
        xr = float(rng.uniform(-0.85, 0.85))
        rhs = 2.0 * cc * xr + (1.0 + cc * xr * xr) * np.log((1.0 - xr) / (1.0 + xr)) + knl * xr**3
        tc = time.perf_counter(); xe = solve_cauchy_pv_integral_cpp(cc, knl, rhs); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-10: ok += 1
    tot_pass += ok; summary_rows.append(["02. Cauchy Principal Value Integral", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Integrale Singuliere de Cauchy P.V.       -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Partie Finie d'Hadamard t^(-alpha) avec alpha in [1.2, 1.85] (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        al = float(rng.uniform(1.2, 1.85))
        xr = float(rng.uniform(0.5, 4.0))
        rhs = 1.0 / (1.0 - al) + xr / (2.0 - al) + 0.5 * xr**2 / (3.0 - al)
        tc = time.perf_counter(); xe, det = solve_hadamard_finite_part_cpp(al, rhs); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-10 and det: ok += 1
    tot_pass += ok; summary_rows.append(["03. Hadamard Finite-Part Non-Integrable", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Partie Finie Hadamard (Non Integrable)    -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Queue Infinie Non Integrable int_0^{inf} (1+x*t)^(-p) dt + exp(k*x) (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        pe = float(rng.uniform(0.3, 0.85))
        ks = float(rng.uniform(3.0, 8.0))
        xr = float(rng.uniform(0.2, 1.2))
        rhs = 1.0 / (xr * (1.0 - pe)) + np.exp(ks * xr)
        tc = time.perf_counter(); xe = solve_nonintegrable_tail_cpp(pe, ks, rhs); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-10: ok += 1
    tot_pass += ok; summary_rows.append(["04. Non-Integrable Infinite Tail", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Queue Infinie Non Integrable (0 < p < 1)  -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_110 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 110)
    print(f"Empreinte SHA-256 (Demo 110 Non-Integrable v68) : {sha_110} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 110 (NON-INTEGRABLE / HADAMARD) : {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 110)

    with open("resultats_4000_nonintegrable_singular_integrals_v68.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "passed", "total", "median_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_nonintegrable_singular_integrals_v68.csv")
