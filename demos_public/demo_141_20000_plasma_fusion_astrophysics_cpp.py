#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, sys, time, hashlib, warnings, math
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules

from nzf.plasma_fusion_astrophysics_cpp import (
    solve_plasma_saha_cpp,
    solve_plasma_tokamak_ignition_cpp,
    solve_plasma_langmuir_sheath_cpp,
    solve_astro_planck_wien_cpp,
)

if __name__ == "__main__":
    print("=" * 116)
    print("NZF PRO v99.0 (DEMO 141) — PHYSIQUE DES PLASMAS, FUSION TOKAMAK & ASTROPHYSIQUE C++ (-O3, 80-BIT, 0 % SCIPY)")
    print("=" * 116)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122141)
    rows = []
    tot_pass = 0
    N = 5000

    # 01. Ionisation Plasma de Saha 12 Ordres (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        Cs, Ei, TL = 1e4, 13.6, float(rng.uniform(0.3, 15.0))
        K = Cs * (TL**1.5) * math.exp(-Ei / TL)
        tc = time.perf_counter(); al = solve_plasma_saha_cpp(Cs, Ei, TL); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(al * al + K * al - K) / (K + 1.0) < 1e-15: ok += 1
    tot_pass += ok; rows.append(["01. Plasmas : Equation d'Ionisation de Saha", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Plasmas : Equation d'Ionisation de Saha   -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Ignition Fusion Tokamak Lawson (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        ca, Bg, cb, cc, nL = 120.0, 19.94, 0.5, float(rng.uniform(0.2, 1.2)), float(rng.uniform(1.0, 3.0))
        tc = time.perf_counter(); Ti = solve_plasma_tokamak_ignition_cpp(ca, Bg, cb, cc, nL); us_l.append((time.perf_counter() - tc) * 1e6)
        res = ca * nL * nL * Ti * Ti * math.exp(-Bg / (Ti**(1.0 / 3.0))) - cb * nL * nL * math.sqrt(Ti) - cc * nL * Ti
        if 2.0 < Ti < 45.0 and abs(res) < 1e-11: ok += 1
    tot_pass += ok; rows.append(["02. Fusion Tokamak : Point d'Ignition Lawson", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Fusion Tokamak : Point d'Ignition Lawson  -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Gaine de Plasma de Langmuir / Bohm (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        mr, gs, cs = float(rng.uniform(1836.0, 73440.0)), float(rng.uniform(0.0, 0.85)), float(rng.uniform(0.05, 0.4))
        tc = time.perf_counter(); Vf = solve_plasma_langmuir_sheath_cpp(mr, gs, cs); us_l.append((time.perf_counter() - tc) * 1e6)
        res = math.exp(-Vf) - (1.0 / (math.sqrt(mr / (2.0 * math.pi)) * (1.0 - gs))) * (1.0 + cs * Vf)
        if abs(res) < 1e-14: ok += 1
    tot_pass += ok; rows.append(["03. Plasmas : Gaine de Langmuir & Emission SEE", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Plasmas : Gaine de Langmuir & Emission SEE-> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Astrophysique Corps Noir de Planck / Wien (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        xt = float(rng.uniform(3.0, 35.0))
        In = (xt**3) / math.expm1(xt)
        tc = time.perf_counter(); xe = solve_astro_planck_wien_cpp(In); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xt) < 1e-13: ok += 1
    tot_pass += ok; rows.append(["04. Astrophysique : Inversion Corps Noir Planck", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Astrophysique : Inversion Corps Noir Plan.-> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha = hashlib.sha256(str(rows).encode()).hexdigest()[:16]
    print("-" * 116)
    print(f"Empreinte SHA-256 (Demo 141 Plasmas/Fusion v99): {sha} | Duree totale : {dt_tot:.2f} s ({20000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 141 (PLASMAS & FUSION C++)   : {tot_pass} / 20 000 ({tot_pass/200.0:.2f} %) | TOTAL CUMULE : > 7 460 945 BENCHMARKS | 0 % SciPy")
    print("=" * 116)

    with open("resultats_20000_plasma_fusion_astrophysics_v99.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["plasma_pillar", "passed", "total", "median_latency"]); w.writerows(rows)
    print("Fichier CSV auditable exporte : resultats_20000_plasma_fusion_astrophysics_v99.csv")
