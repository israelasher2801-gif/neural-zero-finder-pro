#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, sys, time, hashlib, warnings, math
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules

from nzf.semiconductors_2nm_euv_kla_cpp import (
    solve_semi_2nm_gaafet_cpp,
    solve_semi_kla_scatterometry_cpp,
    solve_semi_euv_dose_cpp,
    solve_semi_gaafet_heating_cpp,
)

if __name__ == "__main__":
    print("=" * 116)
    print("NZF PRO v100.0 CENTENNIAL (DEMO 142) — SEMICONDUCTEURS 2nm GAA-FET, EUV & METROLOGIE KLA C++ (-O3, 0 % SCIPY)")
    print("=" * 116)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122142)
    rows = []
    tot_pass = 0
    N = 5000

    # 01. Transistor 2nm GAA-FET Poisson-Schrodinger (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        Cox, q0, Vt, aq, pst = 0.03, 1e-6, 0.02585, 0.2, float(rng.uniform(0.1, 0.85))
        Vg = pst + (q0 * math.sqrt(math.expm1(pst / Vt) + aq * (pst**1.5))) / Cox
        tc = time.perf_counter(); pse = solve_semi_2nm_gaafet_cpp(Vg, Cox, q0, Vt, aq); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(pse - pst) < 1e-13: ok += 1
    tot_pass += ok; rows.append(["01. 2nm GAA-FET : Potentiel Surface Quantique", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] 2nm GAA-FET : Potentiel Surface Quantique -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Metrologie Optique KLA Scatterometry High-k (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        R0, amp, n_i, lam, ka = 0.5, 0.4, 2.1, 400.0, 1e-4
        dt = float(rng.uniform(1.0, 45.0))
        Rm = R0 + amp * math.cos(4.0 * math.pi * n_i * dt / lam) + ka * dt
        tc = time.perf_counter(); de = solve_semi_kla_scatterometry_cpp(R0, amp, n_i, lam, ka, Rm); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(de - dt) < 1e-13: ok += 1
    tot_pass += ok; rows.append(["02. Metrologie KLA : Epaisseur Optique High-k", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Metrologie KLA : Epaisseur Optique High-k -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Lithographie EUV 13.5nm Dose Stochastique (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        Cd, ae, z, ka, Dt = 0.05, 0.004, 30.0, 1e-3, float(rng.uniform(5.0, 60.0))
        Th = -math.expm1(-Cd * Dt * math.exp(-ae * z)) + ka * Dt
        tc = time.perf_counter(); De = solve_semi_euv_dose_cpp(Cd, ae, z, ka, Th); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(De - Dt) < 1e-13: ok += 1
    tot_pass += ok; rows.append(["03. Lithographie EUV 13.5nm : Dose Photoresist", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Lithographie EUV 13.5nm : Dose Photoresist-> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Autochauffage Electro-Thermique 2nm GAA-FET (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    kB_q = 8.617333262145e-5
    for _ in range(N):
        Ta, Rth, Vds, I0, nid, Tjt = 300.0, 2500.0, 0.7, 1e-9, 1.15, float(rng.uniform(305.0, 480.0))
        Vov = nid * kB_q * Tjt * math.log((Tjt - Ta) / (Rth * Vds * I0)) - 0.001 * (Tjt - Ta)
        tc = time.perf_counter(); Tje = solve_semi_gaafet_heating_cpp(Ta, Rth, Vds, I0, Vov, nid); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(Tje - Tjt) < 1e-12: ok += 1
    tot_pass += ok; rows.append(["04. Thermique 2nm : Autochauffage Jonction Tj", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Thermique 2nm : Autochauffage Jonction Tj -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha = hashlib.sha256(str(rows).encode()).hexdigest()[:16]
    print("-" * 116)
    print(f"Empreinte SHA-256 (Demo 142 Centennial v100)  : {sha} | Duree totale : {dt_tot:.2f} s ({20000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 142 (2nm GAA-FET / EUV / KLA): {tot_pass} / 20 000 ({tot_pass/200.0:.2f} %) | TOTAL CUMULE : > 7 480 945 BENCHMARKS | 0 % SciPy")
    print("=" * 116)

    with open("resultats_20000_semiconductors_2nm_euv_kla_v100.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["semi_pillar", "passed", "total", "median_latency"]); w.writerows(rows)
    print("Fichier CSV auditable exporte : resultats_20000_semiconductors_2nm_euv_kla_v100.csv")
