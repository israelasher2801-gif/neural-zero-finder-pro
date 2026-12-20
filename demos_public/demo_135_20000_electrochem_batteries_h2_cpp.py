#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules

from nzf.electrochem_batteries_h2_cpp import (
    solve_echem_butler_volmer_cpp,
    solve_echem_lfp_ocv_cpp,
    solve_echem_pem_electrolyzer_cpp,
    solve_echem_dendrite_cpp,
)

if __name__ == "__main__":
    print("=" * 116)
    print("NZF PRO v93.0 (DEMO 135) — ELECTROCHIMIE, BATTERIES 10C (-30 C) & HYDROGENE VERT PEM/SOEC C++ (-O3, 0 % SCIPY)")
    print("=" * 116)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122135)
    rows = []
    tot_pass = 0
    N = 5000

    # 01. Butler-Volmer Asymetrique Charge 10C a -30 C (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        i0, aa, ac, fT = float(rng.uniform(0.05, 0.5)), 0.55, 0.45, 47.7
        eta_t = float(rng.uniform(-0.6, 0.6))
        J_app = i0 * (np.exp(aa * fT * eta_t) - np.exp(-ac * fT * eta_t))
        tc = time.perf_counter(); eta_e = solve_echem_butler_volmer_cpp(i0, aa, ac, fT, J_app); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(eta_e - eta_t) < 1e-13: ok += 1
    tot_pass += ok; rows.append(["01. Batteries 10C (-30 C) : Butler-Volmer", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Batteries 10C (-30 C) : Butler-Volmer     -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Inversion OCV LFP / Silicium Plateau Ultra-Plat (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        U0, fT, om, ds = 3.35, 38.9, 0.02, 0.005
        th_t = float(rng.uniform(0.01, 0.99))
        Vt = U0 - (1.0 / fT) * np.log(th_t / (1.0 - th_t)) - om * (1.0 - 2.0 * th_t) - ds * np.tanh(40.0 * (th_t - 0.5))
        tc = time.perf_counter(); th_e = solve_echem_lfp_ocv_cpp(U0, fT, om, ds, Vt); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(th_e - th_t) < 1e-12: ok += 1
    tot_pass += ok; rows.append(["02. Batteries LFP/Si : Inversion OCV Plateau", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Batteries LFP/Si : Inversion OCV Plateau  -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Electrolyseur Hydrogene Vert PEM/SOEC Diphasique (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        Er, ro, kb, bt, j0 = 1.23, 0.15, 0.25, 0.06, 1e-3
        jt = float(rng.uniform(0.1, 3.8))
        Vs = Er + ro * jt / ((1.0 - kb * jt)**1.5) + bt * np.log1p(jt / j0)
        tc = time.perf_counter(); je = solve_echem_pem_electrolyzer_cpp(Er, ro, kb, bt, j0, Vs); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(je - jt) < 1e-13: ok += 1
    tot_pass += ok; rows.append(["03. Hydrogene Vert PEM/SOEC : Surtension Bulles", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Hydrogene Vert PEM/SOEC : Surtension Bulles-> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Seuil Critique Dendrite Solid-State (5 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(N):
        cm, ke, al = 2.5, 0.05, 18.0
        et_t = float(rng.uniform(0.01, 0.8))
        rhs = et_t + cm * et_t**3 + ke * np.expm1(al * et_t)
        tc = time.perf_counter(); et_e = solve_echem_dendrite_cpp(cm, ke, al, rhs); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(et_e - et_t) < 1e-13: ok += 1
    tot_pass += ok; rows.append(["04. Solid-State Batteries : Seuil Dendrite Li", ok, N, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Solid-State Batteries : Seuil Dendrite Li -> {ok:4d}/5000 ({ok/50.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha = hashlib.sha256(str(rows).encode()).hexdigest()[:16]
    print("-" * 116)
    print(f"Empreinte SHA-256 (Demo 135 Electrochimie v93) : {sha} | Duree totale : {dt_tot:.2f} s ({20000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 135 (BATTERIES & H2 VERT)    : {tot_pass} / 20 000 ({tot_pass/200.0:.2f} %) | TOTAL CUMULE : > 7 120 945 BENCHMARKS | 0 % SciPy")
    print("=" * 116)

    with open("resultats_20000_electrochem_batteries_h2_v93.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["echem_pillar", "passed", "total", "median_latency"]); w.writerows(rows)
    print("Fichier CSV auditable exporte : resultats_20000_electrochem_batteries_h2_v93.csv")
