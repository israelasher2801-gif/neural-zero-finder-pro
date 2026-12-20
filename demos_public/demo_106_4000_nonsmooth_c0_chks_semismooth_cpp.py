#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v64.0 (DEMO 106) — CERTIFICATION 4 000 TESTS DISCONTINUITE DE DERIVEE (C0\\C1) C++ (-O3, 0 % SCIPY)
4 Pathologies Non Lisses x 1 000 Cas Exacts = 4 000 Tests :
  01. Coins Asymetriques CHKS (Pente 1:250, Slope-Cycle Guard)         [1 000 cas]
  02. Derivee Infinie +-inf |x - x0|^alpha * sign(x - x0) (alpha=0.35) [1 000 cas]
  03. Elasto-Plasticite de Prandtl-Reuss (Transition Non C1 au Seuil)   [1 000 cas]
  04. Calibration Multi-Kink Finance 4 Options Couplées (C0\\C1)        [1 000 cas].
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.nonsmooth_c0_cpp import (
    solve_chks_kink_cpp,
    solve_infinite_slope_fractional_cpp,
    solve_elastoplastic_prandtl_reuss_cpp,
    solve_multikink_payoff_calib_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v64.0 (DEMO 106) — DISCONTINUITE DE DERIVEE (C0\\C1) & SEMISMOOTH CHKS C++ (-O3, 0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122106)
    summary_rows = []
    tot_pass = 0

    _ = solve_chks_kink_cpp(0.5, 100.0, 1.0, 0.0)
    _ = solve_infinite_slope_fractional_cpp(0.35, 0.2, 1.5, 0.0)
    _ = solve_elastoplastic_prandtl_reuss_cpp(200.0, 15.0, 0.002, 0.6)
    _ = solve_multikink_payoff_calib_cpp(np.array([80., 95., 110., 125.]), np.array([1., 2., 1.5, 1.]), 45.0)

    # 01. Coins Asymetriques CHKS Pente 1:250 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        slo, shi = float(rng.uniform(0.2, 0.8)), float(rng.uniform(80.0, 200.0))
        xk = float(rng.uniform(-2.0, 2.0))
        tc = time.perf_counter(); xe, _ = solve_chks_kink_cpp(slo, shi, xk, 0.0); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xk) < 1e-10: ok += 1
    tot_pass += ok; summary_rows.append(["01. CHKS Asymmetric Kink (1:250)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Coins Asymetriques CHKS (Pente 1:250)   -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Derivee Infinie +-inf |x - x0|^alpha * sign(x - x0) (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        al = float(rng.uniform(0.25, 0.55))
        xr = float(rng.uniform(-2.0, 2.0))
        tc = time.perf_counter(); xe = solve_infinite_slope_fractional_cpp(al, 0.3, xr, 0.0); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-10: ok += 1
    tot_pass += ok; summary_rows.append(["02. Infinite Slope |x|^alpha (0<a<1)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Derivee Infinie +-inf |x|^alpha (a<1)   -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Elasto-Plasticite Prandtl-Reuss Non C1 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        Eel, Hpl = float(rng.uniform(180.0, 220.0)), float(rng.uniform(5.0, 25.0))
        ey = 0.002
        eps_ref = float(rng.uniform(0.0025, 0.015))
        sig_ext = Eel * eps_ref + Hpl * (eps_ref - ey)
        tc = time.perf_counter(); eps_e = solve_elastoplastic_prandtl_reuss_cpp(Eel, Hpl, ey, sig_ext); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(eps_e - eps_ref) < 1e-10: ok += 1
    tot_pass += ok; summary_rows.append(["03. Prandtl-Reuss Elastoplasticity", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Elasto-Plasticite Prandtl-Reuss (C0\\C1) -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Calibration Multi-Kink Finance 4 Options Couplées (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        strk = np.sort(rng.uniform(70.0, 140.0, size=4))
        wgts = rng.uniform(0.5, 2.5, size=4)
        s_ref = float(rng.uniform(85.0, 155.0))
        pv_tgt = float(np.sum(wgts * np.maximum(0.0, s_ref - strk)))
        tc = time.perf_counter(); s_e = solve_multikink_payoff_calib_cpp(strk, wgts, pv_tgt); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(s_e - s_ref) < 1e-8: ok += 1
    tot_pass += ok; summary_rows.append(["04. Multi-Kink 4-Option Calibration", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Calibration Multi-Kink Finance (4 Opt.) -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_106 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 108)
    print(f"Empreinte SHA-256 (Demo 106 Non-Lisse v64.0)    : {sha_106} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 106 (C0\\C1 SEMISMOOTH CHKS)   : {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_4000_nonsmooth_c0_chks_semismooth_v64.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "passed", "total", "median_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_nonsmooth_c0_chks_semismooth_v64.csv")
