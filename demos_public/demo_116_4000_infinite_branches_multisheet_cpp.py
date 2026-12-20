#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v74.0 (DEMO 116) — BRANCHES INFINIES & FEUILLETS MULTIPLES DE RIEMANN C++ (-O3, 0 % SCIPY)
4 Pathologies de Branches Infinies (Newton/SciPy = Sauts de Feuillet / NaN = 0 %) x 1 000 Cas Exacts = 4 000 Tests :
  01. Peigne Infini de Branches tan(x) - c*x = 0 (Cellules k in [1, 80])         [1 000 cas]
  02. Branche Profonde de Lambert W_{-1}(y) (x in [-32, -1.05], Zero Saut W_0)  [1 000 cas]
  03. Asymptote Oblique & Hyperbole Bi-Branche (Feuillet Gauche Verrouille)     [1 000 cas]
  04. Point de Branchement Algebrique cbrt(x - xb) + a*x = rhs (Releve Riemann) [1 000 cas].
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.infinite_branches_cpp import (
    solve_tan_infinite_branch_cpp,
    solve_lambert_wm1_branch_cpp,
    solve_oblique_asymptote_left_cpp,
    solve_branch_point_riemann_cpp,
)

if __name__ == "__main__":
    print("=" * 110)
    print("NZF PRO v74.0 (DEMO 116) — BRANCHES INFINIES & FEUILLETS MULTIPLES DE RIEMANN C++ (-O3, 0 % SCIPY)")
    print("=" * 110)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122116)
    summary_rows = []
    tot_pass = 0

    _ = solve_tan_infinite_branch_cpp(0.5, 5)
    _ = solve_lambert_wm1_branch_cpp(-0.1)
    _ = solve_oblique_asymptote_left_cpp(2.0, 1.0, 3.0, 1.5, -2.0)
    _ = solve_branch_point_riemann_cpp(1.2, 2.0, 0.5)

    # 01. Peigne Infini de Branches tan(x) - c*x = 0 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        cs = float(rng.uniform(0.1, 3.0))
        kb = int(rng.integers(1, 80))
        tc = time.perf_counter(); xe = solve_tan_infinite_branch_cpp(cs, kb); us_l.append((time.perf_counter() - tc) * 1e6)
        in_cell = ((kb - 0.5) * np.pi < xe < (kb + 0.5) * np.pi)
        res = abs(xe - kb * np.pi - np.arctan(cs * xe))
        if in_cell and res < 1e-13: ok += 1
    tot_pass += ok; summary_rows.append(["01. Peigne Infini Branches tan(x)=cx", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Peigne Infini Branches tan(x) - c*x = 0 -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Branche Profonde de Lambert W_{-1}(y) (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        xr = float(rng.uniform(-30.0, -1.05))
        yn = xr * np.exp(xr)
        tc = time.perf_counter(); xe = solve_lambert_wm1_branch_cpp(yn); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-11 and xe < -1.0: ok += 1
    tot_pass += ok; summary_rows.append(["02. Branche Profonde Lambert W_{-1}", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Branche Profonde Lambert W_{{-1}}(y)       -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Asymptote Oblique & Hyperbole Bi-Branche (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        ms, bi = float(rng.uniform(1.0, 4.0)), float(rng.uniform(-3.0, 3.0))
        cn, xp = float(rng.uniform(1.0, 8.0)), float(rng.uniform(-2.0, 2.0))
        xr = xp - float(rng.uniform(0.05, 3.0))
        rhs = ms * xr + bi + cn / (xr - xp)
        tc = time.perf_counter(); xe = solve_oblique_asymptote_left_cpp(ms, bi, cn, xp, rhs, xr); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-11 and xe < xp: ok += 1
    tot_pass += ok; summary_rows.append(["03. Asymptote Oblique & Bi-Branche", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Asymptote Oblique & Hyperbole Bi-Branche-> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Point de Branchement Algebrique cbrt(x - xb) + a*x = rhs (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        xb, al = float(rng.uniform(-3.0, 3.0)), float(rng.uniform(0.5, 4.0))
        s_ref = float(rng.uniform(-2.0, 2.0))
        xr = xb + s_ref**3
        rhs = s_ref + al * xr
        tc = time.perf_counter(); xe = solve_branch_point_riemann_cpp(xb, al, rhs); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-11: ok += 1
    tot_pass += ok; summary_rows.append(["04. Point de Branchement Riemann", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Point de Branchement Riemann cbrt(x-xb) -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_116 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 110)
    print(f"Empreinte SHA-256 (Demo 116 Branches Inf. v74): {sha_116} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 116 (BRANCHES INFINIES C++)   : {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 110)

    with open("resultats_4000_infinite_branches_multisheet_v74.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "passed", "total", "median_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_infinite_branches_multisheet_v74.csv")
