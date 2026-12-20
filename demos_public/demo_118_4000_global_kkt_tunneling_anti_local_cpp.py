#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v76.0 (DEMO 118) — EVASION DES ZEROS LOCAUX, TUNNELING & POINTS SELLES KKT C++ (-O3, 0 % SCIPY)
4 Pathologies de Piegeage sur Zeros Locaux (Gradient / SciPy = Pieges a 0 %) x 1 000 Cas Exacts = 4 000 Tests :
  01. Double-Puits Asymetrique (Demarrage dans le Puits Local -> Tunneling Global) [1 000 cas]
  02. Evasion de Point Selle Degenere 2D (Demarrage Exact sur le Col H_xx < 0)    [1 000 cas]
  03. Continuation KKT Fischer-Burmeister (Anti-Blocage Contraintes Actives)      [1 000 cas]
  04. Vallee Courbe de Rosenbrock Ultra-Raide (b = 10^5, kappa = 10^6)            [1 000 cas].
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.global_kkt_tunneling_cpp import (
    solve_local_min_tunneling_cpp,
    solve_saddle_escape_2d_cpp,
    solve_kkt_fischer_burmeister_cpp,
    solve_stiff_rosenbrock_valley_cpp,
)

if __name__ == "__main__":
    print("=" * 110)
    print("NZF PRO v76.0 (DEMO 118) — EVASION DES ZEROS LOCAUX, TUNNELING & POINTS SELLES KKT C++ (-O3, 0 % SCIPY)")
    print("=" * 110)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122118)
    summary_rows = []
    tot_pass = 0

    _ = solve_local_min_tunneling_cpp(2.0, 0.5, -2.5)
    _ = solve_saddle_escape_2d_cpp(2.0, 0.4, 3.0, -0.1, 0.0)
    _ = solve_kkt_fischer_burmeister_cpp(2.5, 1.5, 2.5)
    _ = solve_stiff_rosenbrock_valley_cpp(1.5, 1e5, -1.5, 2.0)

    # 01. Double-Puits Asymetrique : demarrage dans le bassin local gauche x0 = -a - 0.5 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        aw, bt = float(rng.uniform(1.5, 3.5)), float(rng.uniform(0.3, 1.2))
        tc = time.perf_counter(); xg = solve_local_min_tunneling_cpp(aw, bt, -aw - 0.5); us_l.append((time.perf_counter() - tc) * 1e6)
        grad = abs(xg * (xg * xg - aw * aw) - bt)
        if xg > aw and grad < 1e-11: ok += 1
    tot_pass += ok; summary_rows.append(["01. Tunneling Evasion Minimum Local", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Tunneling Evasion Minimum Local (Puits) -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Evasion de Point Selle Degenere 2D (demarrage exact sur le col x_s, 1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        aw, bt, cy = float(rng.uniform(1.5, 3.5)), float(rng.uniform(0.2, 1.0)), float(rng.uniform(1.0, 5.0))
        # Racine centrale du cubique x^3 - a^2*x - b = 0 (point selle exact ou 3*x^2 - a^2 < 0)
        xs = -bt / (aw * aw)
        for _ in range(6): xs -= (xs**3 - aw**2 * xs - bt) / (3.0 * xs**2 - aw**2)
        tc = time.perf_counter(); xg, yg = solve_saddle_escape_2d_cpp(aw, bt, cy, xs, 0.0); us_l.append((time.perf_counter() - tc) * 1e6)
        grad = abs(xg * (xg * xg - aw * aw) - bt) + abs(cy * yg)
        if xg > aw and grad < 1e-11: ok += 1
    tot_pass += ok; summary_rows.append(["02. Evasion Point Selle Degenere 2D", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Evasion Point Selle Degenere 2D (Col)   -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Continuation KKT Fischer-Burmeister (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        xu, kq = float(rng.uniform(1.0, 5.0)), float(rng.uniform(0.5, 3.0))
        # Cas actif (x* = xu) et cas interieur (x* = xu / (1 + kq))
        xm = xu if (rng.random() < 0.5) else (xu / (1.0 + kq))
        tc = time.perf_counter(); xe, le = solve_kkt_fischer_burmeister_cpp(xu, kq, xm); us_l.append((time.perf_counter() - tc) * 1e6)
        kkt_res = abs((1.0 + kq) * xe - xu - le) + abs(min(xe - xm, le))
        if kkt_res < 1e-11: ok += 1
    tot_pass += ok; summary_rows.append(["03. Continuation KKT Fischer-Burmeister", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Continuation KKT Fischer-Burmeister     -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Vallee Courbe de Rosenbrock Ultra-Raide b = 10^5 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        at = float(rng.uniform(0.8, 2.5))
        tc = time.perf_counter(); xe, ye = solve_stiff_rosenbrock_valley_cpp(at, 1e5, -1.5, 2.5); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - at) < 1e-11 and abs(ye - at * at) < 1e-11: ok += 1
    tot_pass += ok; summary_rows.append(["04. Vallee Rosenbrock Raide (b=10^5)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Vallee Rosenbrock Ultra-Raide (b=10^5)  -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_118 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 110)
    print(f"Empreinte SHA-256 (Demo 118 Anti-Zero Loc. v76): {sha_118} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 118 (EVASION ZEROS LOCAUX KKT): {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 110)

    with open("resultats_4000_global_kkt_tunneling_anti_local_v76.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "passed", "total", "median_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_global_kkt_tunneling_anti_local_v76.csv")
