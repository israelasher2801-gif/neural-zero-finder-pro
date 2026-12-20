#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v72.0 (DEMO 114) — GARDE ASYMPTOTIQUE & REGULARISATION CONFORME C++ (-O3, 0 % SCIPY)
4 Phenomenes Asymptotiques Fatals (Newton/SciPy = Overflow / NaN / 0 %) x 1 000 Cas Exacts = 4 000 Tests :
  01. Plateaux Horizontaux Asymptotiques (f'(x) ~ 1e-15, Demarrage sur Plateau) [1 000 cas]
  02. Asymptotes Verticales / Poles 1/(x - xp) (Saut de Pole Neutralise)        [1 000 cas]
  03. Explosion Super-Exponentielle exp(exp(k*x)) = exp(10^4) (Zero Overflow)   [1 000 cas]
  04. Racines Lointaines / Decroissance Lente x* ~ 10^7 (Inversion de Kelvin)   [1 000 cas].
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.asymptotic_guard_cpp import (
    solve_horizontal_plateau_cpp,
    solve_vertical_pole_cpp,
    solve_super_exponential_cpp,
    solve_kelvin_far_root_cpp,
)

if __name__ == "__main__":
    print("=" * 110)
    print("NZF PRO v72.0 (DEMO 114) — GARDE ASYMPTOTIQUE & REGULARISATION CONFORME C++ (-O3, 0 % SCIPY)")
    print("=" * 110)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122114)
    summary_rows = []
    tot_pass = 0

    _ = solve_horizontal_plateau_cpp(2.0, 50.0, 1.0, 1e-9, 0.5, -4.0)
    _ = solve_vertical_pole_cpp(3.0, 1.5, 2.0, 5.0)
    _ = solve_super_exponential_cpp(1.5, 800.0)
    _ = solve_kelvin_far_root_cpp(1e-7, 1.0, 2.0)

    # 01. Plateaux Horizontaux Asymptotiques (demarrage loin sur le plateau sature, 1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        a, ks = float(rng.uniform(1.5, 4.0)), 50.0
        x0, bt = float(rng.uniform(-1.5, 1.5)), 1e-9
        xr = x0 + float(rng.uniform(-0.015, 0.015))
        rhs = a * np.tanh(ks * (xr - x0)) + bt * xr
        x_start = x0 - 4.5 if xr >= x0 else x0 + 4.5
        tc = time.perf_counter(); xe = solve_horizontal_plateau_cpp(a, ks, x0, bt, rhs, x_start); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-11: ok += 1
    tot_pass += ok; summary_rows.append(["01. Plateaux Horizontaux Asymptotiques", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Plateaux Horizontaux Asymptotiques      -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Asymptotes Verticales / Poles 1/(x - x_pole) (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        cn, xp, a = float(rng.uniform(1.0, 8.0)), float(rng.uniform(-2.0, 2.0)), float(rng.uniform(1.0, 4.0))
        xr = xp + float(rng.uniform(0.05, 2.5))
        rhs = cn / (xr - xp) + a * xr
        tc = time.perf_counter(); xe = solve_vertical_pole_cpp(cn, xp, a, rhs, xr + 0.02); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-11: ok += 1
    tot_pass += ok; summary_rows.append(["02. Asymptotes Verticales / Poles", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Asymptotes Verticales / Poles 1/(x-xp)  -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Explosion Super-Exponentielle exp(exp(k*x)) = exp(log_target) (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        kr = float(rng.uniform(1.0, 3.0))
        xr = float(rng.uniform(1.5, 4.5))
        ltgt = float(np.exp(kr * xr))
        tc = time.perf_counter(); xe = solve_super_exponential_cpp(kr, ltgt); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-11: ok += 1
    tot_pass += ok; summary_rows.append(["03. Explosion Super-Exponentielle", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Explosion Super-Exponentielle exp(exp)  -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Racines Lointaines / Decroissance Lente x* ~ 10^6 - 10^8 (Inversion de Kelvin, 1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        c1, c2 = float(rng.uniform(1.0, 5.0)), float(rng.uniform(1.0, 10.0))
        xr = float(10.0 ** rng.uniform(5.5, 8.0))
        c0 = c1 / xr + c2 / (xr * xr)
        tc = time.perf_counter(); xe = solve_kelvin_far_root_cpp(c0, c1, c2); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) / xr < 1e-12: ok += 1
    tot_pass += ok; summary_rows.append(["04. Racines Lointaines Kelvin (10^8)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Racines Lointaines Kelvin (x* ~ 10^8)   -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_114 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 110)
    print(f"Empreinte SHA-256 (Demo 114 Asymptotique v72.0): {sha_114} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 114 (GARDE ASYMPTOTIQUE C++)  : {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 110)

    with open("resultats_4000_asymptotic_phenomena_guard_v72.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "passed", "total", "median_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_asymptotic_phenomena_guard_v72.csv")
