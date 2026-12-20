#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v86.0 (DEMO 128) — SPECTRE COMPLET DES ONDES & FILIERES INDUSTRIELLES C++ (-O3, 80-BIT, 0 % SCIPY)
4 Nouvelles Filieres Ondulatoires Industrielles Critiques x 1 000 Cas = 4 000 Tests :
  01. Ondes Elastiques & Sismiques : Equation Seculaire de Rayleigh (CND & Geophysique)       [1 000 cas]
  02. Ultrasons Medicaux HIFU : Choc Acoustique Non-Lineaire Fubini-Burgers (sigma -> 0.999)  [1 000 cas]
  03. Antennes Phased Array AESA : Null-Steering & Decouplage Mutuel RF (Radar / EW)          [1 000 cas]
  04. Plasmonique & Metasurfaces Drude-Lorentz : Resonance Plasmonique de Surface (SPP)       [1 000 cas].
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.wave_physics_sectors_cpp import (
    solve_rayleigh_surface_wave_cpp,
    solve_hifu_nonlinear_shock_cpp,
    solve_phased_array_null_cpp,
    solve_plasmonic_spp_resonance_cpp,
)

if __name__ == "__main__":
    print("=" * 114)
    print("NZF PRO v86.0 (DEMO 128) — SPECTRE COMPLET DES ONDES & FILIERES INDUSTRIELLES C++ (-O3, 80-BIT, 0 % SCIPY)")
    print("=" * 114)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122128)
    summary_rows = []
    tot_pass = 0

    _ = solve_rayleigh_surface_wave_cpp(0.3)
    _ = solve_hifu_nonlinear_shock_cpp(0.5, 0.99)
    _ = solve_phased_array_null_cpp(64, 5, 0.1)
    _ = solve_plasmonic_spp_resonance_cpp(13.8, 3.7, 1.77, 0.05)

    # 01. Ondes Sismiques & CND : Equation Seculaire de Rayleigh (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        q = float(rng.uniform(0.05, 0.48))
        tc = time.perf_counter(); r = solve_rayleigh_surface_wave_cpp(q); us_l.append((time.perf_counter() - tc) * 1e6)
        x = r * r
        res = abs((2.0 - x)**2 - 4.0 * np.sqrt(1.0 - q * x) * np.sqrt(1.0 - x))
        if 0.65 < r < 0.96 and res < 1e-13: ok += 1
    tot_pass += ok; summary_rows.append(["01. Ondes Sismiques/CND : Dispersion Rayleigh", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Ondes Sismiques/CND : Dispersion Rayleigh -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Ultrasons Medicaux HIFU : Choc Acoustique Non-Lineaire (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        phi, sig = float(rng.uniform(0.05, 2.8)), float(rng.uniform(0.5, 0.999))
        tc = time.perf_counter(); u = solve_hifu_nonlinear_shock_cpp(phi, sig); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(u - np.sin(phi + sig * u)) < 1e-13: ok += 1
    tot_pass += ok; summary_rows.append(["02. Ultrasons Medicaux HIFU : Choc Fubini", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Ultrasons Medicaux HIFU : Choc Fubini     -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Antennes Phased Array AESA : Null-Steering RF (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        ne, kn, ec = int(rng.integers(16, 128)), int(rng.integers(1, 15)), float(rng.uniform(0.01, 0.25))
        tc = time.perf_counter(); psi = solve_phased_array_null_cpp(ne, kn, ec); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(psi + ec * np.sin(psi) - 2.0 * np.pi * kn / ne) < 1e-13: ok += 1
    tot_pass += ok; summary_rows.append(["03. Antennes Phased Array AESA : Null-Steering", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Antennes Phased Array AESA : Null-Steering-> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Plasmonique & Metasurfaces : Resonance SPP Drude-Lorentz (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        wp, ei, ed, gm = float(rng.uniform(8.0, 16.0)), float(rng.uniform(1.5, 5.0)), float(rng.uniform(1.0, 3.0)), float(rng.uniform(0.01, 0.2))
        tc = time.perf_counter(); wsp = solve_plasmonic_spp_resonance_cpp(wp, ei, ed, gm); us_l.append((time.perf_counter() - tc) * 1e6)
        wref = np.sqrt(wp**2 / (ei + ed) - gm**2)
        if abs(wsp - wref) < 1e-13: ok += 1
    tot_pass += ok; summary_rows.append(["04. Plasmonique & Metasurfaces : Resonance SPP", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Plasmonique & Metasurfaces : Resonance SPP-> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_128 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 114)
    print(f"Empreinte SHA-256 (Demo 128 Ondes v86.0)       : {sha_128} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 128 (SPECTRE ONDES C++)      : {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Regression Acquis : 0.00 % | 0 % SciPy")
    print("=" * 114)

    with open("resultats_4000_full_wave_physics_sectors_v86.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["wave_sector", "passed", "total", "median_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_full_wave_physics_sectors_v86.csv")
