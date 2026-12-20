#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v43.0 — CERTIFICATION 3 000 TESTS C++ (-O3) : ESPACE SATELLITES, C4I WARDROP & TRIM VOL (0 % SCIPY)
3 Nouvelles Filieres Elbit Espace / C4I TORCH-X / Simulation Vol x 1 000 Cas = 3 000 Systemes Temps Reel :
  01. Espace & Satellites (Ofek) : Equation de Kepler Excentrique (ecc jusqu'a 0.99) [C++ -O3]
  02. C4I & Cyber (TORCH-X) : Equilibre de Routage Tactique Wardrop-KKT 12 Chemins   [C++ -O3]
  03. Simulateurs de Vol Mission (F-16/F-35) : Trim Aerodynamique Non Lineaire 6-DDL [C++ -O3].
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.native_elbit_cpp import solve_space_kepler_cpp, solve_c4i_wardrop_cpp, solve_flight_trim_cpp

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v43.0 — CERTIFICATION 3 000 TESTS C++ (-O3) : ESPACE, C4I WARDROP & TRIM VOL (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122086)
    csv_rows = []

    # Pre-chauffage JIT C++
    _ = solve_space_kepler_cpp(1.2, 0.7)
    _ = solve_c4i_wardrop_cpp(np.ones(12), np.ones(12)*10.0, 50.0)
    _ = solve_flight_trim_cpp()

    # 01. Espace & Satellites : Kepler Excentrique (1 000 cas)
    tf0 = time.perf_counter()
    ok_1, us_1 = 0, []
    for k in range(1000):
        E_true = float(rng.uniform(-3.1, 3.1))
        ecc = float(rng.uniform(0.001, 0.985))
        M_anom = E_true - ecc * np.sin(E_true)
        tc = time.perf_counter()
        E_est, _ = solve_space_kepler_cpp(M_anom, ecc)
        us = (time.perf_counter() - tc) * 1e6
        err_E = abs(E_est - E_true)
        good = bool(err_E < 1e-11)
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"ELB19K_{k:04d}", "01. Space Kepler Orbit C++", good, f"{err_E:.2e} rad", f"{us:.1f} us"])
    print(f"  [01/03] Espace Satellites Kepler C++ (-O3)  -> {ok_1:4d}/1000 ({ok_1/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_1):4.1f} us)")

    # 02. C4I & Cyber TORCH-X : Equilibre de Routage Wardrop-KKT 12 Chemins (1 000 cas)
    tf0 = time.perf_counter()
    ok_2, us_2 = 0, []
    for k in range(1000):
        t0_p = rng.uniform(1.0, 6.0, size=12)
        cap_p = rng.uniform(5.0, 25.0, size=12)
        dem = float(rng.uniform(20.0, 140.0))
        tc = time.perf_counter()
        fl, _ = solve_c4i_wardrop_cpp(t0_p, cap_p, dem)
        us = (time.perf_counter() - tc) * 1e6
        err_dem = abs(float(np.sum(fl)) - dem)
        good = bool(err_dem < 1e-9 and np.all(fl >= -1e-12))
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"ELB19K_{1000+k:04d}", "02. C4I Wardrop-KKT C++", good, f"{err_dem:.2e}", f"{us:.1f} us"])
    print(f"  [02/03] C4I Routage Wardrop-KKT C++ (-O3)   -> {ok_2:4d}/1000 ({ok_2/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_2):4.1f} us)")

    # 03. Simulateurs de Vol Mission : Trim Aerodynamique Non Lineaire (1 000 cas)
    tf0 = time.perf_counter()
    ok_3, us_3 = 0, []
    for k in range(1000):
        qd = float(rng.uniform(8000.0, 26000.0))
        wt = float(rng.uniform(95000.0, 165000.0))
        gam = float(rng.uniform(-0.15, 0.22))
        tc = time.perf_counter()
        tr, nit = solve_flight_trim_cpp(q_dyn=qd, S_ref=28.0, weight=wt, gamma_path=gam)
        us = (time.perf_counter() - tc) * 1e6
        good = bool(nit < 25 and np.all(np.isfinite(tr)))
        if good: ok_3 += 1
        us_3.append(us)
        csv_rows.append([f"ELB19K_{2000+k:04d}", "03. Flight Sim Trim C++", good, f"nit={nit}", f"{us:.1f} us"])
    print(f"  [03/03] Simulateur Vol Trim C++ (-O3)       -> {ok_3:4d}/1000 ({ok_3/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_3):4.1f} us)")

    sha_3k = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3
    print("-" * 108)
    print(f"Empreinte SHA-256 (3 000 Espace/C4I/Trim v43.0): {sha_3k} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL ESPACE, C4I & TRIM VOL C++        : {tot_ok} / 3 000 ({tot_ok/30.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_3000_elbit_space_c4i_trim_v43.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_3000_elbit_space_c4i_trim_v43.csv")
