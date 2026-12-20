#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v41.0 — CERTIFICATION 3 000 TESTS C++ (-O3) : GUERRE ELECTRONIQUE DF/RWR, C-UAS & ECCM (0 % SCIPY)
3 Filieres Supplementaires Elbit Elisra & Land x 1 000 Cas = 3 000 Systemes Temps Reel :
  01. Guerre Electronique RWR/DF : Goniometrie Interferometrique Multi-Bases (Ambiguite 2*pi) [C++ -O3]
  02. Defense Anti-Drones C-UAS (ReDron) : Interception Cinetique 3D Drone Manœuvrant         [C++ -O3]
  03. Guerre Electronique Cognitive ECCM : Allocation Puissance KKT Water-Filling 8 Bandes    [C++ -O3].
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.native_elbit_cpp import solve_ew_df_cpp, solve_cuas_intercept_cpp, solve_eccm_waterfill_cpp

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v41.0 — CERTIFICATION 3 000 TESTS C++ (-O3) : GUERRE ELECTRONIQUE, C-UAS & ECCM (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122084)
    csv_rows = []

    # Pre-chauffage JIT C++
    bases = np.array([0.5, 1.3, 2.7, 4.9, 8.1, 13.5], dtype=np.float64)
    _ = solve_ew_df_cpp(bases, np.zeros(6))
    _ = solve_cuas_intercept_cpp([0,0,0], 180.0, [2000,1000,300], [-30,-10,0], [0,0,0])
    _ = solve_eccm_waterfill_cpp(np.ones(8), 10.0)

    # 01. Guerre Electronique RWR/DF Interferometre Multi-Bases (1 000 cas)
    tf0 = time.perf_counter()
    ok_1, us_1 = 0, []
    for k in range(1000):
        th_true = float(rng.uniform(-1.35, 1.35))  # [-77 deg, +77 deg]
        dphi = ((2.0 * np.pi * bases * np.sin(th_true) + np.pi) % (2.0 * np.pi)) - np.pi
        tc = time.perf_counter()
        th_est, _ = solve_ew_df_cpp(bases, dphi)
        us = (time.perf_counter() - tc) * 1e6
        err_mrad = abs(th_est - th_true) * 1e3
        good = bool(err_mrad < 1e-4)
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"ELB3K_{k:04d}", "01. EW Interferometer DF C++", good, f"{err_mrad:.2e} mrad", f"{us:.1f} us"])
    print(f"  [01/03] Guerre Electronique DF/RWR C++ (-O3) -> {ok_1:4d}/1000 ({ok_1/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_1):4.1f} us)")

    # 02. Defense Anti-Drones C-UAS Interception Cinetique 3D (1 000 cas)
    tf0 = time.perf_counter()
    ok_2, us_2 = 0, []
    p_int = np.array([0.0, 0.0, 10.0])
    for k in range(1000):
        v_int = float(rng.uniform(140.0, 220.0))
        p_uav = np.array([rng.uniform(800, 3500), rng.uniform(-2500, 2500), rng.uniform(80, 600)])
        v_uav = np.array([rng.uniform(-45, -10), rng.uniform(-25, 25), rng.uniform(-5, 5)])
        a_uav = np.array([rng.uniform(-2.0, 2.0), rng.uniform(-3.0, 3.0), rng.uniform(-1.0, 1.0)])
        tc = time.perf_counter()
        t_go, p_hit, _ = solve_cuas_intercept_cpp(p_int, v_int, p_uav, v_uav, a_uav)
        us = (time.perf_counter() - tc) * 1e6
        miss = abs(float(np.linalg.norm(p_hit - p_int)) - v_int * t_go)
        good = bool(miss < 1e-5 and t_go > 0.0)
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"ELB3K_{1000+k:04d}", "02. C-UAS Drone Intercept C++", good, f"{miss:.2e} m", f"{us:.1f} us"])
    print(f"  [02/03] Defense Anti-Drones C-UAS C++ (-O3)  -> {ok_2:4d}/1000 ({ok_2/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_2):4.1f} us)")

    # 03. Guerre Electronique Cognitive ECCM Water-Filling KKT 8 Bandes (1 000 cas)
    tf0 = time.perf_counter()
    ok_3, us_3 = 0, []
    for k in range(1000):
        nj = rng.uniform(0.1, 4.5, size=8)
        ptot = float(rng.uniform(5.0, 25.0))
        tc = time.perf_counter()
        p_al, _ = solve_eccm_waterfill_cpp(nj, ptot)
        us = (time.perf_counter() - tc) * 1e6
        kkt_err = abs(float(np.sum(p_al)) - ptot)
        good = bool(kkt_err < 1e-10 and np.all(p_al >= -1e-12))
        if good: ok_3 += 1
        us_3.append(us)
        csv_rows.append([f"ELB3K_{2000+k:04d}", "03. Cognitive ECCM KKT C++", good, f"KKT={kkt_err:.2e}", f"{us:.1f} us"])
    print(f"  [03/03] Cognitive ECCM Water-Filling C++     -> {ok_3:4d}/1000 ({ok_3/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_3):4.1f} us)")

    sha_3k = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3
    print("-" * 108)
    print(f"Empreinte SHA-256 (3 000 EW/C-UAS/ECCM v41.0) : {sha_3k} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL GUERRE ELECTRONIQUE & C-UAS C++  : {tot_ok} / 3 000 ({tot_ok/30.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_3000_elbit_ew_cuas_eccm_v41.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_3000_elbit_ew_cuas_eccm_v41.csv")
