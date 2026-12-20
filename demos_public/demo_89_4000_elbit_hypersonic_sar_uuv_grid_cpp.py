#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v46.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : HYPERSONIQUE, RADAR SAR, UUV & MICROGRID (0 % SCIPY)
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.native_elbit_swarm_cpp import (
    solve_hypersonic_intercept_cpp,
    solve_sar_autofocus_cpp,
    solve_underwater_tdoa_cpp,
    solve_tactical_microgrid_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v46.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : HYPERSONIQUE, SAR, UUV & MICROGRID (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122089)
    csv_rows = []

    _ = solve_hypersonic_intercept_cpp([40000, 10000, 35000], [-2800, -500, -100], 2.5, [0, 0, 0], 2400.0)
    _ = solve_sar_autofocus_cpp(np.ones(64, dtype=np.complex128))
    _ = solve_underwater_tdoa_cpp(np.eye(8, 3)*1000, np.zeros(7), [100, 100, -100])
    _ = solve_tactical_microgrid_cpp(np.ones(8), np.ones(8), np.ones(8)*100, 300.0)

    # 01. Interception Planeur Hypersonique Skip-Glide Mach 10 (1 000 cas)
    tf0 = time.perf_counter()
    ok_1, us_1 = 0, []
    p_int = np.array([0.0, 0.0, 0.0])
    for k in range(1000):
        p_hyp = np.array([rng.uniform(35000, 85000), rng.uniform(-25000, 25000), rng.uniform(25000, 48000)])
        v_hyp = np.array([rng.uniform(-3400, -2200), rng.uniform(-600, 600), rng.uniform(-250, -30)])
        ld = float(rng.uniform(1.8, 3.8))
        v_int = float(rng.uniform(2200.0, 3200.0))
        tc = time.perf_counter()
        tg, ph = solve_hypersonic_intercept_cpp(p_hyp, v_hyp, ld, p_int, v_int)
        us = (time.perf_counter() - tc) * 1e6
        miss = abs(float(np.linalg.norm(ph - p_int)) - v_int * tg)
        good = bool(miss < 1e-4 and tg > 0.0)
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"ELB28K_{k:04d}", "01. Hypersonic Intercept C++", good, f"{miss:.2e} m", f"{us:.1f} us"])
    print(f"  [01/04] Interception Hypersonique Mach 10 C++ -> {ok_1:4d}/1000 ({ok_1/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_1):5.1f} us)")

    # 02. Radar SAR / ISAR Phase Gradient Autofocus Complexe (1 000 cas)
    tf0 = time.perf_counter()
    ok_2, us_2 = 0, []
    u_grid = np.linspace(-1.0, 1.0, 64)
    for k in range(1000):
        c2_tr = float(rng.uniform(-1.8, 1.8))
        c3_tr = float(rng.uniform(-0.9, 0.9))
        sig = np.exp(1j * (c2_tr * u_grid**2 + c3_tr * u_grid**3))
        tc = time.perf_counter()
        c_est = solve_sar_autofocus_cpp(sig)
        us = (time.perf_counter() - tc) * 1e6
        err_c = float(np.hypot(c_est[0] - c2_tr, c_est[1] - c3_tr))
        good = bool(err_c < 1e-10)
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"ELB28K_{1000+k:04d}", "02. Radar SAR Autofocus C++", good, f"{err_c:.2e} rad", f"{us:.1f} us"])
    print(f"  [02/04] Radar SAR Phase Autofocus C++ (-O3)  -> {ok_2:4d}/1000 ({ok_2/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_2):5.1f} us)")

    # 03. Localisation Sous-Marine Multi-Statique 3D (8 Bouees TDOA) (1 000 cas)
    tf0 = time.perf_counter()
    ok_3, us_3 = 0, []
    buoys = np.array([
        [0,0,0], [2000,0,0], [0,2000,0], [2000,2000,0],
        [500,500,-50], [1500,500,-50], [500,1500,-50], [1500,1500,-50]
    ], dtype=np.float64)
    for k in range(1000):
        x_tr = np.array([rng.uniform(200, 1800), rng.uniform(200, 1800), rng.uniform(-450, -60)])
        dists = np.linalg.norm(buoys - x_tr[None, :], axis=-1)
        tdoa = dists[1:] - dists[0]
        x_in = x_tr + rng.uniform(-120, 120, size=3)
        tc = time.perf_counter()
        x_est = solve_underwater_tdoa_cpp(buoys, tdoa, x_in)
        us = (time.perf_counter() - tc) * 1e6
        err_u = float(np.linalg.norm(x_est - x_tr))
        good = bool(err_u < 1e-6)
        if good: ok_3 += 1
        us_3.append(us)
        csv_rows.append([f"ELB28K_{2000+k:04d}", "03. UUV Sonar 3D TDOA C++", good, f"{err_u:.2e} m", f"{us:.1f} us"])
    print(f"  [03/04] Localisation Sous-Marine 3D TDOA C++ -> {ok_3:4d}/1000 ({ok_3/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_3):5.1f} us)")

    # 04. Microgrid Tactique Mobile & Blindes Hybrides Dispatch KKT (1 000 cas)
    tf0 = time.perf_counter()
    ok_4, us_4 = 0, []
    for k in range(1000):
        ac = rng.uniform(0.05, 0.5, size=8)
        bc = rng.uniform(1.0, 15.0, size=8)
        pm = rng.uniform(40.0, 120.0, size=8)
        pload = float(rng.uniform(0.25, 0.85) * np.sum(pm))
        tc = time.perf_counter()
        pg = solve_tactical_microgrid_cpp(ac, bc, pm, pload)
        us = (time.perf_counter() - tc) * 1e6
        err_p = abs(float(np.sum(pg)) - pload)
        good = bool(err_p < 1e-8 and np.all(pg >= -1e-12) and np.all(pg <= pm + 1e-10))
        if good: ok_4 += 1
        us_4.append(us)
        csv_rows.append([f"ELB28K_{3000+k:04d}", "04. Tactical Microgrid KKT", good, f"{err_p:.2e} kW", f"{us:.1f} us"])
    print(f"  [04/04] Microgrid Tactique & Blindes KKT C++ -> {ok_4:4d}/1000 ({ok_4/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_4):5.1f} us)")

    sha_28k = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3 + ok_4
    print("-" * 108)
    print(f"Empreinte SHA-256 (4 000 Hyper/SAR/UUV v46.0)  : {sha_28k} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL HYPERSONIQUE, SAR & UUV C++ (-O3) : {tot_ok} / 4 000 ({tot_ok/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_4000_elbit_hypersonic_sar_uuv_grid_v46.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_4000_elbit_hypersonic_sar_uuv_grid_v46.csv")
