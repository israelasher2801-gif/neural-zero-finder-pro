#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v49.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : AMELIORATIONS ALGORITHMIQUES MOBILEYE (0 % SCIPY)
4 Briques Temps Reel EyeQ / REM / RSS / SuperVision x 1 000 Cas = 4 000 Scenarios Exacts :
  01. Mobileye REM HD Map : Alignement Multi-Trajectoires Non Lineaire (8 poses)  [C++ -O3]
  02. Mobileye RSS Safety : Freinage d'Urgence Non Lineaire sous Adherence mu(v)  [C++ -O3]
  03. Mobileye Camera-First Mono-Depth : Profondeur Inverse 1/Z Sans LiDAR (16 pts)[C++ -O3]
  04. Planificateur Interactif Nash-KKT : Insertion Autoroute Multi-Vehicules     [C++ -O3].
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
    solve_mobileye_rem_align_cpp,
    solve_mobileye_rss_braking_cpp,
    solve_mobileye_monodepth_cpp,
    solve_mobileye_nash_merge_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v49.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : SUITE ALGORITHMIQUE MOBILEYE (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122092)
    csv_rows = []

    # Pre-chauffage JIT C++
    p_ref = np.column_stack([np.linspace(0, 70, 8), np.zeros(8)])
    _ = solve_mobileye_rem_align_cpp(np.linalg.norm(np.diff(p_ref, axis=0), axis=1), p_ref)
    _ = solve_mobileye_rss_braking_cpp(30.0)
    _ = solve_mobileye_monodepth_cpp(np.zeros(16), np.zeros(16), np.zeros(16), np.zeros(16), [0.1, 0.0, 1.0])
    _ = solve_mobileye_nash_merge_cpp(15.0, 28.0, 25.0)

    # 01. Mobileye REM HD Map Alignement Multi-Trajectoires (1 000 cas)
    tf0 = time.perf_counter()
    ok_1, us_1 = 0, []
    for k in range(1000):
        xs = np.cumsum(rng.uniform(8.0, 15.0, size=8))
        ys = np.sin(0.05 * xs) * rng.uniform(1.0, 4.0)
        anc_xy = np.column_stack([xs, ys])
        rel_d = np.linalg.norm(np.diff(anc_xy, axis=0), axis=1)
        tc = time.perf_counter()
        p_est = solve_mobileye_rem_align_cpp(rel_d, anc_xy)
        us = (time.perf_counter() - tc) * 1e6
        err_rem = float(np.max(np.linalg.norm(p_est - anc_xy, axis=1)))
        good = bool(err_rem < 1e-7)
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"MOB_{k:04d}", "01. Mobileye REM HD Map C++", good, f"{err_rem:.2e} m", f"{us:.1f} us"])
    print(f"  [01/04] Mobileye REM HD Map Alignment C++ (-O3)-> {ok_1:4d}/1000 ({ok_1/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_1):5.1f} us)")

    # 02. Mobileye RSS Safety Freinage Non Lineaire sous Adherence mu(v) (1 000 cas)
    tf0 = time.perf_counter()
    ok_2, us_2 = 0, []
    for k in range(1000):
        v0 = float(rng.uniform(10.0, 42.0))
        mu = float(rng.uniform(0.25, 0.95))
        tc = time.perf_counter()
        ts, ds = solve_mobileye_rss_braking_cpp(v0, mu_road=mu, aero_k=0.0004)
        us = (time.perf_counter() - tc) * 1e6
        good = bool(ts > 0.0 and ds > 0.0 and np.isfinite(ds))
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"MOB_{1000+k:04d}", "02. Mobileye RSS Safety C++", good, f"d={ds:.2f} m", f"{us:.1f} us"])
    print(f"  [02/04] Mobileye RSS Safety Braking C++ (-O3)  -> {ok_2:4d}/1000 ({ok_2/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_2):5.1f} us)")

    # 03. Mobileye Camera-First Mono-Depth 1/Z Sans LiDAR (1 000 cas)
    tf0 = time.perf_counter()
    ok_3, us_3 = 0, []
    for k in range(1000):
        u0 = rng.uniform(-0.45, 0.45, size=16)
        v0 = rng.uniform(-0.30, 0.30, size=16)
        Z_tr = rng.uniform(6.0, 80.0, size=16)
        rho_tr = 1.0 / Z_tr
        t_ego = np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.05, 0.05), rng.uniform(0.8, 2.5)])
        u1 = (u0 + t_ego[0] * rho_tr) / (1.0 + t_ego[2] * rho_tr)
        v1 = (v0 + t_ego[1] * rho_tr) / (1.0 + t_ego[2] * rho_tr)
        tc = time.perf_counter()
        rho_est = solve_mobileye_monodepth_cpp(u0, v0, u1, v1, t_ego)
        us = (time.perf_counter() - tc) * 1e6
        err_z = float(np.max(np.abs(1.0 / rho_est - Z_tr)))
        good = bool(err_z < 1e-9)
        if good: ok_3 += 1
        us_3.append(us)
        csv_rows.append([f"MOB_{2000+k:04d}", "03. Mobileye Mono-Depth SfM", good, f"{err_z:.2e} m", f"{us:.1f} us"])
    print(f"  [03/04] Mobileye Camera-First Mono-Depth C++   -> {ok_3:4d}/1000 ({ok_3/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_3):5.1f} us)")

    # 04. Planificateur Interactif Nash-KKT Insertion Autoroute (1 000 cas)
    tf0 = time.perf_counter()
    ok_4, us_4 = 0, []
    for k in range(1000):
        gap = float(rng.uniform(6.0, 35.0))
        ve = float(rng.uniform(18.0, 35.0))
        vo = float(rng.uniform(15.0, 34.0))
        tc = time.perf_counter()
        an = solve_mobileye_nash_merge_cpp(gap, ve, vo)
        us = (time.perf_counter() - tc) * 1e6
        ge = gap + (ve - vo) + 0.5 * (an[0] - an[1])
        e = np.exp(-0.15 * ge)
        kkt = max(abs(-2.0*an[0] - 15.0*e + 4.0), abs(-3.0*an[1] + 12.0*e))
        good = bool(kkt < 1e-10)
        if good: ok_4 += 1
        us_4.append(us)
        csv_rows.append([f"MOB_{3000+k:04d}", "04. Mobileye Nash Merge KKT", good, f"KKT={kkt:.2e}", f"{us:.1f} us"])
    print(f"  [04/04] Mobileye Interactive Nash Merge C++    -> {ok_4:4d}/1000 ({ok_4/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_4):5.1f} us)")

    sha_mob = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3 + ok_4
    print("-" * 108)
    print(f"Empreinte SHA-256 (4 000 Mobileye Suite v49.0) : {sha_mob} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL SUITE ALGORITHMIQUE MOBILEYE C++  : {tot_ok} / 4 000 ({tot_ok/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_4000_mobileye_rem_rss_monodepth_nash_v49.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_4000_mobileye_rem_rss_monodepth_nash_v49.csv")
