#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v45.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : GUERRE EN ESSAIMS AUTONOMES LEGION-X / TORCH-X (0 % SCIPY)
4 Briques Multi-Agents Couplées x 1 000 Cas = 4 000 Systemes Temps Reel Embarque :
  01. Localisation Cooperative sans GPS (16 Drones Couples, 32 vars)     [C++ -O3]
  02. Deconfliction & Formation Serree d'Essaim (12 Agents, 24 vars)     [C++ -O3]
  03. Triangulation Optronique Cooperative sur SO(3)^8 (24 DDL)          [C++ -O3]
  04. Assignation Cooperative Arme-Cible WTA Sinkhorn-KKT (256 vars)     [C++ -O3].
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
    solve_swarm_coop_loc_cpp,
    solve_swarm_deconflict_cpp,
    solve_swarm_so3_triang_cpp,
    solve_swarm_wta_kkt_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v45.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : ESSAIMS AUTONOMES LEGION-X / TORCH-X (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122088)
    csv_rows = []

    # Pre-chauffage JIT C++
    anc = np.array([[0.0, 0.0], [1000.0, 0.0], [500.0, 900.0]])
    p0 = rng.uniform(100, 800, size=(16, 2))
    da = np.linalg.norm(p0[:, None, :] - anc[None, :, :], axis=-1)
    dp = np.linalg.norm(p0[:, None, :] - p0[None, :, :], axis=-1)
    _ = solve_swarm_coop_loc_cpp(anc, da, dp, p0 + 10.0)
    _ = solve_swarm_deconflict_cpp(rng.uniform(0, 100, size=(12, 2)))
    _ = solve_swarm_so3_triang_cpp(np.eye(8, 3), np.ones((8, 3))/np.sqrt(3))
    _ = solve_swarm_wta_kkt_cpp(rng.uniform(0.1, 1.0, size=(16, 16)))

    # 01. Localisation Cooperative sans GPS (16 Drones Couples, 32 vars) (1 000 cas)
    tf0 = time.perf_counter()
    ok_1, us_1 = 0, []
    for k in range(1000):
        p_true = rng.uniform(50.0, 950.0, size=(16, 2))
        d_a = np.linalg.norm(p_true[:, None, :] - anc[None, :, :], axis=-1)
        d_p = np.linalg.norm(p_true[:, None, :] - p_true[None, :, :], axis=-1)
        p_init = p_true + rng.uniform(-45.0, 45.0, size=(16, 2))
        tc = time.perf_counter()
        p_est, _ = solve_swarm_coop_loc_cpp(anc, d_a, d_p, p_init)
        us = (time.perf_counter() - tc) * 1e6
        err_m = float(np.max(np.linalg.norm(p_est - p_true, axis=-1)))
        good = bool(err_m < 1e-6)
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"SWARM_{k:04d}", "01. Coop Swarm SLAM 32v C++", good, f"{err_m:.2e} m", f"{us:.1f} us"])
    print(f"  [01/04] Localisation Essaim sans GPS (32v) C++ -> {ok_1:4d}/1000 ({ok_1/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_1):5.1f} us)")

    # 02. Deconfliction & Formation Serree d'Essaim (12 Agents, 24 vars) (1 000 cas)
    tf0 = time.perf_counter()
    ok_2, us_2 = 0, []
    for k in range(1000):
        p_nom = rng.uniform(0.0, 140.0, size=(12, 2))
        tc = time.perf_counter()
        p_safe, _ = solve_swarm_deconflict_cpp(p_nom, r_safe=25.0)
        us = (time.perf_counter() - tc) * 1e6
        dmat = np.linalg.norm(p_safe[:, None, :] - p_safe[None, :, :], axis=-1)
        np.fill_diagonal(dmat, 1e9)
        min_sep = float(np.min(dmat))
        good = bool(min_sep >= 24.5)
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"SWARM_{1000+k:04d}", "02. Swarm Deconflict 24v C++", good, f"dmin={min_sep:.2f} m", f"{us:.1f} us"])
    print(f"  [02/04] Deconfliction Essaim 12 Drones (24v)   -> {ok_2:4d}/1000 ({ok_2/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_2):5.1f} us)")

    # 03. Triangulation Optronique Cooperative SO(3)^8 (24 DDL) (1 000 cas)
    tf0 = time.perf_counter()
    ok_3, us_3 = 0, []
    for k in range(1000):
        t_true = np.array([rng.uniform(-2000, 2000), rng.uniform(-2000, 2000), rng.uniform(0, 500)])
        uavs = rng.uniform(-4000, 4000, size=(8, 3))
        uavs[:, 2] = rng.uniform(800, 3500, size=8)
        vecs = t_true[None, :] - uavs
        dirs = vecs / np.linalg.norm(vecs, axis=-1, keepdims=True)
        tc = time.perf_counter()
        t_est = solve_swarm_so3_triang_cpp(uavs, dirs)
        us = (time.perf_counter() - tc) * 1e6
        err_t = float(np.linalg.norm(t_est - t_true))
        good = bool(err_t < 1e-7)
        if good: ok_3 += 1
        us_3.append(us)
        csv_rows.append([f"SWARM_{2000+k:04d}", "03. Coop SO(3)^8 Triang C++", good, f"{err_t:.2e} m", f"{us:.1f} us"])
    print(f"  [03/04] Triangulation SO(3)^8 (8 Drones) C++   -> {ok_3:4d}/1000 ({ok_3/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_3):5.1f} us)")

    # 04. Assignation Cooperative Arme-Cible WTA Sinkhorn-KKT (16x16 = 256 vars) (1 000 cas)
    tf0 = time.perf_counter()
    ok_4, us_4 = 0, []
    for k in range(1000):
        C_wta = rng.uniform(0.05, 1.5, size=(16, 16))
        tc = time.perf_counter()
        P_ass, _ = solve_swarm_wta_kkt_cpp(C_wta, eps_reg=0.06)
        us = (time.perf_counter() - tc) * 1e6
        marg_err = max(float(np.max(np.abs(P_ass.sum(axis=1) - 1.0))), float(np.max(np.abs(P_ass.sum(axis=0) - 1.0))))
        good = bool(marg_err < 1e-8)
        if good: ok_4 += 1
        us_4.append(us)
        csv_rows.append([f"SWARM_{3000+k:04d}", "04. Swarm WTA KKT 256v C++", good, f"KKT={marg_err:.2e}", f"{us:.1f} us"])
    print(f"  [04/04] Assignation Arme-Cible WTA (256v) C++  -> {ok_4:4d}/1000 ({ok_4/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_4):5.1f} us)")

    sha_sw = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3 + ok_4
    print("-" * 108)
    print(f"Empreinte SHA-256 (4 000 Essaims Legion-X v45.0): {sha_sw} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL ESSAIMS AUTONOMES ELBIT C++ (-O3)  : {tot_ok} / 4 000 ({tot_ok/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_4000_elbit_autonomous_swarm_v45.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_4000_elbit_autonomous_swarm_v45.csv")
