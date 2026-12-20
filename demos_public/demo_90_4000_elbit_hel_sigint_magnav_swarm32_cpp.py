#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v47.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : LASER HEL, SIGINT MUSIC, MAGNAV & ESSAIM 32 DRONES (0 % SCIPY)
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
    solve_hel_laser_aim_cpp,
    solve_sigint_music_newton_cpp,
    solve_magnav_localize_cpp,
    solve_swarm_coop_loc_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v47.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : LASER HEL, SIGINT, MAGNAV & ESSAIM 32v64 (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122090)
    csv_rows = []

    # Pre-chauffage JIT C++
    _ = solve_hel_laser_aim_cpp(1.0, 0.5)
    _ = solve_sigint_music_newton_cpp(np.eye(16, 10, dtype=np.complex128), 0.1)
    _ = solve_magnav_localize_cpp(np.zeros(4), np.zeros(4), np.zeros(4), [0.0, 0.0])

    # 01. Arme a Energie Dirigee HEL (Iron Beam) Compensation Thermal Blooming (1 000 cas)
    tf0 = time.perf_counter()
    ok_1, us_1 = 0, []
    for k in range(1000):
        xt, yt = float(rng.uniform(-4.0, 4.0)), float(rng.uniform(-4.0, 4.0))
        wx, wy = float(rng.uniform(-2.0, 2.0)), float(rng.uniform(-2.0, 2.0))
        rk = float(rng.uniform(1.5, 4.5))
        tc = time.perf_counter()
        aim, _ = solve_hel_laser_aim_cpp(xt, yt, wx, wy, bloom_k=0.04, range_km=rk)
        us = (time.perf_counter() - tc) * 1e6
        c = 0.04 * rk * rk
        ux, uy = aim[0] - wx, aim[1] - wy
        e = np.exp(-0.1 * (ux*ux + uy*uy))
        err_aim = float(np.hypot(aim[0] - c*ux*e - xt, aim[1] - c*uy*e - yt))
        good = bool(err_aim < 1e-9)
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"ELB32K_{k:04d}", "01. HEL Laser Thermal Bloom", good, f"{err_aim:.2e} m", f"{us:.1f} us"])
    print(f"  [01/04] Arme Laser HEL Thermal Blooming C++   -> {ok_1:4d}/1000 ({ok_1/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_1):5.1f} us)")

    # 02. SIGINT Super-Resolution MUSIC-Newton 6 Emetteurs (1 000 cas)
    tf0 = time.perf_counter()
    ok_2, us_2 = 0, []
    M_el = 16
    idx_m = np.arange(M_el, dtype=np.float64)
    for k in range(1000):
        thetas = np.sort(rng.uniform(-0.85, 0.85, size=6))
        while np.min(np.diff(thetas)) < 0.14:
            thetas = np.sort(rng.uniform(-0.85, 0.85, size=6))
        A = np.exp(1j * np.pi * idx_m[:, None] * np.sin(thetas[None, :]))
        R = A @ A.conj().T + 1e-4 * np.eye(M_el)
        _, V = np.linalg.eigh(R)
        En = V[:, :10]
        t_idx = int(k % 6)
        th_true = float(thetas[t_idx])
        th_init = th_true + float(rng.uniform(-0.045, 0.045))
        tc = time.perf_counter()
        th_est = solve_sigint_music_newton_cpp(En, th_init)
        us = (time.perf_counter() - tc) * 1e6
        err_mrad = abs(th_est - th_true) * 1e3
        good = bool(err_mrad < 1e-4)
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"ELB32K_{1000+k:04d}", "02. SIGINT MUSIC-Newton C++", good, f"{err_mrad:.2e} mrad", f"{us:.1f} us"])
    print(f"  [02/04] SIGINT Super-Resolution MUSIC C++ (-O3)-> {ok_2:4d}/1000 ({ok_2/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_2):5.1f} us)")

    # 03. Navigation Magnetometrique sans GPS (MagNav) (1 000 cas)
    tf0 = time.perf_counter()
    ok_3, us_3 = 0, []
    dx_m = np.linspace(-150.0, 150.0, 12)
    dy_m = np.linspace(-120.0, 120.0, 12)
    for k in range(1000):
        x_tr, y_tr = float(rng.uniform(-5000, 5000)), float(rng.uniform(-5000, 5000))
        px, py = x_tr + dx_m, y_tr + dy_m
        bm = 180.0 * np.cos(0.005 * px) * np.sin(0.004 * py) + 95.0 * np.sin(0.009 * px + 0.006 * py)
        x_in, y_in = x_tr + float(rng.uniform(-90, 90)), y_tr + float(rng.uniform(-90, 90))
        tc = time.perf_counter()
        xy_est = solve_magnav_localize_cpp(dx_m, dy_m, bm, [x_in, y_in])
        us = (time.perf_counter() - tc) * 1e6
        err_mag = float(np.hypot(xy_est[0] - x_tr, xy_est[1] - y_tr))
        good = bool(err_mag < 1e-5)
        if good: ok_3 += 1
        us_3.append(us)
        csv_rows.append([f"ELB32K_{2000+k:04d}", "03. MagNav GPS-Denied C++", good, f"{err_mag:.2e} m", f"{us:.1f} us"])
    print(f"  [03/04] Navigation Magnetometrique MagNav C++ -> {ok_3:4d}/1000 ({ok_3/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_3):5.1f} us)")

    # 04. Essaim Massif 32 Drones Couples sans GPS (64 Variables Non Lineaires) (1 000 cas)
    tf0 = time.perf_counter()
    ok_4, us_4 = 0, []
    anc = np.array([[0.0, 0.0], [1500.0, 0.0], [750.0, 1400.0], [0.0, 1400.0]])
    for k in range(1000):
        p_true = rng.uniform(80.0, 1320.0, size=(32, 2))
        d_a = np.linalg.norm(p_true[:, None, :] - anc[None, :, :], axis=-1)
        d_p = np.linalg.norm(p_true[:, None, :] - p_true[None, :, :], axis=-1)
        p_in = p_true + rng.uniform(-50.0, 50.0, size=(32, 2))
        tc = time.perf_counter()
        p_est, _ = solve_swarm_coop_loc_cpp(anc, d_a, d_p, p_in)
        us = (time.perf_counter() - tc) * 1e6
        err_s = float(np.max(np.linalg.norm(p_est - p_true, axis=-1)))
        good = bool(err_s < 1e-6)
        if good: ok_4 += 1
        us_4.append(us)
        csv_rows.append([f"ELB32K_{3000+k:04d}", "04. Massive Swarm 32u/64v C++", good, f"{err_s:.2e} m", f"{us:.1f} us"])
    print(f"  [04/04] Essaim Massif 32 Drones (64 vars) C++ -> {ok_4:4d}/1000 ({ok_4/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_4):5.1f} us)")

    sha_32k = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3 + ok_4
    print("-" * 108)
    print(f"Empreinte SHA-256 (4 000 HEL/SIGINT/32v v47.0): {sha_32k} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL HEL, SIGINT & ESSAIM 32v C++ (-O3): {tot_ok} / 4 000 ({tot_ok/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_4000_elbit_hel_sigint_magnav_swarm32_v47.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_4000_elbit_hel_sigint_magnav_swarm32_v47.csv")
