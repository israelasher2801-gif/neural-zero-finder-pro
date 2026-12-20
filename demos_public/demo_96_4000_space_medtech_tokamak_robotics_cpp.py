#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v53.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : SPACE LANDER, SURGICAL ROBOT, TOKAMAK FUSION & 32-ROBOT FLEET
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
    solve_lunar_landing_guidance_cpp,
    solve_surgical_robot_tissue_cpp,
    solve_tokamak_plasma_eq_cpp,
    solve_warehouse_fleet32_kkt_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v53.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : SPACE, SURGICAL ROBOT, TOKAMAK & FLEET32 (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122096)
    csv_rows = []

    _ = solve_lunar_landing_guidance_cpp(500.0, -40.0)
    _ = solve_surgical_robot_tissue_cpp(0.6, 1.1)
    _ = solve_tokamak_plasma_eq_cpp(1.2, 15.0)
    _ = solve_warehouse_fleet32_kkt_cpp(np.ones(32), np.ones(32)*3.0, 40.0)

    # 01. Alunissage & Guidage Propulsif Spatial (Beresheet / IAI / SpaceX) (1 000 cas)
    tf0 = time.perf_counter()
    ok_1, us_1 = 0, []
    for k in range(1000):
        h0 = float(rng.uniform(250.0, 2500.0))
        vz0 = float(rng.uniform(-90.0, -15.0))
        tc = time.perf_counter()
        res_sp = solve_lunar_landing_guidance_cpp(h0, vz0, m0=600.0, isp_ve=3050.0, g_moon=1.62)
        us = (time.perf_counter() - tc) * 1e6
        T, tg = res_sp[0], res_sp[1]
        mdot = T / 3050.0
        mf = 600.0 - mdot * tg
        ln_r = np.log(600.0 / mf)
        vzf = vz0 + 3050.0 * ln_r - 1.62 * tg
        hf = h0 + vz0 * tg + 3050.0 * (tg - (mf / mdot) * ln_r) - 0.5 * 1.62 * tg * tg
        err_sp = max(abs(hf), abs(vzf))
        good = bool(err_sp < 1e-6)
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"DTF_{k:04d}", "01. Lunar Lander Guidance", good, f"{err_sp:.2e}", f"{us:.1f} us"])
    print(f"  [01/04] Alunissage Propulsif Spatial C++ (-O3) -> {ok_1:4d}/1000 ({ok_1/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_1):5.1f} us)")

    # 02. Chirurgie Robotique Minimale Invasive (Medtronic / Mazor Robotics) (1 000 cas)
    tf0 = time.perf_counter()
    ok_2, us_2 = 0, []
    for k in range(1000):
        q1_t, q2_t = float(rng.uniform(0.1, 0.85)), float(rng.uniform(-0.5, 0.7))
        px = np.sin(q1_t) + 0.5 * np.sin(q1_t + q2_t)
        py = np.cos(q1_t) + 0.5 * np.cos(q1_t + q2_t)
        ft = 1.2 * max(0.0, px - 0.4)**2
        xt, yt = px - 0.15 * ft, py - 0.3 * 0.15 * ft
        tc = time.perf_counter()
        qe = solve_surgical_robot_tissue_cpp(xt, yt, k_bend=0.15, k_tissue=1.2)
        us = (time.perf_counter() - tc) * 1e6
        err_sr = float(np.hypot(qe[0] - q1_t, qe[1] - q2_t))
        good = bool(err_sr < 1e-8)
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"DTF_{1000+k:04d}", "02. Surgical Robot Tissue", good, f"{err_sr:.2e} rad", f"{us:.1f} us"])
    print(f"  [02/04] Chirurgie Robotique Tissu Viscoelastique-> {ok_2:4d}/1000 ({ok_2/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_2):5.1f} us)")

    # 03. Fusion Nucleaire Tokamak Grad-Shafranov Equilibrium (1 000 cas)
    tf0 = time.perf_counter()
    ok_3, us_3 = 0, []
    for k in range(1000):
        bp = float(rng.uniform(0.5, 2.5))
        ip = float(rng.uniform(8.0, 22.0))
        tc = time.perf_counter()
        ic = solve_tokamak_plasma_eq_cpp(bp, ip)
        us = (time.perf_counter() - tc) * 1e6
        f1 = ic[0]*(1.0 + 0.04*ic[0]) + 0.5*ic[1] - ip*(1.0 + 0.3*bp)
        f2 = 0.3*ic[0] + ic[1]*np.exp(0.02*ic[1]) - 0.8*ip
        err_tk = max(abs(f1), abs(f2))
        good = bool(err_tk < 1e-9)
        if good: ok_3 += 1
        us_3.append(us)
        csv_rows.append([f"DTF_{2000+k:04d}", "03. Tokamak Fusion Eq C++", good, f"{err_tk:.2e}", f"{us:.1f} us"])
    print(f"  [03/04] Fusion Nucleaire Tokamak Plasma Eq C++ -> {ok_3:4d}/1000 ({ok_3/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_3):5.1f} us)")

    # 04. Flotte Autonome 32 Robots d'Entrepot KKT (1 000 cas)
    tf0 = time.perf_counter()
    ok_4, us_4 = 0, []
    for k in range(1000):
        wc = rng.uniform(0.5, 3.0, size=32)
        vm = rng.uniform(1.5, 4.0, size=32)
        freq = float(rng.uniform(0.25, 0.85) * np.sum(vm))
        tc = time.perf_counter()
        vo = solve_warehouse_fleet32_kkt_cpp(wc, vm, freq)
        us = (time.perf_counter() - tc) * 1e6
        err_fl = abs(float(np.sum(vo)) - freq)
        good = bool(err_fl < 1e-8 and np.all(vo <= vm + 1e-10))
        if good: ok_4 += 1
        us_4.append(us)
        csv_rows.append([f"DTF_{3000+k:04d}", "04. Warehouse 32-Robot KKT", good, f"{err_fl:.2e}", f"{us:.1f} us"])
    print(f"  [04/04] Flotte Autonome 32 Robots KKT C++ (-O3)-> {ok_4:4d}/1000 ({ok_4/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_4):5.1f} us)")

    sha_dtf = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3 + ok_4
    print("-" * 108)
    print(f"Empreinte SHA-256 (4 000 Deep Tech v53.0)      : {sha_dtf} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL SPACE, MEDTECH, TOKAMAK & FLEET32 : {tot_ok} / 4 000 ({tot_ok/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_4000_space_medtech_tokamak_robotics_v53.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_4000_space_medtech_tokamak_robotics_v53.csv")
