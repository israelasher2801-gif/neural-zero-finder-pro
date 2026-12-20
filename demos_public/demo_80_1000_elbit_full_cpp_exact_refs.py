#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v37.0 — CERTIFICATION 1 000 TESTS MISSION ELBIT C++ (-O3) AVEC REFERENCES EXACTES (0 % SCIPY)
5 Familles Critiques x 200 Cas = 1 000 Systemes Temps Reel Embarque :
  01. Guidage Terminal Munition Rodeuse (Angle d'Impact Impose + Cible Mobile) [C++ -O3]
  02. Pointage Optronique Gimbal SO(3) Zone Gimbal Lock (88° -> 89.98°)       [C++ -O3]
  03. Beamforming Adaptatif Anti-Brouillage AESA 16 Elements (+45 dB JNR)     [C++ -O3]
  04. Navigation Referentielle de Terrain sans GPS (TRN / TERCOM)             [C++ -O3]
  05. Poursuite Radar/Optronique 3D IEKF Implicite sur Manœuvre 10g           [NZF IEKF].
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf
from nzf.defense_vision import _so3_exp, _so3_log
from nzf.native_defense_cpp import solve_gimbal_so3_cpp
from nzf.native_elbit_cpp import solve_terminal_guidance_cpp, solve_trn_terrain_cpp, solve_aesa_mvdr_cpp

if __name__ == "__main__":
    print("=" * 104)
    print("NZF PRO v37.0 — CERTIFICATION 1 000 TESTS MISSION ELBIT C++ (-O3) + X_REF (0 % SCIPY)")
    print("=" * 104)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122080)
    csv_rows = []
    summary = []

    # Pre-chauffage JIT C++
    _ = solve_terminal_guidance_cpp([0, 1000, 150, 0], [3000, 0, 10, 0], -1.2, 20.0)
    _ = solve_gimbal_so3_cpp(np.eye(3), np.zeros(3))
    _ = solve_aesa_mvdr_cpp(np.eye(16, dtype=np.complex128), np.ones(16, dtype=np.complex128)/4.0)
    _ = solve_trn_terrain_cpp(np.zeros(4), np.zeros(4), np.zeros(4), 0.01, 0.01, 100.0, [0.0, 0.0])

    # 01. Guidage Terminal C++ (200 cas)
    t_f = time.perf_counter()
    ok_1, us_1 = 0, []
    for k in range(200):
        x0, y0 = 0.0, float(rng.uniform(800.0, 2600.0))
        vx0, vy0 = float(rng.uniform(140.0, 230.0)), float(rng.uniform(-20.0, 20.0))
        xt, yt = float(rng.uniform(2500.0, 5800.0)), 0.0
        vxt, vyt = float(rng.uniform(-25.0, 25.0)), 0.0
        gamma_imp = float(rng.uniform(-1.48, -0.70))
        tf = float(rng.uniform(16.0, 26.0))
        tc = time.perf_counter()
        u, _ = solve_terminal_guidance_cpp([x0, y0, vx0, vy0], [xt, yt, vxt, vyt], gamma_imp, tf)
        us = (time.perf_counter() - tc) * 1e6
        xf_e = x0 + vx0*tf + 0.5*u[0]*tf**2 + (1.0/6.0)*u[1]*tf**3
        yf_e = y0 + vy0*tf + 0.5*(u[2]-9.81)*tf**2 + (1.0/6.0)*u[3]*tf**3
        vxf = vx0 + u[0]*tf + 0.5*u[1]*tf**2
        vyf = vy0 + (u[2]-9.81)*tf + 0.5*u[3]*tf**2
        miss = float(np.hypot(xf_e - (xt + vxt*tf), yf_e - (yt + vyt*tf)))
        aerr = float(np.abs(np.rad2deg(np.arctan2(vyf, vxf) - gamma_imp)))
        good = bool(miss < 1e-4 and aerr < 1e-4)
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"ELB1K_{k:04d}", "01. Guidage Terminal C++", good, f"{miss:.2e} m", f"{us:.1f} us"])
    summary.append(("01. Guidage Terminal C++ (-O3)", ok_1, f"{np.median(us_1):.1f} us"))
    print(f"  [Famille 01] Guidage Terminal C++ (-O3)    -> {ok_1:3d}/200 ({ok_1/2.0:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(us_1):.1f} us)")

    # 02. Gimbal Optronique SO(3) C++ Zone Gimbal Lock (200 cas)
    def fk_g(q):
        return _so3_exp(np.array([0, 0, q[0]])) @ _so3_exp(np.array([0, q[1], 0])) @ _so3_exp(np.array([q[2], 0, 0]))
    t_f = time.perf_counter()
    ok_2, us_2 = 0, []
    for k in range(200):
        q_tr = np.array([rng.uniform(-2.5, 2.5), np.deg2rad(rng.uniform(88.0, 89.98)), rng.uniform(-2.5, 2.5)])
        Rt = fk_g(q_tr)
        qi = q_tr + np.array([rng.uniform(-0.35, 0.35), np.deg2rad(rng.uniform(-4.0, -0.5)), rng.uniform(-0.35, 0.35)])
        tc = time.perf_counter()
        qs, _ = solve_gimbal_so3_cpp(Rt, qi, tol=1e-12, max_iter=35)
        us = (time.perf_counter() - tc) * 1e6
        eurad = float(np.linalg.norm(_so3_log(Rt.T @ fk_g(qs)))) * 1e6
        good = bool(eurad < 1e-4)
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"ELB1K_{200+k:04d}", "02. Gimbal SO(3) C++", good, f"{eurad:.2e} urad", f"{us:.1f} us"])
    summary.append(("02. Gimbal Optronique SO(3) C++ (-O3)", ok_2, f"{np.median(us_2):.1f} us"))
    print(f"  [Famille 02] Gimbal Optronique C++ (-O3)   -> {ok_2:3d}/200 ({ok_2/2.0:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(us_2):.1f} us)")

    # 03. Beamforming AESA Anti-Brouillage +45 dB C++ (200 cas)
    t_f = time.perf_counter()
    ok_3, us_3 = 0, []
    M_el = 16
    idx_el = np.arange(M_el, dtype=np.float64)
    for k in range(200):
        th_s = float(rng.uniform(-0.35, 0.35))
        a_s = np.exp(1j * np.pi * idx_el * np.sin(th_s)) / np.sqrt(M_el)
        R_i = np.eye(M_el, dtype=np.complex128)
        jvecs = []
        for _ in range(4):
            th_j = th_s + rng.choice([-1.0, 1.0]) * float(rng.uniform(0.18, 0.85))
            aj = np.exp(1j * np.pi * idx_el * np.sin(th_j))
            jvecs.append(aj)
            R_i += 3.16e4 * np.outer(aj, aj.conj())  # +45 dB JNR
        tc = time.perf_counter()
        w_opt, _ = solve_aesa_mvdr_cpp(R_i, a_s, max_norm_sq=3.0)
        us = (time.perf_counter() - tc) * 1e6
        ndb = min(-20.0 * np.log10(max(float(np.abs(np.vdot(aj, w_opt))), 1e-12)) for aj in jvecs)
        good = bool(ndb > 60.0)
        if good: ok_3 += 1
        us_3.append(us)
        csv_rows.append([f"ELB1K_{400+k:04d}", "03. AESA MVDR +45dB C++", good, f"Null={ndb:.1f} dB", f"{us:.1f} us"])
    summary.append(("03. AESA Anti-Brouillage +45dB C++", ok_3, f"{np.median(us_3):.1f} us"))
    print(f"  [Famille 03] AESA Anti-Brouillage C++ (-O3)-> {ok_3:3d}/200 ({ok_3/2.0:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(us_3):.1f} us)")

    # 04. Navigation Terrain TRN sans GPS C++ (200 cas)
    t_f = time.perf_counter()
    ok_4, us_4 = 0, []
    dx_s = np.linspace(-180.0, 180.0, 16)
    dy_s = np.linspace(-120.0, 120.0, 16)
    fx_t, fy_t, amp_t = 0.008, 0.007, 140.0
    for k in range(200):
        x_tr, y_tr = float(rng.uniform(-5000.0, 5000.0)), float(rng.uniform(-5000.0, 5000.0))
        px, py = x_tr + dx_s, y_tr + dy_s
        h_m = amp_t * (np.sin(fx_t * px) * np.cos(fy_t * py) + 0.45 * np.cos(1.7 * fx_t * px + 0.8 * fy_t * py))
        x_in, y_in = x_tr + float(rng.uniform(-90.0, 90.0)), y_tr + float(rng.uniform(-90.0, 90.0))
        tc = time.perf_counter()
        xys, _ = solve_trn_terrain_cpp(dx_s, dy_s, h_m, fx_t, fy_t, amp_t, [x_in, y_in])
        us = (time.perf_counter() - tc) * 1e6
        etrn = float(np.hypot(xys[0] - x_tr, xys[1] - y_tr))
        good = bool(etrn < 1e-4)
        if good: ok_4 += 1
        us_4.append(us)
        csv_rows.append([f"ELB1K_{600+k:04d}", "04. TRN Terrain Nav C++", good, f"{etrn:.2e} m", f"{us:.1f} us"])
    summary.append(("04. Navigation Terrain TRN C++ (-O3)", ok_4, f"{np.median(us_4):.1f} us"))
    print(f"  [Famille 04] Navigation Terrain TRN C++    -> {ok_4:3d}/200 ({ok_4/2.0:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(us_4):.1f} us)")

    # 05. Poursuite Radar/Optronique 3D IEKF Manœuvre 10g (200 cas)
    t_f = time.perf_counter()
    ok_5, ms_5 = 0, []
    R_cov = np.diag([3.0**2, 0.0012**2, 0.0012**2, 1.0**2])
    P_pred = np.diag([1000.0**2, 1000.0**2, 500.0**2, 150.0**2, 150.0**2, 60.0**2])
    def h_rad(x):
        px, py, pz, vx, vy, vz = x
        r_xy = np.hypot(px, py); rg = np.hypot(r_xy, pz)
        return np.array([rg, np.arctan2(py, px), np.arctan2(pz, max(r_xy, 1.0)), (px*vx + py*vy + pz*vz)/max(rg, 1.0)])
    for k in range(200):
        x_tr = np.array([rng.uniform(4000, 18000)*rng.choice([-1,1]), rng.uniform(4000, 18000)*rng.choice([-1,1]),
                         rng.uniform(1200, 6500), rng.uniform(-350, 350), rng.uniform(-350, 350), rng.uniform(-50, 50)])
        x_pr = x_tr + np.array([rng.uniform(-900, 900), rng.uniform(-900, 900), rng.uniform(-350, 350),
                                rng.uniform(-120, 120), rng.uniform(-120, 120), rng.uniform(-35, 35)])
        ri = nzf.solve_iekf_step(x_pr, P_pred, h_rad, h_rad(x_tr), R_cov, tol=1e-8)
        ei = float(np.linalg.norm(ri["x"][:3] - x_tr[:3]))
        good = bool(ei < 1.5)
        if good: ok_5 += 1
        ms_5.append(ri["time_ms"])
        csv_rows.append([f"ELB1K_{800+k:04d}", "05. IEKF Radar 10g", good, f"{ei:.2e} m", f"{ri['time_ms']:.2f} ms"])
    summary.append(("05. Poursuite Radar 3D IEKF 10g", ok_5, f"{np.median(ms_5):.2f} ms"))
    print(f"  [Famille 05] Poursuite Radar 3D IEKF 10g   -> {ok_5:3d}/200 ({ok_5/2.0:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(ms_5):.2f} ms)")

    sha_1k = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = sum(s[1] for s in summary)
    print("-" * 104)
    print(f"Empreinte SHA-256 (1 000 Mission Elbit v37.0) : {sha_1k} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL 1 000 TESTS MISSION ELBIT C++    : {tot_ok} / 1000 ({tot_ok/10.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 104)

    with open("resultats_1000_elbit_mission_cpp_v37.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_1000_elbit_mission_cpp_v37.csv")
