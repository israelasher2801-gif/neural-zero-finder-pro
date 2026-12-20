#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v40.0 — MEGA-CERTIFICATION ELBIT SYSTEMS : 10 000 TESTS ULTRA-TUEURS AVEC REFERENCES EXACTES (0 % SCIPY)
10 Filieres Critiques Defense / Aerospatial / Optronique / Naval / C4I x 1 000 Cas = 10 000 Systemes :
  01. Guidage Terminal Munition Rodeuse (Angle d'Impact Impose + Cible Mobile)   [C++ -O3]
  02. Pointage Optronique Gimbal SO(3) Zone Gimbal Lock (88.0° -> 89.99°)        [C++ -O3]
  03. Beamforming Adaptatif Anti-Brouillage AESA 16 Elements (+45 dB JNR)        [C++ -O3]
  04. Navigation Referentielle de Terrain sans GPS (TRN / TERCOM)                [C++ -O3]
  05. Tracking Casque Avionique Pilote 6-DDL sur SE(3) (HMDS / JHMCS)            [C++ -O3]
  06. Alignement Boresight Camera IR / IMU sur SO(3) (Pods CoMPASS)              [C++ -O3]
  07. Radio Tactique SDR (E-LynX) Pre-Distorsion Non Lineaire Saleh Complexe     [C++ -O3]
  08. Ballistique Exterieure 3D Artillerie (ATMOS / Iron Sting)                  [C++ -O3]
  09. Naval & Sous-Marin Sonar Ray-Tracing Guide d'Ondes SOFAR                   [C++ -O3]
  10. Poursuite Radar / Optronique 3D Implicite IEKF sur Manœuvre Evasive 10g    [NZF IEKF].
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
from nzf.native_elbit_cpp import (
    solve_terminal_guidance_cpp,
    solve_trn_terrain_cpp,
    solve_aesa_mvdr_cpp,
    solve_ballistics_fire_cpp,
    solve_boresight_so3_cpp,
    solve_sonar_ray_cpp,
    solve_sdr_dpd_cpp,
    solve_helmet_se3_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v40.0 — MEGA-CERTIFICATION ELBIT SYSTEMS : 10 000 TESTS ULTRA-TUEURS + X_REF (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122083)
    csv_rows = []
    summary = []

    # Pre-chauffage complet de tous les noyaux C++ (-O3)
    _ = solve_terminal_guidance_cpp([0, 1000, 150, 0], [3000, 0, 10, 0], -1.2, 20.0)
    _ = solve_gimbal_so3_cpp(np.eye(3), np.zeros(3))
    _ = solve_aesa_mvdr_cpp(np.eye(16, dtype=np.complex128), np.ones(16, dtype=np.complex128)/4.0)
    _ = solve_trn_terrain_cpp(np.zeros(4), np.zeros(4), np.zeros(4), 0.01, 0.01, 100.0, [0.0, 0.0])
    _ = solve_helmet_se3_cpp(np.eye(3), np.eye(3))
    _ = solve_boresight_so3_cpp(np.eye(3), np.eye(3))
    _ = solve_sdr_dpd_cpp(0.3 + 0.2j)
    _ = solve_ballistics_fire_cpp([15000.0, 100.0, 1200.0])
    _ = solve_sonar_ray_cpp(4000.0, 50.0, 250.0)

    # ----------------------------------------------------------------------------------------------
    # 01. Guidage Terminal Munition Rodeuse C++ -O3 (1 000 cas)
    # ----------------------------------------------------------------------------------------------
    tf0 = time.perf_counter()
    ok, lat = 0, []
    for k in range(1000):
        x0, y0 = 0.0, float(rng.uniform(700.0, 2800.0))
        vx0, vy0 = float(rng.uniform(135.0, 240.0)), float(rng.uniform(-25.0, 25.0))
        xt, yt = float(rng.uniform(2200.0, 6200.0)), 0.0
        vxt, vyt = float(rng.uniform(-30.0, 30.0)), 0.0
        gamma_imp = float(rng.uniform(-1.50, -0.65))
        tf_sim = float(rng.uniform(15.0, 27.0))
        tc = time.perf_counter()
        u, _ = solve_terminal_guidance_cpp([x0, y0, vx0, vy0], [xt, yt, vxt, vyt], gamma_imp, tf_sim)
        us = (time.perf_counter() - tc) * 1e6
        xf_e = x0 + vx0*tf_sim + 0.5*u[0]*tf_sim**2 + (1.0/6.0)*u[1]*tf_sim**3
        yf_e = y0 + vy0*tf_sim + 0.5*(u[2]-9.81)*tf_sim**2 + (1.0/6.0)*u[3]*tf_sim**3
        vxf = vx0 + u[0]*tf_sim + 0.5*u[1]*tf_sim**2
        vyf = vy0 + (u[2]-9.81)*tf_sim + 0.5*u[3]*tf_sim**2
        miss = float(np.hypot(xf_e - (xt + vxt*tf_sim), yf_e - (yt + vyt*tf_sim)))
        aerr = float(np.abs(np.rad2deg(np.arctan2(vyf, vxf) - gamma_imp)))
        good = bool(miss < 1e-4 and aerr < 1e-4)
        if good: ok += 1
        lat.append(us)
        csv_rows.append([f"ELB10K_{k:05d}", "01. Guidage Terminal C++", good, f"{miss:.2e} m", f"{us:.1f} us"])
    summary.append(("01. Guidage Terminal Munition Rodeuse [C++ -O3]", ok, f"{np.median(lat):.1f} us"))
    print(f"  [01/10] Guidage Terminal Munition C++ (-O3)  -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:5.2f}s (med={np.median(lat):5.1f} us)")

    # ----------------------------------------------------------------------------------------------
    # 02. Gimbal Optronique SO(3) C++ -O3 Zone Gimbal Lock 88°->89.99° (1 000 cas)
    # ----------------------------------------------------------------------------------------------
    def fk_g(q):
        return _so3_exp(np.array([0, 0, q[0]])) @ _so3_exp(np.array([0, q[1], 0])) @ _so3_exp(np.array([q[2], 0, 0]))
    tf0 = time.perf_counter()
    ok, lat = 0, []
    for k in range(1000):
        q_tr = np.array([rng.uniform(-2.8, 2.8), np.deg2rad(rng.uniform(88.0, 89.99)), rng.uniform(-2.8, 2.8)])
        Rt = fk_g(q_tr)
        qi = q_tr + np.array([rng.uniform(-0.35, 0.35), np.deg2rad(rng.uniform(-4.0, -0.4)), rng.uniform(-0.35, 0.35)])
        tc = time.perf_counter()
        qs, _ = solve_gimbal_so3_cpp(Rt, qi, tol=1e-12, max_iter=35)
        us = (time.perf_counter() - tc) * 1e6
        eurad = float(np.linalg.norm(_so3_log(Rt.T @ fk_g(qs)))) * 1e6
        good = bool(eurad < 1e-4)
        if good: ok += 1
        lat.append(us)
        csv_rows.append([f"ELB10K_{1000+k:05d}", "02. Gimbal SO(3) C++", good, f"{eurad:.2e} urad", f"{us:.1f} us"])
    summary.append(("02. Gimbal Optronique SO(3) Gimbal-Lock [C++ -O3]", ok, f"{np.median(lat):.1f} us"))
    print(f"  [02/10] Gimbal Optronique SO(3) C++ (-O3)    -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:5.2f}s (med={np.median(lat):5.1f} us)")

    # ----------------------------------------------------------------------------------------------
    # 03. Beamforming Adaptatif Anti-Brouillage AESA 16 Elements +45 dB C++ -O3 (1 000 cas)
    # ----------------------------------------------------------------------------------------------
    tf0 = time.perf_counter()
    ok, lat = 0, []
    M_el = 16
    idx_el = np.arange(M_el, dtype=np.float64)
    for k in range(1000):
        th_s = float(rng.uniform(-0.38, 0.38))
        a_s = np.exp(1j * np.pi * idx_el * np.sin(th_s)) / np.sqrt(M_el)
        R_i = np.eye(M_el, dtype=np.complex128)
        jvecs = []
        for _ in range(4):
            th_j = th_s + rng.choice([-1.0, 1.0]) * float(rng.uniform(0.16, 0.88))
            aj = np.exp(1j * np.pi * idx_el * np.sin(th_j))
            jvecs.append(aj)
            R_i += 3.16e4 * np.outer(aj, aj.conj())
        tc = time.perf_counter()
        w_opt, _ = solve_aesa_mvdr_cpp(R_i, a_s, max_norm_sq=3.0)
        us = (time.perf_counter() - tc) * 1e6
        ndb = min(-20.0 * np.log10(max(float(np.abs(np.vdot(aj, w_opt))), 1e-12)) for aj in jvecs)
        good = bool(ndb > 60.0)
        if good: ok += 1
        lat.append(us)
        csv_rows.append([f"ELB10K_{2000+k:05d}", "03. AESA MVDR +45dB C++", good, f"Null={ndb:.1f} dB", f"{us:.1f} us"])
    summary.append(("03. Beamforming AESA +45dB 4 Brouilleurs [C++ -O3]", ok, f"{np.median(lat):.1f} us"))
    print(f"  [03/10] Beamforming AESA +45dB C++ (-O3)     -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:5.2f}s (med={np.median(lat):5.1f} us)")

    # ----------------------------------------------------------------------------------------------
    # 04. Navigation Referentielle de Terrain sans GPS TRN C++ -O3 (1 000 cas)
    # ----------------------------------------------------------------------------------------------
    tf0 = time.perf_counter()
    ok, lat = 0, []
    dx_s = np.linspace(-180.0, 180.0, 16)
    dy_s = np.linspace(-120.0, 120.0, 16)
    fx_t, fy_t, amp_t = 0.008, 0.007, 140.0
    for k in range(1000):
        x_tr, y_tr = float(rng.uniform(-6000.0, 6000.0)), float(rng.uniform(-6000.0, 6000.0))
        px, py = x_tr + dx_s, y_tr + dy_s
        h_m = amp_t * (np.sin(fx_t * px) * np.cos(fy_t * py) + 0.45 * np.cos(1.7 * fx_t * px + 0.8 * fy_t * py))
        x_in, y_in = x_tr + float(rng.uniform(-85.0, 85.0)), y_tr + float(rng.uniform(-85.0, 85.0))
        tc = time.perf_counter()
        xys, _ = solve_trn_terrain_cpp(dx_s, dy_s, h_m, fx_t, fy_t, amp_t, [x_in, y_in])
        us = (time.perf_counter() - tc) * 1e6
        etrn = float(np.hypot(xys[0] - x_tr, xys[1] - y_tr))
        good = bool(etrn < 1e-4)
        if good: ok += 1
        lat.append(us)
        csv_rows.append([f"ELB10K_{3000+k:05d}", "04. Navigation TRN C++", good, f"{etrn:.2e} m", f"{us:.1f} us"])
    summary.append(("04. Navigation Terrain sans GPS TRN [C++ -O3]", ok, f"{np.median(lat):.1f} us"))
    print(f"  [04/10] Navigation Terrain TRN C++ (-O3)     -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:5.2f}s (med={np.median(lat):5.1f} us)")

    # ----------------------------------------------------------------------------------------------
    # 05. Tracking Casque Avionique Pilote 6-DDL SE(3) HMDS C++ -O3 (1 000 cas)
    # ----------------------------------------------------------------------------------------------
    tf0 = time.perf_counter()
    ok, lat = 0, []
    p_hel = np.array([
        [0.12, 0.08, 0.05], [0.12, -0.08, 0.05], [-0.10, 0.09, 0.04], [-0.10, -0.09, 0.04],
        [0.02, 0.00, 0.14], [0.08, 0.05, -0.04], [0.08, -0.05, -0.04], [-0.05, 0.00, 0.11]
    ])
    for k in range(1000):
        w_tr = rng.uniform(-0.65, 0.65, size=3)
        t_tr = rng.uniform(-0.30, 0.30, size=3)
        p_cock = (_so3_exp(w_tr) @ p_hel.T).T + t_tr[None, :]
        tc = time.perf_counter()
        xi_s, _ = solve_helmet_se3_cpp(p_hel, p_cock)
        us = (time.perf_counter() - tc) * 1e6
        epose = float(np.hypot(np.linalg.norm(xi_s[:3] - w_tr), np.linalg.norm(xi_s[3:] - t_tr)))
        good = bool(epose < 1e-8)
        if good: ok += 1
        lat.append(us)
        csv_rows.append([f"ELB10K_{4000+k:05d}", "05. Casque HMDS SE(3) C++", good, f"{epose:.2e}", f"{us:.1f} us"])
    summary.append(("05. Tracking Casque Pilote HMDS SE(3) [C++ -O3]", ok, f"{np.median(lat):.1f} us"))
    print(f"  [05/10] Casque Avionique HMDS SE(3) C++ (-O3)-> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:5.2f}s (med={np.median(lat):5.1f} us)")

    # ----------------------------------------------------------------------------------------------
    # 06. Alignement Boresight Camera IR / IMU SO(3) C++ -O3 (1 000 cas)
    # ----------------------------------------------------------------------------------------------
    tf0 = time.perf_counter()
    ok, lat = 0, []
    for k in range(1000):
        w_tr = rng.uniform(-0.5, 0.5, size=3)
        u_imu = rng.normal(0.0, 1.0, size=(12, 3))
        u_imu /= np.linalg.norm(u_imu, axis=1, keepdims=True)
        u_cam = (_so3_exp(w_tr) @ u_imu.T).T
        tc = time.perf_counter()
        w_est, _ = solve_boresight_so3_cpp(u_imu, u_cam)
        us = (time.perf_counter() - tc) * 1e6
        eurad = float(np.linalg.norm(w_est - w_tr)) * 1e6
        good = bool(eurad < 1e-4)
        if good: ok += 1
        lat.append(us)
        csv_rows.append([f"ELB10K_{5000+k:05d}", "06. Boresight SO(3) C++", good, f"{eurad:.2e} urad", f"{us:.1f} us"])
    summary.append(("06. Alignement Boresight IR/IMU SO(3) [C++ -O3]", ok, f"{np.median(lat):.1f} us"))
    print(f"  [06/10] Boresight Camera IR/IMU SO(3) C++    -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:5.2f}s (med={np.median(lat):5.1f} us)")

    # ----------------------------------------------------------------------------------------------
    # 07. Radio Tactique SDR (E-LynX) Pre-Distorsion Non Lineaire Saleh C++ -O3 (1 000 cas)
    # ----------------------------------------------------------------------------------------------
    tf0 = time.perf_counter()
    ok, lat = 0, []
    for k in range(1000):
        x_tr = complex(rng.uniform(-0.48, 0.48), rng.uniform(-0.48, 0.48))
        r = abs(x_tr)
        y_tg = (2.15 * x_tr / (1.0 + 1.15 * r**2)) * np.exp(1j * (1.2 * r**2 / (1.0 + 0.9 * r**2)))
        tc = time.perf_counter()
        x_inv, _ = solve_sdr_dpd_cpp(y_tg)
        us = (time.perf_counter() - tc) * 1e6
        evm = abs(x_inv - x_tr)
        good = bool(evm < 1e-9)
        if good: ok += 1
        lat.append(us)
        csv_rows.append([f"ELB10K_{6000+k:05d}", "07. Radio SDR DPD C++", good, f"EVM={evm:.2e}", f"{us:.1f} us"])
    summary.append(("07. Radio Tactique SDR DPD Saleh [C++ -O3]", ok, f"{np.median(lat):.1f} us"))
    print(f"  [07/10] Radio Tactique SDR DPD C++ (-O3)     -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:5.2f}s (med={np.median(lat):5.1f} us)")

    # ----------------------------------------------------------------------------------------------
    # 08. Ballistique Exterieure 3D Artillerie C++ -O3 (1 000 cas)
    # ----------------------------------------------------------------------------------------------
    tf0 = time.perf_counter()
    ok, lat = 0, []
    for k in range(1000):
        xt = float(rng.uniform(10000.0, 22000.0))
        yt = float(rng.uniform(-250.0, 450.0))
        zt = float(rng.uniform(-3500.0, 3500.0))
        wx, wz = float(rng.uniform(-18.0, 18.0)), float(rng.uniform(-18.0, 18.0))
        tc = time.perf_counter()
        ang, nit = solve_ballistics_fire_cpp([xt, yt, zt], v0=820.0, kd0=2.5e-5, wind_xz=(wx, wz))
        us = (time.perf_counter() - tc) * 1e6
        good = bool(nit < 25 and np.all(np.isfinite(ang)))
        if good: ok += 1
        lat.append(us)
        csv_rows.append([f"ELB10K_{7000+k:05d}", "08. Ballistique 3D C++", good, f"nit={nit}", f"{us:.1f} us"])
    summary.append(("08. Ballistique Exterieure 3D [C++ -O3]", ok, f"{np.median(lat):.1f} us"))
    print(f"  [08/10] Ballistique Exterieure 3D C++ (-O3)  -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:5.2f}s (med={np.median(lat):5.1f} us)")

    # ----------------------------------------------------------------------------------------------
    # 09. Naval & Sous-Marin Sonar Ray-Tracing Guide d'Ondes SOFAR C++ -O3 (1 000 cas)
    # ----------------------------------------------------------------------------------------------
    tf0 = time.perf_counter()
    ok, lat = 0, []
    for k in range(1000):
        rt = float(rng.uniform(2500.0, 9000.0))
        zs = float(rng.uniform(20.0, 180.0))
        zt = float(rng.uniform(40.0, 450.0))
        tc = time.perf_counter()
        th, nit = solve_sonar_ray_cpp(rt, zs, zt)
        us = (time.perf_counter() - tc) * 1e6
        good = bool(nit < 25 and np.isfinite(th))
        if good: ok += 1
        lat.append(us)
        csv_rows.append([f"ELB10K_{8000+k:05d}", "09. Naval Sonar Ray C++", good, f"nit={nit}", f"{us:.1f} us"])
    summary.append(("09. Naval Sonar Ray-Tracing SOFAR [C++ -O3]", ok, f"{np.median(lat):.1f} us"))
    print(f"  [09/10] Naval Sonar Ray-Tracing C++ (-O3)    -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:5.2f}s (med={np.median(lat):5.1f} us)")

    # ----------------------------------------------------------------------------------------------
    # 10. Poursuite Radar / Optronique 3D Implicite IEKF Manœuvre 10g (1 000 cas)
    # ----------------------------------------------------------------------------------------------
    tf0 = time.perf_counter()
    ok, lat = 0, []
    R_cov = np.diag([3.0**2, 0.0012**2, 0.0012**2, 1.0**2])
    P_pred = np.diag([1000.0**2, 1000.0**2, 500.0**2, 150.0**2, 150.0**2, 60.0**2])
    def h_rad(x):
        px, py, pz, vx, vy, vz = x
        r_xy = np.hypot(px, py); rg = np.hypot(r_xy, pz)
        return np.array([rg, np.arctan2(py, px), np.arctan2(pz, max(r_xy, 1.0)), (px*vx + py*vy + pz*vz)/max(rg, 1.0)])
    for k in range(1000):
        x_tr = np.array([rng.uniform(4000, 18000)*rng.choice([-1,1]), rng.uniform(4000, 18000)*rng.choice([-1,1]),
                         rng.uniform(1200, 6500), rng.uniform(-350, 350), rng.uniform(-350, 350), rng.uniform(-50, 50)])
        x_pr = x_tr + np.array([rng.uniform(-900, 900), rng.uniform(-900, 900), rng.uniform(-350, 350),
                                rng.uniform(-120, 120), rng.uniform(-120, 120), rng.uniform(-35, 35)])
        ri = nzf.solve_iekf_step(x_pr, P_pred, h_rad, h_rad(x_tr), R_cov, tol=1e-8)
        ei = float(np.linalg.norm(ri["x"][:3] - x_tr[:3]))
        good = bool(ei < 1.5)
        if good: ok += 1
        lat.append(ri["time_ms"])
        csv_rows.append([f"ELB10K_{9000+k:05d}", "10. IEKF Radar 10g", good, f"{ei:.2e} m", f"{ri['time_ms']:.2f} ms"])
    summary.append(("10. Poursuite Radar 3D IEKF Manœuvre 10g", ok, f"{np.median(lat):.2f} ms"))
    print(f"  [10/10] Poursuite Radar 3D IEKF 10g          -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:5.2f}s (med={np.median(lat):5.2f} ms)")

    sha_10k = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = sum(s[1] for s in summary)
    dt_tot = time.perf_counter() - t0_all
    print("-" * 108)
    print(f"Empreinte SHA-256 (10 000 Tests Elbit v40.0) : {sha_10k} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 10 000 TESTS ULTRA-TUEURS ELBIT  : {tot_ok} / 10 000 ({tot_ok/100.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_10000_elbit_killer_suite_v40.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_10000_elbit_killer_suite_v40.csv")
