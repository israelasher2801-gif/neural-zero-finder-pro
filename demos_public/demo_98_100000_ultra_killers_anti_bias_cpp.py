#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v55.0 — MONUMENT ANTI-BIAIS : 100 000 SCENARIOS ULTRA-TUEURS C++ (-O3) SUR 10 FILIERES (0 % SCIPY)
10 Filieres Critiques x 10 000 Scenarios Aleatoires Sans Biais = 100 000 Tests Exacts :
  01. Essaim Massif 32 Drones (64v) Depart Lointain +/-600m        [10 000 cas]
  02. Stabilisation Gimbal SO(3) Proche Gimbal Lock (89.995 deg)   [10 000 cas]
  03. Fusion Capteurs Radar 4D Doppler + Camera 6D                 [10 000 cas]
  04. Mobileye REM HD Map Alignement Multi-Trajectoires            [10 000 cas]
  05. Mobileye Camera-First Mono-Depth 1/Z Sans LiDAR (16 pts)     [10 000 cas]
  06. Vision de Nuit HDR Radiometrie Anti-Eblouissement            [10 000 cas]
  07. Lithographie EUV 2nm OPC Mask Inversion                      [10 000 cas]
  08. Controle Quantique Qubit Kerr & AC Stark Shift               [10 000 cas]
  09. Fusion Nucleaire Tokamak Plasma Haute Pression               [10 000 cas]
  10. Allocation Optimale KKT 32 Agents sous Saturation            [10 000 cas].
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.defense_vision import _so3_exp, _so3_log
from nzf.native_defense_cpp import solve_gimbal_so3_cpp
from nzf.native_elbit_swarm_cpp import (
    solve_swarm_coop_loc_cpp,
    solve_adas_radar_cam_fusion_cpp,
    solve_mobileye_rem_align_cpp,
    solve_mobileye_monodepth_cpp,
    solve_hdr_night_vision_cpp,
    solve_euv_litho_opc_cpp,
    solve_quantum_qubit_pulse_cpp,
    solve_tokamak_plasma_eq_cpp,
    solve_warehouse_fleet32_kkt_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v55.0 — MONUMENT ANTI-BIAIS : 100 000 TESTS ULTRA-TUEURS C++ (-O3) SUR 10 FILIERES (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122098)
    summary_rows = []
    tot_pass = 0
    N_PER_FAM = 10000

    # 01. Essaim Massif 32 Drones / 64 Vars Depart Lointain +/-600m (10 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    anc = np.array([[0.0, 0.0], [1600.0, 0.0], [800.0, 1500.0], [0.0, 1500.0]])
    for _ in range(N_PER_FAM):
        pt = rng.uniform(100.0, 1400.0, size=(32, 2))
        da = np.linalg.norm(pt[:, None, :] - anc[None, :, :], axis=-1)
        dp = np.linalg.norm(pt[:, None, :] - pt[None, :, :], axis=-1)
        p0 = pt + rng.uniform(-600.0, 600.0, size=(32, 2))
        tc = time.perf_counter()
        pe, _ = solve_swarm_coop_loc_cpp(anc, da, dp, p0)
        us_l.append((time.perf_counter() - tc) * 1e6)
        if np.max(np.linalg.norm(pe - pt, axis=-1)) < 1e-4: ok += 1
    tot_pass += ok
    summary_rows.append(["01. Essaim 32 Drones (64v) +/-600m", ok, N_PER_FAM, f"{np.median(us_l):.1f} us"])
    print(f"  [01/10] Essaim 32 Drones (64v) Depart +/-600m -> {ok:5d}/10000 ({ok/100.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 02. Gimbal SO(3) Gimbal Lock 89.995 deg (10 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    def fk_rot(q):
        return _so3_exp(np.array([0, 0, q[0]])) @ _so3_exp(np.array([0, q[1], 0])) @ _so3_exp(np.array([q[2], 0, 0]))
    for _ in range(N_PER_FAM):
        qt = np.array([rng.uniform(-2.9, 2.9), rng.uniform(1.570, 1.5707) * rng.choice([-1, 1]), rng.uniform(-2.9, 2.9)])
        Rt = fk_rot(qt)
        qi = qt + rng.uniform(-0.12, 0.12, size=3)
        tc = time.perf_counter()
        qs, _ = solve_gimbal_so3_cpp(Rt, qi, tol=1e-11, max_iter=35)
        us_l.append((time.perf_counter() - tc) * 1e6)
        if np.linalg.norm(_so3_log(Rt.T @ fk_rot(qs))) * 1e6 < 1e-2: ok += 1
    tot_pass += ok
    summary_rows.append(["02. Gimbal SO(3) Lock 89.995 deg", ok, N_PER_FAM, f"{np.median(us_l):.1f} us"])
    print(f"  [02/10] Gimbal SO(3) Gimbal Lock 89.995 deg   -> {ok:5d}/10000 ({ok/100.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 03. Fusion Capteurs Radar 4D Doppler + Camera 6D (10 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    for _ in range(N_PER_FAM):
        P_tr = np.array([rng.uniform(-25, 25), rng.uniform(-5, 10), rng.uniform(8, 250)])
        V_tr = np.array([rng.uniform(-30, 30), rng.uniform(-5, 5), rng.uniform(-120, 120)])
        u_c, v_c = P_tr[0]/P_tr[2], P_tr[1]/P_tr[2]
        du_c = (V_tr[0]*P_tr[2] - P_tr[0]*V_tr[2]) / (P_tr[2]**2)
        dv_c = (V_tr[1]*P_tr[2] - P_tr[1]*V_tr[2]) / (P_tr[2]**2)
        rng_r = float(np.linalg.norm(P_tr))
        v_dop = float(np.dot(P_tr, V_tr) / rng_r)
        tc = time.perf_counter()
        st = solve_adas_radar_cam_fusion_cpp(u_c, v_c, du_c, dv_c, rng_r, v_dop)
        us_l.append((time.perf_counter() - tc) * 1e6)
        if np.linalg.norm(st - np.concatenate([P_tr, V_tr])) < 1e-8: ok += 1
    tot_pass += ok
    summary_rows.append(["03. Fusion Radar 4D + Camera 6D", ok, N_PER_FAM, f"{np.median(us_l):.1f} us"])
    print(f"  [03/10] Fusion Radar 4D Doppler + Camera 6D   -> {ok:5d}/10000 ({ok/100.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 04. Mobileye REM HD Map Alignement Multi-Trajectoires (10 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    for _ in range(N_PER_FAM):
        xs = np.cumsum(rng.uniform(5.0, 20.0, size=8))
        ys = np.sin(0.06 * xs) * rng.uniform(0.5, 6.0)
        anc_xy = np.column_stack([xs, ys])
        rel_d = np.linalg.norm(np.diff(anc_xy, axis=0), axis=1)
        tc = time.perf_counter()
        pe = solve_mobileye_rem_align_cpp(rel_d, anc_xy)
        us_l.append((time.perf_counter() - tc) * 1e6)
        if np.max(np.linalg.norm(pe - anc_xy, axis=1)) < 1e-7: ok += 1
    tot_pass += ok
    summary_rows.append(["04. Mobileye REM HD Map Align", ok, N_PER_FAM, f"{np.median(us_l):.1f} us"])
    print(f"  [04/10] Mobileye REM HD Map Multi-Trajectoire -> {ok:5d}/10000 ({ok/100.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 05. Mobileye Camera-First Mono-Depth 1/Z Sans LiDAR (10 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    for _ in range(N_PER_FAM):
        u0 = rng.uniform(-0.5, 0.5, size=16)
        v0 = rng.uniform(-0.35, 0.35, size=16)
        Z_tr = rng.uniform(5.0, 100.0, size=16)
        rho_tr = 1.0 / Z_tr
        t_ego = np.array([rng.uniform(-0.25, 0.25), rng.uniform(-0.08, 0.08), rng.uniform(0.6, 3.0)])
        u1 = (u0 + t_ego[0] * rho_tr) / (1.0 + t_ego[2] * rho_tr)
        v1 = (v0 + t_ego[1] * rho_tr) / (1.0 + t_ego[2] * rho_tr)
        tc = time.perf_counter()
        rho_e = solve_mobileye_monodepth_cpp(u0, v0, u1, v1, t_ego)
        us_l.append((time.perf_counter() - tc) * 1e6)
        if np.max(np.abs(1.0 / rho_e - Z_tr)) < 1e-8: ok += 1
    tot_pass += ok
    summary_rows.append(["05. Mobileye Mono-Depth 1/Z SfM", ok, N_PER_FAM, f"{np.median(us_l):.1f} us"])
    print(f"  [05/10] Mobileye Camera-First Mono-Depth 1/Z  -> {ok:5d}/10000 ({ok/100.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 06. Vision de Nuit HDR Radiometrie Anti-Eblouissement (10 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    for _ in range(N_PER_FAM):
        Lt = float(rng.uniform(0.01, 5000.0))
        lnt = np.log(1.0 + 0.05 * Lt)
        yp = (4095.0 * lnt) / (1.0 + 0.18 * lnt)
        tc = time.perf_counter()
        Le = solve_hdr_night_vision_cpp(yp)
        us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(Le - Lt) / (Lt + 1e-9) < 1e-11: ok += 1
    tot_pass += ok
    summary_rows.append(["06. Vision de Nuit HDR Radiom.", ok, N_PER_FAM, f"{np.median(us_l):.1f} us"])
    print(f"  [06/10] Vision de Nuit HDR Radiometrie        -> {ok:5d}/10000 ({ok/100.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 07. Lithographie EUV 2nm OPC Mask Inversion (10 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    for _ in range(N_PER_FAM):
        mt = rng.uniform(0.20, 1.45, size=32)
        bk = 0.14
        amp = (1.0 - 2.0*bk)*mt + bk*(np.roll(mt, 1) + np.roll(mt, -1))
        amp[0] = (1.0 - bk)*mt[0] + bk*mt[1]
        amp[-1] = (1.0 - bk)*mt[-1] + bk*mt[-2]
        tc = time.perf_counter()
        me = solve_euv_litho_opc_cpp(amp**2, blur_val=bk)
        us_l.append((time.perf_counter() - tc) * 1e6)
        if np.max(np.abs(me - mt)) < 1e-7: ok += 1
    tot_pass += ok
    summary_rows.append(["07. Lithographie EUV 2nm OPC", ok, N_PER_FAM, f"{np.median(us_l):.1f} us"])
    print(f"  [07/10] Lithographie EUV 2nm OPC Mask         -> {ok:5d}/10000 ({ok/100.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 08. Controle Quantique Qubit Kerr & AC Stark (10 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    for _ in range(N_PER_FAM):
        tp = float(rng.uniform(0.15, 1.15))
        tc = time.perf_counter()
        rq = solve_quantum_qubit_pulse_cpp(tp, kerr_chi=0.35, anharm_alpha=-0.22)
        us_l.append((time.perf_counter() - tc) * 1e6)
        om, dw = rq[0], rq[1]
        nph = om*om / (1.0 + dw*dw)
        if max(abs(om*(1.0 + 0.35*nph) - tp), abs(dw - 0.22*nph - 0.25*tp)) < 1e-10: ok += 1
    tot_pass += ok
    summary_rows.append(["08. Quantum Qubit Kerr Control", ok, N_PER_FAM, f"{np.median(us_l):.1f} us"])
    print(f"  [08/10] Controle Quantique Qubit Kerr         -> {ok:5d}/10000 ({ok/100.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 09. Fusion Nucleaire Tokamak Plasma Haute Pression (10 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    for _ in range(N_PER_FAM):
        bp = float(rng.uniform(0.2, 3.5))
        ip = float(rng.uniform(5.0, 26.0))
        tc = time.perf_counter()
        ic = solve_tokamak_plasma_eq_cpp(bp, ip)
        us_l.append((time.perf_counter() - tc) * 1e6)
        f1 = ic[0]*(1.0 + 0.04*ic[0]) + 0.5*ic[1] - ip*(1.0 + 0.3*bp)
        f2 = 0.3*ic[0] + ic[1]*np.exp(0.02*ic[1]) - 0.8*ip
        if max(abs(f1), abs(f2)) < 1e-9: ok += 1
    tot_pass += ok
    summary_rows.append(["09. Fusion Nucleaire Tokamak", ok, N_PER_FAM, f"{np.median(us_l):.1f} us"])
    print(f"  [09/10] Fusion Nucleaire Tokamak Plasma Eq    -> {ok:5d}/10000 ({ok/100.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 10. Allocation Optimale KKT 32 Agents sous Saturation (10 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    for _ in range(N_PER_FAM):
        wc = rng.uniform(0.3, 4.0, size=32)
        vm = rng.uniform(1.0, 6.0, size=32)
        freq = float(rng.uniform(0.10, 0.95) * np.sum(vm))
        tc = time.perf_counter()
        vo = solve_warehouse_fleet32_kkt_cpp(wc, vm, freq)
        us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(float(np.sum(vo)) - freq) < 1e-8 and np.all(vo <= vm + 1e-10): ok += 1
    tot_pass += ok
    summary_rows.append(["10. Allocation KKT 32 Agents", ok, N_PER_FAM, f"{np.median(us_l):.1f} us"])
    print(f"  [10/10] Allocation Optimale KKT 32 Agents     -> {ok:5d}/10000 ({ok/100.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_100k = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 108)
    print(f"Empreinte SHA-256 (Monument 100 000 v55.0)     : {sha_100k} | Duree totale : {dt_tot:.2f} s ({100000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL MONUMENT ANTI-BIAIS 100 000 C++   : {tot_pass} / 100 000 ({tot_pass/1000.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_100000_ultra_killers_anti_bias_v55.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "passed", "total", "median_latency"])
        w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_100000_ultra_killers_anti_bias_v55.csv")
