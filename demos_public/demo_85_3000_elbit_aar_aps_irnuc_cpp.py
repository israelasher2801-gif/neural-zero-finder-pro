#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v42.0 — CERTIFICATION 3 000 TESTS C++ (-O3) : AAR RAVITAILLEMENT, APS IRON FIST & IR SCD (0 % SCIPY)
3 Filieres Supplementaires Elbit Aerospace / Land / ISTAR-SCD x 1 000 Cas = 3 000 Systemes Temps Reel :
  01. Ravitaillement en Vol Automatique AAR (Sillage Aerodynamique Non Lineaire) [C++ -O3]
  02. Protection Active Blindes APS (Iron Fist — Interception ATGM/RPG)          [C++ -O3]
  03. Calibration Radiometrique IR Refroidi (SCD — Inversion Non Lineaire NUC)  [C++ -O3].
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.native_elbit_cpp import solve_aar_docking_cpp, solve_aps_ironfist_cpp, solve_ir_nuc_inverse_cpp

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v42.0 — CERTIFICATION 3 000 TESTS C++ (-O3) : AAR DOCKING, APS IRON FIST & IR SCD (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122085)
    csv_rows = []

    # Pre-chauffage JIT C++
    _ = solve_aar_docking_cpp(-12.0, 4.0, 2.0, -0.5)
    _ = solve_aps_ironfist_cpp([120.0, 15.0, 8.0], [-450.0, -50.0, -25.0])
    _ = solve_ir_nuc_inverse_cpp(1500.0)

    # 01. Ravitaillement en Vol Automatique AAR (1 000 cas)
    tf0 = time.perf_counter()
    ok_1, us_1 = 0, []
    for k in range(1000):
        dx0 = float(rng.uniform(-18.0, -6.0))
        dy0 = float(rng.uniform(-6.0, 6.0))
        vx0 = float(rng.uniform(0.5, 3.0))
        vy0 = float(rng.uniform(-1.0, 1.0))
        bow = float(rng.uniform(1.0, 4.0))
        tf_sim = float(rng.uniform(5.0, 8.5))
        tc = time.perf_counter()
        u, nit = solve_aar_docking_cpp(dx0, dy0, vx0, vy0, bow_strength=bow, tf=tf_sim)
        us = (time.perf_counter() - tc) * 1e6
        good = bool(nit < 25 and np.all(np.isfinite(u)))
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"ELB16K_{k:04d}", "01. AAR Aerial Refuel C++", good, f"nit={nit}", f"{us:.1f} us"])
    print(f"  [01/03] Ravitaillement en Vol AAR C++ (-O3)  -> {ok_1:4d}/1000 ({ok_1/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_1):4.1f} us)")

    # 02. Protection Active Blindes APS Iron Fist (1 000 cas)
    tf0 = time.perf_counter()
    ok_2, us_2 = 0, []
    for k in range(1000):
        p_th = np.array([rng.uniform(70.0, 180.0), rng.uniform(-40.0, 40.0), rng.uniform(3.0, 25.0)])
        v_th = np.array([rng.uniform(-900.0, -250.0), rng.uniform(-80.0, 80.0), rng.uniform(-50.0, -5.0)])
        tc = time.perf_counter()
        t_fire, az_el = solve_aps_ironfist_cpp(p_th, v_th, drag_k=0.15, v_cm=250.0, r_kill=8.0)
        us = (time.perf_counter() - tc) * 1e6
        scale = (1.0 - np.exp(-0.15 * t_fire)) / 0.15
        p_imp = p_th + v_th * scale
        gap_err = abs(float(np.linalg.norm(p_imp)) - (8.0 + 250.0 * t_fire))
        good = bool(gap_err < 1e-6 and t_fire > 0.0)
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"ELB16K_{1000+k:04d}", "02. APS Iron Fist C++", good, f"{gap_err:.2e} m", f"{us:.1f} us"])
    print(f"  [02/03] Protection Active APS Iron Fist C++  -> {ok_2:4d}/1000 ({ok_2/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_2):4.1f} us)")

    # 03. Calibration Radiometrique Detecteurs IR Refroidis SCD (1 000 cas)
    tf0 = time.perf_counter()
    ok_3, us_3 = 0, []
    for k in range(1000):
        phi_true = float(rng.uniform(0.05, 2.2))
        y_adu = 150.0 + 1200.0 * phi_true - 45.0 * (phi_true ** 2) + 320.0 * (1.0 - np.exp(-2.5 * phi_true))
        tc = time.perf_counter()
        phi_est, _ = solve_ir_nuc_inverse_cpp(y_adu)
        us = (time.perf_counter() - tc) * 1e6
        err_phi = abs(phi_est - phi_true)
        good = bool(err_phi < 1e-10)
        if good: ok_3 += 1
        us_3.append(us)
        csv_rows.append([f"ELB16K_{2000+k:04d}", "03. IR SCD NUC Inverse C++", good, f"{err_phi:.2e}", f"{us:.1f} us"])
    print(f"  [03/03] Calibration IR Refroidi SCD C++ (-O3)-> {ok_3:4d}/1000 ({ok_3/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_3):4.1f} us)")

    sha_3k = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3
    print("-" * 108)
    print(f"Empreinte SHA-256 (3 000 AAR/APS/IR-SCD v42.0) : {sha_3k} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL AAR, APS IRON FIST & IR SCD C++   : {tot_ok} / 3 000 ({tot_ok/30.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_3000_elbit_aar_aps_irnuc_v42.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_3000_elbit_aar_aps_irnuc_v42.csv")
