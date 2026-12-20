#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v44.0 — AUDIT ADVERSARIAL CRUEL ELBIT SYSTEMS : 1 000 STRESS-TESTS EXTREMES (0 % SCIPY)
Verification de survie deterministe (0 NaN, 0 Inf, 0 crash) sous conditions limites :
  01. Gimbal SO(3) Ultra-Singulier (89.995 deg)               [200 cas]
  02. Orbite Quasi-Parabolique Kepler (ecc = 0.990 -> 0.998)  [200 cas]
  03. C4I Routage Wardrop-KKT Sous Congestion Extreme 100x    [200 cas]
  04. Ravitaillement AAR & APS Iron Fist Mach 4               [200 cas]
  05. EW DF/RWR Interferometrie + Bruit Phase                 [200 cas].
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
from nzf.native_elbit_cpp import (
    solve_space_kepler_cpp,
    solve_c4i_wardrop_cpp,
    solve_aar_docking_cpp,
    solve_aps_ironfist_cpp,
    solve_ew_df_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v44.0 — AUDIT ADVERSARIAL CRUEL ELBIT SYSTEMS : 1 000 STRESS-TESTS EXTREMES (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122087)
    csv_rows = []

    # 01. Gimbal SO(3) Ultra-Singulier 89.995 deg (200 cas)
    def fk_g(q):
        return _so3_exp(np.array([0, 0, q[0]])) @ _so3_exp(np.array([0, q[1], 0])) @ _so3_exp(np.array([q[2], 0, 0]))
    ok_1 = 0
    for k in range(200):
        q_tr = np.array([rng.uniform(-3.0, 3.0), np.deg2rad(rng.uniform(89.90, 89.995)), rng.uniform(-3.0, 3.0)])
        Rt = fk_g(q_tr)
        qi = q_tr + np.array([rng.uniform(-0.4, 0.4), np.deg2rad(rng.uniform(-5.0, -0.5)), rng.uniform(-0.4, 0.4)])
        qs, _ = solve_gimbal_so3_cpp(Rt, qi, tol=1e-12, max_iter=40)
        eurad = float(np.linalg.norm(_so3_log(Rt.T @ fk_g(qs)))) * 1e6
        good = bool(eurad < 1e-3 and np.all(np.isfinite(qs)))
        if good: ok_1 += 1
        csv_rows.append([f"ADV_{k:04d}", "01. Gimbal 89.995 deg", good, f"{eurad:.2e} urad"])
    print(f"  [01/05] Gimbal SO(3) Ultra-Singulier (89.995°) -> {ok_1:3d}/200 ({ok_1/2.0:5.1f}%)")

    # 02. Kepler Quasi-Parabolique ecc = 0.990 -> 0.998 (200 cas)
    ok_2 = 0
    for k in range(200):
        Et = float(rng.uniform(-3.1, 3.1))
        ecc = float(rng.uniform(0.990, 0.998))
        M = Et - ecc * np.sin(Et)
        Ee, _ = solve_space_kepler_cpp(M, ecc, max_iter=35)
        err = abs(Ee - Et)
        good = bool(err < 1e-10 and np.isfinite(Ee))
        if good: ok_2 += 1
        csv_rows.append([f"ADV_{200+k:04d}", "02. Kepler ecc=0.998", good, f"{err:.2e} rad"])
    print(f"  [02/05] Kepler Quasi-Parabolique (ecc=0.998)   -> {ok_2:3d}/200 ({ok_2/2.0:5.1f}%)")

    # 03. C4I Wardrop-KKT Congestion Extreme 100x (200 cas)
    ok_3 = 0
    for k in range(200):
        t0_p = rng.uniform(0.5, 10.0, size=12)
        cap_p = rng.uniform(2.0, 20.0, size=12)
        dem = float(rng.uniform(100.0, 600.0))
        fl, _ = solve_c4i_wardrop_cpp(t0_p, cap_p, dem)
        err = abs(float(np.sum(fl)) - dem)
        good = bool(err < 1e-8 and np.all(np.isfinite(fl)))
        if good: ok_3 += 1
        csv_rows.append([f"ADV_{400+k:04d}", "03. C4I Congestion 100x", good, f"{err:.2e}"])
    print(f"  [03/05] C4I Wardrop Congestion Extreme 100x    -> {ok_3:3d}/200 ({ok_3/2.0:5.1f}%)")

    # 04. Ravitaillement AAR & APS Iron Fist Hypersonique (200 cas)
    ok_4 = 0
    for k in range(200):
        u, nit_a = solve_aar_docking_cpp(rng.uniform(-22, -5), rng.uniform(-7, 7), rng.uniform(0.5, 3.5), rng.uniform(-1.5, 1.5), bow_strength=3.5, tf=6.5)
        tf_aps, az = solve_aps_ironfist_cpp([rng.uniform(80, 200), rng.uniform(-30, 30), 10.0], [rng.uniform(-1400, -400), 0.0, -10.0])
        good = bool(nit_a < 45 and np.all(np.isfinite(u)) and tf_aps > 0.0 and np.all(np.isfinite(az)))
        if good: ok_4 += 1
        csv_rows.append([f"ADV_{600+k:04d}", "04. AAR + APS Mach 4", good, f"tf={tf_aps:.3f}s"])
    print(f"  [04/05] AAR Sillage Fort & APS Mach 4          -> {ok_4:3d}/200 ({ok_4/2.0:5.1f}%)")

    # 05. EW DF/RWR Interferometre avec Bruit de Phase +/- 8 deg (200 cas)
    ok_5 = 0
    bases = np.array([0.5, 1.3, 2.7, 4.9, 8.1, 13.5], dtype=np.float64)
    for k in range(200):
        th_t = float(rng.uniform(-1.30, 1.30))
        noise = rng.normal(0.0, np.deg2rad(4.0), size=6)
        dphi = ((2.0 * np.pi * bases * np.sin(th_t) + noise + np.pi) % (2.0 * np.pi)) - np.pi
        th_e, _ = solve_ew_df_cpp(bases, dphi)
        err_deg = abs(np.rad2deg(th_e - th_t))
        good = bool(err_deg < 0.5 and np.isfinite(th_e))
        if good: ok_5 += 1
        csv_rows.append([f"ADV_{800+k:04d}", "05. EW DF Bruit Phase", good, f"{err_deg:.3f} deg"])
    print(f"  [05/05] EW DF/RWR sous Bruit Phase (+/-8 deg)  -> {ok_5:3d}/200 ({ok_5/2.0:5.1f}%)")

    sha_adv = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3 + ok_4 + ok_5
    print("-" * 108)
    print(f"Empreinte SHA-256 (1 000 Tests Cruels v44.0)   : {sha_adv} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE AUDIT ADVERSARIAL CRUEL ELBIT C++        : {tot_ok} / 1 000 ({tot_ok/10.0:.2f} %) | 0 Crash / 0 % SciPy")
    print("=" * 108)

    with open("resultats_1000_elbit_adversarial_v44.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "metric"])
        w.writerows(csv_rows)
