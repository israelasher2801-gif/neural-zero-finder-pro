#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v39.0 — CERTIFICATION 600 TESTS C++ (-O3) : NAVAL SONAR, RADIO SDR & CASQUE HMDS (0 % SCIPY)
3 Filieres Elbit Supplementaires x 200 Cas = 600 Systemes Temps Reel Embarque :
  01. Naval & Sous-Marin : Acoustic Ray-Tracing Thermocline de Munk         [C++ -O3]
  02. C4I & Radio Tactique SDR (E-LynX) : Pre-Distorsion Non Lineaire Saleh  [C++ -O3]
  03. Aerospace & Avionique : Tracking Casque Pilote HMDS 6-DDL sur SE(3)    [C++ -O3].
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.defense_vision import _so3_exp
from nzf.native_elbit_cpp import solve_sonar_ray_cpp, solve_sdr_dpd_cpp, solve_helmet_se3_cpp

if __name__ == "__main__":
    print("=" * 104)
    print("NZF PRO v39.0 — CERTIFICATION 600 TESTS C++ (-O3) : NAVAL SONAR, SDR DPD & CASQUE HMDS (0 % SCIPY)")
    print("=" * 104)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122082)
    csv_rows = []

    # Pre-chauffage JIT C++
    _ = solve_sonar_ray_cpp(4000.0, 50.0, 250.0)
    _ = solve_sdr_dpd_cpp(0.5 + 0.3j)
    _ = solve_helmet_se3_cpp(np.eye(3), np.eye(3))

    # 01. Naval & Sous-Marin : Acoustic Ray-Tracing Thermocline (200 cas)
    t_f = time.perf_counter()
    ok_1, us_1 = 0, []
    for k in range(200):
        rt = float(rng.uniform(2500.0, 9000.0))
        zs = float(rng.uniform(20.0, 180.0))
        zt = float(rng.uniform(40.0, 450.0))
        tc = time.perf_counter()
        th, nit = solve_sonar_ray_cpp(rt, zs, zt)
        us = (time.perf_counter() - tc) * 1e6
        good = bool(nit < 25 and np.isfinite(th))
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"ELB600_{k:03d}", "01. Sonar Ray-Tracing C++", good, f"nit={nit}", f"{us:.1f} us"])
    print(f"  [Famille 01] Naval Sonar Ray-Tracing C++ (-O3) -> {ok_1:3d}/200 ({ok_1/2.0:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(us_1):.1f} us)")

    # 02. C4I & Radio Tactique SDR : Pre-Distorsion Non Lineaire Saleh Complexe (200 cas)
    t_f = time.perf_counter()
    ok_2, us_2 = 0, []
    for k in range(200):
        x_true = complex(rng.uniform(-0.45, 0.45), rng.uniform(-0.45, 0.45))
        r = abs(x_true)
        y_target = (2.15 * x_true / (1.0 + 1.15 * r**2)) * np.exp(1j * (1.2 * r**2 / (1.0 + 0.9 * r**2)))
        tc = time.perf_counter()
        x_inv, nit = solve_sdr_dpd_cpp(y_target)
        us = (time.perf_counter() - tc) * 1e6
        err_evm = abs(x_inv - x_true)
        good = bool(err_evm < 1e-9)
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"ELB600_{200+k:03d}", "02. Radio SDR DPD C++", good, f"EVM={err_evm:.2e}", f"{us:.1f} us"])
    print(f"  [Famille 02] Radio Tactique SDR DPD C++ (-O3)  -> {ok_2:3d}/200 ({ok_2/2.0:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(us_2):.1f} us)")

    # 03. Aerospace & Avionique : Tracking Casque Pilote HMDS 6-DDL SE(3) (200 cas)
    t_f = time.perf_counter()
    ok_3, us_3 = 0, []
    p_hel = np.array([
        [0.12, 0.08, 0.05], [0.12, -0.08, 0.05], [-0.10, 0.09, 0.04], [-0.10, -0.09, 0.04],
        [0.02, 0.00, 0.14], [0.08, 0.05, -0.04], [0.08, -0.05, -0.04], [-0.05, 0.00, 0.11]
    ])
    for k in range(200):
        w_tr = rng.uniform(-0.6, 0.6, size=3)
        t_tr = rng.uniform(-0.25, 0.25, size=3)
        R_tr = _so3_exp(w_tr)
        p_cock = (R_tr @ p_hel.T).T + t_tr[None, :]
        tc = time.perf_counter()
        xi_s, nit = solve_helmet_se3_cpp(p_hel, p_cock)
        us = (time.perf_counter() - tc) * 1e6
        err_pose = float(np.hypot(np.linalg.norm(xi_s[:3] - w_tr), np.linalg.norm(xi_s[3:] - t_tr)))
        good = bool(err_pose < 1e-8)
        if good: ok_3 += 1
        us_3.append(us)
        csv_rows.append([f"ELB600_{400+k:03d}", "03. Casque HMDS SE(3) C++", good, f"{err_pose:.2e}", f"{us:.1f} us"])
    print(f"  [Famille 03] Casque Avionique HMDS SE(3) C++   -> {ok_3:3d}/200 ({ok_3/2.0:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(us_3):.1f} us)")

    sha_600 = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3
    print("-" * 104)
    print(f"Empreinte SHA-256 (600 Naval/SDR/HMDS v39.0) : {sha_600} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL NAVAL, SDR & CASQUE HMDS C++    : {tot_ok} / 600 ({tot_ok/6.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 104)

    with open("resultats_600_elbit_naval_sdr_hmds_v39.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_600_elbit_naval_sdr_hmds_v39.csv")
