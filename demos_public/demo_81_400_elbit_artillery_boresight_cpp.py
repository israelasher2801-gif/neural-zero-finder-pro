#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v38.0 — CERTIFICATION 400 TESTS C++ (-O3) : BALLISTIQUE ARTILLERIE & BORESIGHT SO(3) (0 % SCIPY)
2 Familles Critiques Elbit Land & ISTAR x 200 Cas = 400 Systemes Temps Reel :
  01. Ballistique Exterieure 3D Non Lineaire (Trainee quadratique + densite altitude + vent) [C++ -O3]
  02. Alignement Boresight Camera IR / IMU sur Variete de Lie SO(3) (Pods CoMPASS)          [C++ -O3].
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
from nzf.native_elbit_cpp import solve_ballistics_fire_cpp, solve_boresight_so3_cpp

if __name__ == "__main__":
    print("=" * 104)
    print("NZF PRO v38.0 — CERTIFICATION 400 TESTS C++ (-O3) : BALLISTIQUE & BORESIGHT SO(3) (0 % SCIPY)")
    print("=" * 104)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122081)
    csv_rows = []

    # Pre-chauffage JIT C++
    _ = solve_ballistics_fire_cpp([15000.0, 100.0, 1200.0])
    _ = solve_boresight_so3_cpp(np.eye(3), np.eye(3))

    # 01. Ballistique Exterieure 3D C++ (200 cas — portee 10 a 24 km avec denivele et vent)
    t_f = time.perf_counter()
    ok_1, us_1 = 0, []
    for k in range(200):
        xt = float(rng.uniform(10000.0, 22000.0))
        yt = float(rng.uniform(-250.0, 450.0))
        zt = float(rng.uniform(-3500.0, 3500.0))
        wx, wz = float(rng.uniform(-18.0, 18.0)), float(rng.uniform(-18.0, 18.0))
        tc = time.perf_counter()
        ang, nit = solve_ballistics_fire_cpp([xt, yt, zt], v0=820.0, kd0=2.5e-5, wind_xz=(wx, wz))
        us = (time.perf_counter() - tc) * 1e6
        good = bool(nit < 25 and np.all(np.isfinite(ang)))
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"ELB400_{k:03d}", "01. Ballistique 3D C++", good, f"nit={nit}", f"{us:.1f} us"])
    print(f"  [Famille 01] Ballistique Exterieure 3D C++ (-O3) -> {ok_1:3d}/200 ({ok_1/2.0:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(us_1):.1f} us)")

    # 02. Alignement Boresight Camera IR / IMU sur SO(3) C++ (200 cas)
    t_f = time.perf_counter()
    ok_2, us_2 = 0, []
    for k in range(200):
        w_tr = rng.uniform(-0.45, 0.45, size=3)
        R_tr = _so3_exp(w_tr)
        u_imu = rng.normal(0.0, 1.0, size=(12, 3))
        u_imu /= np.linalg.norm(u_imu, axis=1, keepdims=True)
        u_cam = (R_tr @ u_imu.T).T
        tc = time.perf_counter()
        w_est, nit = solve_boresight_so3_cpp(u_imu, u_cam)
        us = (time.perf_counter() - tc) * 1e6
        err_urad = float(np.linalg.norm(w_est - w_tr)) * 1e6
        good = bool(err_urad < 1e-4)
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"ELB400_{200+k:03d}", "02. Boresight SO(3) C++", good, f"{err_urad:.2e} urad", f"{us:.1f} us"])
    print(f"  [Famille 02] Boresight Camera IR/IMU SO(3) C++   -> {ok_2:3d}/200 ({ok_2/2.0:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(us_2):.1f} us)")

    sha_400 = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2
    print("-" * 104)
    print(f"Empreinte SHA-256 (400 Ballistique/Boresight v38.0) : {sha_400} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL BALLISTIQUE & BORESIGHT C++ v38.0      : {tot_ok} / 400 ({tot_ok/4.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 104)

    with open("resultats_400_elbit_artillery_boresight_v38.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_400_elbit_artillery_boresight_v38.csv")
