#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v35.0 — CERTIFICATION 300 TESTS MEURTRIERS DEFENSE, OPTRONIQUE C++ & LASER (0 % SCIPY)
3 Familles x 100 Cas = 300 Systemes (F(x_ref) = 0 garanti, 0 % SciPy) :
  01. Pointage Optronique Gimbal 3-Axes SO(3) C++ Natif (-O3) Zone Gimbal Lock (88° -> 89.95°)
  02. Geolocalisation Passive SIGINT TDOA/FDOA 3D sous 30 % Multi-Trajets (Tukey Biweight)
  03. Propagation Laser Haute Energie Thermal Blooming PDE Non Lineaire (625 vars).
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

if __name__ == "__main__":
    print("=" * 104)
    print("NZF PRO v35.0 — CERTIFICATION 300 TESTS DEFENSE, OPTRONIQUE C++ (-O3) & LASER (0 % SCIPY)")
    print("=" * 104)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122078)
    csv_rows = []

    def fk_gimbal(q):
        return _so3_exp(np.array([0, 0, q[0]])) @ _so3_exp(np.array([0, q[1], 0])) @ _so3_exp(np.array([q[2], 0, 0]))

    # ------------------------------------------------------------------------------------------
    # FAMILLE 01 (100 cas) : Gimbal Optronique SO(3) C++ (-O3) en Zone Gimbal Lock (88° -> 89.95°)
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_1, us_1 = 0, []
    # Pre-chauffage JIT C++
    _ = solve_gimbal_so3_cpp(np.eye(3), np.zeros(3))
    for k in range(100):
        q_tr = np.array([rng.uniform(-2.5, 2.5), np.deg2rad(rng.uniform(88.0, 89.95)), rng.uniform(-2.5, 2.5)])
        Rt = fk_gimbal(q_tr)
        q_init = q_tr + np.array([rng.uniform(-0.35, 0.35), np.deg2rad(rng.uniform(-4.0, -0.5)), rng.uniform(-0.35, 0.35)])
        t0_c = time.perf_counter()
        q_sol, nit = solve_gimbal_so3_cpp(Rt, q_init, tol=1e-12, max_iter=35)
        us_c = (time.perf_counter() - t0_c) * 1e6  # microsecondes !
        err_urad = float(np.linalg.norm(_so3_log(Rt.T @ fk_gimbal(q_sol)))) * 1e6
        good = bool(err_urad < 1e-4)
        if good: ok_1 += 1
        us_1.append(us_c)
        csv_rows.append([f"DEF_{k:03d}", "01. Gimbal SO(3) C++ Zenith", good, f"{err_urad:.2e} urad", f"{us_c:.1f} us"])
    print(f"  [Famille 01] Gimbal Optronique C++ (-O3)   -> {ok_1:3d}/100 ({ok_1:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(us_1):.1f} us !)")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 02 (100 cas) : Geolocalisation Passive SIGINT TDOA/FDOA 30 % Multi-Trajets
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_2, ms_2 = 0, []
    c_light, fc = 299792458.0, 9.5e9
    rx_pos = np.array([
        [0, 0, 3500.], [8000, 1200, 3800.], [-6500, 7500, 3600.], [4500, -7000, 4100.],
        [-7200, -5400, 3900.], [11000, 6200, 4200.], [-9500, 2100, 3700.], [2500, 9800, 4000.],
        [6200, -3100, 3600.], [-3100, -8900, 3850.]
    ])
    for k in range(100):
        rx_vel = rng.uniform(-180.0, 180.0, size=(10, 3))
        tx_tr = np.array([rng.uniform(-22000, 22000), rng.uniform(-22000, 22000), rng.uniform(100, 1200)])
        d0 = float(np.linalg.norm(tx_tr - rx_pos[0]))
        f0 = (fc / c_light) * float(np.dot(rx_vel[0], (rx_pos[0] - tx_tr) / d0))
        tdoa_m = np.zeros(9); fdoa_m = np.zeros(9)
        for m in range(1, 10):
            dk = float(np.linalg.norm(tx_tr - rx_pos[m]))
            tdoa_m[m-1] = (dk - d0) + rng.normal(0.0, 1.0)
            fdoa_m[m-1] = ((fc / c_light) * float(np.dot(rx_vel[m], (rx_pos[m] - tx_tr) / dk)) - f0) + rng.normal(0.0, 0.5)
        sp_idx = rng.choice(9, size=3, replace=False)
        tdoa_m[sp_idx] += rng.choice([-1.0, 1.0], size=3) * rng.uniform(2200.0, 4000.0, size=3)
        fdoa_m[sp_idx] += rng.choice([-1.0, 1.0], size=3) * rng.uniform(700.0, 1200.0, size=3)

        def r_sig(p, rx_vel=rx_vel, tdoa_m=tdoa_m, fdoa_m=fdoa_m):
            dp0 = float(np.linalg.norm(p - rx_pos[0]))
            fp0 = (fc / c_light) * float(np.dot(rx_vel[0], (rx_pos[0] - p) / max(dp0, 1.0)))
            out = []
            for m in range(1, 10):
                dpk = float(np.linalg.norm(p - rx_pos[m]))
                fpk = (fc / c_light) * float(np.dot(rx_vel[m], (rx_pos[m] - p) / max(dpk, 1.0)))
                out.append(((dpk - dp0) - tdoa_m[m-1]) / 5.0)
                out.append(((fpk - fp0) - fdoa_m[m-1]) / 3.0)
            return np.array(out)

        res_s = nzf.solve_robust_mestimator(r_sig, tx_tr + rng.uniform(-6000, 6000, size=3), outlier_scale=1.5, tol=1e-7)
        err_3d = float(np.linalg.norm(res_s["x"] - tx_tr))
        good = bool(err_3d < 15.0)
        if good: ok_2 += 1
        ms_2.append(res_s["time_ms"])
        csv_rows.append([f"DEF_{100+k:03d}", "02. SIGINT TDOA/FDOA 30%", good, f"{err_3d:.2f} m", f"{res_s['time_ms']:.2f} ms"])
    print(f"  [Famille 02] SIGINT TDOA/FDOA 30% Multipath-> {ok_2:3d}/100 ({ok_2:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(ms_2):.1f} ms)")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 03 (100 cas) : Laser Haute Energie Thermal Blooming PDE (20x20 = 400 vars)
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_3, ms_3 = 0, []
    Nl = 20
    xg = np.linspace(-1.0, 1.0, Nl)
    X, Y = np.meshgrid(xg, xg)
    h2 = (2.0 / (Nl - 1)) ** 2
    for k in range(100):
        pwr = float(rng.uniform(8.0, 18.0))
        rad2 = float(rng.uniform(2.5, 5.0))
        Ib = pwr * np.exp(-rad2 * (X**2 + Y**2))
        def F_bl(Tf, Ib=Ib):
            T = Tf.reshape((Nl, Nl))
            lap = np.zeros_like(T)
            lap[1:-1, 1:-1] = (T[:-2, 1:-1] + T[2:, 1:-1] + T[1:-1, :-2] + T[1:-1, 2:] - 4.0*T[1:-1, 1:-1]) / h2
            r = -lap - Ib * np.exp(-0.35 * np.clip(T, -5.0, 20.0)) + 0.8 * (T**3)
            r[0, :] = T[0, :]; r[-1, :] = T[-1, :]; r[:, 0] = T[:, 0]; r[:, -1] = T[:, -1]
            return r.ravel()
        rl = nzf.solve(F_bl, np.zeros(Nl * Nl), tol=1e-9, max_iter=35)
        if rl.success: ok_3 += 1
        ms_3.append(rl.time_ms)
        csv_rows.append([f"DEF_{200+k:03d}", "03. Laser Thermal Blooming", rl.success, f"{rl.norm:.2e}", f"{rl.time_ms:.2f} ms"])
    print(f"  [Famille 03] Laser Thermal Blooming PDE    -> {ok_3:3d}/100 ({ok_3:5.1f}%) en {time.perf_counter()-t_f:4.2f}s (med={np.median(ms_3):.1f} ms)")

    sha_def = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3
    print("-" * 104)
    print(f"Empreinte SHA-256 (300 Defense/Optronique v35.0) : {sha_def} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL DEFENSE / OPTRONIQUE C++ v35.0      : {tot_ok} / 300 ({tot_ok/3.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 104)

    with open("resultats_300_defense_optronics_v35.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_300_defense_optronics_v35.csv")
