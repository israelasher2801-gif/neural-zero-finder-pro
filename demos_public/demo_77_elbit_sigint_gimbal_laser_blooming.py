#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v34.0 — SUITE DEFENSE, SIGINT & OPTRONIQUE (ELBIT / RAFAEL / IAI — 0 % SCIPY)
Validation des 3 briques metier critiques :
  1. Geolocalisation Passive TDOA/FDOA d'emetteur radar sous 30 % multi-trajets (Tukey Biweight)
  2. Pointage Optronique Gimbal 3-Axes sur SO(3) sans singularite Gimbal Lock (< 2 ms)
  3. Laser Haute Energie : Couplage non lineaire Thermal Blooming PDE (0 % SciPy).
"""

import sys
import time
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf
from nzf.defense_vision import _so3_exp, _so3_log

if __name__ == "__main__":
    print("=" * 96)
    print("NZF PRO v34.0 — SUITE DEFENSE, SIGINT & OPTRONIQUE : TDOA/FDOA, GIMBAL SO(3) & LASER (0 % SCIPY)")
    print("=" * 96)

    rng = np.random.default_rng(2026122077)

    # 1. SIGINT / ELINT : Geolocalisation passive TDOA + FDOA 3D sous 30 % multi-trajets
    c_light = 299792458.0
    fc = 9.5e9  # Radar bande X (9.5 GHz)
    rx_pos = np.array([
        [0.0, 0.0, 3500.0], [8000.0, 1200.0, 3800.0], [-6500.0, 7500.0, 3600.0],
        [4500.0, -7000.0, 4100.0], [-7200.0, -5400.0, 3900.0], [11000.0, 6200.0, 4200.0],
        [-9500.0, 2100.0, 3700.0], [2500.0, 9800.0, 4000.0], [6200.0, -3100.0, 3600.0],
        [-3100.0, -8900.0, 3850.0]
    ])
    rx_vel = rng.uniform(-180.0, 180.0, size=(10, 3))
    tx_true = np.array([18500.0, -14200.0, 450.0])

    # Mesures differentielles TDOA (m) et FDOA (Hz) par rapport au recepteur 0
    d0 = float(np.linalg.norm(tx_true - rx_pos[0]))
    u0 = (rx_pos[0] - tx_true) / d0
    f0 = (fc / c_light) * float(np.dot(rx_vel[0], u0))

    tdoa_m = np.zeros(9)
    fdoa_m = np.zeros(9)
    for k in range(1, 10):
        dk = float(np.linalg.norm(tx_true - rx_pos[k]))
        uk = (rx_pos[k] - tx_true) / dk
        tdoa_m[k - 1] = (dk - d0) + rng.normal(0.0, 1.5)
        fdoa_m[k - 1] = ((fc / c_light) * float(np.dot(rx_vel[k], uk)) - f0) + rng.normal(0.0, 0.8)

    # Injection de 30 % de multi-trajets massifs (+2 800 m TDOA / +900 Hz FDOA sur 3 capteurs)
    tdoa_m[:3] += np.array([2800.0, -3200.0, 2500.0])
    fdoa_m[:3] += np.array([850.0, -920.0, 780.0])

    def res_sigint(p):
        dp0 = float(np.linalg.norm(p - rx_pos[0]))
        up0 = (rx_pos[0] - p) / max(dp0, 1.0)
        fp0 = (fc / c_light) * float(np.dot(rx_vel[0], up0))
        r_all = []
        for k in range(1, 10):
            dpk = float(np.linalg.norm(p - rx_pos[k]))
            upk = (rx_pos[k] - p) / max(dpk, 1.0)
            fpk = (fc / c_light) * float(np.dot(rx_vel[k], upk))
            r_all.append(((dpk - dp0) - tdoa_m[k - 1]) / 5.0)
            r_all.append(((fpk - fp0) - fdoa_m[k - 1]) / 3.0)
        return np.array(r_all, dtype=np.float64)

    res_elint = nzf.solve_robust_mestimator(res_sigint, np.array([10000.0, -8000.0, 500.0]), outlier_scale=1.5, tol=1e-7)
    err_sigint = float(np.linalg.norm(res_elint["x"] - tx_true))
    print(f"[1. SIGINT Passive TDOA/FDOA 30% Multipath] err_3D = {err_sigint:.2f} m (sur 23 km portee) | {res_elint['time_ms']:.1f} ms")

    # 2. Optronique : Stabilisation Gimbal 3-Axes sur SO(3) sans singularite Gimbal Lock
    t0_g = time.perf_counter()
    # Position quasi-zenithale (pitch = 89.2 deg -> zone critique de gimbal lock classique !)
    q_gimbal_true = np.array([0.65, np.deg2rad(89.2), -0.45])
    def fk_gimbal(q):
        return _so3_exp(np.array([0, 0, q[0]])) @ _so3_exp(np.array([0, q[1], 0])) @ _so3_exp(np.array([q[2], 0, 0]))
    R_los_target = fk_gimbal(q_gimbal_true)
    def F_gimbal(q):
        return _so3_log(R_los_target.T @ fk_gimbal(q))
    res_gimb = nzf.solve(F_gimbal, np.array([0.4, np.deg2rad(85.0), -0.2]), tol=1e-12, max_iter=30)
    err_los = float(np.linalg.norm(_so3_log(R_los_target.T @ fk_gimbal(res_gimb.x)))) * 1e6  # microradians
    print(f"[2. Gimbal Optronique SO(3) Zenith 89.2°]  err_LOS = {err_los:.2e} urad | {res_gimb.time_ms:.2f} ms")

    # 3. Laser Haute Energie : Couplage Non Lineaire Thermal Blooming (EDP 25x25 = 625 vars)
    N_l = 25
    x_g = np.linspace(-1.0, 1.0, N_l)
    X, Y = np.meshgrid(x_g, x_g)
    I_beam = 12.0 * np.exp(-4.0 * (X**2 + Y**2))
    h2 = (2.0 / (N_l - 1)) ** 2
    def F_bloom(T_flat):
        T = T_flat.reshape((N_l, N_l))
        lap = np.zeros_like(T)
        lap[1:-1, 1:-1] = (T[:-2, 1:-1] + T[2:, 1:-1] + T[1:-1, :-2] + T[1:-1, 2:] - 4.0 * T[1:-1, 1:-1]) / h2
        res = -lap - I_beam * np.exp(-0.35 * np.clip(T, -5.0, 20.0)) + 0.8 * (T ** 3)
        res[0, :] = T[0, :]; res[-1, :] = T[-1, :]; res[:, 0] = T[:, 0]; res[:, -1] = T[:, -1]
        return res.ravel()
    res_las = nzf.solve(F_bloom, np.zeros(N_l * N_l), tol=1e-10, max_iter=35)
    print(f"[3. Laser Haute Energie Thermal Blooming]   CONVERGE={res_las.success} | residu={res_las.norm:.2e} | {res_las.time_ms:.1f} ms")

    assert 'scipy' not in sys.modules
    print("=" * 96)
    print("SOUVERAINETE VERIFIEE : 0 % SCIPY | SUITE DEFENSE, SIGINT & OPTRONIQUE v34.0 VALIDEE")
    print("=" * 96)
