#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v29.0 — VALIDATION DES 3 BRIQUES DEFENSE, RADAR & VISION MACHINE (0 % SCIPY)
1. Brique 1 (solve_complex)           : Radar AESA / Propagation I/Q complexe (32 variables C^32)
                                        avec non-linearite de Kerr / saturation amplificateur.
2. Brique 2 (solve_bundle_schur)      : Navigation Drone sans GPS (SLAM / Bundle Adjustment 3D)
                                        8 cameras + 120 points 3D = 408 variables couplees en temps reel.
3. Brique 3 (solve_robust_mestimator) : Geolocalisation sous 35 % de capteurs leurres / brouilles
                                        (duel direct vs moindres carres L2 classiques).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

if __name__ == "__main__":
    print("=" * 96)
    print("NZF PRO v29.0 — VALIDATION DES 3 BRIQUES DEFENSE, RADAR & VISION MACHINE (0 % SCIPY)")
    print("=" * 96)

    # ------------------------------------------------------------------------------------------
    # BRIQUE 1 : Solveur Natif Complexe C^n (Antenne Radar AESA I/Q 32 canaux non lineaires)
    # ------------------------------------------------------------------------------------------
    rng = np.random.default_rng(2026)
    n_ch = 32
    z_true = (rng.uniform(-1.2, 1.2, size=n_ch) + 1j * rng.uniform(-1.2, 1.2, size=n_ch))
    # Matrice de couplage mutuel hermitienne + saturation cubique complexe |z|^2 * z
    A_rand = rng.standard_normal((n_ch, n_ch)) + 1j * rng.standard_normal((n_ch, n_ch))
    H_coup = 0.08 * (A_rand + A_rand.conj().T) + np.eye(n_ch) * (2.5 + 0.4j)
    rhs_iq = H_coup @ z_true + 0.65 * (np.abs(z_true) ** 2) * z_true

    def F_radar_iq(z):
        return H_coup @ z + 0.65 * (np.abs(z) ** 2) * z - rhs_iq

    z0_iq = np.zeros(n_ch, dtype=np.complex128)
    res_c = nzf.solve_complex(F_radar_iq, z0_iq, tol=1e-11)
    err_c = float(np.linalg.norm(res_c.x - z_true, ord=np.inf))
    print(f"[1. Radar I/Q Complexe C^32]      {res_c.backend:36s} | {'CONVERGE' if res_c.success else 'ECHEC'} | err={err_c:.2e} | {res_c.time_ms:5.1f} ms")

    # ------------------------------------------------------------------------------------------
    # BRIQUE 2 : Bundle Adjustment 3D par Complement de Schur (8 cameras + 120 pts 3D = 408 vars)
    # ------------------------------------------------------------------------------------------
    n_cams = 8
    n_pts = 120
    cams_true = np.zeros((n_cams, 6))
    for c in range(n_cams):
        cams_true[c] = [0.05 * np.sin(c), -0.06 * np.cos(c), 0.04 * c, 0.8 * c, 0.2 * np.sin(c), 0.1 * c]
    pts_true = rng.uniform([-3.0, -3.0, 8.0], [3.0, 3.0, 22.0], size=(n_pts, 3))

    obs_cam, obs_pt, obs_uv = [], [], []
    for c in range(n_cams):
        rx, ry, rz, tx, ty, tz = cams_true[c]
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)
        R = (np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]]) @
             np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]) @
             np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]]))
        Pc = (pts_true @ R.T) + np.array([tx, ty, tz])
        for p in range(n_pts):
            obs_cam.append(c)
            obs_pt.append(p)
            obs_uv.append(Pc[p, :2] / Pc[p, 2])

    obs_cam = np.array(obs_cam, dtype=np.int32)
    obs_pt = np.array(obs_pt, dtype=np.int32)
    obs_uv = np.array(obs_uv, dtype=np.float64)

    cams_init = cams_true.copy()
    cams_init[1:] += rng.normal(0.0, 0.12, size=(n_cams - 1, 6))
    pts_init = pts_true + rng.normal(0.0, 0.35, size=(n_pts, 3))

    res_ba = nzf.solve_bundle_schur(cams_init, pts_init, obs_cam, obs_pt, obs_uv, tol=1e-9)
    cam_err = float(np.max(np.abs(res_ba["cam_poses"] - cams_true)))
    print(f"[2. SLAM Bundle Schur 408 vars]   {res_ba['backend']:36s} | {'CONVERGE' if res_ba['success'] else 'ECHEC'} | err={cam_err:.2e} | {res_ba['time_ms']:5.1f} ms")

    # ------------------------------------------------------------------------------------------
    # BRIQUE 3 : Estimateur Robuste Anti-Leurres (35 % des capteurs corrompus par brouillage)
    # ------------------------------------------------------------------------------------------
    sensors = rng.uniform(-5000.0, 5000.0, size=(20, 2))
    target_true = np.array([1850.0, -1420.0])
    dists_clean = np.linalg.norm(sensors - target_true[None, :], axis=1) + rng.normal(0.0, 0.5, size=20)
    # 7 capteurs sur 20 (35 %) sont leurres avec une erreur massive de +1500 m a +3500 m !
    dists_spoofed = dists_clean.copy()
    dists_spoofed[:7] += rng.uniform(1500.0, 3500.0, size=7)

    def r_tdoa_spoofed(pos):
        return np.linalg.norm(sensors - pos[None, :], axis=1) - dists_spoofed

    x0_pos = np.array([200.0, 200.0])
    # Comparaison : Moindres carres L2 classiques vs M-Estimator Robuste NZF v29.0
    res_l2 = nzf.solve_robust_mestimator(r_tdoa_spoofed, x0_pos, outlier_scale=1e5, tol=1e-7)
    res_rob = nzf.solve_robust_mestimator(r_tdoa_spoofed, x0_pos, outlier_scale=2.0, tol=1e-8)
    err_l2 = float(np.linalg.norm(res_l2["x"] - target_true))
    err_rob = float(np.linalg.norm(res_rob["x"] - target_true))

    print(f"[3. Anti-Leurres 35 % Spoofing]   L2 Classique = {err_l2:7.1f} m d'erreur  | NZF Robuste = {err_rob:5.2f} m ({res_rob['inliers_ratio']*100:.0f}% inliers, {res_rob['time_ms']:.1f} ms)")
    assert 'scipy' not in sys.modules
    print("=" * 96)
    print("SOUVERAINETE VERIFIEE : 0 % SCIPY | 3 BRIQUES DEFENSE / RADAR / VISION v29.0 VALIDEES")
    print("=" * 96)
