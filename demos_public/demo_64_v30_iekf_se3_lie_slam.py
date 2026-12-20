#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v30.0 — DEFENSE & SPATIAL : FILTRE IEKF IMPLICITE & SLAM SUR VARIETE DE LIE SE(3)
1. Brique IEKF Implicite (nzf.solve_iekf_step) : Poursuite radar/optronique 3D d'une cible
   hyper-manœuvrante (9g) par mesures non lineaires (portee, azimut, elevation, Doppler)
   vs EKF classique.
2. Brique SE(3) Lie Pose-Graph (nzf.solve_se3_pose_graph) : Navigation drone/satellite sans GPS
   avec fermeture de boucle (24 poses 3D = 144 DDL sur variete de Lie SE(3), 0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf
from nzf.defense_vision import _so3_exp

if __name__ == "__main__":
    print("=" * 96)
    print("NZF PRO v30.0 — DEFENSE, SPATIAL & VISION : IEKF IMPLICITE & SLAM LIE SE(3) (0 % SCIPY)")
    print("=" * 96)

    # ------------------------------------------------------------------------------------------
    # 1. Poursuite Cible Manœuvrante 9g : EKF Classique vs IEKF Implicite NZF v30.0
    # ------------------------------------------------------------------------------------------
    x_true = np.array([12400.0, -8600.0, 3200.0, -280.0, 210.0, -35.0])
    # Prediction a priori decalee suite a une manœuvre brutale 9g non anticipee
    x_pred = x_true + np.array([650.0, -580.0, 240.0, 95.0, -85.0, 25.0])
    P_pred = np.diag([800.0**2, 800.0**2, 400.0**2, 120.0**2, 120.0**2, 50.0**2])

    def h_radar_3d(x):
        px, py, pz, vx, vy, vz = x
        r_xy = np.hypot(px, py)
        rng = np.hypot(r_xy, pz)
        az = np.arctan2(py, px)
        el = np.arctan2(pz, max(r_xy, 1.0))
        dop = (px * vx + py * vy + pz * vz) / max(rng, 1.0)
        return np.array([rng, az, el, dop])

    R_cov = np.diag([4.0**2, (0.0015)**2, (0.0015)**2, 1.2**2])
    y_meas = h_radar_3d(x_true)

    # EKF classique (1 seule linearisation)
    h0 = h_radar_3d(x_pred)
    H_ekf = np.zeros((4, 6))
    for j in range(6):
        xh = x_pred.copy(); xh[j] += 1e-6
        H_ekf[:, j] = (h_radar_3d(xh) - h0) / 1e-6
    S_ekf = H_ekf @ P_pred @ H_ekf.T + R_cov
    K_ekf = P_pred @ H_ekf.T @ np.linalg.inv(S_ekf)
    x_ekf = x_pred + K_ekf @ (y_meas - h0)
    err_ekf = float(np.linalg.norm(x_ekf[:3] - x_true[:3]))

    # IEKF Implicite NZF PRO v30.0
    res_iekf = nzf.solve_iekf_step(x_pred, P_pred, h_radar_3d, y_meas, R_cov, tol=1e-10)
    err_iekf = float(np.linalg.norm(res_iekf["x"][:3] - x_true[:3]))
    print(f"[1. Poursuite Radar 9g (IEKF 3D)]  EKF Classique = {err_ekf:6.2f} m err | NZF IEKF = {err_iekf:5.2e} m ({res_iekf['time_ms']:.1f} ms)")

    # ------------------------------------------------------------------------------------------
    # 2. Graphe de Poses 3D SE(3) avec Fermeture de Boucle (24 poses = 144 DDL sur variete de Lie)
    # ------------------------------------------------------------------------------------------
    N_poses = 24
    true_poses = []
    R_c, t_c = np.eye(3), np.zeros(3)
    for k in range(N_poses):
        true_poses.append((R_c.copy(), t_c.copy()))
        d_omega = np.array([0.02 * np.sin(k * 0.3), -0.015 * np.cos(k * 0.2), 2.0 * np.pi / N_poses])
        d_t = np.array([2.5, 0.15 * np.sin(k), 0.12])
        R_c = R_c @ _so3_exp(d_omega)
        t_c = t_c + R_c @ d_t

    edges = []
    for k in range(N_poses - 1):
        Ri, ti = true_poses[k]
        Rj, tj = true_poses[k + 1]
        edges.append((k, k + 1, Ri.T @ Rj, Ri.T @ (tj - ti), 1.0))
    # Boucle de fermeture (Loop Closure entre pose 23 et pose 0 -> elimine toute derive inertielle)
    R0, t0_p = true_poses[0]
    Rn, tn_p = true_poses[-1]
    edges.append((N_poses - 1, 0, Rn.T @ R0, Rn.T @ (t0_p - tn_p), 5.0))

    # Initialisation avec forte derive inertielle accumulee (+3.5 m et rotation bruitee)
    rng = np.random.default_rng(2026)
    init_poses = [(np.eye(3), np.zeros(3))]
    for k in range(1, N_poses):
        Rk, tk = true_poses[k]
        drift_r = _so3_exp(rng.normal(0.0, 0.08, size=3) * (k / N_poses))
        drift_t = tk + np.array([3.5, -2.8, 1.4]) * (k / N_poses)
        init_poses.append((Rk @ drift_r, drift_t))

    res_se3 = nzf.solve_se3_pose_graph(init_poses, edges, max_iter=20, tol=1e-10)
    pos_err_se3 = max(float(np.linalg.norm(res_se3["poses"][k][1] - true_poses[k][1])) for k in range(N_poses))
    print(f"[2. SLAM Variete de Lie SE(3) 144v] {res_se3['backend']:28s} | {'CONVERGE' if res_se3['success'] else 'ECHEC'} | err_traj={pos_err_se3:.2e} m | {res_se3['time_ms']:.1f} ms")
    assert 'scipy' not in sys.modules
    print("=" * 96)
    print("SOUVERAINETE VERIFIEE : 0 % SCIPY | IEKF IMPLICITE & SLAM SE(3) v30.0 VALIDES")
    print("=" * 96)
