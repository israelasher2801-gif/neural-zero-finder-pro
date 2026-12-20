#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v31.0 — ROBOTIQUE HUMANOIDE & MANIPULATEURS 7-DDL : CINEMATIQUE INVERSE SO(3) + KKT
Imbrication des briques :
  - Cinematique directe 3D sur groupe de Lie SO(3) (bras manipulant 7 DDL redondant)
  - Contraintes articulaires [q_min, q_max] par complementarite KKT de Fischer-Burmeister
  - Verification stricte des invariants geometriques & souverainete totale (0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf
from nzf.defense_vision import _so3_exp, _so3_log

def run_robotics_ik_kkt_demo():
    # Bras robotique industriel / humanoide 7 DDL (axes alternes Z-Y-Z-Y-Z-Y-Z)
    axes = [
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
    ]
    links = [
        np.array([0.0, 0.0, 0.34]),
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.40]),
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.38]),
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.14]),
    ]

    q_min = np.array([-2.8, -1.8, -2.8, -2.1, -2.8, -1.9, -3.0])
    q_max = np.array([ 2.8,  1.8,  2.8,  2.1,  2.8,  1.9,  3.0])

    def fk_7dof(q):
        R = np.eye(3)
        p = np.zeros(3)
        for j in range(7):
            R = R @ _so3_exp(axes[j] * q[j])
            p = p + R @ links[j]
        return R, p

    # Pose cible exigeante (position 3D + orientation 3D complete) atteignable sous limites articulaires
    q_ref = np.array([0.85, 0.92, -0.65, 1.45, 0.55, -0.88, 1.10])
    R_target, p_target = fk_7dof(q_ref)
    q_rest = np.zeros(7)

    # Systeme KKT couple :
    # - 7 angles articulaires q
    # - 6 multiplicateurs de pose 6-DDL (3 position + 3 orientation SO(3)) : nu
    # - 7 multiplicateurs borne inf (mu_min) + 7 multiplicateurs borne sup (mu_max)
    # Total = 27 equations non lineaires couplees
    def F_ik_kkt(z):
        q = z[:7]
        nu = z[7:13]
        mu_min = z[13:20]
        mu_max = z[20:27]

        R_c, p_c = fk_7dof(q)
        err_p = p_c - p_target
        err_R = _so3_log(R_target.T @ R_c)
        c_pose = np.concatenate([err_p, err_R])

        # Jacobienne geometrique 6x7 de la pose
        eps = 1e-6
        J_pose = np.zeros((6, 7))
        for j in range(7):
            qp = q.copy(); qp[j] += eps
            Rp, pp = fk_7dof(qp)
            J_pose[:3, j] = (pp - p_c) / eps
            J_pose[3:, j] = (_so3_log(R_target.T @ Rp) - err_R) / eps

        # 1. Stationnarite Lagrangienne (minimisation energie articulaire + contraintes pose & butees)
        stat = 0.05 * (q - q_rest) + J_pose.T @ nu - mu_min + mu_max
        # 2. Contrainte cinematique 6-DDL exacte
        kin = 10.0 * c_pose
        # 3. Complementarite KKT Fischer-Burmeister sur q >= q_min et q <= q_max
        sl_min = q - q_min
        sl_max = q_max - q
        fb_min = np.sqrt(mu_min**2 + sl_min**2 + 1e-22) - mu_min - sl_min
        fb_max = np.sqrt(mu_max**2 + sl_max**2 + 1e-22) - mu_max - sl_max
        return np.concatenate([stat, kin, fb_min, fb_max])

    z0 = np.zeros(27)
    res_ik = nzf.solve(F_ik_kkt, z0, tol=1e-10, max_iter=60)
    q_sol = res_ik.x[:7]
    R_sol, p_sol = fk_7dof(q_sol)
    pos_err = float(np.linalg.norm(p_sol - p_target))
    rot_err = float(np.linalg.norm(_so3_log(R_target.T @ R_sol)))
    within_limits = bool(np.all(q_sol >= q_min - 1e-9) and np.all(q_sol <= q_max + 1e-9))

    assert 'scipy' not in sys.modules
    print("=" * 96)
    print("NZF PRO v31.0 — ROBOTIQUE HUMANOIDE & 7-DDL : CINEMATIQUE INVERSE SO(3) + KKT (0 % SCIPY)")
    print("=" * 96)
    print(f"Bras Manipulateur Redondant 7 DDL + Butees Articulaires KKT (27 equations couplees) :")
    print(f"  -> Backend API                  : {res_ik.backend}")
    print(f"  -> Statut Cinematique Inverse   : {'CONVERGE' if res_ik.success else 'ECHEC'} | residu={res_ik.norm:.2e} | {res_ik.time_ms:.1f} ms")
    print(f"  -> Precision Effecteur 6-DDL    : err_pos = {pos_err:.2e} m | err_orient = {rot_err:.2e} rad")
    print(f"  -> Respect Butees Articulaires  : {'100 % RESPECTEES' if within_limits else 'VIOLATION'}")
    print("=" * 96)

if __name__ == "__main__":
    run_robotics_ik_kkt_demo()
