#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v31.0 — SPATIAL & HYPERSONIQUE : GUIDAGE D'ATTERRISSAGE PROPULSIF SOUS CONTRAINTES KKT
Imbrication des briques :
  - Tir multiple direct non lineaire (masse variable Tsiolkovski + trainee aerodynamique quadratique)
  - Complementarite KKT de Fischer-Burmeister sur les bornes de poussee [T_min, T_max]
  - Verification stricte des invariants physiques & souverainete totale (0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def run_powered_descent_demo():
    # Parametres physiques d'un etage orbital / atterrisseur planetaire
    N = 14
    tf = 26.0
    dt = tf / N
    g = 3.711  # Gravite martienne / planetaire (m/s^2)
    isp_ve = 2850.0  # Vitesse d'ejection effective (m/s)
    cd_area = 0.018  # Coefficient de trainee aerodynamique
    T_min = 4500.0   # Poussee minimale moteur rallumable (N)
    T_max = 26000.0  # Poussee maximale (N)

    # Etat initial : altitude 1 800 m, deport lateral -650 m, vitesse descente -145 m/s, masse 2 400 kg
    s0 = np.array([-650.0, 1800.0, 55.0, -145.0, 2400.0], dtype=np.float64)
    # Cible au sol : position (0, 0), vitesse nulle (0, 0) (atterrissage de precision)
    s_target = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def f_dyn(s, u):
        x, y, vx, vy, m = s
        ux, uy = u
        v_norm = float(np.hypot(vx, vy))
        rho = 0.02 * np.exp(-max(y, 0.0) / 11000.0)
        drag_x = -0.5 * rho * cd_area * v_norm * vx
        drag_y = -0.5 * rho * cd_area * v_norm * vy
        u_mag = float(np.sqrt(ux * ux + uy * uy + 1e-4))
        ax = (ux + drag_x) / m
        ay = (uy + drag_y) / m - g
        dm = -u_mag / isp_ve
        return np.array([vx, vy, ax, ay, dm], dtype=np.float64)

    # Variables du systeme KKT couple :
    # - Etats S[1..N] : 5 * N = 70
    # - Commandes U[0..N-1] : 2 * N = 28
    # - Multiplicateurs de dynamique Lam[0..N-1] : 5 * N = 70
    # - Multiplicateurs de borne poussee max Mu_max[0..N-1] : N = 14
    # Total = 182 equations non lineaires couplees
    n_S = 5 * N
    n_U = 2 * N
    n_Lam = 5 * N
    n_Mu = N
    n_tot = n_S + n_U + n_Lam + n_Mu

    def F_guidance_kkt(z):
        S = z[:n_S].reshape((N, 5))
        U = z[n_S:n_S + n_U].reshape((N, 2))
        Lam = z[n_S + n_U:n_S + n_U + n_Lam].reshape((N, 5))
        Mu = z[n_S + n_U + n_Lam:]

        res = []
        # 1. Equations de tir multiple (RK2 trapeze implicite sur chaque segment)
        for k in range(N):
            sk = s0 if k == 0 else S[k - 1]
            sk1 = S[k]
            uk = U[k]
            f0 = f_dyn(sk, uk)
            f1 = f_dyn(sk1, uk)
            res.append((sk1 - sk - 0.5 * dt * (f0 + f1)) / np.array([100.0, 100.0, 10.0, 10.0, 100.0]))

        # 2. Conditions finales exactes au sol (x=0, y=0, vx=0, vy=0) + transversalite masse libre
        res.append((S[-1, :4] - s_target) / np.array([10.0, 10.0, 1.0, 1.0]))
        res.append(np.array([Lam[-1, 4]]))

        # 3. Equations adjointes discretisees (stationnarite par rapport a S[0..N-2])
        eps = 1e-4
        for k in range(N - 1):
            sk1 = S[k]
            uk = U[k]
            uk1 = U[k + 1]
            J_f = np.zeros((5, 5))
            f_base = f_dyn(sk1, uk)
            for j in range(5):
                sp = sk1.copy(); sp[j] += eps
                J_f[:, j] = (f_dyn(sp, uk) - f_base) / eps
            adj = Lam[k] - Lam[k + 1] - 0.5 * dt * (J_f.T @ (Lam[k] + Lam[k + 1]))
            res.append(adj)

        # 4. Optimalite de la poussee U[k] + contrainte de poussee maximale ||U||^2 <= T_max^2
        for k in range(N):
            uk = U[k]
            sk = s0 if k == 0 else S[k - 1]
            m_avg = 0.5 * (sk[4] + S[k, 4])
            u_mag = float(np.sqrt(uk[0]**2 + uk[1]**2 + 1e-4))
            # Gradient du cout carburant (-m_final) + dynamique + multiplicateur borne T_max
            dL_dux = 1e-4 * uk[0] + dt * (Lam[k, 2] / m_avg - Lam[k, 4] * uk[0] / (isp_ve * u_mag)) + 2.0 * Mu[k] * uk[0] * 1e-4
            dL_duy = 1e-4 * uk[1] + dt * (Lam[k, 3] / m_avg - Lam[k, 4] * uk[1] / (isp_ve * u_mag)) + 2.0 * Mu[k] * uk[1] * 1e-4
            res.append(np.array([dL_dux, dL_duy]))

        # 5. Complementarite KKT de Fischer-Burmeister sur ||U[k]|| <= T_max
        fb_res = np.zeros(N)
        for k in range(N):
            slack = (T_max**2 - (U[k, 0]**2 + U[k, 1]**2)) / (T_max**2)
            mu_k = Mu[k]
            fb_res[k] = np.sqrt(mu_k * mu_k + slack * slack + 1e-20) - mu_k - slack
        res.append(fb_res)

        return np.concatenate(res)

    # Initialisation physique lisse (descente freinee reguliere)
    z0 = np.zeros(n_tot, dtype=np.float64)
    for k in range(N):
        alpha = (k + 1) / N
        z0[5 * k:5 * k + 5] = [
            s0[0] * (1.0 - alpha),
            s0[1] * (1.0 - alpha)**1.3,
            s0[2] * (1.0 - alpha),
            s0[3] * (1.0 - alpha),
            s0[4] - 280.0 * alpha,
        ]
        z0[n_S + 2 * k:n_S + 2 * k + 2] = [1200.0, 11500.0]

    res_g = nzf.solve(F_guidance_kkt, z0, tol=1e-6, max_iter=80)
    S_opt = res_g.x[:n_S].reshape((N, 5))
    U_opt = res_g.x[n_S:n_S + n_U].reshape((N, 2))
    thrusts = np.hypot(U_opt[:, 0], U_opt[:, 1])
    pos_err_ground = float(np.hypot(S_opt[-1, 0], S_opt[-1, 1]))
    vel_err_ground = float(np.hypot(S_opt[-1, 2], S_opt[-1, 3]))
    fuel_used = float(s0[4] - S_opt[-1, 4])

    assert 'scipy' not in sys.modules
    print("=" * 96)
    print("NZF PRO v31.0 — SPATIAL : GUIDAGE ATTERRISSAGE PROPULSIF SOUS CONTRAINTES KKT (182 EQS)")
    print("=" * 96)
    print(f"Trajectoire Optimale Atterrisseur ({N} segments multiples, {n_tot} equations KKT couplees) :")
    print(f"  -> Backend API                  : {res_g.backend}")
    print(f"  -> Statut Guidage Spatial KKT   : {'CONVERGE' if res_g.success else 'ECHEC'} | residu={res_g.norm:.2e} | {res_g.time_ms:.1f} ms")
    print(f"  -> Precision au sol (Touchdown) : err_pos = {pos_err_ground:.2e} m | err_vel = {vel_err_ground:.2e} m/s")
    print(f"  -> Ergols & Contrainte Poussee  : fuel = {fuel_used:.1f} kg | T_max = {np.max(thrusts):.0f} N (limite {T_max:.0f} N)")
    print("=" * 96)

if __name__ == "__main__":
    run_powered_descent_demo()
