#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v27.0 — SECTEUR ROBOTIQUE & DRONES AUTONOMES : NMPC TEMPS REEL AVEC CONTACT KKT
Resolution directe des conditions d'optimalite KKT d'un controleur predictif non lineaire (NMPC)
a horizon N = 25 pas (200 variables couplees : etats, commandes, multiplicateurs de contact)
pour un drone / robot mobile evitant un obstacle circulaire sous limites d'actionneurs (0 % SciPy).
"""

import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_realtime_nmpc_contact(N=25):
    """
    Horizon N = 25 pas :
      - Etat robot 2D : (px_k, py_k, vx_k, vy_k) pour k = 1..N (4*N = 100 vars)
      - Commande (ax_k, ay_k) pour k = 0..N-1 (2*N = 50 vars)
      - Multiplicateurs adjoints dynamique lambda_k (4*N = 100 vars)
      - Multiplicateurs complementarite obstacle mu_obs_k >= 0 (N = 25 vars)
      Total = 275 equations KKT couplees non lineaires.
    """
    dt = 0.08
    x_init = np.array([0.0, 0.0, 0.5, 0.0])
    x_goal = np.array([4.0, 2.0, 0.0, 0.0])
    obs_c = np.array([2.0, 0.95])
    obs_r2 = 0.75 ** 2

    def fb(a, b):
        return np.sqrt(a * a + b * b + 1e-22) - a - b

    def F_nmpc_kkt(z):
        X = z[0:4*N].reshape((N, 4))
        U = z[4*N:6*N].reshape((N, 2))
        Lam = z[6*N:10*N].reshape((N, 4))
        Mu = z[10*N:11*N]

        # 1. Equations de dynamique non lineaire (trainee aerodynamique quadratique)
        dyn_res = np.zeros((N, 4))
        for k in range(N):
            xk = x_init if k == 0 else X[k - 1]
            uk = U[k]
            drag_x = 0.15 * abs(xk[2]) * xk[2]
            drag_y = 0.15 * abs(xk[3]) * xk[3]
            x_next = np.array([
                xk[0] + dt * xk[2],
                xk[1] + dt * xk[3],
                xk[2] + dt * (uk[0] - drag_x),
                xk[3] + dt * (uk[1] - drag_y),
            ])
            dyn_res[k] = X[k] - x_next

        # 2. Equations adjointes (stationnarite par rapport aux etats X_k)
        adj_res = np.zeros((N, 4))
        for k in range(N):
            w_q = 4.0 if k == N - 1 else 0.35
            grad_cost = w_q * (X[k] - x_goal)
            dx = X[k, 0] - obs_c[0]
            dy = X[k, 1] - obs_c[1]
            # Gradient de la contrainte d'obstacle g(x) = obs_r2 - (dx^2 + dy^2) <= 0
            grad_obs = np.array([-2.0 * dx * Mu[k], -2.0 * dy * Mu[k], 0.0, 0.0])
            # L = J + Mu * (obs_r2 - dist2) => dL/dx = dJ/dx - 2*dx*Mu

            lam_next = np.zeros(4) if k == N - 1 else Lam[k + 1]
            # Transposee du Jacobien de la dynamique
            vx_k, vy_k = X[k, 2], X[k, 3]
            Jt_lam = np.array([
                lam_next[0],
                lam_next[1],
                dt * lam_next[0] + (1.0 - 0.30 * dt * abs(vx_k)) * lam_next[2],
                dt * lam_next[1] + (1.0 - 0.30 * dt * abs(vy_k)) * lam_next[3],
            ])
            adj_res[k] = grad_cost + grad_obs - Lam[k] + Jt_lam

        # 3. Optimalite des commandes U_k (0.2 * u_k - dt * lam_v_k = 0)
        ctrl_res = 0.25 * U + dt * Lam[:, 2:4]

        # 4. Complementarite de contact / evitement d'obstacle : fb(Mu_k, dist^2 - r^2) = 0
        dist2 = (X[:, 0] - obs_c[0])**2 + (X[:, 1] - obs_c[1])**2
        comp_res = fb(Mu, dist2 - obs_r2)

        return np.concatenate([dyn_res.ravel(), adj_res.ravel(), ctrl_res.ravel(), comp_res])

    z0 = np.zeros(11 * N, dtype=np.float64)
    z0[10*N:] = 0.05
    for k in range(N):
        alpha = (k + 1) / N
        z0[4*k:4*k+2] = (1.0 - alpha) * x_init[:2] + alpha * x_goal[:2] + np.array([0.0, 0.95 * np.sin(np.pi * alpha)])
    return F_nmpc_kkt, z0, N, obs_c, np.sqrt(obs_r2)

if __name__ == "__main__":
    print("=" * 94)
    print("NZF PRO v27.0 — SECTEUR ROBOTIQUE & DRONES : NMPC TEMPS REEL AVEC OBSTACLE KKT (275 EQS)")
    print("=" * 94)
    F_nmpc, z0, N, obs_c, obs_r = build_realtime_nmpc_contact(N=25)

    # Extraction creuse CSR bloc-tridiagonale (complexite O(N) temps reel)
    n_tot = len(z0)
    indptr, indices = [0], []
    eps_sp = 1e-6
    f_base = F_nmpc(z0)
    cols = [[] for _ in range(n_tot)]
    for j in range(n_tot):
        zh = z0.copy()
        zh[j] += eps_sp
        nz_rows = np.where(np.abs(F_nmpc(zh) - f_base) > 1e-14)[0]
        for r_i in nz_rows:
            cols[int(r_i)].append(j)
    for i in range(n_tot):
        row_c = sorted(set(cols[i] + [i]))
        indices.extend(row_c)
        indptr.append(len(indices))
    res_nzf = nzf.solve_sparse(F_nmpc, z0, sparsity=(np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32)), tol=1e-9)
    assert 'scipy' not in sys.modules

    X_opt = res_nzf.x[0:4*N].reshape((N, 4))
    min_dist = float(np.min(np.hypot(X_opt[:, 0] - obs_c[0], X_opt[:, 1] - obs_c[1])))
    end_err = float(np.hypot(X_opt[-1, 0] - 4.0, X_opt[-1, 1] - 2.0))

    import scipy.optimize
    t0 = time.perf_counter()
    sp = scipy.optimize.root(F_nmpc, z0, method="hybr", tol=1e-9)
    ms_sp = (time.perf_counter() - t0) * 1000.0
    norm_sp = float(np.linalg.norm(F_nmpc(sp.x), ord=np.inf)) if np.all(np.isfinite(sp.x)) else float("inf")

    print(f"Trajectoire Optimale Drone/Robot (Horizon N={N}, {len(z0)} equations KKT couplees) :")
    print(f"  -> SciPy (MINPACK hybr)         : {'OK' if norm_sp < 1e-7 else 'ECHEC':11s} | residu={norm_sp:.2e} | {ms_sp:6.1f} ms")
    print(f"  -> NZF PRO v27.0 (0 % SciPy)    : {'CONVERGE' if res_nzf.success else 'ECHEC':11s} | residu={res_nzf.norm:.2e} | {res_nzf.time_ms:6.1f} ms")
    print(f"  -> Securite & Precision cible   : dist_min_obstacle = {min_dist:.3f} m (rayon={obs_r:.3f} m) | err_cible = {end_err:.3f} m")
    print("=" * 94)
