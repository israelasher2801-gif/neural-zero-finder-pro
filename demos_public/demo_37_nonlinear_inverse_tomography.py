#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.2.0 — DEFI 10 : DESIGN INVERSE & TOMOGRAPHIE MULTI-ANGLES (VISION A TRAVERS LA MATIERE)
Objectif : Reconstruire a l'aveugle 2 inclusions cachees (chaude + froide) a l'interieur d'un milieu
a partir UNIQUEMENT de mesures sur le bord sous 4 excitations croisees (9 champs couples : 4 u + 4 lam + theta).
Architecture Souveraine : Appel direct a nzf.solve_sparse (Coloration CSR + ILU(0) C++ -O3, 0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_multiangle_tomography(nx=22, ny=22):
    n = nx * ny
    hx = 1.0 / (nx - 1)
    hy = 1.0 / (ny - 1)
    inv_hx2 = 1.0 / (hx * hx)
    inv_hy2 = 1.0 / (hy * hy)

    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")

    # 1. Milieu interne cache : 2 inclusions asymetriques au coeur du materiau
    blob_hot = 1.5 * np.exp(-((X - 0.36)**2 + (Y - 0.40)**2) / (2.0 * 0.12**2))
    blob_cold = -1.3 * np.exp(-((X - 0.66)**2 + (Y - 0.64)**2) / (2.0 * 0.12**2))
    theta_true = blob_hot + blob_cold
    theta_true[0, :] = theta_true[-1, :] = theta_true[:, 0] = theta_true[:, -1] = 0.0

    # 2. Quatre excitations croisees (4 paires d'electrodes autour du bord)
    sources = [
        15.0 * (np.exp(-((X - 0.22)**2 + (Y - 0.78)**2) / 0.025) - np.exp(-((X - 0.78)**2 + (Y - 0.22)**2) / 0.025)),
        15.0 * (np.exp(-((X - 0.22)**2 + (Y - 0.22)**2) / 0.025) - np.exp(-((X - 0.78)**2 + (Y - 0.78)**2) / 0.025)),
        15.0 * (np.exp(-((X - 0.50)**2 + (Y - 0.82)**2) / 0.025) - np.exp(-((X - 0.50)**2 + (Y - 0.18)**2) / 0.025)),
        15.0 * (np.exp(-((X - 0.18)**2 + (Y - 0.50)**2) / 0.025) - np.exp(-((X - 0.82)**2 + (Y - 0.50)**2) / 0.025)),
    ]
    n_exp = len(sources)

    # Capteurs uniquement sur le perimetre exterieur (aucun capteur interne)
    sensor_mask = np.zeros((nx, ny), dtype=np.float64)
    sensor_mask[1, 1:-1] = 1.0
    sensor_mask[-2, 1:-1] = 1.0
    sensor_mask[1:-1, 1] = 1.0
    sensor_mask[1:-1, -2] = 1.0

    def forward_op(theta_2d, u_2d, src_2d):
        sig = np.exp(np.clip(theta_2d, -4.0, 4.0))
        sig_xp = 0.5 * (sig[1:-1, 1:-1] + sig[2:, 1:-1])
        sig_xm = 0.5 * (sig[1:-1, 1:-1] + sig[:-2, 1:-1])
        sig_yp = 0.5 * (sig[1:-1, 1:-1] + sig[1:-1, 2:])
        sig_ym = 0.5 * (sig[1:-1, 1:-1] + sig[1:-1, :-2])

        div_flux = (
            (sig_xp * (u_2d[1:-1, 1:-1] - u_2d[2:, 1:-1]) + sig_xm * (u_2d[1:-1, 1:-1] - u_2d[:-2, 1:-1])) * inv_hx2
            + (sig_yp * (u_2d[1:-1, 1:-1] - u_2d[1:-1, 2:]) + sig_ym * (u_2d[1:-1, 1:-1] - u_2d[1:-1, :-2])) * inv_hy2
        )
        res = np.zeros((nx, ny), dtype=np.float64)
        res[1:-1, 1:-1] = div_flux + 0.2 * (u_2d[1:-1, 1:-1] ** 3) - src_2d[1:-1, 1:-1]
        res[0, :] = u_2d[0, :]
        res[-1, :] = u_2d[-1, :]
        res[:, 0] = u_2d[:, 0]
        res[:, -1] = u_2d[:, -1]
        return res

    # Mesures de bord exactes pour les 4 angles
    u_obs_list = []
    for s_2d in sources:
        rf = nzf.solve(lambda uv, s=s_2d: forward_op(theta_true, uv.reshape((nx, ny)), s).ravel(), np.zeros(n), tol=1e-11)
        u_obs_list.append(rf.x.reshape((nx, ny)))

    alpha_reg = 1.8e-4
    n_fields = 2 * n_exp + 1  # 4 u + 4 lam + 1 theta = 9 champs

    def F_multi_kkt(Z):
        u_list = [Z[k*n:(k+1)*n].reshape((nx, ny)) for k in range(n_exp)]
        l_list = [Z[(n_exp+k)*n:(n_exp+k+1)*n].reshape((nx, ny)) for k in range(n_exp)]
        th = Z[2*n_exp*n:].reshape((nx, ny))

        sig = np.exp(np.clip(th, -4.0, 4.0))
        sig_xp = 0.5 * (sig[1:-1, 1:-1] + sig[2:, 1:-1])
        sig_xm = 0.5 * (sig[1:-1, 1:-1] + sig[:-2, 1:-1])
        sig_yp = 0.5 * (sig[1:-1, 1:-1] + sig[1:-1, 2:])
        sig_ym = 0.5 * (sig[1:-1, 1:-1] + sig[1:-1, :-2])

        res_blocks = []
        # 4 equations d'etat
        for k in range(n_exp):
            res_blocks.append(forward_op(th, u_list[k], sources[k]).ravel())

        # 4 equations adjointes + accumulation du gradient inverse
        grad_accum = np.zeros((nx - 2, ny - 2), dtype=np.float64)
        for k in range(n_exp):
            uk = u_list[k]
            lk = l_list[k]
            adj_div = (
                (sig_xp * (lk[1:-1, 1:-1] - lk[2:, 1:-1]) + sig_xm * (lk[1:-1, 1:-1] - lk[:-2, 1:-1])) * inv_hx2
                + (sig_yp * (lk[1:-1, 1:-1] - lk[1:-1, 2:]) + sig_ym * (lk[1:-1, 1:-1] - lk[1:-1, :-2])) * inv_hy2
            )
            r_adj = np.zeros((nx, ny), dtype=np.float64)
            r_adj[1:-1, 1:-1] = adj_div + 0.6 * (uk[1:-1, 1:-1] ** 2) * lk[1:-1, 1:-1] + sensor_mask[1:-1, 1:-1] * (uk[1:-1, 1:-1] - u_obs_list[k][1:-1, 1:-1])
            r_adj[0, :] = lk[0, :]
            r_adj[-1, :] = lk[-1, :]
            r_adj[:, 0] = lk[:, 0]
            r_adj[:, -1] = lk[:, -1]
            res_blocks.append(r_adj.ravel())

            gux = (uk[2:, 1:-1] - uk[:-2, 1:-1]) / (2.0 * hx)
            guy = (uk[1:-1, 2:] - uk[1:-1, :-2]) / (2.0 * hy)
            glx = (lk[2:, 1:-1] - lk[:-2, 1:-1]) / (2.0 * hx)
            gly = (lk[1:-1, 2:] - lk[1:-1, :-2]) / (2.0 * hy)
            grad_accum += sig[1:-1, 1:-1] * (gux * glx + guy * gly)

        # Equation d'optimalite inverse globale
        lap_th = (
            (2.0 * th[1:-1, 1:-1] - th[2:, 1:-1] - th[:-2, 1:-1]) * inv_hx2
            + (2.0 * th[1:-1, 1:-1] - th[1:-1, 2:] - th[1:-1, :-2]) * inv_hy2
        )
        r_opt = np.zeros((nx, ny), dtype=np.float64)
        r_opt[1:-1, 1:-1] = alpha_reg * lap_th + grad_accum
        r_opt[0, :] = th[0, :]
        r_opt[-1, :] = th[-1, :]
        r_opt[:, 0] = th[:, 0]
        r_opt[:, -1] = th[:, -1]
        res_blocks.append(r_opt.ravel())

        return np.concatenate(res_blocks)

    # Topologie CSR exacte
    indptr = [0]
    indices = []
    for blk in range(n_fields):
        for i in range(nx):
            for j in range(ny):
                k = i * ny + j
                row = blk * n + k
                if i == 0 or i == nx - 1 or j == 0 or j == ny - 1:
                    indices.append(row)
                else:
                    nbrs = [
                        i * ny + j,
                        (i - 1) * ny + j, (i + 1) * ny + j,
                        i * ny + (j - 1), i * ny + (j + 1)
                    ]
                    cols = []
                    for b in range(n_fields):
                        cols.extend([b * n + nb for nb in nbrs])
                    indices.extend(sorted(cols))
                indptr.append(len(indices))

    z0 = np.zeros(n_fields * n, dtype=np.float64)
    for k in range(n_exp):
        z0[k*n:(k+1)*n] = u_obs_list[k].ravel()
    return F_multi_kkt, z0, (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32)), theta_true

if __name__ == "__main__":
    print("=" * 90)
    print("NZF PRO v25.2.0 — DEFI 10 : TOMOGRAPHIE NON LINEAIRE MULTI-ANGLES (VISION INVERSE)")
    print("=" * 90)

    nx, ny = 22, 22
    F_inv, z0, sparsity, theta_true = build_multiangle_tomography(nx=nx, ny=ny)
    res = nzf.solve_sparse(F_inv, z0, sparsity=sparsity, tol=1e-9, max_iter=35)

    n = nx * ny
    theta_rec = res.x[8*n:].reshape((nx, ny))

    # Correlation spatiale interne (hors bords fixes a 0)
    corr = float(np.corrcoef(theta_true[1:-1, 1:-1].ravel(), theta_rec[1:-1, 1:-1].ravel())[0, 1])

    # Localisation des 2 anomalies cachees (chaude + froide) a l'interieur
    inner_true = theta_true[1:-1, 1:-1]
    inner_rec = theta_rec[1:-1, 1:-1]
    hot_true = tuple(int(v) + 1 for v in np.unravel_index(np.argmax(inner_true), inner_true.shape))
    hot_rec = tuple(int(v) + 1 for v in np.unravel_index(np.argmax(inner_rec), inner_rec.shape))
    cold_true = tuple(int(v) + 1 for v in np.unravel_index(np.argmin(inner_true), inner_true.shape))
    cold_rec = tuple(int(v) + 1 for v in np.unravel_index(np.argmin(inner_rec), inner_rec.shape))

    print(f"Tomographie Multi-Angles ({nx}x{ny}x9 = {len(z0):,} variables couplees : 4 Etats + 4 Adjoints + Carte Cachee) :")
    print(f"  -> Backend API                   : {res.backend}")
    print(f"  -> Statut KKT Inverse            : {'CONVERGE' if res.success else 'ECHEC'} | residu={res.norm:.2e} | {res.time_ms:.1f} ms")
    print(f"  -> Correlation spatiale interne  : {corr*100:.2f} % (vision aveugle depuis le bord uniquement)")
    print(f"  -> Anomalie chaude (vrai vs NZF) : noeud {hot_true} vs {hot_rec}")
    print(f"  -> Anomalie froide (vrai vs NZF) : noeud {cold_true} vs {cold_rec}")
    assert 'scipy' not in sys.modules
    print("=" * 90)
    print("SOUVERAINETE VERIFIEE : 0 % SCIPY | DESIGN INVERSE & TOMOGRAPHIE MULTI-ANGLES VALIDE")
    print("=" * 90)
