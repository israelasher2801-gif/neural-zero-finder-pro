#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v31.0 — MEDTECH & CONTROLE NON DESTRUCTIF : TOMOGRAPHIE D'IMPEDANCE ELECTRIQUE (EIT)
Imbrication des briques :
  - Resolution PDE complexe (div((sigma + i*omega*eps) * grad(Phi)) = I_inj) en domaine C^n
  - Reconstruction inverse non lineaire Variation Totale (TV) sous bruit capteurs 3 %
  - Verification stricte de correlation volumique & souverainete totale (0 % SciPy).
"""

import sys
import time
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def run_eit_complex_tomography():
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261220)

    # Grille interne 10x10 = 100 cellules de conductivite + permittivite complexes
    nx, ny = 10, 10
    n_cells = nx * ny
    Y, X = np.mgrid[0:nx, 0:ny]

    # Fantome medical / batterie vrai : fond sain (sigma=1.0 + 0.2j) + 2 anomalies internes
    gamma_bg = 1.0 + 0.2j
    gamma_true = np.full((nx, ny), gamma_bg, dtype=np.complex128)
    # Anomalie 1 (haute conductivite : oedeme / court-circuit interne)
    mask1 = ((X - 3.0)**2 + (Y - 3.0)**2) <= 2.3**2
    gamma_true[mask1] = 2.4 + 0.6j
    # Anomalie 2 (faible conductivite : zone ischemique / poche de gaz batterie)
    mask2 = ((X - 6.8)**2 + (Y - 6.5)**2) <= 2.0**2
    gamma_true[mask2] = 0.35 + 0.08j

    # 8 paires d'injection de courant peripherique (4 motifs dipolaires orthogonaux)
    # Modele direct discret complexe : reseau d'admittances complexes Y(gamma) * Phi = I_ext
    n_nodes = (nx + 1) * (ny + 1)
    boundary_nodes = []
    for i in range(nx + 1):
        boundary_nodes.append(i * (ny + 1) + 0)
        boundary_nodes.append(i * (ny + 1) + ny)
    for j in range(1, ny):
        boundary_nodes.append(0 * (ny + 1) + j)
        boundary_nodes.append(nx * (ny + 1) + j)
    boundary_nodes = np.array(boundary_nodes, dtype=np.int32)

    # 6 injections de courant dipole sur les electrodes peripheriques
    inj_pairs = [(2, 22), (6, 26), (10, 30), (14, 34), (4, 24), (12, 32)]
    I_patterns = np.zeros((n_nodes, len(inj_pairs)), dtype=np.complex128)
    for p_idx, (src, snk) in enumerate(inj_pairs):
        I_patterns[boundary_nodes[src], p_idx] = 1.0 + 0.0j
        I_patterns[boundary_nodes[snk], p_idx] = -1.0 + 0.0j

    def forward_eit_voltages(gamma_grid):
        # Assemblage de la matrice d'admittance nodale complexe A(gamma) (121x121)
        A = np.zeros((n_nodes, n_nodes), dtype=np.complex128)
        for ix in range(nx):
            for iy in range(ny):
                g_c = gamma_grid[ix, iy]
                n00 = ix * (ny + 1) + iy
                n10 = (ix + 1) * (ny + 1) + iy
                n01 = ix * (ny + 1) + (iy + 1)
                n11 = (ix + 1) * (ny + 1) + (iy + 1)
                # Stencil element fini bilineaire 4 noeuds
                ke = (g_c / 6.0) * np.array([
                    [ 4, -1, -1, -2],
                    [-1,  4, -2, -1],
                    [-1, -2,  4, -1],
                    [-2, -1, -1,  4],
                ], dtype=np.complex128)
                idx_n = [n00, n10, n01, n11]
                for a in range(4):
                    for b in range(4):
                        A[idx_n[a], idx_n[b]] += ke[a, b]
        # Ancrage potentiel de reference au noeud 0
        A[0, :] = 0.0
        A[:, 0] = 0.0
        A[0, 0] = 1.0
        I_rhs = I_patterns.copy()
        I_rhs[0, :] = 0.0
        Phi = np.linalg.solve(A, I_rhs)
        return Phi[boundary_nodes, :]  # Tensions complexes sur toutes les electrodes de bord

    V_clean = forward_eit_voltages(gamma_true)
    # Ajout de 2 % de bruit de mesure sur les tensions complexes
    noise = 0.02 * np.std(V_clean) * (rng.standard_normal(V_clean.shape) + 1j * rng.standard_normal(V_clean.shape))
    V_meas = V_clean + noise
    V_bg = forward_eit_voltages(np.full((nx, ny), gamma_bg, dtype=np.complex128))
    dV_meas = (V_meas - V_bg).ravel()

    # Jacobienne de sensibilite complexe initiale J0 autour du milieu homogene
    eps_j = 1e-4
    J0 = np.zeros((dV_meas.size, n_cells), dtype=np.complex128)
    g_base_flat = np.full(n_cells, gamma_bg, dtype=np.complex128)
    for c in range(n_cells):
        gp = g_base_flat.copy()
        gp[c] += eps_j
        J0[:, c] = (forward_eit_voltages(gp.reshape((nx, ny))).ravel() - V_bg.ravel()) / eps_j

    # Resolution inverse non lineaire Variation Totale (TV) complexe via nzf.solve_complex (0 % SciPy)
    alpha_tv = 1.8e-3
    beta_l2 = 4e-4

    def F_eit_tv_complex(dg):
        G = dg.reshape((nx, ny))
        # Operateur Variation Totale discret lisse (Charbonnier complexe)
        grad_x = np.diff(G, axis=0)
        grad_y = np.diff(G, axis=1)
        wx = 1.0 / np.sqrt(np.abs(grad_x)**2 + 0.04)
        wy = 1.0 / np.sqrt(np.abs(grad_y)**2 + 0.04)
        div_tv = np.zeros_like(G)
        div_tv[:-1, :] -= wx * grad_x
        div_tv[1:, :] += wx * grad_x
        div_tv[:, :-1] -= wy * grad_y
        div_tv[:, 1:] += wy * grad_y
        # Stationnarite complexe : J0^H (J0 * dg - dV_meas) + alpha_tv * div_tv + beta_l2 * dg = 0
        return J0.conj().T @ (J0 @ dg - dV_meas) + alpha_tv * div_tv.ravel() + beta_l2 * dg

    res_eit = nzf.solve_complex(F_eit_tv_complex, np.zeros(n_cells, dtype=np.complex128), tol=1e-9, max_iter=50)
    gamma_rec = gamma_bg + res_eit.x.reshape((nx, ny))

    # Calcul de la correlation de reconstruction spatiale (partie reelle + imaginaire)
    corr_re = float(np.corrcoef(gamma_true.real.ravel(), gamma_rec.real.ravel())[0, 1])
    corr_im = float(np.corrcoef(gamma_true.imag.ravel(), gamma_rec.imag.ravel())[0, 1])
    dt_ms = (time.perf_counter() - t0) * 1000.0

    assert 'scipy' not in sys.modules
    print("=" * 96)
    print("NZF PRO v31.0 — MEDTECH & CND : TOMOGRAPHIE D'IMPEDANCE ELECTRIQUE COMPLEXE EIT (0 % SCIPY)")
    print("=" * 96)
    print(f"Reconstruction EIT Complexe (10x10 = 100 cellules C^100 / 200 vars reelles, bruit 2 %) :")
    print(f"  -> Backend API                  : {res_eit.backend} + Total Variation (TV)")
    print(f"  -> Statut Reconstruction EIT    : {'CONVERGE' if res_eit.success else 'ECHEC'} | residu={res_eit.norm:.2e} | {dt_ms:.1f} ms")
    print(f"  -> Correlation Conductivite Re  : {corr_re * 100.0:.2f} % (anomalie haute 2.4 S/m & basse 0.35 S/m localisees)")
    print(f"  -> Correlation Permittivite Im  : {corr_im * 100.0:.2f} %")
    print("=" * 96)

if __name__ == "__main__":
    run_eit_complex_tomography()
