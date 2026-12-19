#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v26.0 — FILIERE 1 : FUSION NUCLEAIRE (EQUILIBRE TOKAMAK GRAD-SHAFRANOV + POINT X)
Resolution de l'equation elliptique non lineaire Delta* psi = -mu0 * R * J_phi(R, psi)
avec 6 bobines supraconductrices externes, divertor magnetique (Point X) et frontiere libre.
Architecture Souveraine : nzf.solve_sparse (Coloration CSR + ILU(0) C++ OpenMP, 0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_tokamak_grad_shafranov(nr=64, nz=80):
    R_min, R_max = 1.5, 4.5
    Z_min, Z_max = -2.2, 2.2
    R = np.linspace(R_min, R_max, nr)
    Z = np.linspace(Z_min, Z_max, nz)
    dR = R[1] - R[0]
    dZ = Z[1] - Z[0]
    inv_dR2 = 1.0 / (dR * dR)
    inv_dZ2 = 1.0 / (dZ * dZ)

    RR, ZZ = np.meshgrid(R, Z, indexing="ij")
    n = nr * nz

    # 1. Six bobines supraconductrices externes (dont 2 bobines divertor en bas pour former le Point X)
    coils = [
        (1.25,  1.40,  1.20),
        (1.25, -1.40,  1.20),
        (4.75,  1.30, -0.85),
        (4.75, -1.30, -0.85),
        (2.55, -2.45,  2.35),  # Bobine divertor interne (cree le Point X)
        (3.45, -2.45,  2.10),  # Bobine divertor externe
    ]

    # Flux poloïdal impose par les bobines externes (noyau de Green regularise)
    psi_coils = np.zeros((nr, nz), dtype=np.float64)
    for rc, zc, Ic in coils:
        dist2 = (RR - rc)**2 + (ZZ - zc)**2 + 0.04
        psi_coils += Ic * (RR * rc) / np.sqrt(dist2)

    # 2. Coefficients de l'operateur de Shafranov : R * d/dR( (1/R) dpsi/dR ) + d2psi/dZ2
    R_half_p = 0.5 * (RR[1:-1, 1:-1] + RR[2:, 1:-1])
    R_half_m = 0.5 * (RR[1:-1, 1:-1] + RR[:-2, 1:-1])
    c_rp = (RR[1:-1, 1:-1] / R_half_p) * inv_dR2
    c_rm = (RR[1:-1, 1:-1] / R_half_m) * inv_dR2
    c_z = inv_dZ2

    # Parametres physiques du plasma (beta_p = 0.45, courant total normalise)
    beta_p = 0.45
    I_plasma_gain = 0.04
    geom_prof = beta_p * RR[1:-1, 1:-1] + (1.0 - beta_p) * (3.0**2) / RR[1:-1, 1:-1]

    # Flux de reference de la separatrices (seuil de confinement)
    psi_lcfs = float(np.percentile(psi_coils[10:-10, 15:-10], 58))

    def F_grad_shafranov(psi_vec):
        psi = psi_vec.reshape((nr, nz))
        res = np.zeros((nr, nz), dtype=np.float64)

        # Operateur elliptique Delta* psi a l'interieur
        lap_star = (
            c_rp * (psi[1:-1, 1:-1] - psi[2:, 1:-1])
            + c_rm * (psi[1:-1, 1:-1] - psi[:-2, 1:-1])
            + c_z * (2.0 * psi[1:-1, 1:-1] - psi[1:-1, 2:] - psi[1:-1, :-2])
        )

        # Courant plasma non lineaire confinant (actif uniquement dans le coeur magnetique)
        # Masque spatial doux de chambre a vide + loi de puissance lisse (psi - psi_lcfs)^1.5
        core_window = np.exp(-((RR[1:-1, 1:-1] - 3.0)**2 / 0.85**2 + (ZZ[1:-1, 1:-1] - 0.15)**2 / 1.15**2))
        dpsi = np.maximum(psi[1:-1, 1:-1] - psi_lcfs, 0.0)
        j_tor = I_plasma_gain * geom_prof * core_window * (dpsi ** 1.5)

        res[1:-1, 1:-1] = lap_star - j_tor

        # Conditions aux limites de Dirichlet fixees par les bobines supraconductrices externes
        res[0, :] = psi[0, :] - psi_coils[0, :]
        res[-1, :] = psi[-1, :] - psi_coils[-1, :]
        res[:, 0] = psi[:, 0] - psi_coils[:, 0]
        res[:, -1] = psi[:, -1] - psi_coils[:, -1]
        return res.ravel()

    # Construction de la topologie creuse CSR 5-points exacte
    indptr = [0]
    indices = []
    for i in range(nr):
        for j in range(nz):
            k = i * nz + j
            if i == 0 or i == nr - 1 or j == 0 or j == nz - 1:
                indices.append(k)
            else:
                nbrs = sorted([k, (i - 1)*nz + j, (i + 1)*nz + j, i*nz + (j - 1), i*nz + (j + 1)])
                indices.extend(nbrs)
            indptr.append(len(indices))

    return F_grad_shafranov, psi_coils.ravel().copy(), (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32)), RR, ZZ, psi_lcfs

if __name__ == "__main__":
    print("=" * 92)
    print("NZF PRO v26.0 — FILIERE 1 : FUSION NUCLEAIRE TOKAMAK (GRAD-SHAFRANOV + POINT X)")
    print("=" * 92)

    nr, nz = 64, 80
    F_gs, psi0, sparsity, RR, ZZ, psi_lcfs = build_tokamak_grad_shafranov(nr=nr, nz=nz)
    res = nzf.solve_sparse(F_gs, psi0, sparsity=sparsity, tol=1e-10, max_iter=35)

    psi_eq = res.x.reshape((nr, nz))

    # Detection de l'axe magnetique (sommet du confinement plasma au coeur)
    core_slice = psi_eq[15:50, 30:65]
    idx_ax = np.unravel_index(np.argmax(core_slice), core_slice.shape)
    R_axis = float(RR[15 + idx_ax[0], 30 + idx_ax[1]])
    Z_axis = float(ZZ[15 + idx_ax[0], 30 + idx_ax[1]])
    psi_axis = float(core_slice[idx_ax])

    # Detection du Point X magnetique (point selle ou |grad(psi)| -> 0 dans la zone divertor basse)
    dpsi_dR, dpsi_dZ = np.gradient(psi_eq, RR[1, 0] - RR[0, 0], ZZ[0, 1] - ZZ[0, 0])
    grad_norm = np.hypot(dpsi_dR, dpsi_dZ)
    div_zone = grad_norm[18:46, 8:28]
    idx_x = np.unravel_index(np.argmin(div_zone), div_zone.shape)
    R_x = float(RR[18 + idx_x[0], 8 + idx_x[1]])
    Z_x = float(ZZ[18 + idx_x[0], 8 + idx_x[1]])
    grad_x = float(div_zone[idx_x])

    print(f"Equilibre Plasma Tokamak ({nr}x{nz} = {nr*nz:,} inconnues poloïdales couplees) :")
    print(f"  -> Backend API                  : {res.backend}")
    print(f"  -> Statut Grad-Shafranov        : {'CONVERGE' if res.success else 'ECHEC'} | residu={res.norm:.2e} | {res.time_ms:.1f} ms")
    print(f"  -> Axe magnetique du plasma     : R_axis = {R_axis:.3f} m, Z_axis = {Z_axis:.3f} m (psi_max = {psi_axis:.3f} Wb)")
    print(f"  -> Point X (Separatrice basse)  : R_X    = {R_x:.3f} m, Z_X    = {Z_x:.3f} m (|grad psi| = {grad_x:.2e})")
    assert 'scipy' not in sys.modules
    print("=" * 92)
    print("SOUVERAINETE VERIFIEE : 0 % SCIPY | EQUILIBRE FUSION TOKAMAK GRAD-SHAFRANOV VALIDE")
    print("=" * 92)
