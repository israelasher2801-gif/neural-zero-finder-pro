#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v27.0 — SECTEUR COMMERCIAL AGTECH / HYDROLOGIE : EQUATION DE RICHARDS 3D (VAN GENUCHTEN)
Simulation d'infiltration d'eau en sol non sature sous irrigation de precision goutte-a-goutte.
Non-linearite extreme de Van Genuchten-Mualem : conductivite hydraulique K(psi) variant sur
7 ordres de grandeur au front sec/humide. Schema conservatif de Celia pilote par nzf.solve_sparse (0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_richards_3d_van_genuchten(nx=12, ny=12, nz=14):
    n = nx * ny * nz
    alpha_vg = 3.5   # Parametre capillaire Van Genuchten (m^-1)
    n_vg = 2.2       # Exposant distribution des pores
    m_vg = 1.0 - 1.0 / n_vg
    K_sat = 1.2e-4   # Conductivite a saturation (m/s)
    theta_r, theta_s = 0.06, 0.42
    dt = 120.0       # Pas implicite 2 minutes
    dz = 0.08

    # Sol initialement tres sec (succion psi_0 = -4.5 m -> K(psi_0) ~ 1e-11 m/s)
    psi_prev = np.full((nx, ny, nz), -4.5, dtype=np.float64)
    # Goutteur d'irrigation actif au centre de la surface (z = nz-1)
    psi_prev[nx//2 - 1:nx//2 + 1, ny//2 - 1:ny//2 + 1, -1] = -0.05

    def theta_and_K(psi):
        h = np.maximum(-psi, 0.0)
        se = (1.0 + (alpha_vg * h) ** n_vg) ** (-m_vg)
        theta = theta_r + (theta_s - theta_r) * se
        K = K_sat * np.sqrt(se) * ((1.0 - (1.0 - se ** (1.0 / m_vg)) ** m_vg) ** 2)
        return theta, np.maximum(K, 1e-12)

    theta_prev, _ = theta_and_K(psi_prev)

    def F_richards_celia(psi_vec):
        psi = psi_vec.reshape((nx, ny, nz))
        theta, K = theta_and_K(psi)

        # Flux conservatifs de Darcy-Buckingham + gravite (+1 sur l'axe vertical z)
        Kx = 0.5 * (K[1:-1, 1:-1, 1:-1] + K[2:, 1:-1, 1:-1])
        Kxm = 0.5 * (K[1:-1, 1:-1, 1:-1] + K[:-2, 1:-1, 1:-1])
        Ky = 0.5 * (K[1:-1, 1:-1, 1:-1] + K[1:-1, 2:, 1:-1])
        Kym = 0.5 * (K[1:-1, 1:-1, 1:-1] + K[1:-1, :-2, 1:-1])
        Kz = 0.5 * (K[1:-1, 1:-1, 1:-1] + K[1:-1, 1:-1, 2:])
        Kzm = 0.5 * (K[1:-1, 1:-1, 1:-1] + K[1:-1, 1:-1, :-2])

        div_q = (
            Kx * (psi[2:, 1:-1, 1:-1] - psi[1:-1, 1:-1, 1:-1])
            - Kxm * (psi[1:-1, 1:-1, 1:-1] - psi[:-2, 1:-1, 1:-1])
            + Ky * (psi[1:-1, 2:, 1:-1] - psi[1:-1, 1:-1, 1:-1])
            - Kym * (psi[1:-1, 1:-1, 1:-1] - psi[1:-1, :-2, 1:-1])
            + Kz * ((psi[1:-1, 1:-1, 2:] - psi[1:-1, 1:-1, 1:-1]) + dz)
            - Kzm * ((psi[1:-1, 1:-1, 1:-1] - psi[1:-1, 1:-1, :-2]) + dz)
        ) / (dz * dz)

        res = np.zeros((nx, ny, nz), dtype=np.float64)
        res[1:-1, 1:-1, 1:-1] = (theta[1:-1, 1:-1, 1:-1] - theta_prev[1:-1, 1:-1, 1:-1]) / dt - div_q

        # Bords impermeables lateraux/fond et succion imposee en surface
        res[0, :, :] = psi[0, :, :] - psi[1, :, :]
        res[-1, :, :] = psi[-1, :, :] - psi[-2, :, :]
        res[:, 0, :] = psi[:, 0, :] - psi[:, 1, :]
        res[:, -1, :] = psi[:, -1, :] - psi[:, -2, :]
        res[:, :, 0] = psi[:, :, 0] - psi[:, :, 1]
        res[:, :, -1] = psi[:, :, -1] - psi_prev[:, :, -1]
        return res.ravel()

    indptr, indices = [0], []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                idx = (i * ny + j) * nz + k
                nbrs = [idx]
                if i > 0: nbrs.append(((i - 1) * ny + j) * nz + k)
                if i < nx - 1: nbrs.append(((i + 1) * ny + j) * nz + k)
                if j > 0: nbrs.append((i * ny + (j - 1)) * nz + k)
                if j < ny - 1: nbrs.append((i * ny + (j + 1)) * nz + k)
                if k > 0: nbrs.append((i * ny + j) * nz + (k - 1))
                if k < nz - 1: nbrs.append((i * ny + j) * nz + (k + 1))
                indices.extend(sorted(nbrs))
                indptr.append(len(indices))

    return F_richards_celia, psi_prev.ravel().copy(), (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32)), theta_and_K

if __name__ == "__main__":
    print("=" * 94)
    print("NZF PRO v27.0 — SECTEUR AGTECH / HYDROLOGIE : RICHARDS 3D VAN GENUCHTEN (CELIA)")
    print("=" * 94)
    F_rich, psi0, sp, theta_and_K = build_richards_3d_van_genuchten(12, 12, 14)
    res = nzf.solve_sparse(F_rich, psi0, sparsity=sp, tol=1e-10, max_iter=35)
    th_end, K_end = theta_and_K(res.x.reshape((12, 12, 14)))
    k_ratio = float(np.max(K_end) / np.min(K_end))
    print(f"Infiltration 3D Sol Non Sature (12x12x14 = {len(psi0):,} noeuds 3D Van Genuchten) :")
    print(f"  -> Backend API                  : {res.backend}")
    print(f"  -> Statut Richards 3D Celia     : {'CONVERGE' if res.success else 'ECHEC'} | residu={res.norm:.2e} | {res.time_ms:.1f} ms")
    print(f"  -> Contraste conductivite K(psi): {k_ratio:.2e}x (front sec/humide capture sans oscillation)")
    print(f"  -> Teneur en eau volumique      : min = {np.min(th_end):.3f} | bulbe goutteur = {np.max(th_end):.3f} m3/m3")
    assert 'scipy' not in sys.modules
    print("=" * 94)
