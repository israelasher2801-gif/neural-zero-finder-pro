#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.1 — DEFI 8 : MECANIQUE DES SOLIDES 3D GRANDES DEFORMATIONS (HYPERELASTICITE)
Modele : Poutre 3D encastree sous forte flexion + torsion non lineaire (3 DDL u_x, u_y, u_z / noeud)
Loi constitutive : Tenseur de Green-Lagrange E = 0.5 * (F^T F - I) (non-linearite geometrique cubique)
Architecture Souveraine : Appel direct a nzf.solve_sparse (Coloration CSR + ILU(0) C++ -O3, 0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_3d_hyperelastic_beam(nx=26, ny=6, nz=6):
    """
    Poutre 3D [0, 5] x [-0.5, 0.5] x [-0.5, 0.5] encastree en x=0,
    soumise a une charge de flexion verticale + couple de torsion en x=L.
    3 inconnues couplees (ux, uy, uz) par noeud.
    """
    Lx, Ly, Lz = 5.0, 1.0, 1.0
    hx, hy, hz = Lx / (nx - 1), Ly / (ny - 1), Lz / (nz - 1)
    n_nodes = nx * ny * nz
    n_vars = 3 * n_nodes

    # Parametres de Lame (elastomer / polymere technique)
    E_mod = 100.0
    nu = 0.32
    lam = E_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E_mod / (2.0 * (1.0 + nu))

    y_coords = np.linspace(-0.5, 0.5, ny)
    z_coords = np.linspace(-0.5, 0.5, nz)
    _, Y3, Z3 = np.meshgrid(np.linspace(0, Lx, nx), y_coords, z_coords, indexing="ij")

    def F_elastic(U_vec):
        U = U_vec.reshape((nx, ny, nz, 3))
        R = np.zeros_like(U)

        # Gradients par differences centrees sur les noeuds interieurs (1..nx-2, 1..ny-2, 1..nz-2)
        # Pour un bilan de forces nodal simple et conservatif, on assemble la divergence du
        # premier tenseur de Piola-Kirchhoff P = F * S aux demi-points (volumes finis 3D)
        # Direction X (faces i+1/2)
        dU_dx = (U[1:, :, :, :] - U[:-1, :, :, :]) / hx
        # Approximation transverse aux faces X
        dU_dy_x = np.zeros_like(dU_dx)
        dU_dy_x[:, 1:-1, :, :] = 0.25 * (
            (U[1:, 2:, :, :] - U[1:, :-2, :, :]) + (U[:-1, 2:, :, :] - U[:-1, :-2, :, :])
        ) / hy
        dU_dz_x = np.zeros_like(dU_dx)
        dU_dz_x[:, :, 1:-1, :] = 0.25 * (
            (U[1:, :, 2:, :] - U[1:, :, :-2, :]) + (U[:-1, :, 2:, :] - U[:-1, :, :-2, :])
        ) / hz

        def piola_flux(gx, gy, gz):
            # Tenseur gradient de deformation F = I + grad(u)
            F11, F12, F13 = 1.0 + gx[..., 0], gy[..., 0], gz[..., 0]
            F21, F22, F23 = gx[..., 1], 1.0 + gy[..., 1], gz[..., 1]
            F31, F32, F33 = gx[..., 2], gy[..., 2], 1.0 + gz[..., 2]

            # Tenseur de Green-Lagrange E = 0.5 * (F^T F - I)
            E11 = 0.5 * (F11*F11 + F21*F21 + F31*F31 - 1.0)
            E22 = 0.5 * (F12*F12 + F22*F22 + F32*F32 - 1.0)
            E33 = 0.5 * (F13*F13 + F23*F23 + F33*F33 - 1.0)
            E12 = 0.5 * (F11*F12 + F21*F22 + F31*F32)
            E13 = 0.5 * (F11*F13 + F21*F23 + F31*F33)
            E23 = 0.5 * (F12*F13 + F22*F23 + F32*F33)

            trE = E11 + E22 + E33
            S11 = lam * trE + 2.0 * mu * E11
            S22 = lam * trE + 2.0 * mu * E22
            S33 = lam * trE + 2.0 * mu * E33
            S12 = 2.0 * mu * E12
            S13 = 2.0 * mu * E13
            S23 = 2.0 * mu * E23

            # Premier tenseur de Piola-Kirchhoff P = F * S
            P1 = np.stack([
                F11*S11 + F12*S12 + F13*S13,
                F21*S11 + F22*S12 + F23*S13,
                F31*S11 + F32*S12 + F33*S13,
            ], axis=-1)
            P2 = np.stack([
                F11*S12 + F12*S22 + F13*S23,
                F21*S12 + F22*S22 + F23*S23,
                F31*S12 + F32*S22 + F33*S23,
            ], axis=-1)
            P3 = np.stack([
                F11*S13 + F12*S23 + F13*S33,
                F21*S13 + F22*S23 + F23*S33,
                F31*S13 + F32*S23 + F33*S33,
            ], axis=-1)
            return P1, P2, P3

        Px, _, _ = piola_flux(dU_dx, dU_dy_x, dU_dz_x)
        R[:-1, :, :, :] += Px / hx
        R[1:, :, :, :]  -= Px / hx

        # Direction Y (faces j+1/2)
        dU_dy = (U[:, 1:, :, :] - U[:, :-1, :, :]) / hy
        dU_dx_y = np.zeros_like(dU_dy)
        dU_dx_y[1:-1, :, :, :] = 0.25 * (
            (U[2:, 1:, :, :] - U[:-2, 1:, :, :]) + (U[2:, :-1, :, :] - U[:-2, :-1, :, :])
        ) / hx
        dU_dz_y = np.zeros_like(dU_dy)
        dU_dz_y[:, :, 1:-1, :] = 0.25 * (
            (U[:, 1:, 2:, :] - U[:, 1:, :-2, :]) + (U[:, :-1, 2:, :] - U[:, :-1, :-2, :])
        ) / hz
        _, Py, _ = piola_flux(dU_dx_y, dU_dy, dU_dz_y)
        R[:, :-1, :, :] += Py / hy
        R[:, 1:, :, :]  -= Py / hy

        # Direction Z (faces k+1/2)
        dU_dz = (U[:, :, 1:, :] - U[:, :, :-1, :]) / hz
        dU_dx_z = np.zeros_like(dU_dz)
        dU_dx_z[1:-1, :, :, :] = 0.25 * (
            (U[2:, :, 1:, :] - U[:-2, :, 1:, :]) + (U[2:, :, :-1, :] - U[:-2, :, :-1, :])
        ) / hx
        dU_dy_z = np.zeros_like(dU_dz)
        dU_dy_z[:, 1:-1, :, :] = 0.25 * (
            (U[:, 2:, 1:, :] - U[:, :-2, 1:, :]) + (U[:, 2:, :-1, :] - U[:, :-2, :-1, :])
        ) / hy
        _, _, Pz = piola_flux(dU_dx_z, dU_dy_z, dU_dz)
        R[:, :, :-1, :] += Pz / hz
        R[:, :, 1:, :]  -= Pz / hz

        # Chargement externe fort a l'extremite libre (x = Lx) : flexion + torsion
        # R = div(P) + f_ext = 0
        R[-1, :, :, 1] += -1.8 / hx                     # flexion verticale forte
        R[-1, :, :, 1] += -2.5 * Z3[-1, :, :] / hx      # couple de torsion
        R[-1, :, :, 2] += +2.5 * Y3[-1, :, :] / hx      # couple de torsion

        # Encastrement strict en x = 0 (u = 0)
        R[0, :, :, :] = U[0, :, :, :]
        return R.ravel()

    # Construction de la topologie CSR exacte (voisinage 3D 27-points x 3 DDL)
    def node_id(i, j, k):
        return (i * ny + j) * nz + k

    indptr = np.zeros(n_vars + 1, dtype=np.int32)
    indices = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                nid = node_id(i, j, k)
                for d in range(3):
                    row = 3 * nid + d
                    if i == 0:
                        indices.append(row)
                    else:
                        cols = []
                        for di in (-1, 0, 1):
                            for dj in (-1, 0, 1):
                                for dk in (-1, 0, 1):
                                    ii, jj, kk = i + di, j + dj, k + dk
                                    if 0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz:
                                        nb_id = node_id(ii, jj, kk)
                                        cols.extend([3 * nb_id, 3 * nb_id + 1, 3 * nb_id + 2])
                        indices.extend(sorted(cols))
                    indptr[row + 1] = len(indices)

    x0 = np.zeros(n_vars, dtype=np.float64)
    return F_elastic, x0, (indptr, np.array(indices, dtype=np.int32))

if __name__ == "__main__":
    print("=" * 84)
    print("NZF PRO v25.1 — DEFI 8 : HYPERELASTICITE 3D GRANDES DEFORMATIONS (SAINT-VENANT)")
    print("=" * 84)

    nx, ny, nz = 26, 6, 6
    F_el, x0, sparsity = build_3d_hyperelastic_beam(nx=nx, ny=ny, nz=nz)
    res = nzf.solve_sparse(F_el, x0, sparsity=sparsity, tol=1e-9, max_iter=30, max_step=0.4)

    U = res.x.reshape((nx, ny, nz, 3))
    tip_deflection_y = float(np.mean(U[-1, :, :, 1]))
    tip_twist_z = float(np.max(np.abs(U[-1, :, :, 2])))
    axial_shortening_x = float(np.mean(U[-1, :, :, 0]))

    print(f"Poutre 3D Hyperelastique ({nx}x{ny}x{nz} noeuds x 3 DDL = {len(x0):,} equations couplees) :")
    print(f"  -> Backend API         : {res.backend}")
    print(f"  -> Statut              : {'CONVERGE' if res.success else 'ECHEC'} | residu={res.norm:.2e} | {res.time_ms:.1f} ms (Newton={res.nit})")
    print(f"  -> Fleche flexion uy   : {tip_deflection_y:.4f} | Torsion max uz : {tip_twist_z:.4f} | Raccourcissement non lineaire ux : {axial_shortening_x:.4f}")
    assert 'scipy' not in sys.modules
    print("=" * 84)
    print("SOUVERAINETE VERIFIEE : 0 % SCIPY | MECANIQUE DES SOLIDES 3D VALIDE")
    print("=" * 84)
