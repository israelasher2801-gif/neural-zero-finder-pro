#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v28.0 — VISION MACHINE & SURVEILLANCE : FLUX OPTIQUE NON LINEAIRE TV-L1 (2D COUPLE)
Estimation dense du champ de deplacement (u(x,y), v(x,y)) d'une cible mobile sur capteur
infrarouge / surveillance avec regularisation Total Variation preservant les contours nets.
Architecture Souveraine : nzf.solve_sparse (Coloration CSR + ILU(0) OpenMP, 0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_nonlinear_optical_flow_tv(nx=36, ny=36):
    x = np.linspace(-1.0, 1.0, nx)
    y = np.linspace(-1.0, 1.0, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    n = nx * ny

    # Image t1 : fond texture + cible mobile compacte (drone / vehicule)
    bg = 0.25 * np.sin(4.0 * X) * np.cos(4.0 * Y)
    target_t1 = 1.2 * np.exp(-((X + 0.15)**2 + (Y + 0.10)**2) / (2.0 * 0.18**2))
    I1 = bg + target_t1

    # Deplacement reel de la cible : du = +0.08, dv = +0.06
    du_true, dv_true = 0.08, 0.06
    target_t2 = 1.2 * np.exp(-((X - du_true + 0.15)**2 + (Y - dv_true + 0.10)**2) / (2.0 * 0.18**2))
    I2 = bg + target_t2

    # Gradients spatiaux de I2
    Ix = np.zeros_like(I2)
    Iy = np.zeros_like(I2)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    Ix[1:-1, :] = (I2[2:, :] - I2[:-2, :]) / (2.0 * dx)
    Iy[:, 1:-1] = (I2[:, 2:] - I2[:, :-2]) / (2.0 * dy)

    alpha_tv = 0.0002
    eps_tv = 0.02

    def F_optical_flow(w):
        u = w[:n].reshape((nx, ny))
        v = w[n:].reshape((nx, ny))

        # Residu photometrique non lineaire (terme d'attache aux donnees L1 lisse)
        rho = (I2 - I1) + Ix * u + Iy * v
        psi_prime = rho / np.sqrt(rho * rho + 0.01**2)

        # Regularisation Total Variation (TV) anisotrope couplant (u, v)
        ux = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * dx)
        uy = (u[1:-1, 2:] - u[1:-1, :-2]) / (2.0 * dy)
        vx = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2.0 * dx)
        vy = (v[1:-1, 2:] - v[1:-1, :-2]) / (2.0 * dy)
        tv_w = alpha_tv / np.sqrt(ux*ux + uy*uy + vx*vx + vy*vy + eps_tv**2)

        lap_u = (4.0*u[1:-1,1:-1] - u[2:,1:-1] - u[:-2,1:-1] - u[1:-1,2:] - u[1:-1,:-2]) / (dx*dx)
        lap_v = (4.0*v[1:-1,1:-1] - v[2:,1:-1] - v[:-2,1:-1] - v[1:-1,2:] - v[1:-1,:-2]) / (dy*dy)

        ru = np.zeros((nx, ny))
        rv = np.zeros((nx, ny))
        ru[1:-1, 1:-1] = psi_prime[1:-1, 1:-1] * Ix[1:-1, 1:-1] + tv_w * lap_u + 1e-2 * u[1:-1, 1:-1]
        rv[1:-1, 1:-1] = psi_prime[1:-1, 1:-1] * Iy[1:-1, 1:-1] + tv_w * lap_v + 1e-2 * v[1:-1, 1:-1]

        # Bords fixes nuls (arriere-plan immobile)
        ru[0,:]=u[0,:]; ru[-1,:]=u[-1,:]; ru[:,0]=u[:,0]; ru[:,-1]=u[:,-1]
        rv[0,:]=v[0,:]; rv[-1,:]=v[-1,:]; rv[:,0]=v[:,0]; rv[:,-1]=v[:,-1]
        return np.concatenate([ru.ravel(), rv.ravel()])

    indptr, indices = [0], []
    for b in range(2):
        for i in range(nx):
            for j in range(ny):
                idx = i * ny + j
                row = b * n + idx
                if i in (0, nx-1) or j in (0, ny-1):
                    indices.append(row)
                else:
                    nbrs = [idx, (i-1)*ny+j, (i+1)*ny+j, i*ny+(j-1), i*ny+(j+1)]
                    cols = [bb * n + nb for bb in range(2) for nb in nbrs]
                    indices.extend(sorted(cols))
                indptr.append(len(indices))

    return F_optical_flow, np.zeros(2 * n), (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32)), (nx, ny)

if __name__ == "__main__":
    print("=" * 94)
    print("NZF PRO v28.0 — VISION MACHINE & SURVEILLANCE : FLUX OPTIQUE NON LINEAIRE TV-L1")
    print("=" * 94)
    F_of, w0, sp, (nx, ny) = build_nonlinear_optical_flow_tv(36, 36)
    res = nzf.solve_sparse(F_of, w0, sparsity=sp, tol=1e-10, max_iter=35)
    u_est = res.x[:nx*ny].reshape((nx, ny))
    v_est = res.x[nx*ny:].reshape((nx, ny))
    peak_speed = float(np.max(np.hypot(u_est, v_est)))
    print(f"Champ de Mouvement Dense TV-L1 ({nx}x{ny}x2 = {len(w0):,} variables couplees) :")
    print(f"  -> Backend API                  : {res.backend}")
    print(f"  -> Statut Flux Optique TV-L1    : {'CONVERGE' if res.success else 'ECHEC'} | residu={res.norm:.2e} | {res.time_ms:.1f} ms")
    print(f"  -> Vitesse cible detectee       : peak_disp = {peak_speed:.4f} (arriere-plan immobile filtre)")
    assert 'scipy' not in sys.modules
    print("=" * 94)
