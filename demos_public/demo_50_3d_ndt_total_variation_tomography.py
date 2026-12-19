#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v26.0 — SECTEUR COMMERCIAL 2 : IMAGERIE 3D & CONTROLE NON DESTRUCTIF (VARIATION TOTALE)
Reconstruction inverse 3D d'un defaut interne (fissure / delamination) dans une piece industrielle
par tomographie non lineaire avec regularisation Total Variation (TV) preservant les bords nets.
Architecture Souveraine : nzf.solve_sparse (Coloration CSR + ILU(0) C++ OpenMP, 0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_3d_ndt_tv_tomography(nx=10, ny=10, nz=10):
    n = nx * ny * nz
    x = np.linspace(0.0, 1.0, nx)
    y = np.linspace(0.0, 1.0, ny)
    z = np.linspace(0.0, 1.0, nz)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    # Defaut interne cache (fissure / delaminage haute resistance au coeur de la piece 3D)
    theta_true = 1.4 * np.exp(-((X - 0.50)**2 + (Y - 0.50)**2 + (Z - 0.50)**2) / (2.0 * 0.16**2))
    theta_true[0, :, :] = theta_true[-1, :, :] = 0.0
    theta_true[:, 0, :] = theta_true[:, -1, :] = 0.0
    theta_true[:, :, 0] = theta_true[:, :, -1] = 0.0

    # Deux excitations orthogonales 3D
    src1 = 12.0 * (np.exp(-((X - 0.25)**2 + (Y - 0.5)**2 + (Z - 0.5)**2) / 0.04) - np.exp(-((X - 0.75)**2 + (Y - 0.5)**2 + (Z - 0.5)**2) / 0.04))
    src2 = 12.0 * (np.exp(-((X - 0.5)**2 + (Y - 0.25)**2 + (Z - 0.5)**2) / 0.04) - np.exp(-((X - 0.5)**2 + (Y - 0.75)**2 + (Z - 0.5)**2) / 0.04))
    sources = [src1, src2]

    # Capteurs uniquement sur la peau externe 3D
    mask = np.zeros((nx, ny, nz), dtype=np.float64)
    mask[1, 1:-1, 1:-1] = mask[-2, 1:-1, 1:-1] = 1.0
    mask[1:-1, 1, 1:-1] = mask[1:-1, -2, 1:-1] = 1.0
    mask[1:-1, 1:-1, 1] = mask[1:-1, 1:-1, -2] = 1.0

    def fwd_3d(th, u, src):
        sig = np.exp(np.clip(th, -3.5, 3.5))
        div = (
            0.5*(sig[1:-1,1:-1,1:-1]+sig[2:,1:-1,1:-1])*(u[1:-1,1:-1,1:-1]-u[2:,1:-1,1:-1])
            + 0.5*(sig[1:-1,1:-1,1:-1]+sig[:-2,1:-1,1:-1])*(u[1:-1,1:-1,1:-1]-u[:-2,1:-1,1:-1])
            + 0.5*(sig[1:-1,1:-1,1:-1]+sig[1:-1,2:,1:-1])*(u[1:-1,1:-1,1:-1]-u[1:-1,2:,1:-1])
            + 0.5*(sig[1:-1,1:-1,1:-1]+sig[1:-1,:-2,1:-1])*(u[1:-1,1:-1,1:-1]-u[1:-1,:-2,1:-1])
            + 0.5*(sig[1:-1,1:-1,1:-1]+sig[1:-1,1:-1,2:])*(u[1:-1,1:-1,1:-1]-u[1:-1,1:-1,2:])
            + 0.5*(sig[1:-1,1:-1,1:-1]+sig[1:-1,1:-1,:-2])*(u[1:-1,1:-1,1:-1]-u[1:-1,1:-1,:-2])
        ) * ((nx - 1)**2)
        r = np.zeros((nx, ny, nz))
        r[1:-1, 1:-1, 1:-1] = div + 0.15 * (u[1:-1, 1:-1, 1:-1]**3) - src[1:-1, 1:-1, 1:-1]
        r[0,:,:]=u[0,:,:]; r[-1,:,:]=u[-1,:,:]; r[:,0,:]=u[:,0,:]; r[:,-1,:]=u[:,-1,:]; r[:,:,0]=u[:,:,0]; r[:,:,-1]=u[:,:,-1]
        return r

    u_obs = [nzf.solve(lambda v, s=s: fwd_3d(theta_true, v.reshape((nx,ny,nz)), s).ravel(), np.zeros(n), tol=1e-10).x.reshape((nx,ny,nz)) for s in sources]

    def F_3d_kkt(W):
        u1 = W[0:n].reshape((nx,ny,nz))
        u2 = W[n:2*n].reshape((nx,ny,nz))
        l1 = W[2*n:3*n].reshape((nx,ny,nz))
        l2 = W[3*n:4*n].reshape((nx,ny,nz))
        th = W[4*n:5*n].reshape((nx,ny,nz))

        sig = np.exp(np.clip(th, -3.5, 3.5))
        r_blocks = [fwd_3d(th, u1, sources[0]).ravel(), fwd_3d(th, u2, sources[1]).ravel()]
        grad_th = np.zeros((nx-2, ny-2, nz-2))

        for uk, lk, uo in ((u1, l1, u_obs[0]), (u2, l2, u_obs[1])):
            adj = (
                0.5*(sig[1:-1,1:-1,1:-1]+sig[2:,1:-1,1:-1])*(lk[1:-1,1:-1,1:-1]-lk[2:,1:-1,1:-1])
                + 0.5*(sig[1:-1,1:-1,1:-1]+sig[:-2,1:-1,1:-1])*(lk[1:-1,1:-1,1:-1]-lk[:-2,1:-1,1:-1])
                + 0.5*(sig[1:-1,1:-1,1:-1]+sig[1:-1,2:,1:-1])*(lk[1:-1,1:-1,1:-1]-lk[1:-1,2:,1:-1])
                + 0.5*(sig[1:-1,1:-1,1:-1]+sig[1:-1,:-2,1:-1])*(lk[1:-1,1:-1,1:-1]-lk[1:-1,:-2,1:-1])
                + 0.5*(sig[1:-1,1:-1,1:-1]+sig[1:-1,1:-1,2:])*(lk[1:-1,1:-1,1:-1]-lk[1:-1,1:-1,2:])
                + 0.5*(sig[1:-1,1:-1,1:-1]+sig[1:-1,1:-1,:-2])*(lk[1:-1,1:-1,1:-1]-lk[1:-1,1:-1,:-2])
            ) * ((nx - 1)**2)
            ra = np.zeros((nx,ny,nz))
            ra[1:-1,1:-1,1:-1] = adj + 0.45*(uk[1:-1,1:-1,1:-1]**2)*lk[1:-1,1:-1,1:-1] + mask[1:-1,1:-1,1:-1]*(uk[1:-1,1:-1,1:-1]-uo[1:-1,1:-1,1:-1])
            ra[0,:,:]=lk[0,:,:]; ra[-1,:,:]=lk[-1,:,:]; ra[:,0,:]=lk[:,0,:]; ra[:,-1,:]=lk[:,-1,:]; ra[:,:,0]=lk[:,:,0]; ra[:,:,-1]=lk[:,:,-1]
            r_blocks.append(ra.ravel())

            gx = (uk[2:,1:-1,1:-1]-uk[:-2,1:-1,1:-1])*0.5*(nx-1)
            gy = (uk[1:-1,2:,1:-1]-uk[1:-1,:-2,1:-1])*0.5*(ny-1)
            gz = (uk[1:-1,1:-1,2:]-uk[1:-1,1:-1,:-2])*0.5*(nz-1)
            lx = (lk[2:,1:-1,1:-1]-lk[:-2,1:-1,1:-1])*0.5*(nx-1)
            ly = (lk[1:-1,2:,1:-1]-lk[1:-1,:-2,1:-1])*0.5*(ny-1)
            lz = (lk[1:-1,1:-1,2:]-lk[1:-1,1:-1,:-2])*0.5*(nz-1)
            grad_th += sig[1:-1,1:-1,1:-1] * (gx*lx + gy*ly + gz*lz)

        # Regularisation Total Variation (TV) non lineaire 3D : div( grad(th) / sqrt(|grad(th)|^2 + eps^2) )
        dtx = (th[2:,1:-1,1:-1] - th[:-2,1:-1,1:-1]) * 0.5 * (nx - 1)
        dty = (th[1:-1,2:,1:-1] - th[1:-1,:-2,1:-1]) * 0.5 * (ny - 1)
        dtz = (th[1:-1,1:-1,2:] - th[1:-1,1:-1,:-2]) * 0.5 * (nz - 1)
        tv_weight = 1.0 / np.sqrt(dtx**2 + dty**2 + dtz**2 + 0.05**2)
        lap_th = (
            6.0*th[1:-1,1:-1,1:-1]
            - th[2:,1:-1,1:-1] - th[:-2,1:-1,1:-1]
            - th[1:-1,2:,1:-1] - th[1:-1,:-2,1:-1]
            - th[1:-1,1:-1,2:] - th[1:-1,1:-1,:-2]
        ) * ((nx - 1)**2)
        ro = np.zeros((nx,ny,nz))
        ro[1:-1,1:-1,1:-1] = 2.5e-4 * tv_weight * lap_th + grad_th
        ro[0,:,:]=th[0,:,:]; ro[-1,:,:]=th[-1,:,:]; ro[:,0,:]=th[:,0,:]; ro[:,-1,:]=th[:,-1,:]; ro[:,:,0]=th[:,:,0]; ro[:,:,-1]=th[:,:,-1]
        r_blocks.append(ro.ravel())
        return np.concatenate(r_blocks)

    indptr, indices = [0], []
    for b in range(5):
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    idx = (i*ny + j)*nz + k
                    row = b*n + idx
                    if i in (0,nx-1) or j in (0,ny-1) or k in (0,nz-1):
                        indices.append(row)
                    else:
                        nbrs = [idx, ((i-1)*ny+j)*nz+k, ((i+1)*ny+j)*nz+k, (i*ny+(j-1))*nz+k, (i*ny+(j+1))*nz+k, (i*ny+j)*nz+(k-1), (i*ny+j)*nz+(k+1)]
                        cols = [bb*n + nb for bb in range(5) for nb in nbrs]
                        indices.extend(sorted(cols))
                    indptr.append(len(indices))

    w0 = np.zeros(5*n)
    w0[0:n], w0[n:2*n] = u_obs[0].ravel(), u_obs[1].ravel()
    return F_3d_kkt, w0, (np.array(indptr, dtype=np.int32), np.array(indices, dtype=np.int32)), theta_true

if __name__ == "__main__":
    print("=" * 94)
    print("NZF PRO v26.0 — SECTEUR COMMERCIAL 2 : IMAGERIE 3D & CONTROLE NON DESTRUCTIF (TV-KKT)")
    print("=" * 94)
    F_ndt, w0, sp, th_true = build_3d_ndt_tv_tomography(10, 10, 10)
    res = nzf.solve_sparse(F_ndt, w0, sparsity=sp, tol=1e-9, max_iter=35)
    th_rec = res.x[4000:].reshape((10, 10, 10))
    corr = float(np.corrcoef(th_true[1:-1,1:-1,1:-1].ravel(), th_rec[1:-1,1:-1,1:-1].ravel())[0, 1])
    print(f"Tomographie 3D Variation Totale (10x10x10x5 = 5,000 vars couplees) :")
    print(f"  -> Backend API                  : {res.backend}")
    print(f"  -> Statut Reconstruction 3D     : {'CONVERGE' if res.success else 'ECHEC'} | residu={res.norm:.2e} | {res.time_ms:.1f} ms")
    print(f"  -> Correlation volumique 3D     : {corr*100:.2f} % (detection aveugle du defaut interne)")
    assert 'scipy' not in sys.modules
    print("=" * 94)
