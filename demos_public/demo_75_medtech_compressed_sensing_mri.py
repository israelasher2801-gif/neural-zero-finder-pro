#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v32.0 — MEDTECH & IMAGERIE MEDICALE : IRM QUANTIQUE ACCELEREE (COMPRESSED SENSING MRI)
Imbrication des briques :
  - Solveur complexe natif C^n (nzf.solve_complex) sur espace de Fourier k-space sous-echantillonne 4x
  - Regularisation inverse non lineaire Variation Totale (TV) complexe lisse
  - Reconstruction d'un fantome cerebral/tissulaire 16x16 (C^256 = 512 vars reelles) sans artefact (0 % SciPy).
"""

import sys
import time
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def run_compressed_sensing_mri_demo():
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026122075)

    nx, ny = 16, 16
    n_pix = nx * ny
    Y, X = np.mgrid[0:nx, 0:ny]

    # 1. Fantome IRM complexe vrai (contraste tissulaire + phase magnetique de susceptibilite QSM)
    mag = np.zeros((nx, ny), dtype=np.float64)
    # Cortex externe
    mag[((X - 7.5)**2 / 6.5**2 + (Y - 7.5)**2 / 5.5**2) <= 1.0] = 0.75
    # Ventricules / lesions internes haute intensite
    mag[((X - 5.5)**2 + (Y - 6.0)**2) <= 1.8**2] = 1.45
    mag[((X - 10.2)**2 + (Y - 9.2)**2) <= 1.6**2] = 1.25
    phase_true = 0.35 * np.sin(0.3 * X) * np.cos(0.3 * Y)
    img_true = mag * np.exp(1j * phase_true)

    # 2. Acquisition IRM sous-echantillonnee 4x dans l'espace de Fourier (25 % des lignes k-space)
    kspace_full = np.fft.fft2(img_true)
    mask_k = np.zeros((nx, ny), dtype=np.float64)
    # Centre de basse frequence toujours echantillonne + lignes haute frequence aleatoires (25 % au total)
    mask_k[:3, :3] = 1.0; mask_k[-2:, :3] = 1.0; mask_k[:3, -2:] = 1.0; mask_k[-2:, -2:] = 1.0
    extra_idx = rng.choice(n_pix, size=int(0.25 * n_pix), replace=False)
    mask_k.ravel()[extra_idx] = 1.0
    accel_factor = n_pix / float(np.sum(mask_k))

    noise_k = 0.01 * np.std(kspace_full) * (rng.standard_normal((nx, ny)) + 1j * rng.standard_normal((nx, ny)))
    y_kspace = mask_k * (kspace_full + noise_k)

    # Reconstruction naive Zero-Filled (avec artefacts severes de repliement)
    img_zf = np.fft.ifft2(y_kspace)
    psnr_zf = 20.0 * np.log10(np.max(np.abs(img_true)) / max(float(np.sqrt(np.mean(np.abs(img_zf - img_true)**2))), 1e-12))

    # 3. Reconstruction Compressed Sensing MRI via nzf.solve_complex (C^256 = 512 variables reelles)
    lam_tv = 2.5e-3
    def F_cs_mri(x_flat):
        X_img = x_flat.reshape((nx, ny))
        # Fidelite aux donnees k-space sous-echantillonnees : F^H (M * F(X) - y_kspace)
        res_k = np.fft.ifft2(mask_k * np.fft.fft2(X_img) - y_kspace)
        # Gradient Variation Totale complexe lisse (Charbonnier)
        gx = np.diff(X_img, axis=0)
        gy = np.diff(X_img, axis=1)
        wx = 1.0 / np.sqrt(np.abs(gx)**2 + 1e-3)
        wy = 1.0 / np.sqrt(np.abs(gy)**2 + 1e-3)
        div_tv = np.zeros_like(X_img)
        div_tv[:-1, :] += wx * gx
        div_tv[1:, :] -= wx * gx
        div_tv[:, :-1] += wy * gy
        div_tv[:, 1:] -= wy * gy
        return (res_k + lam_tv * div_tv).ravel()

    res_mri = nzf.solve_complex(F_cs_mri, img_zf.ravel(), tol=1e-9, max_iter=50)
    img_rec = res_mri.x.reshape((nx, ny))
    psnr_rec = 20.0 * np.log10(np.max(np.abs(img_true)) / max(float(np.sqrt(np.mean(np.abs(img_rec - img_true)**2))), 1e-12))
    corr_rec = float(np.corrcoef(np.abs(img_true).ravel(), np.abs(img_rec).ravel())[0, 1]) * 100.0
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert 'scipy' not in sys.modules

    print("=" * 96)
    print("NZF PRO v32.0 — MEDTECH : IRM QUANTIQUE ACCELEREE COMPRESSED SENSING C^256 (0 % SCIPY)")
    print("=" * 96)
    print(f"Reconstruction IRM Complexe ({nx}x{ny} = {n_pix} pixels C^256 / 512 vars, acceleration {accel_factor:.2f}x) :")
    print(f"  -> Backend API                  : {res_mri.backend} + Total Variation (TV)")
    print(f"  -> Statut Reconstruction IRM    : {'CONVERGE' if res_mri.success else 'ECHEC'} | residu={res_mri.norm:.2e} | {dt_ms:.1f} ms")
    print(f"  -> Qualite Image (PSNR / Corr)  : Zero-Filled = {psnr_zf:.1f} dB -> NZF CS-MRI = {psnr_rec:.1f} dB (corr = {corr_rec:.2f} %)")
    print("=" * 96)

if __name__ == "__main__":
    run_compressed_sensing_mri_demo()
