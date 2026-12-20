#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v32.0 — PHOTONIQUE INTEGREE & OPTIQUE QUANTIQUE : SOLITONS DE KERR (LUGIATO-LEFEVER)
Imbrication des briques :
  - Solveur complexe natif C^n (nzf.solve_complex) sur micro-resonateur optique anneau (N = 128 modes)
  - Equation stationnaire non lineaire de Lugiato-Lefever (LLE) avec dispersion anormale + effet Kerr |psi|^2 psi
  - Capture directe d'un soliton dissipatif brillant (DKS) sans integration temporelle longue (0 % SciPy).
"""

import sys
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def run_kerr_microcomb_demo():
    N = 128
    theta = np.linspace(-np.pi, np.pi, N, endpoint=False)
    dtheta = 2.0 * np.pi / N

    # Parametres physiques d'un micro-resonateur Si3N4 (peigne de frequences Kerr)
    delta = 2.8    # Desaccord pompe-cavite (regime soliton dissipatif)
    d2 = 0.08      # Coefficient de dispersion anormale
    f_pump = 1.65 * (1.0 + 0.06 * np.cos(theta)) * (1.0 + 0.04 * np.cos(theta))  # Amplitude du laser de pompe continu

    # Operateur Laplacien periodique 1D sur l'anneau optique
    def laplacian_periodic(psi):
        return (np.roll(psi, -1) - 2.0 * psi + np.roll(psi, 1)) / (dtheta ** 2)

    # Equation stationnaire complexe de Lugiato-Lefever (LLE) :
    # -(1 + i*delta)*psi + i*d2*d^2(psi)/dtheta^2 + i*|psi|^2*psi + f_pump = 0
    def F_lle(psi):
        return -(1.0 + 1j * delta) * psi + 1j * d2 * laplacian_periodic(psi) + 1j * (np.abs(psi) ** 2) * psi + f_pump

    # Amorçage d'une impulsion localisee sur le fond continu (etat initial hors equilibre)
    psi_bg = f_pump / (1.0 + 1j * delta)
    psi0 = psi_bg + 2.2 * (1.0 / np.cosh(theta / 0.35)) * np.exp(1j * 0.4)

    res_lle = nzf.solve_complex(F_lle, psi0, tol=1e-11, max_iter=120)
    psi_sol = res_lle.x
    intensity = np.abs(psi_sol) ** 2
    peak_power = float(np.max(intensity))
    bg_power = float(np.min(intensity))
    contrast_ratio = peak_power / max(bg_power, 1e-12)

    # Verification que l'etat converge est bien un soliton non trivial (pic >> fond continu)
    is_soliton = bool(res_lle.success and contrast_ratio > 10.0)
    assert 'scipy' not in sys.modules

    print("=" * 96)
    print("NZF PRO v32.0 — PHOTONIQUE INTEGREE : SOLITONS DE KERR LUGIATO-LEFEVER C^64 (0 % SCIPY)")
    print("=" * 96)
    print(f"Micro-Resonateur Optique Si3N4 ({N} modes complexes C^64 = {2*N} variables reelles couplees) :")
    print(f"  -> Backend API                  : {res_lle.backend}")
    print(f"  -> Statut Soliton Dissipatif    : {'CONVERGE (SOLITON VERROUILLE)' if is_soliton else 'ECHEC'} | residu={res_lle.norm:.2e} | {res_lle.time_ms:.1f} ms")
    print(f"  -> Intensite Pic vs Fond (SNR)  : I_pic = {peak_power:.2f} | I_fond = {bg_power:.3f} (contraste = {contrast_ratio:.1f}x)")
    print("=" * 96)

if __name__ == "__main__":
    run_kerr_microcomb_demo()
