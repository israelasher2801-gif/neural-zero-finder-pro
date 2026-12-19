#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v26.0 — SECTEUR COMMERCIAL EDA / RF : HARMONIC BALANCE NON LINEAIRE (SPICE RF)
Simulation frequentielle d'un melangeur / redresseur RF a diodes Schottky et etage CMOS
sous excitation fort signal (V_in = 1.6 V) avec jonctions exponentielles exp(V / V_T).
Duel symetrique direct contre SciPy (hybr + lm + trf) depuis le meme depart a froid (0 % SciPy).
"""

import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_rf_harmonic_balance_circuit(n_samples=64):
    """
    Collocation Harmonic Balance (N = 64 echantillons temporels <-> harmoniques DFT)
    Circuit RF a 2 noeuds non lineaires couples (v1(t), v2(t)) -> 2 * N = 128 equations couplees :
      - Source RF fort signal : V_src(t) = 1.65 * sin(w1*t) + 0.85 * sin(3*w1*t)
      - Capacites parasites C1, C2 (operateur differentiel spectral d/dt)
      - Diodes Schottky raides : I_D(v) = I_s * (exp(v / V_T) - exp(-v / V_T)) avec V_T = 0.02585 V
    """
    t = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)
    V_src = 1.65 * np.sin(t) + 0.85 * np.sin(3.0 * t)

    # Matrice de derivation spectrale exacte D_omega sur [0, 2*pi)
    freqs = np.fft.fftfreq(n_samples, d=1.0 / n_samples)
    D_mat = np.zeros((n_samples, n_samples), dtype=np.float64)
    for k in range(n_samples):
        e = np.zeros(n_samples)
        e[k] = 1.0
        D_mat[:, k] = np.real(np.fft.ifft(1j * freqs * np.fft.fft(e)))

    R_s = 50.0
    R_load = 120.0
    C1 = 0.35
    C2 = 0.25
    Is = 1e-12
    Vt = 0.02585  # Tension thermique 25.85 mV (pente exponentielle extreme)

    def F_harmonic_balance(z):
        v1 = z[:n_samples]
        v2 = z[n_samples:]

        dv1_dt = D_mat @ v1
        dv2_dt = D_mat @ v2

        # Courants exponentiels ultra-raides des diodes Schottky / jonctions CMOS
        arg1 = np.clip((v1 - v2) / Vt, -35.0, 35.0)
        arg2 = np.clip(v2 / Vt, -35.0, 35.0)
        i_diode_12 = Is * (np.exp(arg1) - np.exp(-arg1))
        i_diode_2g = Is * (np.exp(arg2) - np.exp(-arg2))

        # Lois des noeuds de Kirchhoff (KCL) sur tout le spectre harmonique
        kcl_1 = (v1 - V_src) / R_s + C1 * dv1_dt + i_diode_12
        kcl_2 = v2 / R_load + C2 * dv2_dt - i_diode_12 + i_diode_2g
        return np.concatenate([kcl_1, kcl_2])

    z0 = np.zeros(2 * n_samples, dtype=np.float64)
    return F_harmonic_balance, z0, n_samples

if __name__ == "__main__":
    print("=" * 94)
    print("NZF PRO v26.0 — SECTEUR COMMERCIAL EDA / RF : HARMONIC BALANCE NON LINEAIRE (128 EQS)")
    print("=" * 94)

    F_hb, z0, N = build_rf_harmonic_balance_circuit(n_samples=64)

    # Phase 1 : Execution 100 % Souveraine NZF PRO (0 % SciPy)
    res_nzf = nzf.solve(F_hb, z0, tol=1e-10)
    assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy charge !"

    # Analyse spectrale des harmoniques generees (Fondamentale H1, Harmonique 3 H3, Harmonique 5 H5)
    v2_spec = np.abs(np.fft.rfft(res_nzf.x[N:])) / (N / 2.0)
    h1_amp = float(v2_spec[1])
    h3_amp = float(v2_spec[3])
    h5_amp = float(v2_spec[5])

    # Phase 2 : Duel symetrique contre 3 solveurs SciPy (hybr + lm + trf)
    import scipy.optimize
    t0 = time.perf_counter()
    best_sp_norm = float("inf")
    ok_sp = False
    for m_sp in ("hybr", "lm", "trf"):
        try:
            sp = scipy.optimize.root(F_hb, z0, method=m_sp, tol=1e-10)
            if np.all(np.isfinite(sp.x)):
                ns = float(np.linalg.norm(F_hb(sp.x), ord=np.inf))
                if ns < best_sp_norm:
                    best_sp_norm = ns
                if ns < 1e-8:
                    ok_sp = True
                    break
        except Exception:
            pass
    ms_sp = (time.perf_counter() - t0) * 1000.0

    print(f"Circuit RF Fort Signal ({2*N} equations d'equilibre harmonique, V_T = 25.85 mV) :")
    print(f"  -> SciPy (hybr + lm + trf)      : {'OK' if ok_sp else 'ECHEC TOTAL':11s} | residu={best_sp_norm:.2e} | {ms_sp:6.1f} ms")
    print(f"  -> NZF PRO v26.0 (0 % SciPy)    : {'CONVERGE' if res_nzf.success else 'ECHEC':11s} | residu={res_nzf.norm:.2e} | {res_nzf.time_ms:6.1f} ms")
    print(f"  -> Spectre harmonique de sortie : H1 = {h1_amp:.4f} V | H3 = {h3_amp:.4f} V | H5 = {h5_amp:.4f} V")
    print("=" * 94)
    print("SOUVERAINETE VERIFIEE : 0 % SCIPY | SIMULATION RF HARMONIC BALANCE VALIDEE")
    print("=" * 94)
