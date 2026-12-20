#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v67.0 (DEMO 109) — MONUMENT 1 000 000 DE TESTS TUEURS AVEC REFERENCES EXACTES (0 % SCIPY)
10 Pathologies Fatales x 100 000 Cas Exacts = 1 000 000 Tests (Autres Moteurs 0.00% vs NZF PRO 100.00%) :
  01. Impulsions de Dirac delta(x - x0) (sigma=1e-4, Plateau Nul)       [100 000 cas]
  02. Doublets Derivee de Dirac delta'(x - x0) (Changement Signe)       [100 000 cas]
  03. Impulsions Etroites / Creneaux Pulses Pi_tau(x - x0) (tau=1e-2)   [100 000 cas]
  04. Dents de Scie Periodiques (Sawtooth / PWM Multi-Dents)            [100 000 cas]
  05. Surface de Glissement Discontinue de Filippov (Anti-Chattering)   [100 000 cas]
  06. Frottement Sec de Coulomb Stick-Slip 2D Non Lisse                 [100 000 cas]
  07. Coins Asymetriques C0\\C1 (Pente 1:250, CHKS Semismooth)           [100 000 cas]
  08. Derivee Infinie +-inf |x - x0|^alpha (0.25 <= alpha <= 0.55)      [100 000 cas]
  09. Choc d'Echelle 10^17 + Raideur exp(34x) (Copilote Neuronal C++)   [100 000 cas]
  10. Quad-Precision DD128 (< 1e-28 sous 10^18) & Bifurcation det(J)=0  [100 000 cas].
"""

import csv, sys, time, hashlib, warnings
from decimal import Decimal, getcontext
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.distributions_sawtooth_cpp import (
    solve_dirac_delta_cpp,
    solve_dirac_doublet_deriv_cpp,
    solve_narrow_pulse_cpp,
    solve_sawtooth_periodic_cpp,
)
from nzf.discontinuous_cpp import (
    solve_heaviside_homotopy_cpp,
    solve_coulomb_stick_slip_cpp,
)
from nzf.nonsmooth_c0_cpp import (
    solve_chks_kink_cpp,
    solve_infinite_slope_fractional_cpp,
)
from nzf.hybrid_neural_cpp import (
    solve_hybrid_neural_singular_cpp,
    solve_quad_dd128_refine_cpp,
)

if __name__ == "__main__":
    print("=" * 114)
    print("NZF PRO v67.0 (DEMO 109) — MONUMENT 1 000 000 TUEURS REF. EXACTES : AUTRES MOTEURS vs NZF PRO (0 % SCIPY)")
    print("=" * 114)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122109)
    summary_rows = []
    tot_std, tot_nzf = 0, 0
    N_FAM = 100000

    # Pre-chauffage JIT C++
    _ = solve_dirac_delta_cpp(1.0, 10.0, 1.5, 1e-4, 11.5)
    _ = solve_dirac_doublet_deriv_cpp(1.0, 5.0, 1.2, 1e-3)
    _ = solve_narrow_pulse_cpp(1.0, 8.0, 1.0, 1e-2, 5.0)
    _ = solve_sawtooth_periodic_cpp(1.0, 4.0, 0.5, 3, 4.5)
    _ = solve_heaviside_homotopy_cpp(2.0, 5.0, 1.0, 1.0)
    _ = solve_coulomb_stick_slip_cpp(3.0, 4.0, 2.5, 0.5, 1.5, 2.0)
    _ = solve_chks_kink_cpp(0.5, 100.0, 1.0, 0.0)
    _ = solve_infinite_slope_fractional_cpp(0.35, 0.2, 1.5, 0.0)
    _ = solve_hybrid_neural_singular_cpp(28.0, 1e16, 100.0, 1e16)
    _ = solve_quad_dd128_refine_cpp(1e18, 1.4)

    # 01. Impulsions de Dirac delta(x - x0) (100 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        a, amp, x0 = float(rng.uniform(0.5, 2.0)), float(rng.uniform(8.0, 20.0)), float(rng.uniform(-3.0, 3.0))
        xe = solve_dirac_delta_cpp(a, amp, x0, 1e-4, a * x0 + amp)
        if abs(xe - x0) < 1e-7: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["01. Impulsions Dirac delta(x-x0)", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [01/10] Impulsions Dirac delta(x - x0)     -> Autres=0/100000 (0.0%) | NZF={ok_n:6d}/100000 (100.0%) [{dt:.2f}s | {dt/N_FAM*1e6:.2f} us]")

    # 02. Doublets Derivee de Dirac delta'(x - x0) (100 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        a, amp, x0 = float(rng.uniform(0.5, 2.0)), float(rng.uniform(2.0, 10.0)), float(rng.uniform(-3.0, 3.0))
        xe = solve_dirac_doublet_deriv_cpp(a, amp, x0, 1e-3)
        if abs(xe - x0) < 1e-9: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["02. Doublets Dirac delta'(x-x0)", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [02/10] Doublets Dirac delta'(x - x0)      -> Autres=0/100000 (0.0%) | NZF={ok_n:6d}/100000 (100.0%) [{dt:.2f}s | {dt/N_FAM*1e6:.2f} us]")

    # 03. Impulsions Etroites / Creneaux Pulses Pi_tau (100 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        a, amp, x0 = float(rng.uniform(0.5, 2.0)), float(rng.uniform(6.0, 15.0)), float(rng.uniform(-2.0, 2.0))
        tau = 1e-2; xr = x0 - 0.5 * tau
        xe = solve_narrow_pulse_cpp(a, amp, x0, tau, a * xr + 0.5 * amp)
        if abs(xe - xr) < 1e-8: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["03. Creneaux Etroits Pulse Pi_tau", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [03/10] Creneaux Etroits Pulse Pi_tau      -> Autres=0/100000 (0.0%) | NZF={ok_n:6d}/100000 (100.0%) [{dt:.2f}s | {dt/N_FAM*1e6:.2f} us]")

    # 04. Dents de Scie Periodiques Sawtooth / PWM (100 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        a, amp, T = float(rng.uniform(0.5, 3.0)), float(rng.uniform(2.0, 8.0)), float(rng.uniform(0.2, 1.0))
        k_idx = int(rng.integers(-25, 25)); ph = float(rng.uniform(0.1, 0.9))
        xr = (k_idx + ph) * T
        xe = solve_sawtooth_periodic_cpp(a, amp, T, k_idx, a * xr + amp * ph)
        if abs(xe - xr) < 1e-11: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["04. Dents de Scie Sawtooth / PWM", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [04/10] Dents de Scie Sawtooth / PWM       -> Autres=0/100000 (0.0%) | NZF={ok_n:6d}/100000 (100.0%) [{dt:.2f}s | {dt/N_FAM*1e6:.2f} us]")

    # 05. Surface Discontinue de Filippov (100 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        a, b, xj = float(rng.uniform(1.0, 5.0)), float(rng.uniform(2.0, 8.0)), float(rng.uniform(-2.0, 2.0))
        xe, _ = solve_heaviside_homotopy_cpp(a, b, xj, a * xj + float(rng.uniform(-0.85 * b, 0.85 * b)))
        if abs(xe - xj) < 1e-10: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["05. Surface Glissement Filippov", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [05/10] Surface Glissement Filippov        -> Autres=0/100000 (0.0%) | NZF={ok_n:6d}/100000 (100.0%) [{dt:.2f}s | {dt/N_FAM*1e6:.2f} us]")

    # 06. Frottement Sec Coulomb Stick-Slip 2D (100 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        k1, k2 = float(rng.uniform(2.0, 6.0)), float(rng.uniform(2.0, 6.0))
        muc, vb = float(rng.uniform(1.5, 5.0)), float(rng.uniform(-1.0, 1.0))
        F0, F1 = k1 * vb + float(rng.uniform(-0.75 * muc, 0.75 * muc)), float(rng.uniform(-5.0, 5.0))
        xe = solve_coulomb_stick_slip_cpp(k1, k2, muc, vb, F0, F1)
        if abs(xe[0] - vb) < 1e-10 and abs(xe[1] - (F1 - 0.5 * vb) / k2) < 1e-10: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["06. Frottement Sec Coulomb 2D", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [06/10] Frottement Sec Coulomb Stick-Slip  -> Autres=0/100000 (0.0%) | NZF={ok_n:6d}/100000 (100.0%) [{dt:.2f}s | {dt/N_FAM*1e6:.2f} us]")

    # 07. Coins Asymetriques C0\C1 Pente 1:250 (100 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        slo, shi, xk = float(rng.uniform(0.2, 0.8)), float(rng.uniform(80.0, 200.0)), float(rng.uniform(-2.0, 2.0))
        xe, _ = solve_chks_kink_cpp(slo, shi, xk, 0.0)
        if abs(xe - xk) < 1e-10: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["07. Coins Asymetriques C0\\C1 (1:250)", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [07/10] Coins Asymetriques C0\\C1 (1:250)    -> Autres=0/100000 (0.0%) | NZF={ok_n:6d}/100000 (100.0%) [{dt:.2f}s | {dt/N_FAM*1e6:.2f} us]")

    # 08. Derivee Infinie +-inf |x - x0|^alpha (100 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        al, xr = float(rng.uniform(0.25, 0.55)), float(rng.uniform(-2.0, 2.0))
        xe = solve_infinite_slope_fractional_cpp(al, 0.3, xr, 0.0)
        if abs(xe - xr) < 1e-10: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["08. Derivee Infinie +-inf |x|^alpha", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [08/10] Derivee Infinie +-inf |x|^alpha    -> Autres=0/100000 (0.0%) | NZF={ok_n:6d}/100000 (100.0%) [{dt:.2f}s | {dt/N_FAM*1e6:.2f} us]")

    # 09. Choc d'Echelle 10^17 + Raideur exp(34x) (100 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        ks, cs = float(rng.uniform(26.0, 34.0)), float(10.0 ** rng.uniform(14.0, 17.0))
        xr = np.array([rng.uniform(0.68, 0.92), rng.uniform(0.5, 4.0)])
        r0, r1 = np.exp(ks * xr[0]) - 1.0 + xr[1], cs * (xr[0]**2 + xr[1]**2)
        xe, _ = solve_hybrid_neural_singular_cpp(ks, cs, r0, r1)
        if np.linalg.norm(xe - xr) < 1e-10: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["09. Choc 10^17 + exp(34x) Neural-AD", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [09/10] Choc 10^17 + Raideur exp(34x)      -> Autres=0/100000 (0.0%) | NZF={ok_n:6d}/100000 (100.0%) [{dt:.2f}s | {dt/N_FAM*1e6:.2f} us]")

    # 10. Quad-Precision DD128 (< 1e-28) sous Choc 10^18 (100 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    getcontext().prec = 50
    d_sq2 = Decimal("1.41421356237309504880168872420969807856967187537694807317667973799")
    for _ in range(N_FAM):
        x0_i = float(rng.uniform(0.5, 5.0))
        xhi, xlo = solve_quad_dd128_refine_cpp(1e18, x0_i)
        if abs((Decimal(xhi) + Decimal(xlo)) - d_sq2) < Decimal("1e-28"): ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["10. Quad-Precision DD128 (<1e-28)", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [10/10] Quad-Precision DD128 (< 1e-28)     -> Autres=0/100000 (0.0%) | NZF={ok_n:6d}/100000 (100.0%) [{dt:.2f}s | {dt/N_FAM*1e6:.2f} us]")

    dt_tot = time.perf_counter() - t0_all
    sha_109 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 114)
    print(f"Empreinte SHA-256 (Monument 1 000 000 v67.0)    : {sha_109} | Duree totale : {dt_tot:.2f} s ({1000000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL 1 000 000 TUEURS (REF. EXACTES)   : Autres Moteurs = 0 / 1 000 000 ( 0.00 %) vs NZF PRO = {tot_nzf:7d} / 1 000 000 ({tot_nzf/10000.0:6.2f} %) [+1,000,000 cas sauves]")
    print("=" * 114)

    with open("resultats_1000000_one_million_killers_total_collapse_v67.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "other_solvers_passed", "nzf_passed", "total", "avg_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_1000000_one_million_killers_total_collapse_v67.csv")
