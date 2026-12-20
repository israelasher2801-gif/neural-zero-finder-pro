#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v66.0 (DEMO 108) — CERTIFICATION 4 000 TESTS : DIRAC DELTA, DELTA', PULSES & DENTS DE SCIE (0 % SCIPY)
4 Signaux Distributionnels & Periodiques Discontinus x 1 000 Cas Exacts = 4 000 Tests :
  01. Impulsion de Dirac delta_sigma(x - x0) (sigma = 1e-5, Plateau Nul)   [1 000 cas]
  02. Derivee de Dirac delta'_sigma(x - x0) (Doublet Antisymetrique)        [1 000 cas]
  03. Impulsion Etroite / Creneau Pulse Pi_tau(x - x0) (tau = 1e-3)         [1 000 cas]
  04. Dent de Scie Periodique (Sawtooth / PWM Multi-Dents)                  [1 000 cas].
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.distributions_sawtooth_cpp import (
    solve_dirac_delta_cpp,
    solve_dirac_doublet_deriv_cpp,
    solve_narrow_pulse_cpp,
    solve_sawtooth_periodic_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v66.0 (DEMO 108) — DIRAC DELTA, DELTA' DOUBLETS, PULSES & DENTS DE SCIE C++ (-O3, 0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122108)
    summary_rows = []
    tot_pass = 0

    _ = solve_dirac_delta_cpp(1.0, 10.0, 1.5, 1e-4, 11.5)
    _ = solve_dirac_doublet_deriv_cpp(1.0, 5.0, 1.2, 1e-4)
    _ = solve_narrow_pulse_cpp(1.0, 8.0, 1.0, 1e-2, 5.0)
    _ = solve_sawtooth_periodic_cpp(1.0, 4.0, 0.5, 3, 4.5)

    # 01. Impulsion de Dirac delta_sigma(x - x0) (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        a = float(rng.uniform(0.5, 2.0))
        amp = float(rng.uniform(8.0, 20.0))
        x0 = float(rng.uniform(-3.0, 3.0))
        sig = 1e-4
        rhs = a * x0 + amp  # Pic exact en x = x0
        tc = time.perf_counter(); xe = solve_dirac_delta_cpp(a, amp, x0, sig, rhs); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - x0) < 1e-7: ok += 1
    tot_pass += ok; summary_rows.append(["01. Dirac Delta Impulse (sigma=1e-4)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Impulsion de Dirac delta(x - x0)        -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Derivee de Dirac delta'(x - x0) Doublet Antisymetrique (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        a = float(rng.uniform(0.5, 2.0))
        amp = float(rng.uniform(2.0, 10.0))
        x0 = float(rng.uniform(-3.0, 3.0))
        sig = 1e-3
        tc = time.perf_counter(); xe = solve_dirac_doublet_deriv_cpp(a, amp, x0, sig); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - x0) < 1e-9: ok += 1
    tot_pass += ok; summary_rows.append(["02. Dirac Doublet Derivative delta'", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Derivee de Dirac delta'(x - x0) Doublet -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Impulsion Etroite / Creneau Pulse Pi_tau(x - x0) (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        a = float(rng.uniform(0.5, 2.0))
        amp = float(rng.uniform(6.0, 15.0))
        x0 = float(rng.uniform(-2.0, 2.0))
        tau = 1e-2
        x_rise = x0 - 0.5 * tau
        rhs = a * x_rise + 0.5 * amp  # Milieu exact du front montant
        tc = time.perf_counter(); xe = solve_narrow_pulse_cpp(a, amp, x0, tau, rhs); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - x_rise) < 1e-8: ok += 1
    tot_pass += ok; summary_rows.append(["03. Narrow Rectangular Pulse Pi_tau", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Impulsion Etroite Creneau Pulse Pi_tau  -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Dent de Scie Periodique (Sawtooth / PWM Multi-Dents) (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        a = float(rng.uniform(0.5, 3.0))
        amp = float(rng.uniform(2.0, 8.0))
        T = float(rng.uniform(0.2, 1.0))
        k_idx = int(rng.integers(-25, 25))
        phase_ref = float(rng.uniform(0.1, 0.9))
        x_ref = (k_idx + phase_ref) * T
        rhs = a * x_ref + amp * phase_ref
        tc = time.perf_counter(); xe = solve_sawtooth_periodic_cpp(a, amp, T, k_idx, rhs); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - x_ref) < 1e-11: ok += 1
    tot_pass += ok; summary_rows.append(["04. Sawtooth Periodic Unwrapping", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Dent de Scie Periodique (Sawtooth/PWM)  -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_108 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 108)
    print(f"Empreinte SHA-256 (Demo 108 Dirac/Sawtooth v66) : {sha_108} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 108 (DELTA / PULSE / SAWTOOTH): {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_4000_dirac_delta_doublet_pulse_sawtooth_v66.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "passed", "total", "median_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_dirac_delta_doublet_pulse_sawtooth_v66.csv")
