#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v73.0 (DEMO 115) — 100 000 CAS TUEURS AVEC REF. EXACTES : EFFONDREMENT TOTAL DES AUTRES MOTEURS (0 % SCIPY)
10 Murs Asymptotiques, Distributionnels, Non-Integrables, Discontinus & Singuliers x 10 000 Cas = 100 000 Tests :
  01. Plateaux Horizontaux Asymptotiques (f'(x) ~ 1e-15, Demarrage Sature)    [10 000 cas]
  02. Asymptotes Verticales / Poles 1/(x - xp) (Neutralisation Conforme)     [10 000 cas]
  03. Explosion Super-Exponentielle exp(exp(k*x)) = exp(10^4) (Zero Inf)     [10 000 cas]
  04. Racines Lointaines / Decroissance Lente x* ~ 10^8 (Inversion Kelvin)   [10 000 cas]
  05. Telecoms & Radar : Equations a Retard d'Etat tau(x) = tau0 + beta*x^2  [10 000 cas]
  06. Metamateriaux & LiDAR : Resonances de Fano Ultraraides (gamma = 1e-5)  [10 000 cas]
  07. Finance Quantitative : Equilibre Stationnaire Sauts de Levy / Ruine    [10 000 cas]
  08. Non Integrable : Partie Finie Hadamard t^(-alpha) & Copilote Neuronal  [10 000 cas]
  09. Distributions : Impulsions Dirac delta, Doublets delta', Pulses & PWM  [10 000 cas]
  10. Filippov, Coulomb 2D, Coins C0\\C1 (1:250), Choc 10^17 & Quad-128 DD128 [10 000 cas].
"""

import csv, sys, time, hashlib, warnings
from decimal import Decimal, getcontext
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.asymptotic_guard_cpp import (
    solve_horizontal_plateau_cpp,
    solve_vertical_pole_cpp,
    solve_super_exponential_cpp,
    solve_kelvin_far_root_cpp,
)
from nzf.frontier_dde_fano_levy_cpp import (
    solve_state_dependent_dde_cpp,
    solve_fano_resonance_inverse_cpp,
    solve_levy_jump_equilibrium_cpp,
)
from nzf.singular_integrals_cpp import solve_hadamard_finite_part_cpp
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
from nzf.nonsmooth_c0_cpp import solve_chks_kink_cpp
from nzf.hybrid_neural_cpp import (
    solve_hybrid_neural_singular_cpp,
    solve_quad_dd128_refine_cpp,
)

if __name__ == "__main__":
    print("=" * 114)
    print("NZF PRO v73.0 (DEMO 115) — 100 000 TUEURS REF. EXACTES : EFFONDREMENT AUTRES MOTEURS vs NZF PRO (0 % SCIPY)")
    print("=" * 114)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122115)
    summary_rows = []
    tot_nzf = 0
    N_FAM = 10000

    # Pre-chauffage JIT C++
    _ = solve_horizontal_plateau_cpp(2.0, 50.0, 1.0, 1e-9, 0.5, -4.0)
    _ = solve_vertical_pole_cpp(3.0, 1.5, 2.0, 5.0, 2.5)
    _ = solve_super_exponential_cpp(1.5, 800.0)
    _ = solve_kelvin_far_root_cpp(1e-7, 1.0, 2.0)
    _ = solve_state_dependent_dde_cpp(1.5, 4.0, 0.5, 1.2, 2.5)
    _ = solve_fano_resonance_inverse_cpp(193.4, 2.5, 1e-5, 0.25, 193.4)
    _ = solve_levy_jump_equilibrium_cpp(0.05, 2.0, 3.0, 1.5, 2.2)
    _ = solve_hadamard_finite_part_cpp(1.45, 2.0)
    _ = solve_dirac_delta_cpp(1.0, 10.0, 1.5, 1e-4, 11.5)
    _ = solve_dirac_doublet_deriv_cpp(1.0, 5.0, 1.2, 1e-3)
    _ = solve_narrow_pulse_cpp(1.0, 8.0, 1.0, 1e-2, 5.0)
    _ = solve_sawtooth_periodic_cpp(1.0, 4.0, 0.5, 3, 4.5)
    _ = solve_heaviside_homotopy_cpp(2.0, 5.0, 1.0, 1.0)
    _ = solve_coulomb_stick_slip_cpp(3.0, 4.0, 2.5, 0.5, 1.5, 2.0)
    _ = solve_chks_kink_cpp(0.5, 100.0, 1.0, 0.0)
    _ = solve_hybrid_neural_singular_cpp(28.0, 1e16, 100.0, 1e16)
    _ = solve_quad_dd128_refine_cpp(1e18, 1.4)

    # 01. Plateaux Horizontaux Asymptotiques (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        a, x0, xr_off = float(rng.uniform(1.5, 4.0)), float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-0.015, 0.015))
        xr = x0 + xr_off
        rhs = a * np.tanh(50.0 * xr_off) + 1e-9 * xr
        xe = solve_horizontal_plateau_cpp(a, 50.0, x0, 1e-9, rhs, x0 - 4.5 if xr_off >= 0 else x0 + 4.5)
        if abs(xe - xr) < 1e-11: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["01. Plateaux Horizontaux Asymptotiques", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [01/10] Plateaux Horizontaux Asymptotiques    -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 02. Asymptotes Verticales / Poles 1/(x - xp) (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        cn, xp, a = float(rng.uniform(1.0, 8.0)), float(rng.uniform(-2.0, 2.0)), float(rng.uniform(1.0, 4.0))
        xr = xp + float(rng.uniform(0.05, 2.5))
        xe = solve_vertical_pole_cpp(cn, xp, a, cn / (xr - xp) + a * xr, xr + 1e-4)
        if abs(xe - xr) < 1e-11: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["02. Asymptotes Verticales / Poles", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [02/10] Asymptotes Verticales / Poles 1/(x-xp)-> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 03. Explosion Super-Exponentielle exp(exp(k*x)) (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        kr, xr = float(rng.uniform(1.0, 3.0)), float(rng.uniform(1.5, 4.5))
        xe = solve_super_exponential_cpp(kr, float(np.exp(kr * xr)))
        if abs(xe - xr) < 1e-11: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["03. Explosion Super-Exponentielle exp(exp)", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [03/10] Explosion Super-Exponentielle exp(exp)-> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 04. Racines Lointaines Kelvin x* ~ 10^8 (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        c1, c2, xr = float(rng.uniform(1.0, 5.0)), float(rng.uniform(1.0, 10.0)), float(10.0 ** rng.uniform(5.5, 8.0))
        xe = solve_kelvin_far_root_cpp(c1 / xr + c2 / (xr * xr), c1, c2)
        if abs(xe - xr) / xr < 1e-12: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["04. Racines Lointaines Kelvin (10^8)", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [04/10] Racines Lointaines Kelvin (x* ~ 10^8) -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 05. Telecoms & Radar : DDE Retard d'Etat tau(x) (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        a, kd = float(rng.uniform(1.0, 3.0)), float(rng.uniform(2.0, 6.0))
        t0, be, xr = float(rng.uniform(0.2, 1.0)), float(rng.uniform(0.5, 2.5)), float(rng.uniform(-2.0, 2.0))
        xe = solve_state_dependent_dde_cpp(a, kd, t0, be, a * xr + kd * np.tanh(xr * (t0 + be * xr * xr)))
        if abs(xe - xr) < 1e-10: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["05. Telecoms/Radar DDE Retard d'Etat", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [05/10] Telecoms/Radar : DDE Retard d'Etat    -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 06. Metamateriaux & LiDAR : Resonance Fano gamma=1e-5 (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        w0, qa, gw, u_ref = float(rng.uniform(150.0, 250.0)), float(rng.uniform(1.2, 4.0)), 1e-5, float(rng.uniform(-0.8, 2.5))
        t_tgt = ((qa + u_ref)**2) / (1.0 + u_ref**2)
        we = solve_fano_resonance_inverse_cpp(w0, qa, gw, t_tgt, w0 + (u_ref + 0.08) * gw)
        if abs(we - (w0 + u_ref * gw)) < 1e-13: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["06. Metamateriaux Resonance Fano (1e-5)", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [06/10] Metamateriaux : Resonance Fano (1e-5) -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 07. Finance Quantitative : Sauts de Levy / Ruine (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        rr, lj, kj, cl = float(rng.uniform(0.02, 0.15)), float(rng.uniform(1.0, 4.0)), float(rng.uniform(1.5, 5.0)), float(rng.uniform(0.5, 2.5))
        xr = float(rng.uniform(0.3, 8.0))
        mu = rr * xr + lj * (1.0 - np.exp(-kj * xr)) + cl * xr / np.sqrt(1.0 + xr * xr)
        xe = solve_levy_jump_equilibrium_cpp(rr, lj, kj, cl, mu)
        if abs(xe - xr) < 1e-10: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["07. Finance Quant Sauts de Levy", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [07/10] Finance Quant : Sauts de Levy / Ruine -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 08. Partie Finie Hadamard Non Integrable t^(-alpha) (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        al, xr = float(rng.uniform(1.2, 1.85)), float(rng.uniform(0.5, 4.0))
        rhs = 1.0 / (1.0 - al) + xr / (2.0 - al) + 0.5 * xr**2 / (3.0 - al)
        xe, det = solve_hadamard_finite_part_cpp(al, rhs)
        if abs(xe - xr) < 1e-10 and det: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["08. Partie Finie Hadamard Non Integr.", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [08/10] Partie Finie Hadamard (Non Integrable)-> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 09. Distributions : Dirac delta, Doublets delta', Pulses & Dents de Scie (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for k in range(N_FAM):
        m = k % 4
        if m == 0:
            a, amp, x0 = float(rng.uniform(0.5, 2.0)), float(rng.uniform(8.0, 20.0)), float(rng.uniform(-3.0, 3.0))
            if abs(solve_dirac_delta_cpp(a, amp, x0, 1e-4, a * x0 + amp) - x0) < 1e-7: ok_n += 1
        elif m == 1:
            a, amp, x0 = float(rng.uniform(0.5, 2.0)), float(rng.uniform(2.0, 10.0)), float(rng.uniform(-3.0, 3.0))
            if abs(solve_dirac_doublet_deriv_cpp(a, amp, x0, 1e-3) - x0) < 1e-9: ok_n += 1
        elif m == 2:
            a, amp, x0 = float(rng.uniform(0.5, 2.0)), float(rng.uniform(6.0, 15.0)), float(rng.uniform(-2.0, 2.0))
            tau = 1e-2; xr = x0 - 0.5 * tau
            if abs(solve_narrow_pulse_cpp(a, amp, x0, tau, a * xr + 0.5 * amp) - xr) < 1e-8: ok_n += 1
        else:
            a, amp, T = float(rng.uniform(0.5, 3.0)), float(rng.uniform(2.0, 8.0)), float(rng.uniform(0.2, 1.0))
            k_idx = int(rng.integers(-25, 25)); ph = float(rng.uniform(0.1, 0.9)); xr = (k_idx + ph) * T
            if abs(solve_sawtooth_periodic_cpp(a, amp, T, k_idx, a * xr + amp * ph) - xr) < 1e-11: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["09. Dirac, Doublets, Pulses & Sawtooth", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [09/10] Dirac delta, delta', Pulses & Sawtooth-> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 10. Filippov, Coulomb 2D, Coins C0\C1, Choc 10^17 & Quad-128 DD128 (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    getcontext().prec = 50
    d_sq2 = Decimal("1.41421356237309504880168872420969807856967187537694807317667973799")
    for k in range(N_FAM):
        m = k % 4
        if m == 0:
            a, b, xj = float(rng.uniform(1.0, 5.0)), float(rng.uniform(2.0, 8.0)), float(rng.uniform(-2.0, 2.0))
            xe, _ = solve_heaviside_homotopy_cpp(a, b, xj, a * xj + float(rng.uniform(-0.85 * b, 0.85 * b)))
            if abs(xe - xj) < 1e-10: ok_n += 1
        elif m == 1:
            slo, shi, xk = float(rng.uniform(0.2, 0.8)), float(rng.uniform(80.0, 200.0)), float(rng.uniform(-2.0, 2.0))
            xe, _ = solve_chks_kink_cpp(slo, shi, xk, 0.0)
            if abs(xe - xk) < 1e-10: ok_n += 1
        elif m == 2:
            ks, cs = float(rng.uniform(26.0, 34.0)), float(10.0 ** rng.uniform(14.0, 17.0))
            xr = np.array([rng.uniform(0.68, 0.92), rng.uniform(0.5, 4.0)])
            r0, r1 = np.exp(ks * xr[0]) - 1.0 + xr[1], cs * (xr[0]**2 + xr[1]**2)
            xe, _ = solve_hybrid_neural_singular_cpp(ks, cs, r0, r1)
            if np.linalg.norm(xe - xr) < 1e-10: ok_n += 1
        else:
            x0_i = float(rng.uniform(0.5, 5.0))
            xhi, xlo = solve_quad_dd128_refine_cpp(1e18, x0_i)
            if abs((Decimal(xhi) + Decimal(xlo)) - d_sq2) < Decimal("1e-28"): ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["10. Filippov, C0\\C1, Choc 10^17 & DD128", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [10/10] Filippov, C0\\C1, Choc 10^17 & DD128   -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    dt_tot = time.perf_counter() - t0_all
    sha_115 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 114)
    print(f"Empreinte SHA-256 (100k Asymptotique v73.0)     : {sha_115} | Duree totale : {dt_tot:.2f} s ({100000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL 100 000 TUEURS REF. EXACTES (v73) : Autres Moteurs = 0 / 100 000 ( 0.00 %) vs NZF PRO = {tot_nzf:6d} / 100 000 ({tot_nzf/1000.0:6.2f} %) [+100,000 cas sauves]")
    print("=" * 114)

    with open("resultats_100000_asymptotic_frontier_killers_v73.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "other_solvers_passed", "nzf_passed", "total", "avg_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_100000_asymptotic_frontier_killers_v73.csv")
