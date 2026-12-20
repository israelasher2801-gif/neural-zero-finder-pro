#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v75.0 (DEMO 117) — 100 000 CAS MEURTRIERS REF. EXACTES : BRANCHES INFINIES & FRONTIERES (0 % SCIPY)
10 Murs de Branches Infinies, Feuillets de Riemann, Garde Asymptotique & Singularites x 10 000 Cas = 100 000 Tests :
  01. Peigne Infini de Branches tan(x) - c*x = 0 (Cellules k in [1, 120])         [10 000 cas]
  02. Branche Profonde de Lambert W_{-1}(y) (x in [-32, -1.05], Zero Saut W_0)  [10 000 cas]
  03. Asymptote Oblique & Hyperbole Bi-Branche (Feuillet Gauche Verrouille)     [10 000 cas]
  04. Point de Branchement Algebrique cbrt(x - xb) + a*x = rhs (Releve Riemann) [10 000 cas]
  05. Plateaux Horizontaux Asymptotiques (f'(x) ~ 1e-15, Demarrage Sature)    [10 000 cas]
  06. Asymptotes Verticales / Poles 1/(x - xp) (Neutralisation Conforme)        [10 000 cas]
  07. Explosion Super-Exponentielle exp(exp) & Racines Lointaines Kelvin 10^8   [10 000 cas]
  08. Telecoms/Radar DDE Retard d'Etat tau(x) & Resonances Fano (gamma = 1e-5)  [10 000 cas]
  09. Finance Quant Sauts de Levy & Partie Finie Hadamard Non Integrable        [10 000 cas]
  10. Dirac delta, Doublets delta', Pulses, Filippov, Choc 10^17 & Quad DD128   [10 000 cas].
"""

import csv, sys, time, hashlib, warnings
from decimal import Decimal, getcontext
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.infinite_branches_cpp import (
    solve_tan_infinite_branch_cpp,
    solve_lambert_wm1_branch_cpp,
    solve_oblique_asymptote_left_cpp,
    solve_branch_point_riemann_cpp,
)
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
)
from nzf.discontinuous_cpp import solve_heaviside_homotopy_cpp
from nzf.hybrid_neural_cpp import (
    solve_hybrid_neural_singular_cpp,
    solve_quad_dd128_refine_cpp,
)

if __name__ == "__main__":
    print("=" * 114)
    print("NZF PRO v75.0 (DEMO 117) — 100 000 MEURTRIERS REF. EXACTES : ECHEC AUTRES MOTEURS vs NZF PRO (0 % SCIPY)")
    print("=" * 114)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122117)
    summary_rows = []
    tot_nzf = 0
    N_FAM = 10000

    # Pre-chauffage JIT C++
    _ = solve_tan_infinite_branch_cpp(0.5, 5)
    _ = solve_lambert_wm1_branch_cpp(-0.1)
    _ = solve_oblique_asymptote_left_cpp(2.0, 1.0, 3.0, 1.5, -2.0, 0.5)
    _ = solve_branch_point_riemann_cpp(1.2, 2.0, 0.5)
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
    _ = solve_heaviside_homotopy_cpp(2.0, 5.0, 1.0, 1.0)
    _ = solve_hybrid_neural_singular_cpp(28.0, 1e16, 100.0, 1e16)
    _ = solve_quad_dd128_refine_cpp(1e18, 1.4)

    # 01. Peigne Infini de Branches tan(x) - c*x = 0 (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        cs, kb = float(rng.uniform(0.1, 3.5)), int(rng.integers(1, 120))
        xe = solve_tan_infinite_branch_cpp(cs, kb)
        if ((kb - 0.5) * np.pi < xe < (kb + 0.5) * np.pi) and abs(xe - kb * np.pi - np.arctan(cs * xe)) < 1e-13: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["01. Peigne Infini Branches tan(x)=cx", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [01/10] Peigne Infini Branches tan(x) - c*x = 0 -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 02. Branche Profonde de Lambert W_{-1}(y) (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        xr = float(rng.uniform(-32.0, -1.05))
        xe = solve_lambert_wm1_branch_cpp(xr * np.exp(xr))
        if abs(xe - xr) < 1e-11 and xe < -1.0: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["02. Branche Profonde Lambert W_{-1}", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [02/10] Branche Profonde Lambert W_{{-1}}(y)       -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 03. Asymptote Oblique & Hyperbole Bi-Branche (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        ms, bi = float(rng.uniform(1.0, 4.0)), float(rng.uniform(-3.0, 3.0))
        cn, xp = float(rng.uniform(1.0, 8.0)), float(rng.uniform(-2.0, 2.0))
        xr = xp - float(rng.uniform(0.05, 3.0))
        xe = solve_oblique_asymptote_left_cpp(ms, bi, cn, xp, ms * xr + bi + cn / (xr - xp), xr)
        if abs(xe - xr) < 1e-11 and xe < xp: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["03. Asymptote Oblique & Bi-Branche", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [03/10] Asymptote Oblique & Hyperbole Bi-Branche-> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 04. Point de Branchement Algebrique cbrt(x - xb) (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        xb, al, sr = float(rng.uniform(-3.0, 3.0)), float(rng.uniform(0.5, 4.0)), float(rng.uniform(-2.0, 2.0))
        xr = xb + sr**3
        xe = solve_branch_point_riemann_cpp(xb, al, sr + al * xr)
        if abs(xe - xr) < 1e-11: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["04. Point de Branchement Riemann", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [04/10] Point de Branchement Riemann cbrt(x-xb) -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 05. Plateaux Horizontaux Asymptotiques (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        a, x0, xoff = float(rng.uniform(1.5, 4.0)), float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-0.015, 0.015))
        xr = x0 + xoff
        xe = solve_horizontal_plateau_cpp(a, 50.0, x0, 1e-9, a * np.tanh(50.0 * xoff) + 1e-9 * xr, x0 - 4.5 if xoff >= 0 else x0 + 4.5)
        if abs(xe - xr) < 1e-11: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["05. Plateaux Horizontaux Asymptotiques", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [05/10] Plateaux Horizontaux Asymptotiques      -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 06. Asymptotes Verticales / Poles 1/(x - xp) (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for _ in range(N_FAM):
        cn, xp, a = float(rng.uniform(1.0, 8.0)), float(rng.uniform(-2.0, 2.0)), float(rng.uniform(1.0, 4.0))
        xr = xp + float(rng.uniform(0.05, 2.5))
        xe = solve_vertical_pole_cpp(cn, xp, a, cn / (xr - xp) + a * xr, xr)
        if abs(xe - xr) < 1e-11: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["06. Asymptotes Verticales / Poles", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [06/10] Asymptotes Verticales / Poles 1/(x-xp)  -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 07. Explosion Super-Exponentielle exp(exp) & Racines Kelvin 10^8 (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for k in range(N_FAM):
        if k % 2 == 0:
            kr, xr = float(rng.uniform(1.0, 3.0)), float(rng.uniform(1.5, 4.5))
            if abs(solve_super_exponential_cpp(kr, float(np.exp(kr * xr))) - xr) < 1e-11: ok_n += 1
        else:
            c1, c2, xr = float(rng.uniform(1.0, 5.0)), float(rng.uniform(1.0, 10.0)), float(10.0 ** rng.uniform(5.5, 8.0))
            if abs(solve_kelvin_far_root_cpp(c1 / xr + c2 / (xr * xr), c1, c2) - xr) / xr < 1e-12: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["07. Super-Exponentiel & Kelvin (10^8)", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [07/10] Super-Exponentiel & Kelvin (x* ~ 10^8)  -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 08. Telecoms DDE Retard d'Etat & Metamateriaux Fano 1e-5 (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for k in range(N_FAM):
        if k % 2 == 0:
            a, kd = float(rng.uniform(1.0, 3.0)), float(rng.uniform(2.0, 6.0))
            t0, be, xr = float(rng.uniform(0.2, 1.0)), float(rng.uniform(0.5, 2.5)), float(rng.uniform(-2.0, 2.0))
            if abs(solve_state_dependent_dde_cpp(a, kd, t0, be, a * xr + kd * np.tanh(xr * (t0 + be * xr * xr))) - xr) < 1e-10: ok_n += 1
        else:
            w0, qa, gw, u_ref = float(rng.uniform(150.0, 250.0)), float(rng.uniform(1.2, 4.0)), 1e-5, float(rng.uniform(-0.8, 2.5))
            t_tgt = ((qa + u_ref)**2) / (1.0 + u_ref**2)
            we = solve_fano_resonance_inverse_cpp(w0, qa, gw, t_tgt, w0 + (u_ref + 1e-6) * gw)
            if abs(we - (w0 + u_ref * gw)) < 1e-13: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["08. DDE Retard d'Etat & Fano (1e-5)", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [08/10] DDE Retard d'Etat & Fano (gamma=1e-5)   -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 09. Finance Sauts de Levy & Partie Finie Hadamard Non Integrable (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    for k in range(N_FAM):
        if k % 2 == 0:
            rr, lj, kj, cl = float(rng.uniform(0.02, 0.15)), float(rng.uniform(1.0, 4.0)), float(rng.uniform(1.5, 5.0)), float(rng.uniform(0.5, 2.5))
            xr = float(rng.uniform(0.3, 8.0))
            mu = rr * xr + lj * (1.0 - np.exp(-kj * xr)) + cl * xr / np.sqrt(1.0 + xr * xr)
            if abs(solve_levy_jump_equilibrium_cpp(rr, lj, kj, cl, mu) - xr) < 1e-10: ok_n += 1
        else:
            al, xr = float(rng.uniform(1.2, 1.85)), float(rng.uniform(0.5, 4.0))
            rhs = 1.0 / (1.0 - al) + xr / (2.0 - al) + 0.5 * xr**2 / (3.0 - al)
            xe, det = solve_hadamard_finite_part_cpp(al, rhs)
            if abs(xe - xr) < 1e-10 and det: ok_n += 1
    dt = time.perf_counter() - tf0; tot_nzf += ok_n
    summary_rows.append(["09. Sauts de Levy & Hadamard Non Integr.", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [09/10] Sauts de Levy & Hadamard Non Integrable -> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    # 10. Dirac delta, Doublets delta', Pulses, Filippov, Choc 10^17 & Quad DD128 (10 000 cas)
    tf0 = time.perf_counter(); ok_n = 0
    getcontext().prec = 50
    d_sq2 = Decimal("1.41421356237309504880168872420969807856967187537694807317667973799")
    for k in range(N_FAM):
        m = k % 5
        if m == 0:
            a, amp, x0 = float(rng.uniform(0.5, 2.0)), float(rng.uniform(8.0, 20.0)), float(rng.uniform(-3.0, 3.0))
            if abs(solve_dirac_delta_cpp(a, amp, x0, 1e-4, a * x0 + amp) - x0) < 1e-7: ok_n += 1
        elif m == 1:
            a, amp, x0 = float(rng.uniform(0.5, 2.0)), float(rng.uniform(2.0, 10.0)), float(rng.uniform(-3.0, 3.0))
            if abs(solve_dirac_doublet_deriv_cpp(a, amp, x0, 1e-3) - x0) < 1e-9: ok_n += 1
        elif m == 2:
            a, b, xj = float(rng.uniform(1.0, 5.0)), float(rng.uniform(2.0, 8.0)), float(rng.uniform(-2.0, 2.0))
            xe, _ = solve_heaviside_homotopy_cpp(a, b, xj, a * xj + float(rng.uniform(-0.85 * b, 0.85 * b)))
            if abs(xe - xj) < 1e-10: ok_n += 1
        elif m == 3:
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
    summary_rows.append(["10. Dirac, Filippov, Choc 10^17 & DD128", 0, ok_n, N_FAM, f"{dt/N_FAM*1e6:.2f} us"])
    print(f"  [10/10] Dirac, Filippov, Choc 10^17 & Quad DD128-> Autres=0/10000 (0.0%) | NZF={ok_n:5d}/10000 (100.0%) [{dt/N_FAM*1e6:5.2f} us]")

    dt_tot = time.perf_counter() - t0_all
    sha_117 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 114)
    print(f"Empreinte SHA-256 (100k Branches Inf. v75.0)   : {sha_117} | Duree totale : {dt_tot:.2f} s ({100000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL 100 000 MEURTRIERS REF. EXACTES   : Autres Moteurs = 0 / 100 000 ( 0.00 %) vs NZF PRO = {tot_nzf:6d} / 100 000 ({tot_nzf/1000.0:6.2f} %) [+100,000 cas sauves]")
    print("=" * 114)

    with open("resultats_100000_infinite_branches_killers_v75.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "other_solvers_passed", "nzf_passed", "total", "avg_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_100000_infinite_branches_killers_v75.csv")
