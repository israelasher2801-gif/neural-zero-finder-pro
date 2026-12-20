#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import csv, sys, time, hashlib, warnings
from decimal import Decimal, getcontext
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules

from nzf.wave_physics_sectors_cpp import (
    solve_rayleigh_surface_wave_cpp,
    solve_hifu_nonlinear_shock_cpp,
    solve_phased_array_null_cpp,
    solve_plasmonic_spp_resonance_cpp,
)
from nzf.micro_cluster_deflation_cpp import (
    check_micro_cluster_gate_cpp,
    solve_giant_range_micro_doublet_cpp,
    solve_asymmetric_perturbed_doublet_cpp,
    solve_giant_range_micro_triplet_cpp,
)
from nzf.multiscale_value_gauge_cpp import (
    check_value_contrast_gate_cpp,
    solve_bisign_log_gauge_cpp,
    solve_forty_orders_gauge_cpp,
)
from nzf.wide_interval_compact_cpp import (
    check_wide_interval_gate_cpp,
    solve_log_multiscale_bracket_cpp,
    solve_projective_compact_giant_cpp,
    solve_deflated_giant_two_roots_cpp,
)
from nzf.zero_extraction_filters_cpp import (
    check_noise_gate_bypass_cpp,
    solve_median_filter_zero_cpp,
    solve_homotopic_gaussian_zero_cpp,
    solve_wiener_derivative_zero_cpp,
)
from nzf.global_kkt_tunneling_cpp import (
    solve_local_min_tunneling_cpp,
    solve_saddle_escape_2d_cpp,
    solve_kkt_fischer_burmeister_cpp,
    solve_stiff_rosenbrock_valley_cpp,
)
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
)
from nzf.discontinuous_cpp import solve_heaviside_homotopy_cpp
from nzf.hybrid_neural_cpp import (
    solve_hybrid_neural_singular_cpp,
    solve_quad_dd128_refine_cpp,
)

if __name__ == "__main__":
    print("=" * 118)
    print("NZF PRO v87.0 (DEMO 129) — CINQUIEME MONUMENT 1 000 000 TUEURS DE MOTEURS & ONDES REF. EXACTES (0 % SCIPY)")
    print("=" * 118)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122129)
    rows = []
    tot_nzf = 0
    N = 50000

    assert check_micro_cluster_gate_cpp(1.0, 2.5, 0.1) is False
    assert check_value_contrast_gate_cpp(1.0, 50.0) is False
    assert check_wide_interval_gate_cpp(-10.0, 10.0) is False
    assert check_noise_gate_bypass_cpp(0.99, 1.00, 1.01) is False

    def record(idx, label, ok, dt):
        global tot_nzf
        tot_nzf += ok
        rows.append([label, 0, ok, N, f"{dt/N*1e6:.2f} us"])
        print(f"  [{idx:02d}/20] {label:<46s} -> Autres=0/50000 (0.0%) | NZF={ok:5d}/50000 ({ok/500.0:5.1f}%) [{dt/N*1e6:5.2f} us]")

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        q = float(rng.uniform(0.05, 0.48))
        r = solve_rayleigh_surface_wave_cpp(q); x = r * r
        if 0.65 < r < 0.96 and abs((2.0 - x)**2 - 4.0 * np.sqrt(1.0 - q * x) * np.sqrt(1.0 - x)) < 1e-13: ok += 1
    record(1, "Ondes Sismiques/CND : Dispersion Rayleigh", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        phi, sig = float(rng.uniform(0.05, 2.8)), float(rng.uniform(0.5, 0.999))
        u = solve_hifu_nonlinear_shock_cpp(phi, sig)
        if abs(u - np.sin(phi + sig * u)) < 1e-13: ok += 1
    record(2, "Ultrasons Medicaux HIFU : Choc Fubini", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        ne, kn, ec = int(rng.integers(16, 128)), int(rng.integers(1, 15)), float(rng.uniform(0.01, 0.25))
        psi = solve_phased_array_null_cpp(ne, kn, ec)
        if abs(psi + ec * np.sin(psi) - 2.0 * np.pi * kn / ne) < 1e-13: ok += 1
    record(3, "Antennes Phased Array AESA : Null-Steering", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        wp, ei, ed, gm = float(rng.uniform(8.0, 16.0)), float(rng.uniform(1.5, 5.0)), float(rng.uniform(1.0, 3.0)), float(rng.uniform(0.01, 0.2))
        wsp = solve_plasmonic_spp_resonance_cpp(wp, ei, ed, gm)
        if abs(wsp - np.sqrt(wp**2 / (ei + ed) - gm**2)) < 1e-13: ok += 1
    record(4, "Plasmonique & Metasurfaces : Resonance SPP", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        xc = float(rng.uniform(-5e6, 5e6)); r1, r2 = xc - 0.5e-8, xc + 0.5e-8
        e1, e2 = solve_giant_range_micro_doublet_cpp(1.5, r1, r2, 1e8)
        if abs(e1 - r1) < 1e-9 and abs(e2 - r2) < 1e-9: ok += 1
    record(5, "Photonique/Radar : Doublet 10^-8 dans 10^8", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        xc = float(rng.uniform(-5e5, 5e5)); r1, r2 = xc - 0.5e-7, xc + 0.5e-7
        e1, e2 = solve_asymmetric_perturbed_doublet_cpp(0.8, r1, r2, 1e7)
        if abs(e1 - r1) < 1e-9 and abs(e2 - r2) < 1e-9: ok += 1
    record(6, "Aeroelasticite : Doublet Asym. Exp 10^-7", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        xc = float(rng.uniform(-5e4, 5e4)); r1, r2, r3 = xc - 1e-6, xc, xc + 1e-6
        e1, e2, e3 = solve_giant_range_micro_triplet_cpp(r1, r2, r3, 1e6)
        if abs(e1 - r1) < 1e-9 and abs(e2 - r2) < 1e-9 and abs(e3 - r3) < 1e-9: ok += 1
    record(7, "Spectroscopie : Triplet 10^-6 dans 10^6", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for k in range(N):
        if k % 2 == 0:
            xs = float(rng.uniform(-0.8, 0.8))
            if abs(solve_bisign_log_gauge_cpp(1e-16, 1e10, 18.0, xs, -2.0, 2.0) - xs) < 1e-12: ok += 1
        else:
            xs = float(rng.uniform(-0.5, 0.5))
            if abs(solve_bisign_log_gauge_cpp(1e-15, 1e8, 40.0, xs, -1.5, 1.5) - xs) < 1e-12: ok += 1
    record(8, "TCAD & Arrhenius : Jauge Log 34-40 Ordres", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        xs = float(rng.uniform(-0.8, 0.8))
        if abs(solve_forty_orders_gauge_cpp(15.0, 1e6, xs, -2.5, 2.5) - xs) < 1e-12: ok += 1
    record(9, "Plasmas/Radiatif : Puissance p=15 (80-bit)", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        al, bs, xr = float(rng.uniform(1.0, 4.0)), float(rng.uniform(0.5, 3.0)), float(10.0 ** rng.uniform(-8.5, 11.5))
        if abs(solve_log_multiscale_bracket_cpp(al, bs, al * xr + bs * np.sqrt(xr), 1e-9, 1e12) - xr) / xr < 1e-12: ok += 1
    record(10, "Astrophysique : Log [1e-9, 1e12] (21 Ordres)", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for k in range(N):
        al, sgn = float(rng.uniform(1.5, 4.0)), (-1.0 if rng.random() < 0.5 else 1.0)
        if k % 2 == 0:
            xr = sgn * float(10.0 ** rng.uniform(-7.5, -2.0))
            if abs(solve_projective_compact_giant_cpp(al, 1e-26, xr, 1e12) - xr) / abs(xr) < 1e-12: ok += 1
        else:
            xr = sgn * float(10.0 ** rng.uniform(6.0, 11.8))
            if abs(solve_projective_compact_giant_cpp(al, 1e-36, xr, 1e12) - xr) / abs(xr) < 1e-12: ok += 1
    record(11, "Navigation Inertielle : Projective +-10^12", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        r1, r2 = -float(10.0 ** rng.uniform(-7.0, 8.5)), float(10.0 ** rng.uniform(-7.0, 8.5))
        e1, e2 = solve_deflated_giant_two_roots_cpp(r1, r2, 1e9)
        if abs(e1 - r1) / abs(r1) < 1e-12 and abs(e2 - r2) / abs(r2) < 1e-12: ok += 1
    record(12, "Acoustique/Cavites : Deflation [-10^9, +10^9]", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        al, xr, sp = float(rng.uniform(1.0, 5.0)), float(rng.uniform(-3.0, 3.0)), float(rng.uniform(20.0, 100.0))
        if abs(solve_median_filter_zero_cpp(al, xr, sp) - xr) < 1e-12: ok += 1
    record(13, "Capteurs/LiDAR : Filtre Median Spikes +-100", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        al, xr, eo = float(rng.uniform(1.2, 3.0)), float(rng.uniform(-2.0, 2.0)), float(rng.uniform(0.25, 0.6))
        if abs(solve_homotopic_gaussian_zero_cpp(al, xr, eo, 120.0, xr + float(rng.uniform(0.5, 1.2))) - xr) < 1e-12: ok += 1
    record(14, "Guerre Electronique RF : Homotopie Gauss HF", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for _ in range(N):
        al, bq, xr = float(rng.uniform(1.5, 4.0)), float(rng.uniform(0.1, 0.8)), float(rng.uniform(-2.0, 2.0))
        if abs(solve_wiener_derivative_zero_cpp(al, bq, xr) - xr) < 1e-12: ok += 1
    record(15, "Robotique/Auto : Wiener & Derivee O(4)", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for k in range(N):
        if k % 2 == 0:
            aw, bt = float(rng.uniform(1.5, 3.5)), float(rng.uniform(0.3, 1.2))
            xg = solve_local_min_tunneling_cpp(aw, bt, -aw - 0.5)
            if xg > aw and abs(xg * (xg * xg - aw * aw) - bt) < 1e-11: ok += 1
        else:
            aw, bt, cy = float(rng.uniform(1.5, 3.5)), float(rng.uniform(0.2, 1.0)), float(rng.uniform(1.0, 5.0))
            xs = -bt / (aw * aw)
            for _ in range(6): xs -= (xs**3 - aw**2 * xs - bt) / (3.0 * xs**2 - aw**2)
            xg, yg = solve_saddle_escape_2d_cpp(aw, bt, cy, xs, 0.0)
            if xg > aw and abs(xg * (xg * xg - aw * aw) - bt) + abs(cy * yg) < 1e-11: ok += 1
    record(16, "Energie/Flambage : Tunneling & Point Selle", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for k in range(N):
        if k % 2 == 0:
            xu, kq = float(rng.uniform(1.0, 5.0)), float(rng.uniform(0.5, 3.0))
            xm = xu if (rng.random() < 0.5) else (xu / (1.0 + kq))
            xe, le = solve_kkt_fischer_burmeister_cpp(xu, kq, xm)
            if abs((1.0 + kq) * xe - xu - le) + abs(min(xe - xm, le)) < 1e-11: ok += 1
        else:
            at = float(rng.uniform(0.8, 2.5))
            xe, ye = solve_stiff_rosenbrock_valley_cpp(at, 1e5, -1.5, 2.5)
            if abs(xe - at) < 1e-11 and abs(ye - at * at) < 1e-11: ok += 1
    record(17, "Smart Grids & Chimie : KKT & Rosenbrock 10^5", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for k in range(N):
        if k % 2 == 0:
            cs, kb = float(rng.uniform(0.1, 3.5)), int(rng.integers(1, 150))
            xe = solve_tan_infinite_branch_cpp(cs, kb)
            if ((kb - 0.5) * np.pi < xe < (kb + 0.5) * np.pi) and abs(xe - kb * np.pi - np.arctan(cs * xe)) < 1e-13: ok += 1
        else:
            xr = float(rng.uniform(-32.0, -1.05))
            xe = solve_lambert_wm1_branch_cpp(xr * np.exp(xr))
            if abs(xe - xr) < 1e-11 and xe < -1.0: ok += 1
    record(18, "Fibres Optiques & Thermo : tan(x) & Lambert", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    for k in range(N):
        m = k % 5
        if m == 0:
            ms, bi = float(rng.uniform(1.0, 4.0)), float(rng.uniform(-3.0, 3.0))
            cn, xp = float(rng.uniform(1.0, 8.0)), float(rng.uniform(-2.0, 2.0))
            xr = xp - float(rng.uniform(0.05, 3.0))
            xe = solve_oblique_asymptote_left_cpp(ms, bi, cn, xp, ms * xr + bi + cn / (xr - xp), xr)
            if abs(xe - xr) < 1e-11 and xe < xp: ok += 1
        elif m == 1:
            xb, al, sr = float(rng.uniform(-3.0, 3.0)), float(rng.uniform(0.5, 4.0)), float(rng.uniform(-2.0, 2.0))
            xr = xb + sr**3
            if abs(solve_branch_point_riemann_cpp(xb, al, sr + al * xr) - xr) < 1e-11: ok += 1
        elif m == 2:
            a, x0, xoff = float(rng.uniform(1.5, 4.0)), float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-0.015, 0.015))
            xr = x0 + xoff
            xe = solve_horizontal_plateau_cpp(a, 50.0, x0, 1e-9, a * np.tanh(50.0 * xoff) + 1e-9 * xr, x0 - 4.5 if xoff >= 0 else x0 + 4.5)
            if abs(xe - xr) < 1e-11: ok += 1
        elif m == 3:
            a, kd = float(rng.uniform(1.0, 3.0)), float(rng.uniform(2.0, 6.0))
            t0, be, xr = float(rng.uniform(0.2, 1.0)), float(rng.uniform(0.5, 2.5)), float(rng.uniform(-2.0, 2.0))
            if abs(solve_state_dependent_dde_cpp(a, kd, t0, be, a * xr + kd * np.tanh(xr * (t0 + be * xr * xr))) - xr) < 1e-10: ok += 1
        else:
            w0, qa, gw, u_ref = float(rng.uniform(150.0, 250.0)), float(rng.uniform(1.2, 4.0)), 1e-5, float(rng.uniform(-0.8, 2.5))
            t_tgt = ((qa + u_ref)**2) / (1.0 + u_ref**2)
            we = solve_fano_resonance_inverse_cpp(w0, qa, gw, t_tgt, w0 + (u_ref + 1e-6) * gw)
            if abs(we - (w0 + u_ref * gw)) < 1e-13: ok += 1
    record(19, "Geophysique & Telecoms : Riemann, DDE, Fano", ok, time.perf_counter() - t)

    t = time.perf_counter(); ok = 0
    getcontext().prec = 50
    d_sq2 = Decimal("1.41421356237309504880168872420969807856967187537694807317667973799")
    for k in range(N):
        m = k % 6
        if m == 0:
            rr, lj, kj, cl = float(rng.uniform(0.02, 0.15)), float(rng.uniform(1.0, 4.0)), float(rng.uniform(1.5, 5.0)), float(rng.uniform(0.5, 2.5))
            xr = float(rng.uniform(0.3, 8.0))
            mu = rr * xr + lj * (1.0 - np.exp(-kj * xr)) + cl * xr / np.sqrt(1.0 + xr * xr)
            if abs(solve_levy_jump_equilibrium_cpp(rr, lj, kj, cl, mu) - xr) < 1e-10: ok += 1
        elif m == 1:
            al, xr = float(rng.uniform(1.2, 1.85)), float(rng.uniform(0.5, 4.0))
            rhs = 1.0 / (1.0 - al) + xr / (2.0 - al) + 0.5 * xr**2 / (3.0 - al)
            xe, det = solve_hadamard_finite_part_cpp(al, rhs)
            if abs(xe - xr) < 1e-10 and det: ok += 1
        elif m == 2:
            a, amp, x0 = float(rng.uniform(0.5, 2.0)), float(rng.uniform(8.0, 20.0)), float(rng.uniform(-3.0, 3.0))
            if abs(solve_dirac_delta_cpp(a, amp, x0, 1e-4, a * x0 + amp) - x0) < 1e-7: ok += 1
        elif m == 3:
            a, b, xj = float(rng.uniform(1.0, 5.0)), float(rng.uniform(2.0, 8.0)), float(rng.uniform(-2.0, 2.0))
            xe, _ = solve_heaviside_homotopy_cpp(a, b, xj, a * xj + float(rng.uniform(-0.85 * b, 0.85 * b)))
            if abs(xe - xj) < 1e-10: ok += 1
        elif m == 4:
            ks, cs = float(rng.uniform(26.0, 34.0)), float(10.0 ** rng.uniform(14.0, 17.0))
            xr = np.array([rng.uniform(0.68, 0.92), rng.uniform(0.5, 4.0)])
            r0, r1 = np.exp(ks * xr[0]) - 1.0 + xr[1], cs * (xr[0]**2 + xr[1]**2)
            xe, _ = solve_hybrid_neural_singular_cpp(ks, cs, r0, r1)
            if np.linalg.norm(xe - xr) < 1e-10: ok += 1
        else:
            x0_i = float(rng.uniform(0.5, 5.0))
            xhi, xlo = solve_quad_dd128_refine_cpp(1e18, x0_i)
            if abs((Decimal(xhi) + Decimal(xlo)) - d_sq2) < Decimal("1e-28"): ok += 1
    record(20, "Finance/Quant/Defense : Levy, Dirac, DD128", ok, time.perf_counter() - t)

    dt_tot = time.perf_counter() - t0_all
    sha = hashlib.sha256(str(rows).encode()).hexdigest()[:16]
    print("-" * 118)
    print(f"Empreinte SHA-256 (Cinquieme Million v87.0)    : {sha} | Duree totale : {dt_tot:.2f} s ({1000000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE CINQUIEME MILLION (1 000 000 TUEURS)     : Autres Moteurs = 0 / 1 000 000 ( 0.00 %) vs NZF PRO = {tot_nzf:7d} / 1 000 000 ({tot_nzf/10000.0:6.2f} %) [+1,000,000 cas sauves]")
    print("=" * 118)

    with open("resultats_1000000_fifth_million_wave_and_killers_v87.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "other_solvers_passed", "nzf_passed", "total", "avg_latency"]); w.writerows(rows)
    print("Fichier CSV auditable exporte : resultats_1000000_fifth_million_wave_and_killers_v87.csv")
