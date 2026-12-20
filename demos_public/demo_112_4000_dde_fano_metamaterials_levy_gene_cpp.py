#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v70.0 (DEMO 112) — NOUVELLES FILIERES : DDE RETARD D'ETAT, RESONANCES FANO, SAUTS DE LEVY & BIOLOGIE (0 % SCIPY)
4 Nouvelles Filieres Industrielles x 1 000 Cas Exacts = 4 000 Tests C++ (-O3) :
  01. Telecoms & Radar : Equations a Retard d'Etat tau(x) = tau0 + beta*x^2 [1 000 cas]
  02. Metamateriaux & LiDAR : Inversion Resonances de Fano (gamma = 1e-5)   [1 000 cas]
  03. Finance Quantitative : Equilibre Stationnaire Sauts de Levy / Ruine   [1 000 cas]
  04. Biologie Computationnelle : Regulation Genique de Hill (n = 8)        [1 000 cas].
"""

import csv, sys, time, hashlib, warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.frontier_dde_fano_levy_cpp import (
    solve_state_dependent_dde_cpp,
    solve_fano_resonance_inverse_cpp,
    solve_levy_jump_equilibrium_cpp,
    solve_gene_hill_bistable_cpp,
)

if __name__ == "__main__":
    print("=" * 110)
    print("NZF PRO v70.0 (DEMO 112) — NOUVELLES FILIERES : DDE RETARD D'ETAT, FANO METAMATERIAUX, LEVY & BIOLOGIE (0 % SCIPY)")
    print("=" * 110)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122112)
    summary_rows = []
    tot_pass = 0

    _ = solve_state_dependent_dde_cpp(1.5, 4.0, 0.5, 1.2, 2.5)
    _ = solve_fano_resonance_inverse_cpp(193.4, 2.5, 1e-5, 0.25)
    _ = solve_levy_jump_equilibrium_cpp(0.05, 2.0, 3.0, 1.5, 2.2)
    _ = solve_gene_hill_bistable_cpp(10.0, 1.2, 0.8, 8)

    # 01. Telecoms & Radar : DDE a Retard d'Etat tau(x) = tau0 + beta*x^2 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        a, kd = float(rng.uniform(1.0, 3.0)), float(rng.uniform(2.0, 6.0))
        t0, be = float(rng.uniform(0.2, 1.0)), float(rng.uniform(0.5, 2.5))
        xr = float(rng.uniform(-2.0, 2.0))
        rhs = a * xr + kd * np.tanh(xr * (t0 + be * xr * xr))
        tc = time.perf_counter(); xe = solve_state_dependent_dde_cpp(a, kd, t0, be, rhs); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-10: ok += 1
    tot_pass += ok; summary_rows.append(["01. State-Dependent DDE (Radar/Sat)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [01/04] Telecoms/Radar : DDE Retard d'Etat tau(x) -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 02. Metamateriaux & LiDAR : Inversion Resonances de Fano gamma=1e-5 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        w0 = float(rng.uniform(150.0, 250.0))
        qa = float(rng.uniform(1.2, 4.0))
        gw = 1e-5
        u_ref = float(rng.uniform(-0.8, 2.5))
        t_tgt = ((qa + u_ref)**2) / (1.0 + u_ref**2)
        tc = time.perf_counter(); we = solve_fano_resonance_inverse_cpp(w0, qa, gw, t_tgt); us_l.append((time.perf_counter() - tc) * 1e6)
        u_est = (we - w0) / gw
        t_est = ((qa + u_est)**2) / (1.0 + u_est**2)
        if abs(t_est - t_tgt) < 1e-12: ok += 1
    tot_pass += ok; summary_rows.append(["02. Fano Metamaterial Resonance (1e-5)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [02/04] Metamateriaux : Resonance Fano (1e-5)     -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 03. Finance Quantitative : Equilibre Stationnaire Sauts de Levy (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        rr, lj = float(rng.uniform(0.02, 0.15)), float(rng.uniform(1.0, 4.0))
        kj, cl = float(rng.uniform(1.5, 5.0)), float(rng.uniform(0.5, 2.5))
        xr = float(rng.uniform(0.3, 8.0))
        mu = rr * xr + lj * (1.0 - np.exp(-kj * xr)) + cl * xr / np.sqrt(1.0 + xr * xr)
        tc = time.perf_counter(); xe = solve_levy_jump_equilibrium_cpp(rr, lj, kj, cl, mu); us_l.append((time.perf_counter() - tc) * 1e6)
        if abs(xe - xr) < 1e-10: ok += 1
    tot_pass += ok; summary_rows.append(["03. Levy Jump-Diffusion Equilibrium", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [03/04] Finance Quant : Sauts de Levy / Ruine     -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    # 04. Biologie Computationnelle : Regulation Genique de Hill n=8 (1 000 cas)
    tf0 = time.perf_counter(); ok, us_l = 0, []
    for _ in range(1000):
        al, kh, dl = float(rng.uniform(5.0, 25.0)), float(rng.uniform(0.5, 3.0)), float(rng.uniform(0.3, 1.5))
        tc = time.perf_counter(); xe = solve_gene_hill_bistable_cpp(al, kh, dl, 8); us_l.append((time.perf_counter() - tc) * 1e6)
        res = abs(al / (1.0 + (xe / kh)**8) - dl * xe)
        if res < 1e-11: ok += 1
    tot_pass += ok; summary_rows.append(["04. Gene Network Hill Switch (n=8)", ok, 1000, f"{np.median(us_l):.2f} us"])
    print(f"  [04/04] Biologie Comp : Reseau Genique Hill (n=8) -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.2f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_112 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 110)
    print(f"Empreinte SHA-256 (Demo 112 Nouv. Filieres v70) : {sha_112} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 112 (DDE / FANO / LEVY / BIO) : {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 110)

    with open("resultats_4000_dde_fano_metamaterials_levy_gene_v70.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["family", "passed", "total", "median_latency"]); w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_dde_fano_metamaterials_levy_gene_v70.csv")
