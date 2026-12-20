#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v60.0 (DEMO 100) — CERTIFICATION 4 000 TESTS : EXACT-AD DUELS, DD128 QUAD-PRECISION, DEFLATION & ARC-LENGTH
4 Briques Nouvelle Generation x 1 000 Cas = 4 000 Scenarios Exacts (0 % SciPy) :
  01. Exact-AD Nombres Duaux + Certificat Formel de Kantorovich (Chocs 10^16)  [1 000 cas]
  02. Quad-Precision Double-Double 128 bits (Residu < 1e-26 sur choc 10^18)     [1 000 cas]
  03. Deflation Algebrique Multi-Racines (3 racines distinctes par systeme)   [1 000 cas]
  04. Continuation Pseudo-Arclength (Traversee point singulier det(J) = 0)    [1 000 cas].
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.hybrid_neural_cpp import (
    solve_exact_ad_kantorovich_cpp,
    solve_quad_dd128_refine_cpp,
    solve_deflation_multiroots_cpp,
    solve_arclength_turning_point_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v60.0 (DEMO 100) — EXACT-AD DUELS, DD128 QUAD-PRECISION, DEFLATION & ARC-LENGTH (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122100)
    summary_rows = []
    tot_pass = 0

    # Pre-chauffage JIT C++
    _ = solve_exact_ad_kantorovich_cpp(25.0, 1e14, 100.0, 1e14)
    _ = solve_quad_dd128_refine_cpp(1e18, 1.4)
    _ = solve_deflation_multiroots_cpp(1.8)
    _ = solve_arclength_turning_point_cpp(0.05, 35)

    # 01. Exact-AD Nombres Duaux + Certificat Kantorovich (1 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    for _ in range(1000):
        ks = float(rng.uniform(20.0, 32.0))
        cs = float(10.0 ** rng.uniform(12.0, 16.0))
        xr = np.array([rng.uniform(0.65, 0.92), rng.uniform(0.5, 4.0)])
        r0 = np.exp(ks * xr[0]) - 1.0 + xr[1]
        r1 = cs * (xr[0]**2 + xr[1]**2)
        tc = time.perf_counter()
        xe, kh = solve_exact_ad_kantorovich_cpp(ks, cs, r0, r1)
        us_l.append((time.perf_counter() - tc) * 1e6)
        if np.linalg.norm(xe - xr) < 1e-10 and kh < 0.5: ok += 1
    tot_pass += ok
    summary_rows.append(["01. Exact-AD + Kantorovich Proof", ok, 1000, f"{np.median(us_l):.1f} us"])
    print(f"  [01/04] Exact-AD Duaux + Certificat Kantorovich -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 02. Quad-Precision Double-Double 128 bits (Residu < 1e-26) (1 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    sqrt2_exact = "1.41421356237309504880168872420969807856967187537694807317667973799"
    from decimal import Decimal, getcontext
    getcontext().prec = 50
    d_sq2 = Decimal(sqrt2_exact)
    for _ in range(1000):
        x0_i = float(rng.uniform(0.5, 5.0))
        tc = time.perf_counter()
        xhi, xlo = solve_quad_dd128_refine_cpp(1e18, x0_i)
        us_l.append((time.perf_counter() - tc) * 1e6)
        err_dd = abs((Decimal(xhi) + Decimal(xlo)) - d_sq2)
        if err_dd < Decimal("1e-28"): ok += 1
    tot_pass += ok
    summary_rows.append(["02. Quad-Precision DD128 (<1e-28)", ok, 1000, f"{np.median(us_l):.1f} us"])
    print(f"  [02/04] Quad-Precision DD128 (Err < 1e-28)      -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 03. Deflation Algebrique Multi-Racines (3 racines distinctes) (1 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    for _ in range(1000):
        ac = float(rng.uniform(1.3, 4.5))
        tc = time.perf_counter()
        rts = solve_deflation_multiroots_cpp(ac)
        us_l.append((time.perf_counter() - tc) * 1e6)
        target_rts = np.array([0.0, 1.0, ac])
        if np.max(np.abs(rts - target_rts)) < 1e-10: ok += 1
    tot_pass += ok
    summary_rows.append(["03. Deflation 3-Roots Discovery", ok, 1000, f"{np.median(us_l):.1f} us"])
    print(f"  [03/04] Deflation Multi-Racines (3 Racines/Sys) -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    # 04. Continuation Pseudo-Arclength Traversee Point Singulier det(J)=0 (1 000 cas)
    tf0 = time.perf_counter()
    ok, us_l = 0, []
    for _ in range(1000):
        ds_val = float(rng.uniform(0.04, 0.07))
        tc = time.perf_counter()
        mx = solve_arclength_turning_point_cpp(ds_val, 35)
        us_l.append((time.perf_counter() - tc) * 1e6)
        # Verifie que la branche a bien franchi le point singulier x_crit = 1/sqrt(3) = 0.57735
        if mx > 0.85: ok += 1
    tot_pass += ok
    summary_rows.append(["04. Arc-Length Singularity Cross", ok, 1000, f"{np.median(us_l):.1f} us"])
    print(f"  [04/04] Continuation Arc-Length det(J)=0        -> {ok:4d}/1000 ({ok/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_l):5.1f} us)")

    dt_tot = time.perf_counter() - t0_all
    sha_100 = hashlib.sha256(str(summary_rows).encode()).hexdigest()[:16]
    print("-" * 108)
    print(f"Empreinte SHA-256 (Demo 100 v60.0-alpha)        : {sha_100} | Duree totale : {dt_tot:.2f} s ({4000.0/dt_tot:,.0f} tests/s)")
    print(f"SCORE GLOBAL DEMO 100 (EXACT-AD / DD128 / SING) : {tot_pass} / 4 000 ({tot_pass/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_4000_exact_ad_dd128_deflation_arclength_v60.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["family", "passed", "total", "median_latency"])
        w.writerows(summary_rows)
    print("Fichier CSV auditable exporte : resultats_4000_exact_ad_dd128_deflation_arclength_v60.csv")
