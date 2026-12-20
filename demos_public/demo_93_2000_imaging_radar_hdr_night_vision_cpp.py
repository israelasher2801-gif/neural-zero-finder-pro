#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v50.0 — CERTIFICATION 2 000 TESTS C++ (-O3) : IMAGING RADAR MIMO & VISION DE NUIT HDR (0 % SCIPY)
2 Briques Communes Mobileye / Elbit x 1 000 Cas = 2 000 Scenarios Exacts :
  01. Imaging Radar MIMO 4D : Separation Super-Resolution 2 Cibles Proches  [C++ -O3]
  02. Vision de Nuit & Anti-Eblouissement HDR : Inversion Radiometrique     [C++ -O3].
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.native_elbit_swarm_cpp import solve_imaging_radar_mimo_cpp, solve_hdr_night_vision_cpp

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v50.0 — CERTIFICATION 2 000 TESTS C++ (-O3) : IMAGING RADAR MIMO & HDR NIGHT VISION (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122093)
    csv_rows = []

    # Pre-chauffage JIT C++
    _ = solve_imaging_radar_mimo_cpp(np.ones(24, dtype=np.complex128), [-0.1, 0.1])
    _ = solve_hdr_night_vision_cpp(1200.0)

    # 01. Imaging Radar MIMO 4D Super-Resolution 2 Cibles Proches (1 000 cas)
    tf0 = time.perf_counter()
    ok_1, us_1 = 0, []
    m_idx = np.arange(24, dtype=np.float64)
    for k in range(1000):
        th1_t = float(rng.uniform(-0.65, 0.45))
        th2_t = th1_t + float(rng.uniform(0.08, 0.22))
        a1 = float(rng.uniform(0.4, 1.0)) * np.exp(1j * rng.uniform(-np.pi, np.pi))
        a2 = float(rng.uniform(1.0, 2.5)) * np.exp(1j * rng.uniform(-np.pi, np.pi))
        sig = a1 * np.exp(1j * np.pi * m_idx * np.sin(th1_t)) + a2 * np.exp(1j * np.pi * m_idx * np.sin(th2_t))
        th_in = [th1_t + float(rng.uniform(-0.025, 0.025)), th2_t + float(rng.uniform(-0.025, 0.025))]
        tc = time.perf_counter()
        th_e = solve_imaging_radar_mimo_cpp(sig, th_in)
        us = (time.perf_counter() - tc) * 1e6
        err_th = max(abs(th_e[0] - th1_t), abs(th_e[1] - th2_t))
        good = bool(err_th < 1e-5)
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"V50_{k:04d}", "01. Imaging Radar MIMO C++", good, f"{err_th:.2e} rad", f"{us:.1f} us"])
    print(f"  [01/02] Imaging Radar MIMO 4D Super-Res C++   -> {ok_1:4d}/1000 ({ok_1/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_1):5.1f} us)")

    # 02. Vision de Nuit & Anti-Eblouissement HDR Inversion Radiometrique (1 000 cas)
    tf0 = time.perf_counter()
    ok_2, us_2 = 0, []
    for k in range(1000):
        L_true = float(rng.uniform(0.01, 5000.0))
        ln_t = np.log(1.0 + 0.05 * L_true)
        y_pix = (4095.0 * ln_t) / (1.0 + 0.18 * ln_t)
        tc = time.perf_counter()
        L_est = solve_hdr_night_vision_cpp(y_pix)
        us = (time.perf_counter() - tc) * 1e6
        rel_err = abs(L_est - L_true) / (L_true + 1e-9)
        good = bool(rel_err < 1e-11)
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"V50_{1000+k:04d}", "02. HDR Night Vision C++", good, f"{rel_err:.2e}", f"{us:.1f} us"])
    print(f"  [02/02] Vision de Nuit HDR Radiometrie C++    -> {ok_2:4d}/1000 ({ok_2/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_2):5.1f} us)")

    sha_50 = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2
    print("-" * 108)
    print(f"Empreinte SHA-256 (2 000 Radar MIMO/HDR v50.0) : {sha_50} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL IMAGING RADAR & HDR VISION C++    : {tot_ok} / 2 000 ({tot_ok/20.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_2000_imaging_radar_hdr_night_vision_v50.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_2000_imaging_radar_hdr_night_vision_v50.csv")
