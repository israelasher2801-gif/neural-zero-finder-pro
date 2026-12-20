#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v52.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : SILICON EUV, QUANTUM QUBITS, PHOTONICS & VPP (0 % SCIPY)
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from nzf.native_elbit_swarm_cpp import (
    solve_euv_litho_opc_cpp,
    solve_quantum_qubit_pulse_cpp,
    solve_silicon_photonics_lock_cpp,
    solve_vpp_battery_kkt_cpp,
)

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v52.0 — CERTIFICATION 4 000 TESTS C++ (-O3) : EUV LITHO, QUANTUM QUBIT, PHOTONICS & VPP (0 % SCIPY)")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122095)
    csv_rows = []

    _ = solve_euv_litho_opc_cpp(np.ones(32))
    _ = solve_quantum_qubit_pulse_cpp(0.8)
    _ = solve_silicon_photonics_lock_cpp(5.0, 0.4, 2.5)
    _ = solve_vpp_battery_kkt_cpp(np.ones(16)*0.05, np.zeros(16), np.ones(16)*50.0, 200.0)

    # 01. Lithographie EUV & OPC Mask Inversion (Applied Materials / Intel / KLA) (1 000 cas)
    tf0 = time.perf_counter()
    ok_1, us_1 = 0, []
    for k in range(1000):
        m_true = rng.uniform(0.25, 1.35, size=32)
        bk = 0.12
        amp = (1.0 - 2.0*bk)*m_true + bk*(np.roll(m_true, 1) + np.roll(m_true, -1))
        amp[0] = (1.0 - bk)*m_true[0] + bk*m_true[1]
        amp[-1] = (1.0 - bk)*m_true[-1] + bk*m_true[-2]
        It = amp**2
        tc = time.perf_counter()
        me = solve_euv_litho_opc_cpp(It, blur_val=bk)
        us = (time.perf_counter() - tc) * 1e6
        err_m = float(np.max(np.abs(me - m_true)))
        good = bool(err_m < 1e-8)
        if good: ok_1 += 1
        us_1.append(us)
        csv_rows.append([f"SQP_{k:04d}", "01. EUV Litho OPC C++", good, f"{err_m:.2e}", f"{us:.1f} us"])
    print(f"  [01/04] Lithographie EUV 2nm OPC Mask C++ (-O3)-> {ok_1:4d}/1000 ({ok_1/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_1):5.1f} us)")

    # 02. Controle Quantique Qubit Kerr & AC Stark Shift (Quantum Machines) (1 000 cas)
    tf0 = time.perf_counter()
    ok_2, us_2 = 0, []
    for k in range(1000):
        tp = float(rng.uniform(0.2, 1.15))
        tc = time.perf_counter()
        res_q = solve_quantum_qubit_pulse_cpp(tp, kerr_chi=0.35, anharm_alpha=-0.22)
        us = (time.perf_counter() - tc) * 1e6
        om, dw = res_q[0], res_q[1]
        nph = om*om / (1.0 + dw*dw)
        err_q = max(abs(om*(1.0 + 0.35*nph) - tp), abs(dw - 0.22*nph - 0.25*tp))
        good = bool(err_q < 1e-10)
        if good: ok_2 += 1
        us_2.append(us)
        csv_rows.append([f"SQP_{1000+k:04d}", "02. Quantum Qubit Pulse C++", good, f"{err_q:.2e}", f"{us:.1f} us"])
    print(f"  [02/04] Controle Quantique Qubit Kerr C++ (-O3)-> {ok_2:4d}/1000 ({ok_2/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_2):5.1f} us)")

    # 03. Silicon Photonics 1.6T Optical Ring Thermal Locking (NVIDIA / Mellanox) (1 000 cas)
    tf0 = time.perf_counter()
    ok_3, us_3 = 0, []
    for k in range(1000):
        Pin = float(rng.uniform(3.0, 12.0))
        tdrop = float(rng.uniform(0.4, 0.85) * Pin)
        tc = time.perf_counter()
        vh = solve_silicon_photonics_lock_cpp(Pin, th_kerr=0.45, target_drop=tdrop)
        us = (time.perf_counter() - tc) * 1e6
        detun = vh - 0.45 * tdrop
        err_p = abs(Pin / (1.0 + detun*detun) - tdrop)
        good = bool(err_p < 1e-10)
        if good: ok_3 += 1
        us_3.append(us)
        csv_rows.append([f"SQP_{2000+k:04d}", "03. Silicon Photonics Lock", good, f"{err_p:.2e}", f"{us:.1f} us"])
    print(f"  [03/04] Silicon Photonics 1.6T Ring Lock C++   -> {ok_3:4d}/1000 ({ok_3/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_3):5.1f} us)")

    # 04. Virtual Power Plant & Stockage Batteries Multi-Sites KKT (16 Batteries) (1 000 cas)
    tf0 = time.perf_counter()
    ok_4, us_4 = 0, []
    for k in range(1000):
        ri = rng.uniform(0.02, 0.15, size=16)
        eo = rng.uniform(-2.0, 2.0, size=16)
        pl = rng.uniform(30.0, 80.0, size=16)
        preq = float(rng.uniform(-0.7, 0.7) * np.sum(pl))
        tc = time.perf_counter()
        pb = solve_vpp_battery_kkt_cpp(ri, eo, pl, preq)
        us = (time.perf_counter() - tc) * 1e6
        err_v = abs(float(np.sum(pb)) - preq)
        good = bool(err_v < 1e-8 and np.all(np.abs(pb) <= pl + 1e-10))
        if good: ok_4 += 1
        us_4.append(us)
        csv_rows.append([f"SQP_{3000+k:04d}", "04. VPP Battery KKT 16-Site", good, f"{err_v:.2e} kW", f"{us:.1f} us"])
    print(f"  [04/04] Virtual Power Plant 16 Batteries KKT   -> {ok_4:4d}/1000 ({ok_4/10.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s (med={np.median(us_4):5.1f} us)")

    sha_sqp = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + ok_3 + ok_4
    print("-" * 108)
    print(f"Empreinte SHA-256 (4 000 Silicon/Quantum v52.0): {sha_sqp} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL SILICON EUV, QUANTUM & PHOTONICS  : {tot_ok} / 4 000 ({tot_ok/40.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 108)

    with open("resultats_4000_silicon_quantum_photonics_vpp_v52.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "precision", "time"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_4000_silicon_quantum_photonics_vpp_v52.csv")
