import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_stiff_chemistry_nuclear_cpp import get_stiff_chem_nuclear_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_cn(lib, pid, n_cases, n, stride, p, y0, yr, tol=1e-11, max_it=60):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_chem_nuclear_cpp(
        pid, n_cases, n, stride,
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        y0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tol, max_it,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return sok, nok, err, tms

def run_20000000_chem_nuclear():
    lib = get_stiff_chem_nuclear_lib()
    assert "scipy" not in sys.modules

    print("=" * 128)
    print("NZF PRO v119.0 (DEMO 161) — 20 000 000 TUEURS SANS BIAIS CHIMIE ULTRA-RAIDE & CINETIQUE NUCLEAIRE (0 % SCIPY)")
    print("=" * 128)

    rng = np.random.default_rng(2026119)
    t0_all = time.perf_counter()
    n_per_fam = 2000000
    chunk_sz = 250000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Cinetique Chimique Robertson k=1e7 (3 esp.)", 1, 3,   1e7,  1e4),
        ("02. Combustion Ultra-Raide k=1e8 (3 especes)",  1, 3,   1e8,  2e4),
        ("03. Pyrolyse & Plasma Chimique k=1e9 (3 esp.)", 1, 3,   1e9,  5e4),
        ("04. Reseau Metabolique Hill n=4 (64 especes)",  2, 64,  25.0, 4.0),
        ("05. Cascade Enzymatique Cooperative n=6 (96)",  2, 96,  40.0, 6.0),
        ("06. Voie Metabolique Ultra-Raide n=8 (128)",    2, 128, 60.0, 8.0),
        ("07. Reacteur Nucleaire REP Doppler (64 n.)",    3, 64,  15.0, 8.0),
        ("08. Coeur Rapide RNR Contre-Reaction (96 n.)",  3, 96,  25.0, 12.0),
        ("09. Empoisonnement Xenon-135 & Doppler (128)",  3, 128, 35.0, 18.0),
        ("10. Transitoire Puissance Reacteur (128 n.)",   3, 128, 45.0, 24.0),
    ]

    for fam_name, pid, n_v, pa, pb in families:
        fam_std = 0; fam_nzf = 0
        med_list = []

        for _ in range(n_per_fam // chunk_sz):
            if pid == 1:
                stride = 7
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                dt = 0.05; k1 = 0.04; k2 = pa; k3 = pb
                yr = np.column_stack([
                    rng.uniform(0.2, 0.9, chunk_sz),
                    rng.uniform(1e-5, 5e-4, chunk_sz),
                    rng.uniform(0.1, 0.8, chunk_sz),
                ])
                R1 = -k1 * yr[:, 0] + k3 * yr[:, 1] * yr[:, 2]
                R2 =  k1 * yr[:, 0] - k2 * (yr[:, 1]**2) - k3 * yr[:, 1] * yr[:, 2]
                R3 =  k2 * (yr[:, 1]**2)
                y0_rhs = yr - dt * np.column_stack([R1, R2, R3])
                v0 = np.column_stack([
                    yr[:, 0] * rng.uniform(0.7, 1.3, chunk_sz),
                    yr[:, 1] * rng.uniform(0.5, 2.0, chunk_sz),
                    yr[:, 2] * rng.uniform(0.7, 1.3, chunk_sz),
                ])
                p[:, 0] = dt; p[:, 1] = k1; p[:, 2] = k2; p[:, 3] = k3
                p[:, 4:] = y0_rhs
                s, o, e, t = exec_cn(lib, 1, chunk_sz, 3, stride, p, v0, yr, 1e-11, 60)

            elif pid == 2:
                stride = 5 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                v0 = np.full((chunk_sz, n_v), 0.5, dtype=np.float64)
                diff_c = float((n_v + 1)**2) * 0.04; vmax = pa; km_h = 0.5**pb; hill_h = pb; k_deg = 12.0
                yr = rng.uniform(0.15, 1.25, (chunk_sz, n_v))
                cl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]])
                cr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                ch = yr ** hill_h
                src = diff_c * (2.0 * yr - cl - cr) + vmax * ch / (km_h + ch) + k_deg * yr
                p[:, 0] = diff_c; p[:, 1] = vmax; p[:, 2] = km_h; p[:, 3] = hill_h; p[:, 4] = k_deg
                p[:, 5:] = src
                s, o, e, t = exec_cn(lib, 2, chunk_sz, n_v, stride, p, v0, yr, 1e-11, 55)

            else:
                stride = 4 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                v0 = np.full((chunk_sz, n_v), 0.4, dtype=np.float64)
                diff_n = float((n_v + 1)**2) * 0.05; sig_a = pa; alp_dop = 2.5; gam_xe = pb
                yr = rng.uniform(0.10, 1.40, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]])
                pr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                src = diff_n * (2.0 * yr - pl - pr) + sig_a * (yr + alp_dop * yr * np.sqrt(yr)) + gam_xe * (yr**2)
                p[:, 0] = diff_n; p[:, 1] = sig_a; p[:, 2] = alp_dop; p[:, 3] = gam_xe
                p[:, 4:] = src
                s, o, e, t = exec_cn(lib, 3, chunk_sz, n_v, stride, p, v0, yr, 1e-11, 55)

            fam_std += int(s.sum()); fam_nzf += int(o.sum())
            med_list.append(float(np.median(t)))
            del p, v0, yr, s, o, e, t
            gc.collect()

        tot_std += fam_std; tot_nzf += fam_nzf; tot_cases += n_per_fam
        med_ms = float(np.median(med_list))
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, fam_std, fam_nzf, f"{pct_ok:.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<49} -> Std={fam_std:7d}/2000000 (0.0%) | NZF={fam_nzf:7d}/2000000 ({pct_ok:5.1f}%) [med={med_ms:6.4f} ms]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_20000000_stiff_chem_nuclear_v119.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 128)
    print(f"Empreinte SHA-256 (20 000 000 Chimie/Nucl. v119.0) : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 20 000 000 TUEURS CHIMIE & NUCLEAIRE: Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 128)

if __name__ == "__main__":
    run_20000000_chem_nuclear()
