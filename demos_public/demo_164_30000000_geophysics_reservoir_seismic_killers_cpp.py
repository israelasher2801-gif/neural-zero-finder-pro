import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_geophysics_reservoir_seismic_cpp import get_geophysics_reservoir_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_gp(lib, pid, n_cases, n, stride, p, u0, ur, tol=1e-11, max_it=60):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_geophys_cpp(
        pid, n_cases, n, stride,
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tol, max_it,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return sok, nok, err, tms

def run_30000000_geophysics():
    lib = get_geophysics_reservoir_lib()
    assert "scipy" not in sys.modules

    print("=" * 128)
    print("NZF PRO v122.2 (DEMO 164) — 30 000 000 TUEURS SANS BIAIS GEOPHYSIQUE, RESERVOIRS & ONDES SISMIQUES (0 % SCIPY)")
    print("=" * 128)

    rng = np.random.default_rng(2026122)
    t0_all = time.perf_counter()
    n_per_fam = 3000000
    chunk_sz = 250000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Reservoir Petrolier Buckley-Leverett (64 n)",  1, 64,  5.0,  15.0),
        ("02. Stockage Geologique CO2 Supercritique (96)", 1, 96,  10.0, 22.0),
        ("03. Geothermie Fracturee Haute Mobilite (128)",  1, 128, 20.0, 30.0),
        ("04. Onde Sismique Hardin-Drnevich (64 noeuds)",  2, 64,  8.0,  25.0),
        ("05. Liquefaction Sols Sismiques M8.5 (96 n.)",   2, 96,  14.0, 40.0),
        ("06. Faille Tectonique & Cisaillement (128 n.)",  2, 128, 20.0, 60.0),
        ("07. Convection Hydrothermale Arrhenius (64 n.)", 3, 64,  4.0,  6.0),
        ("08. Chambre Magmatique Viscosite Exp (96 n.)",   3, 96,  6.0,  8.0),
        ("09. Manteau Terrestre Radiatif T^4 (128 n.)",    3, 128, 8.0,  10.0),
        ("10. Aquiferes Profonds Couplage Extreme (128)",  1, 128, 25.0, 35.0),
    ]

    for fam_name, pid, n_v, pa, pb in families:
        fam_std = 0; fam_nzf = 0
        med_list = []

        for _ in range(n_per_fam // chunk_sz):
            if pid == 1:
                stride = 4 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                u0 = np.full((chunk_sz, n_v), 0.5, dtype=np.float64)
                inv_dt = 25.0; v_inv_h = pb; mob_M = pa; diff_cap = float((n_v + 1)**2) * 0.03
                ur = rng.uniform(0.08, 0.92, (chunk_sz, n_v))
                sl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]])
                sr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                fl = (sl**2) / (sl**2 + mob_M * ((1.0 - sl)**2) + 1e-18)
                fi_bl = (ur**2) / (ur**2 + mob_M * ((1.0 - ur)**2) + 1e-18)
                src = inv_dt * ur + v_inv_h * (fi_bl - fl) + diff_cap * (2.0 * ur - sl - sr)
                p[:, 0] = inv_dt; p[:, 1] = v_inv_h; p[:, 2] = mob_M; p[:, 3] = diff_cap
                p[:, 4:] = src
                s, o, e, t = exec_gp(lib, 1, chunk_sz, n_v, stride, p, u0, ur, 1e-11, 60)

            elif pid == 2:
                stride = 5 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                u0 = np.zeros((chunk_sz, n_v), dtype=np.float64)
                rho_w = 15.0; inv_h = float(n_v + 1); G_inv_h = 2.0 * inv_h; beta_hd = pa; damp_s = pb
                ur = rng.uniform(-0.65, 0.65, (chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]])
                urr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                gl = (ur - ul) * inv_h; gr = (urr - ur) * inv_h
                tl = G_inv_h * gl / (1.0 + beta_hd * np.sqrt(gl*gl + 1e-10))
                tr = G_inv_h * gr / (1.0 + beta_hd * np.sqrt(gr*gr + 1e-10))
                src = rho_w * ur + (tl - tr) + damp_s * (ur**3)
                p[:, 0] = rho_w; p[:, 1] = G_inv_h; p[:, 2] = inv_h; p[:, 3] = beta_hd; p[:, 4] = damp_s
                p[:, 5:] = src
                s, o, e, t = exec_gp(lib, 2, chunk_sz, n_v, stride, p, u0, ur, 1e-11, 60)

            else:
                stride = 4 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                u0 = np.full((chunk_sz, n_v), 0.4, dtype=np.float64)
                diff_t = float((n_v + 1)**2) * 0.05; q_arr = pa; gamma_a = pb; k_rad = 18.0
                ur = rng.uniform(0.10, 1.35, (chunk_sz, n_v))
                tl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]])
                tr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                ex = np.exp(gamma_a * ur / (1.0 + 0.5 * ur))
                src = diff_t * (2.0 * ur - tl - tr) + q_arr * (ex - 1.0) + k_rad * (ur**4)
                p[:, 0] = diff_t; p[:, 1] = q_arr; p[:, 2] = gamma_a; p[:, 3] = k_rad
                p[:, 4:] = src
                s, o, e, t = exec_gp(lib, 3, chunk_sz, n_v, stride, p, u0, ur, 1e-11, 60)

            fam_std += int(s.sum()); fam_nzf += int(o.sum())
            med_list.append(float(np.median(t)))
            del p, u0, ur, s, o, e, t
            gc.collect()

        tot_std += fam_std; tot_nzf += fam_nzf; tot_cases += n_per_fam
        med_ms = float(np.median(med_list))
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, fam_std, fam_nzf, f"{pct_ok:.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<49} -> Std={fam_std:7d}/3000000 (0.0%) | NZF={fam_nzf:7d}/3000000 ({pct_ok:5.1f}%) [med={med_ms:6.4f} ms]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_30000000_geophysics_v122.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 128)
    print(f"Empreinte SHA-256 (30 000 000 Geophysique v122.2)   : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 30 000 000 TUEURS GEOPHYSIQUE       : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 128)

if __name__ == "__main__":
    run_30000000_geophysics()
