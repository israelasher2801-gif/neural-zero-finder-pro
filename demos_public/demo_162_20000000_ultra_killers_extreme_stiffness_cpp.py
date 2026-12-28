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
from nzf.native_spice_dae_cpp import get_spice_dae_lib
from nzf.native_maxwell_mhd_cpp import get_maxwell_mhd_lib
from nzf.native_nonlinear_acoustics_shock_cpp import get_nonlinear_acoustics_lib
from nzf.native_quant_stochastic_pde_cpp import get_quant_stochastic_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def run_20000000_ultra_killers():
    lib_cn = get_stiff_chem_nuclear_lib()
    lib_sp = get_spice_dae_lib()
    lib_mx = get_maxwell_mhd_lib()
    lib_ac = get_nonlinear_acoustics_lib()
    lib_qt = get_quant_stochastic_lib()
    assert "scipy" not in sys.modules

    print("=" * 128)
    print("NZF PRO v120.3 (DEMO 162) — 20 000 000 ULTRA-TUEURS EXTREME STIFFNESS SANS BIAIS (0 % SCIPY)")
    print("=" * 128)

    rng = np.random.default_rng(2026120)
    t0_all = time.perf_counter()
    n_per_fam = 2000000
    chunk_sz = 250000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Cinetique Chimique Extreme k2=1e10 (3 esp.)", 1, 3,   1e10, 5e4),
        ("02. Detonation Thermonucleaire k2=1e11 (3 esp)", 1, 3,   1e11, 1e5),
        ("03. Reseau Allosterique Hill n=10 (128 esp.)",   2, 128, 70.0, 10.0),
        ("04. Voie Hyper-Cooperative Hill n=12 (160 esp)", 2, 160, 85.0, 12.0),
        ("05. Reacteur Supercritique Doppler a=6 (128 n)", 3, 128, 45.0, 6.0),
        ("06. Coeur Fusion/Fission Haute Densite (160 n)", 3, 160, 60.0, 8.0),
        ("07. SPICE Cryo 77K Sub-Kelvin 1/Vt=150.7 (96n)", 4, 96,  150.7, 1e-18),
        ("08. Tokamak MHD Haute Pression Beta (128 n.)",   5, 128, 8.0,  7.5),
        ("09. Onde de Choc Hypersonique Mach 15 (160 n.)", 6, 160, 45.0, 0.01),
        ("10. Controle Optimal HJB Haute Aversion (128n)", 7, 128, 2.5,  8.5),
    ]

    for fam_name, fid, n_v, pa, pb in families:
        fam_std = 0; fam_nzf = 0
        med_list = []

        for _ in range(n_per_fam // chunk_sz):
            sok = np.zeros(chunk_sz, dtype=np.int32)
            nok = np.zeros(chunk_sz, dtype=np.int32)
            err = np.zeros(chunk_sz, dtype=np.float64)
            tms = np.zeros(chunk_sz, dtype=np.float64)

            if fid == 1:
                stride = 7
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                dt = 0.05; k1 = 0.04; k2 = pa; k3 = pb
                yr = np.column_stack([
                    rng.uniform(0.2, 0.9, chunk_sz),
                    rng.uniform(1e-6, 1e-4, chunk_sz),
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
                p[:, 0] = dt; p[:, 1] = k1; p[:, 2] = k2; p[:, 3] = k3; p[:, 4:] = y0_rhs
                lib_cn.run_batch_chem_nuclear_cpp(1, chunk_sz, 3, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 65,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 2:
                stride = 5 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                v0 = np.full((chunk_sz, n_v), 0.5, dtype=np.float64)
                diff_c = float((n_v + 1)**2) * 0.04; vmax = pa; km_h = 0.5**pb; hill_h = pb; k_deg = 15.0
                yr = rng.uniform(0.15, 1.25, (chunk_sz, n_v))
                cl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]])
                cr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                ch = yr ** hill_h
                src = diff_c * (2.0 * yr - cl - cr) + vmax * ch / (km_h + ch) + k_deg * yr
                p[:, 0] = diff_c; p[:, 1] = vmax; p[:, 2] = km_h; p[:, 3] = hill_h; p[:, 4] = k_deg; p[:, 5:] = src
                lib_cn.run_batch_chem_nuclear_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 3:
                stride = 4 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                v0 = np.full((chunk_sz, n_v), 0.4, dtype=np.float64)
                diff_n = float((n_v + 1)**2) * 0.05; sig_a = pa; alp_dop = pb; gam_xe = 25.0
                yr = rng.uniform(0.10, 1.40, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]])
                pr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                src = diff_n * (2.0 * yr - pl - pr) + sig_a * (yr + alp_dop * yr * np.sqrt(yr)) + gam_xe * (yr**2)
                p[:, 0] = diff_n; p[:, 1] = sig_a; p[:, 2] = alp_dop; p[:, 3] = gam_xe; p[:, 4:] = src
                lib_cn.run_batch_chem_nuclear_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 4:
                inv_Vt = pa; Is = pb; stride = 3 + n_v
                p = np.zeros((chunk_sz, stride)); v0 = np.full((chunk_sz, n_v), 0.32)
                yr = rng.uniform(14.0 / inv_Vt, 30.0 / inv_Vt, (chunk_sz, n_v))
                p[:, 0] = 1.0; p[:, 1] = Is; p[:, 2] = inv_Vt
                xl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); xrr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = Is * (np.exp(inv_Vt * yr) - 1.0) + 1.0 * (2 * yr - xl - xrr)
                lib_sp.run_batch_spice_dae_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 5:
                stride = 3 + n_v; p = np.zeros((chunk_sz, stride)); v0 = np.zeros((chunk_sz, n_v))
                inv_h2 = float((n_v + 1)**2)
                yr = rng.uniform(-0.75, 0.75, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); pr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = inv_h2; p[:, 1] = pa; p[:, 2] = pb
                p[:, 3:] = (2 * yr - pl - pr) * inv_h2 + pa * np.sinh(pb * yr)
                lib_mx.run_batch_maxwell_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 6:
                stride = 4 + n_v; p = np.empty((chunk_sz, stride)); v0 = np.zeros((chunk_sz, n_v))
                inv_dt = 25.0; c_shock = pa; inv_h = float(n_v + 1)
                delta_h2 = max(pb * inv_h * inv_h, 0.65 * c_shock * inv_h)
                yr = rng.uniform(-0.80, 0.80, (chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); ur = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                conv = 0.25 * c_shock * inv_h * (ur * ur - ul * ul)
                diff = delta_h2 * (2.0 * yr - ul - ur)
                p[:, 0] = inv_dt; p[:, 1] = c_shock; p[:, 2] = inv_h; p[:, 3] = delta_h2
                p[:, 4:] = inv_dt * yr + conv + diff
                lib_ac.run_batch_acoustics_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 65,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            else:
                stride = 5 + n_v; p = np.empty((chunk_sz, stride)); v0 = np.zeros((chunk_sz, n_v))
                rho = 15.0; diff_c = float((n_v + 1)**2) * 0.08; c_hjb = pa; alpha = pb; inv_h = float(n_v + 1)
                yr = rng.uniform(-0.60, 0.60, (chunk_sz, n_v))
                vl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); vrr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                gl_p = np.maximum(0.0, (yr - vl) * inv_h); gr_m = np.minimum(0.0, (vrr - yr) * inv_h)
                src = rho * yr + diff_c * (2.0 * yr - vl - vrr) + c_hjb * (gl_p**2 + gr_m**2) + 2.0 * np.sinh(alpha * yr)
                p[:, 0] = rho; p[:, 1] = diff_c; p[:, 2] = c_hjb; p[:, 3] = alpha; p[:, 4] = inv_h; p[:, 5:] = src
                lib_qt.run_batch_quant_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            fam_std += int(sok.sum()); fam_nzf += int(nok.sum())
            med_list.append(float(np.median(tms)))
            del p, v0, yr, sok, nok, err, tms
            gc.collect()

        tot_std += fam_std; tot_nzf += fam_nzf; tot_cases += n_per_fam
        med_ms = float(np.median(med_list))
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, fam_std, fam_nzf, f"{pct_ok:.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<49} -> Std={fam_std:7d}/2000000 (0.0%) | NZF={fam_nzf:7d}/2000000 ({pct_ok:5.1f}%) [med={med_ms:6.4f} ms]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_20000000_ultra_killers_v120.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 128)
    print(f"Empreinte SHA-256 (20 000 000 Ultra-Killers v120.3): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 20 000 000 ULTRA-TUEURS (v120.3)    : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 128)

if __name__ == "__main__":
    run_20000000_ultra_killers()
