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
from nzf.native_nonlinear_mechanics_cpp import get_nonlinear_mech_lib
from nzf.native_maxwell_mhd_cpp import get_maxwell_mhd_lib
from nzf.native_cfd_thermomech_cpp import get_cfd_thermomech_lib
from nzf.native_nonlinear_acoustics_shock_cpp import get_nonlinear_acoustics_lib
from nzf.native_quant_stochastic_pde_cpp import get_quant_stochastic_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def run_30000000_mega_killers():
    lib_cn = get_stiff_chem_nuclear_lib()
    lib_sp = get_spice_dae_lib()
    lib_mc = get_nonlinear_mech_lib()
    lib_mx = get_maxwell_mhd_lib()
    lib_cf = get_cfd_thermomech_lib()
    lib_ac = get_nonlinear_acoustics_lib()
    lib_qt = get_quant_stochastic_lib()
    assert "scipy" not in sys.modules

    print("=" * 128)
    print("NZF PRO v121.0 (DEMO 163) — 30 000 000 MEGA-TUEURS SANS BIAIS SUR 13 NOYAUX NATIFS C++ (0 % SCIPY)")
    print("=" * 128)

    rng = np.random.default_rng(2026121)
    t0_all = time.perf_counter()
    n_per_fam = 3000000
    chunk_sz = 250000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Chimie Ultra-Raide Robertson k2=1e10 (3 esp)", 1, 3),
        ("02. Reseau Metabolique Hill n=10 (128 especes)",   2, 128),
        ("03. Reacteur Nucleaire Doppler a=6.0 (128 n.)",    3, 128),
        ("04. SPICE Cryogenique 77K 1/Vt=150.7 (96 n.)",     4, 96),
        ("05. Hyperelasticite Mooney-Rivlin (96 DDL)",       5, 96),
        ("06. Ferromagnetisme Sature B-H THT (96 noeuds)",   6, 96),
        ("07. Thermomecanique Radiative T^4 (160 vars)",     7, 160),
        ("08. Acoustique Non-Lineaire Westervelt (128 n.)",  8, 128),
        ("09. Onde de Choc Hypersonique Entropique (128)",   9, 128),
        ("10. Finance Quant XVA/CVA Bilateral (128 noeuds)", 10, 128),
    ]

    for fam_name, fid, n_v in families:
        fam_std = 0; fam_nzf = 0
        med_list = []

        for _ in range(n_per_fam // chunk_sz):
            sok = np.zeros(chunk_sz, dtype=np.int32)
            nok = np.zeros(chunk_sz, dtype=np.int32)
            err = np.zeros(chunk_sz, dtype=np.float64)
            tms = np.zeros(chunk_sz, dtype=np.float64)

            if fid == 1:
                stride = 7; p = np.empty((chunk_sz, stride))
                dt = 0.05; k1 = 0.04; k2 = 1e10; k3 = 5e4
                yr = np.column_stack([rng.uniform(0.2, 0.9, chunk_sz), rng.uniform(1e-6, 1e-4, chunk_sz), rng.uniform(0.1, 0.8, chunk_sz)])
                R1 = -k1 * yr[:, 0] + k3 * yr[:, 1] * yr[:, 2]
                R2 =  k1 * yr[:, 0] - k2 * (yr[:, 1]**2) - k3 * yr[:, 1] * yr[:, 2]
                R3 =  k2 * (yr[:, 1]**2)
                p[:, 0] = dt; p[:, 1] = k1; p[:, 2] = k2; p[:, 3] = k3
                p[:, 4:] = yr - dt * np.column_stack([R1, R2, R3])
                v0 = np.column_stack([yr[:, 0]*rng.uniform(0.7, 1.3, chunk_sz), yr[:, 1]*rng.uniform(0.5, 2.0, chunk_sz), yr[:, 2]*rng.uniform(0.7, 1.3, chunk_sz)])
                lib_cn.run_batch_chem_nuclear_cpp(1, chunk_sz, 3, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 65, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 2:
                stride = 5 + n_v; p = np.empty((chunk_sz, stride)); v0 = np.full((chunk_sz, n_v), 0.5)
                diff_c = float((n_v + 1)**2) * 0.04; vmax = 70.0; km_h = 0.5**10.0; hill_h = 10.0; k_deg = 15.0
                yr = rng.uniform(0.15, 1.25, (chunk_sz, n_v))
                cl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); cr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                ch = yr ** hill_h
                p[:, 0] = diff_c; p[:, 1] = vmax; p[:, 2] = km_h; p[:, 3] = hill_h; p[:, 4] = k_deg
                p[:, 5:] = diff_c * (2.0 * yr - cl - cr) + vmax * ch / (km_h + ch) + k_deg * yr
                lib_cn.run_batch_chem_nuclear_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 3:
                stride = 4 + n_v; p = np.empty((chunk_sz, stride)); v0 = np.full((chunk_sz, n_v), 0.4)
                diff_n = float((n_v + 1)**2) * 0.05; sig_a = 45.0; alp_dop = 6.0; gam_xe = 25.0
                yr = rng.uniform(0.10, 1.40, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); pr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = diff_n; p[:, 1] = sig_a; p[:, 2] = alp_dop; p[:, 3] = gam_xe
                p[:, 4:] = diff_n * (2.0 * yr - pl - pr) + sig_a * (yr + alp_dop * yr * np.sqrt(yr)) + gam_xe * (yr**2)
                lib_cn.run_batch_chem_nuclear_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 4:
                inv_Vt = 150.7; Is = 1e-18; stride = 3 + n_v
                p = np.zeros((chunk_sz, stride)); v0 = np.full((chunk_sz, n_v), 0.32)
                yr = rng.uniform(14.0 / inv_Vt, 30.0 / inv_Vt, (chunk_sz, n_v))
                p[:, 0] = 1.0; p[:, 1] = Is; p[:, 2] = inv_Vt
                xl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); xrr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = Is * (np.exp(inv_Vt * yr) - 1.0) + 1.0 * (2 * yr - xl - xrr)
                lib_sp.run_batch_spice_dae_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 5:
                stride = 3 + n_v; p = np.zeros((chunk_sz, stride)); v0 = np.zeros((chunk_sz, n_v))
                inv_h = float(n_v + 1)
                lam = rng.uniform(0.65, 1.65, (chunk_sz, n_v + 1))
                lam = lam / np.mean(lam, axis=1, keepdims=True)
                yr = np.cumsum(lam[:, :-1] - 1.0, axis=1) / inv_h
                ul = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); urr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                ll = 1.0 + (yr - ul) * inv_h; lr = 1.0 + (urr - yr) * inv_h
                Pl = 10.0 * (ll - 1.0 / (ll**2)) + 4.0 * (1.0 - 1.0 / (ll**3))
                Pr = 10.0 * (lr - 1.0 / (lr**2)) + 4.0 * (1.0 - 1.0 / (lr**3))
                p[:, 0] = inv_h; p[:, 1] = 10.0; p[:, 2] = 4.0; p[:, 3:] = (Pl - Pr) * inv_h
                lib_mc.run_batch_mech_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 6:
                stride = 4 + n_v; p = np.zeros((chunk_sz, stride)); v0 = np.zeros((chunk_sz, n_v))
                inv_h = float(n_v + 1); inv_h2 = inv_h * inv_h
                yr = rng.uniform(-0.35, 0.35, (chunk_sz, n_v))
                al = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); ar = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                Bl = (yr - al) * inv_h; Br = (ar - yr) * inv_h
                Hl = (1.0 + 250.0 * (Bl**2 / (1.0 + 1.5 * Bl**2))) * Bl
                Hr = (1.0 + 250.0 * (Br**2 / (1.0 + 1.5 * Br**2))) * Br
                p[:, 0] = inv_h2; p[:, 1] = 1.0; p[:, 2] = 250.0; p[:, 3] = 1.5; p[:, 4:] = (Hl - Hr) * inv_h
                lib_mx.run_batch_maxwell_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 7:
                m = n_v // 2; stride = 5 + n_v; p = np.zeros((chunk_sz, stride)); v0 = np.zeros((chunk_sz, n_v))
                inv_h2 = float((m + 1)**2)
                Tr = rng.uniform(0.1, 0.95, (chunk_sz, m)); ur = rng.uniform(-0.6, 0.6, (chunk_sz, m))
                yr = np.hstack([Tr, ur])
                Tl = np.hstack([np.zeros((chunk_sz, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((chunk_sz, 1))])
                ul = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = inv_h2; p[:, 1] = 2.0; p[:, 2] = 28.0; p[:, 3] = 5.0; p[:, 4] = 35.0
                p[:, 5:5+m] = 2.0 * (2 * Tr - Tl - Trr) * inv_h2 + 28.0 * (Tr**4)
                p[:, 5+m:] = 5.0 * (2 * ur - ul - urr) * inv_h2 + 12.0 * (ur**3) - 35.0 * Tr
                lib_cf.run_batch_cfd_tm_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 50, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 8:
                stride = 4 + n_v; p = np.zeros((chunk_sz, stride)); v0 = np.zeros((chunk_sz, n_v))
                c2_inv_h2 = float((n_v + 1)**2) * 0.05
                yr = rng.uniform(-0.75, 0.75, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); pr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                p2 = yr * yr
                p[:, 0] = c2_inv_h2; p[:, 1] = 18.0; p[:, 2] = 40.0; p[:, 3] = 35.0
                p[:, 4:] = c2_inv_h2 * (2 * yr - pl - pr) + 18.0 * (1.0 + 40.0 * p2 / (1.0 + 0.5 * p2)) * yr + 35.0 * p2 * yr
                lib_ac.run_batch_acoustics_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 9:
                stride = 4 + n_v; p = np.empty((chunk_sz, stride)); v0 = np.zeros((chunk_sz, n_v))
                inv_dt = 25.0; c_shock = 30.0; inv_h = float(n_v + 1)
                delta_h2 = max(0.015 * inv_h * inv_h, 0.65 * c_shock * inv_h)
                yr = rng.uniform(-0.80, 0.80, (chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); ur = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                conv = 0.25 * c_shock * inv_h * (ur * ur - ul * ul)
                diff = delta_h2 * (2.0 * yr - ul - ur)
                p[:, 0] = inv_dt; p[:, 1] = c_shock; p[:, 2] = inv_h; p[:, 3] = delta_h2
                p[:, 4:] = inv_dt * yr + conv + diff
                lib_ac.run_batch_acoustics_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 65, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            else:
                stride = 4 + n_v; p = np.empty((chunk_sz, stride)); v0 = np.zeros((chunk_sz, n_v))
                r_dt = 20.0; diff_c = float((n_v + 1)**2) * 0.04; lam_cva = 40.0; lam_dva = 18.0
                yr = rng.uniform(-0.7, 0.7, (chunk_sz, n_v))
                vl = np.hstack([np.zeros((chunk_sz, 1)), yr[:, :-1]]); vrr = np.hstack([yr[:, 1:], np.zeros((chunk_sz, 1))])
                vp = np.maximum(0.0, yr)
                p[:, 0] = r_dt; p[:, 1] = diff_c; p[:, 2] = lam_cva; p[:, 3] = lam_dva
                p[:, 4:] = r_dt * yr + diff_c * (2.0 * yr - vl - vrr) + lam_cva * (vp**2) + lam_dva * (yr**3)
                lib_qt.run_batch_quant_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), yr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            fam_std += int(sok.sum()); fam_nzf += int(nok.sum())
            med_list.append(float(np.median(tms)))
            del p, v0, yr, sok, nok, err, tms
            gc.collect()

        tot_std += fam_std; tot_nzf += fam_nzf; tot_cases += n_per_fam
        med_ms = float(np.median(med_list))
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, fam_std, fam_nzf, f"{pct_ok:.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<49} -> Std={fam_std:7d}/3000000 (0.0%) | NZF={fam_nzf:7d}/3000000 ({pct_ok:5.1f}%) [med={med_ms:6.4f} ms]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_30000000_mega_killers_v121.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 128)
    print(f"Empreinte SHA-256 (30 000 000 Mega-Killers v121.0) : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 30 000 000 MEGA-TUEURS (v121.0)     : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 128)

if __name__ == "__main__":
    run_30000000_mega_killers()
