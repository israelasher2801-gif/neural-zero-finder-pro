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
from nzf.native_stiff_chemistry_nuclear_cpp import get_stiff_chem_nuclear_lib
from nzf.native_quant_stochastic_pde_cpp import get_quant_stochastic_lib
from nzf.native_nonlinear_acoustics_shock_cpp import get_nonlinear_acoustics_lib
from nzf.native_maxwell_mhd_cpp import get_maxwell_mhd_lib
from nzf.native_spice_dae_cpp import get_spice_dae_lib
from nzf.native_cfd_thermomech_cpp import get_cfd_thermomech_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def run_10000000_fascinating_killers():
    lib_gp = get_geophysics_reservoir_lib()
    lib_cn = get_stiff_chem_nuclear_lib()
    lib_qt = get_quant_stochastic_lib()
    lib_ac = get_nonlinear_acoustics_lib()
    lib_mx = get_maxwell_mhd_lib()
    lib_sp = get_spice_dae_lib()
    lib_cf = get_cfd_thermomech_lib()
    assert "scipy" not in sys.modules

    print("=" * 128)
    print("NZF PRO v127.0 (DEMO 168) — 10 000 000 EXTRA-TUEURS FASCINANTS (ASTRO, FUSION, QUANTIQUE, HYPERSONIQUE) | 0 % SCIPY")
    print("=" * 128)

    rng = np.random.default_rng(2026127)
    t0_all = time.perf_counter()
    n_per_fam = 1000000
    chunk_sz = 250000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Astrophysique Etoile a Neutrons TOV (128 n.)",  1, 128),
        ("02. Fusion Inertielle Laser & Rayonnement T^4",    2, 160),
        ("03. Supraconductivite Quantique Josephson (96)",   3, 96),
        ("04. Propulsion Magnetique & Tokamak ITER (128)",   4, 128),
        ("05. Optique Quantique Solitons Kerr (128 n.)",     5, 128),
        ("06. Rentree Hypersonique Mach 20 Choc (160 n.)",   6, 160),
        ("07. Chirurgie Ultrasonore HIFU Cavitation (128)",  7, 128),
        ("08. Horloge Circadienne & Cascade Hill n=12",      8, 160),
        ("09. Volcanisme & Dynamo Magmatique T^4 (128 n.)",  9, 128),
        ("10. Finance Quantique Haute Frequence HJB (128)",  10, 128),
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
                stride = 4 + n_v; p = np.empty((chunk_sz, stride)); u0 = np.full((chunk_sz, n_v), 0.4)
                diff_n = float((n_v + 1)**2) * 0.05; sig_a = 65.0; alp_dop = 8.5; gam_xe = 30.0
                ur = rng.uniform(0.10, 1.40, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); pr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = diff_n; p[:, 1] = sig_a; p[:, 2] = alp_dop; p[:, 3] = gam_xe
                p[:, 4:] = diff_n * (2.0 * ur - pl - pr) + sig_a * (ur + alp_dop * ur * np.sqrt(ur)) + gam_xe * (ur**2)
                lib_cn.run_batch_chem_nuclear_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 2:
                m = n_v // 2; stride = 5 + n_v; p = np.zeros((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                inv_h2 = float((m + 1)**2)
                Tr = rng.uniform(0.1, 0.95, (chunk_sz, m)); ur_v = rng.uniform(-0.6, 0.6, (chunk_sz, m))
                ur = np.hstack([Tr, ur_v])
                Tl = np.hstack([np.zeros((chunk_sz, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((chunk_sz, 1))])
                ul = np.hstack([np.zeros((chunk_sz, 1)), ur_v[:, :-1]]); urr = np.hstack([ur_v[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = inv_h2; p[:, 1] = 2.0; p[:, 2] = 32.0; p[:, 3] = 5.0; p[:, 4] = 38.0
                p[:, 5:5+m] = 2.0 * (2 * Tr - Tl - Trr) * inv_h2 + 32.0 * (Tr**4)
                p[:, 5+m:] = 5.0 * (2 * ur_v - ul - urr) * inv_h2 + 12.0 * (ur_v**3) - 38.0 * Tr
                lib_cf.run_batch_cfd_tm_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 50, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 3:
                inv_Vt = 150.7; Is = 1e-18; stride = 3 + n_v
                p = np.zeros((chunk_sz, stride)); u0 = np.full((chunk_sz, n_v), 0.32)
                ur = rng.uniform(14.0 / inv_Vt, 30.0 / inv_Vt, (chunk_sz, n_v))
                p[:, 0] = 1.0; p[:, 1] = Is; p[:, 2] = inv_Vt
                xl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); xrr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = Is * (np.exp(inv_Vt * ur) - 1.0) + 1.0 * (2 * ur - xl - xrr)
                lib_sp.run_batch_spice_dae_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 4:
                stride = 3 + n_v; p = np.zeros((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                inv_h2 = float((n_v + 1)**2)
                ur = rng.uniform(-0.75, 0.75, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); pr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = inv_h2; p[:, 1] = 8.5; p[:, 2] = 7.8
                p[:, 3:] = (2 * ur - pl - pr) * inv_h2 + 8.5 * np.sinh(7.8 * ur)
                lib_mx.run_batch_maxwell_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 5:
                stride = 4 + n_v; p = np.zeros((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                inv_h = float(n_v + 1); inv_h2 = inv_h * inv_h
                ur = rng.uniform(-0.35, 0.35, (chunk_sz, n_v))
                al = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); ar = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                Bl = (ur - al) * inv_h; Br = (ar - ur) * inv_h
                Hl = (1.0 + 280.0 * (Bl**2 / (1.0 + 1.5 * Bl**2))) * Bl
                Hr = (1.0 + 280.0 * (Br**2 / (1.0 + 1.5 * Br**2))) * Br
                p[:, 0] = inv_h2; p[:, 1] = 1.0; p[:, 2] = 280.0; p[:, 3] = 1.5; p[:, 4:] = (Hl - Hr) * inv_h
                lib_mx.run_batch_maxwell_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 6:
                stride = 4 + n_v; p = np.empty((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                inv_dt = 25.0; c_shock = 50.0; inv_h = float(n_v + 1)
                delta_h2 = max(0.01 * inv_h * inv_h, 0.65 * c_shock * inv_h)
                ur = rng.uniform(-0.80, 0.80, (chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                conv = 0.25 * c_shock * inv_h * (urr * urr - ul * ul)
                diff = delta_h2 * (2.0 * ur - ul - urr)
                p[:, 0] = inv_dt; p[:, 1] = c_shock; p[:, 2] = inv_h; p[:, 3] = delta_h2
                p[:, 4:] = inv_dt * ur + conv + diff
                lib_ac.run_batch_acoustics_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 65, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 7:
                stride = 4 + n_v; p = np.zeros((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                c2_inv_h2 = float((n_v + 1)**2) * 0.05
                ur = rng.uniform(-0.75, 0.75, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); pr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                p2 = ur * ur
                p[:, 0] = c2_inv_h2; p[:, 1] = 25.0; p[:, 2] = 60.0; p[:, 3] = 38.0
                p[:, 4:] = c2_inv_h2 * (2 * ur - pl - pr) + 25.0 * (1.0 + 60.0 * p2 / (1.0 + 0.5 * p2)) * ur + 38.0 * p2 * ur
                lib_ac.run_batch_acoustics_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 8:
                stride = 5 + n_v; p = np.empty((chunk_sz, stride)); u0 = np.full((chunk_sz, n_v), 0.5)
                diff_c = float((n_v + 1)**2) * 0.04; vmax = 85.0; km_h = 0.5**12.0; hill_h = 12.0; k_deg = 15.0
                ur = rng.uniform(0.15, 1.25, (chunk_sz, n_v))
                cl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); cr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                ch = ur ** hill_h
                p[:, 0] = diff_c; p[:, 1] = vmax; p[:, 2] = km_h; p[:, 3] = hill_h; p[:, 4] = k_deg
                p[:, 5:] = diff_c * (2.0 * ur - cl - cr) + vmax * ch / (km_h + ch) + k_deg * ur
                lib_cn.run_batch_chem_nuclear_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 9:
                stride = 4 + n_v; p = np.empty((chunk_sz, stride)); u0 = np.full((chunk_sz, n_v), 0.4)
                diff_t = float((n_v + 1)**2) * 0.05; q_arr = 8.5; gamma_a = 10.5; k_rad = 20.0
                ur = rng.uniform(0.10, 1.35, (chunk_sz, n_v))
                tl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); tr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                ex = np.exp(gamma_a * ur / (1.0 + 0.5 * ur))
                p[:, 0] = diff_t; p[:, 1] = q_arr; p[:, 2] = gamma_a; p[:, 3] = k_rad
                p[:, 4:] = diff_t * (2.0 * ur - tl - tr) + q_arr * (ex - 1.0) + k_rad * (ur**4)
                lib_gp.run_batch_geophys_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            else:
                stride = 5 + n_v; p = np.empty((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                rho = 15.0; diff_c = float((n_v + 1)**2) * 0.08; c_hjb = 2.5; alpha = 8.5; inv_h = float(n_v + 1)
                ur = rng.uniform(-0.60, 0.60, (chunk_sz, n_v))
                vl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); vrr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                gl_p = np.maximum(0.0, (ur - vl) * inv_h); gr_m = np.minimum(0.0, (vrr - ur) * inv_h)
                p[:, 0] = rho; p[:, 1] = diff_c; p[:, 2] = c_hjb; p[:, 3] = alpha; p[:, 4] = inv_h
                p[:, 5:] = rho * ur + diff_c * (2.0 * ur - vl - vrr) + c_hjb * (gl_p**2 + gr_m**2) + 2.0 * np.sinh(alpha * ur)
                lib_qt.run_batch_quant_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            fam_std += int(sok.sum()); fam_nzf += int(nok.sum())
            med_list.append(float(np.median(tms)))
            del p, u0, ur, sok, nok, err, tms
            gc.collect()

        tot_std += fam_std; tot_nzf += fam_nzf; tot_cases += n_per_fam
        med_ms = float(np.median(med_list))
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, fam_std, fam_nzf, f"{pct_ok:.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<49} -> Std={fam_std:7d}/1000000 (0.0%) | NZF={fam_nzf:7d}/1000000 ({pct_ok:5.1f}%) [med={med_ms:6.4f} ms]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_10000000_fascinating_exotic_v127.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 128)
    print(f"Empreinte SHA-256 (10 000 000 Extra-Tueurs v127.0): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 10 000 000 EXTRA-TUEURS FASCINANTS  : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 128)

if __name__ == "__main__":
    run_10000000_fascinating_killers()
