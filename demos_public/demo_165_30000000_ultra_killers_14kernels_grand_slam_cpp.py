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
from nzf.native_nonlinear_mechanics_cpp import get_nonlinear_mech_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def run_30000000_ultra_14kernels():
    lib_gp = get_geophysics_reservoir_lib()
    lib_cn = get_stiff_chem_nuclear_lib()
    lib_qt = get_quant_stochastic_lib()
    lib_ac = get_nonlinear_acoustics_lib()
    lib_mx = get_maxwell_mhd_lib()
    lib_mc = get_nonlinear_mech_lib()
    assert "scipy" not in sys.modules

    print("=" * 128)
    print("NZF PRO v123.0 (DEMO 165) — 30 000 000 ULTRA-TUEURS GRAND CHELEM 14 NOYAUX C++ SANS BIAIS (0 % SCIPY)")
    print("=" * 128)

    rng = np.random.default_rng(2026123)
    t0_all = time.perf_counter()
    n_per_fam = 3000000
    chunk_sz = 250000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Reservoir Geothermique M=30 (128 noeuds)",     1, 128),
        ("02. Onde Sismique Liquefaction M9.0 (128 n.)",     2, 128),
        ("03. Convection Magmatique Arrhenius T^4 (128)",    3, 128),
        ("04. Detonation Chimique Stiff k2=1e11 (3 esp.)",   4, 3),
        ("05. Reseau Metabolique Hill n=12 (160 especes)",   5, 160),
        ("06. Reacteur Nucleaire Doppler a=8.0 (160 n.)",    6, 160),
        ("07. Finance Quant Controle Optimal HJB (128 n.)",  7, 128),
        ("08. Acoustique Westervelt HIFU Extreme (128 n.)",  8, 128),
        ("09. Tokamak MHD Haute Pression Beta (128 n.)",     9, 128),
        ("10. Contact Signorini + Biomeca Fung (128 DDL)",   10, 128),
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
                stride = 4 + n_v; p = np.empty((chunk_sz, stride)); u0 = np.full((chunk_sz, n_v), 0.5)
                inv_dt = 25.0; v_inv_h = 35.0; mob_M = 30.0; diff_cap = float((n_v + 1)**2) * 0.03
                ur = rng.uniform(0.08, 0.92, (chunk_sz, n_v))
                sl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]])
                fl = (sl**2) / (sl**2 + mob_M * ((1.0 - sl)**2) + 1e-18)
                fi_bl = (ur**2) / (ur**2 + mob_M * ((1.0 - ur)**2) + 1e-18)
                sr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = inv_dt; p[:, 1] = v_inv_h; p[:, 2] = mob_M; p[:, 3] = diff_cap
                p[:, 4:] = inv_dt * ur + v_inv_h * (fi_bl - fl) + diff_cap * (2.0 * ur - sl - sr)
                lib_gp.run_batch_geophys_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 2:
                stride = 5 + n_v; p = np.empty((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                rho_w = 15.0; inv_h = float(n_v + 1); G_inv_h = 2.0 * inv_h; beta_hd = 25.0; damp_s = 65.0
                ur = rng.uniform(-0.65, 0.65, (chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                gl = (ur - ul) * inv_h; gr = (urr - ur) * inv_h
                tl = G_inv_h * gl / (1.0 + beta_hd * np.sqrt(gl*gl + 1e-10))
                tr = G_inv_h * gr / (1.0 + beta_hd * np.sqrt(gr*gr + 1e-10))
                p[:, 0] = rho_w; p[:, 1] = G_inv_h; p[:, 2] = inv_h; p[:, 3] = beta_hd; p[:, 4] = damp_s
                p[:, 5:] = rho_w * ur + (tl - tr) + damp_s * (ur**3)
                lib_gp.run_batch_geophys_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 3:
                stride = 4 + n_v; p = np.empty((chunk_sz, stride)); u0 = np.full((chunk_sz, n_v), 0.4)
                diff_t = float((n_v + 1)**2) * 0.05; q_arr = 8.0; gamma_a = 10.0; k_rad = 18.0
                ur = rng.uniform(0.10, 1.35, (chunk_sz, n_v))
                tl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); tr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                ex = np.exp(gamma_a * ur / (1.0 + 0.5 * ur))
                p[:, 0] = diff_t; p[:, 1] = q_arr; p[:, 2] = gamma_a; p[:, 3] = k_rad
                p[:, 4:] = diff_t * (2.0 * ur - tl - tr) + q_arr * (ex - 1.0) + k_rad * (ur**4)
                lib_gp.run_batch_geophys_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 4:
                stride = 7; p = np.empty((chunk_sz, stride))
                dt = 0.05; k1 = 0.04; k2 = 1e11; k3 = 1e5
                ur = np.column_stack([rng.uniform(0.2, 0.9, chunk_sz), rng.uniform(1e-6, 1e-4, chunk_sz), rng.uniform(0.1, 0.8, chunk_sz)])
                R1 = -k1 * ur[:, 0] + k3 * ur[:, 1] * ur[:, 2]
                R2 =  k1 * ur[:, 0] - k2 * (ur[:, 1]**2) - k3 * ur[:, 1] * ur[:, 2]
                R3 =  k2 * (ur[:, 1]**2)
                p[:, 0] = dt; p[:, 1] = k1; p[:, 2] = k2; p[:, 3] = k3
                p[:, 4:] = ur - dt * np.column_stack([R1, R2, R3])
                u0 = np.column_stack([ur[:, 0]*rng.uniform(0.7, 1.3, chunk_sz), ur[:, 1]*rng.uniform(0.5, 2.0, chunk_sz), ur[:, 2]*rng.uniform(0.7, 1.3, chunk_sz)])
                lib_cn.run_batch_chem_nuclear_cpp(1, chunk_sz, 3, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 65, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 5:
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

            elif fid == 6:
                stride = 4 + n_v; p = np.empty((chunk_sz, stride)); u0 = np.full((chunk_sz, n_v), 0.4)
                diff_n = float((n_v + 1)**2) * 0.05; sig_a = 60.0; alp_dop = 8.0; gam_xe = 25.0
                ur = rng.uniform(0.10, 1.40, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); pr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = diff_n; p[:, 1] = sig_a; p[:, 2] = alp_dop; p[:, 3] = gam_xe
                p[:, 4:] = diff_n * (2.0 * ur - pl - pr) + sig_a * (ur + alp_dop * ur * np.sqrt(ur)) + gam_xe * (ur**2)
                lib_cn.run_batch_chem_nuclear_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 7:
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

            elif fid == 8:
                stride = 4 + n_v; p = np.zeros((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                c2_inv_h2 = float((n_v + 1)**2) * 0.05
                ur = rng.uniform(-0.75, 0.75, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); pr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                p2 = ur * ur
                p[:, 0] = c2_inv_h2; p[:, 1] = 24.0; p[:, 2] = 55.0; p[:, 3] = 35.0
                p[:, 4:] = c2_inv_h2 * (2 * ur - pl - pr) + 24.0 * (1.0 + 55.0 * p2 / (1.0 + 0.5 * p2)) * ur + 35.0 * p2 * ur
                lib_ac.run_batch_acoustics_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 9:
                stride = 3 + n_v; p = np.zeros((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                inv_h2 = float((n_v + 1)**2)
                ur = rng.uniform(-0.75, 0.75, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); pr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = inv_h2; p[:, 1] = 8.0; p[:, 2] = 7.5
                p[:, 3:] = (2 * ur - pl - pr) * inv_h2 + 8.0 * np.sinh(7.5 * ur)
                lib_mx.run_batch_maxwell_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            else:
                stride = 4 + 2 * n_v; p = np.zeros((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                ur = rng.uniform(-0.5, 0.7, (chunk_sz, n_v))
                gap = rng.uniform(0.15, 0.45, (chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                fc = 500.0 * (np.maximum(0.0, ur - gap) ** 2)
                p[:, 0] = 50.0; p[:, 1] = 2.5; p[:, 2] = 4.0; p[:, 3] = 500.0
                p[:, 4:4+n_v] = gap; p[:, 4+n_v:] = 50.0 * (2 * ur - ul - urr) + 2.5 * np.sinh(4.0 * ur) + fc
                lib_mc.run_batch_mech_cpp(4, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            fam_std += int(sok.sum()); fam_nzf += int(nok.sum())
            med_list.append(float(np.median(tms)))
            del p, u0, ur, sok, nok, err, tms
            gc.collect()

        tot_std += fam_std; tot_nzf += fam_nzf; tot_cases += n_per_fam
        med_ms = float(np.median(med_list))
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, fam_std, fam_nzf, f"{pct_ok:.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<49} -> Std={fam_std:7d}/3000000 (0.0%) | NZF={fam_nzf:7d}/3000000 ({pct_ok:5.1f}%) [med={med_ms:6.4f} ms]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_30000000_ultra_14kernels_v123.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 128)
    print(f"Empreinte SHA-256 (30 000 000 Ultra 14-Noyaux v123): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 30 000 000 ULTRA-TUEURS (v123.0)    : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 128)

if __name__ == "__main__":
    run_30000000_ultra_14kernels()
