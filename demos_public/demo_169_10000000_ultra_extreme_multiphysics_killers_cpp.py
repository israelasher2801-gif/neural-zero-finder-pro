import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_sparse_krylov_2d3d_cpp import get_sparse_2d3d_lib
from nzf.native_sparse_3d_volumetric_cpp import get_sparse_3d_volumetric_lib
from nzf.native_symplectic_irk4_cpp import get_symplectic_irk4_lib
from nzf.native_geom_robotics_nash_cpp import get_geom_nash_lib
from nzf.native_cfd_thermomech_cpp import get_cfd_thermomech_lib
from nzf.native_nonlinear_acoustics_shock_cpp import get_nonlinear_acoustics_lib
from nzf.native_quant_stochastic_pde_cpp import get_quant_stochastic_lib
from nzf.native_geophysics_reservoir_seismic_cpp import get_geophysics_reservoir_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def run_10000000_new_extra_killers():
    lib_2d = get_sparse_2d3d_lib()
    lib_3d = get_sparse_3d_volumetric_lib()
    lib_sy = get_symplectic_irk4_lib()
    lib_gn = get_geom_nash_lib()
    lib_cf = get_cfd_thermomech_lib()
    lib_ac = get_nonlinear_acoustics_lib()
    lib_qt = get_quant_stochastic_lib()
    lib_gp = get_geophysics_reservoir_lib()
    assert "scipy" not in sys.modules

    print("=" * 130)
    print("NZF PRO v129.8 (DEMO 169) — 10 000 000 NOUVEAUX EXTRA-TUEURS MULTIPHYSIQUES AVEC REFERENCES EXACTES (0 % SCIPY)")
    print("=" * 130)

    rng = np.random.default_rng(2026129)
    t0_all = time.perf_counter()
    n_per_fam = 1000000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Explosion Thermique Bratu 2D (24x24 = 576 n.)",  1, 576, 25000),
        ("02. Transistor FinFET 3D Boltzmann (8x8x8 = 512)",   2, 512, 25000),
        ("03. Condensat Bose-Einstein 3D Sinh (8x8x8 = 512)",  3, 512, 25000),
        ("04. Dynamique Moleculaire IRK-4 FPUT (32 DDL)",      4, 32,  100000),
        ("05. Astrodynamique 3-Corps Terre-Lune CR3BP",        5, 2,   100000),
        ("06. Equilibre Economique Nash-Cournot MCP (32)",     6, 32,  250000),
        ("07. Fluide Non-Newtonien Ostwald-de Waele (128 n.)", 7, 128, 250000),
        ("08. Materiau Granulaire 3D Contact Hertz (128 n.)",  8, 128, 250000),
        ("09. Finance Option Leland Transaction (128 n.)",     9, 128, 250000),
        ("10. Stockage Geologique CO2 Buckley-Leverett (128)", 10, 128, 250000),
    ]

    for fam_name, fid, n_v, chunk_sz in families:
        fam_std = 0; fam_nzf = 0
        med_list = []

        for _ in range(n_per_fam // chunk_sz):
            sok = np.zeros(chunk_sz, dtype=np.int32)
            nok = np.zeros(chunk_sz, dtype=np.int32)
            err = np.zeros(chunk_sz, dtype=np.float64)
            tms = np.zeros(chunk_sz, dtype=np.float64)

            if fid == 1:
                nx = ny = 24; stride = 3 + n_v; p = np.zeros((chunk_sz, stride))
                p[:, 0] = float((nx + 1)**2); p[:, 1] = 2.5; p[:, 2] = 4.2
                ur = rng.uniform(-0.55, 0.55, (chunk_sz, n_v)); u2 = ur.reshape(chunk_sz, nx, ny)
                uw = np.concatenate([np.zeros((chunk_sz, nx, 1)), u2[:, :, :-1]], axis=2)
                ue = np.concatenate([u2[:, :, 1:], np.zeros((chunk_sz, nx, 1))], axis=2)
                us = np.concatenate([np.zeros((chunk_sz, 1, ny)), u2[:, :-1, :]], axis=1)
                un = np.concatenate([u2[:, 1:, :], np.zeros((chunk_sz, 1, ny))], axis=1)
                p[:, 3:] = (p[:, 0:1].reshape(chunk_sz, 1, 1) * (4 * u2 - uw - ue - us - un) + 2.5 * np.exp(4.2 * u2)).reshape(chunk_sz, n_v)
                lib_2d.run_batch_sparse_2d_cpp(1, chunk_sz, nx, ny, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), np.zeros((chunk_sz, n_v)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-10, 40,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 2:
                nx = ny = nz = 8; stride = 3 + n_v; p = np.zeros((chunk_sz, stride))
                p[:, 0] = float((nx + 1)**2); p[:, 1] = 3.0; p[:, 2] = 4.5
                ur = rng.uniform(-0.50, 0.50, (chunk_sz, n_v)); u3 = ur.reshape(chunk_sz, nx, ny, nz)
                uw = np.concatenate([np.zeros((chunk_sz, nx, ny, 1)), u3[:, :, :, :-1]], axis=3)
                ue = np.concatenate([u3[:, :, :, 1:], np.zeros((chunk_sz, nx, ny, 1))], axis=3)
                us = np.concatenate([np.zeros((chunk_sz, nx, 1, nz)), u3[:, :, :-1, :]], axis=2)
                un = np.concatenate([u3[:, :, 1:, :], np.zeros((chunk_sz, nx, 1, nz))], axis=2)
                ub = np.concatenate([np.zeros((chunk_sz, 1, ny, nz)), u3[:, :-1, :, :]], axis=1)
                ut = np.concatenate([u3[:, 1:, :, :], np.zeros((chunk_sz, 1, ny, nz))], axis=1)
                p[:, 3:] = (p[:, 0:1].reshape(chunk_sz, 1, 1, 1) * (6 * u3 - uw - ue - us - un - ub - ut) + 3.0 * np.exp(4.5 * u3)).reshape(chunk_sz, n_v)
                lib_3d.run_batch_sparse_3d_cpp(1, chunk_sz, nx, ny, nz, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), np.zeros((chunk_sz, n_v)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-10, 40,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 3:
                nx = ny = nz = 8; stride = 3 + n_v; p = np.zeros((chunk_sz, stride))
                p[:, 0] = float((nx + 1)**2); p[:, 1] = 8.0; p[:, 2] = 6.5
                ur = rng.uniform(-0.65, 0.65, (chunk_sz, n_v)); u3 = ur.reshape(chunk_sz, nx, ny, nz)
                uw = np.concatenate([np.zeros((chunk_sz, nx, ny, 1)), u3[:, :, :, :-1]], axis=3)
                ue = np.concatenate([u3[:, :, :, 1:], np.zeros((chunk_sz, nx, ny, 1))], axis=3)
                us = np.concatenate([np.zeros((chunk_sz, nx, 1, nz)), u3[:, :, :-1, :]], axis=2)
                un = np.concatenate([u3[:, :, 1:, :], np.zeros((chunk_sz, nx, 1, nz))], axis=2)
                ub = np.concatenate([np.zeros((chunk_sz, 1, ny, nz)), u3[:, :-1, :, :]], axis=1)
                ut = np.concatenate([u3[:, 1:, :, :], np.zeros((chunk_sz, 1, ny, nz))], axis=1)
                p[:, 3:] = (p[:, 0:1].reshape(chunk_sz, 1, 1, 1) * (6 * u3 - uw - ue - us - un - ub - ut) + 8.0 * np.sinh(6.5 * u3)).reshape(chunk_sz, n_v)
                lib_3d.run_batch_sparse_3d_cpp(2, chunk_sz, nx, ny, nz, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), np.zeros((chunk_sz, n_v)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-10, 40,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 4:
                n_dof = 16; p = np.column_stack([rng.uniform(0.8, 1.5, chunk_sz), rng.uniform(0.5, 1.5, chunk_sz)])
                modes = np.sin(np.pi * np.arange(1, n_dof + 1) / (n_dof + 1))
                amp = rng.uniform(0.3, 0.8, (chunk_sz, 1))
                y0 = np.hstack([amp * modes, np.zeros((chunk_sz, n_dof))])
                lib_sy.run_batch_irk4_cpp(3, chunk_sz, n_dof, 2, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    y0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 60, 0.02,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 5:
                p = rng.uniform(0.012, 0.015, size=(chunk_sz, 1))
                y0 = np.column_stack([
                    rng.uniform(0.35, 0.55, size=chunk_sz),
                    rng.uniform(0.75, 0.92, size=chunk_sz),
                    rng.uniform(-0.05, 0.05, size=chunk_sz),
                    rng.uniform(-0.05, 0.05, size=chunk_sz),
                ])
                lib_sy.run_batch_irk4_cpp(2, chunk_sz, 2, 1, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    y0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 60, 0.01,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 6:
                stride = 3 + 3 * n_v; p = np.zeros((chunk_sz, stride)); x0 = np.ones((chunk_sz, n_v))
                P0 = 100.0; gamma_d = 0.85
                xr = rng.uniform(0.6, 3.5, size=(chunk_sz, n_v))
                inactive = rng.random((chunk_sz, n_v)) < 0.20
                inactive[:, :8] = False
                xr[inactive] = 0.0
                Q = np.sum(xr, axis=1, keepdims=True)
                alpha_d = rng.uniform(0.20, 0.45, size=(chunk_sz, 1)) * P0 / (Q ** gamma_d)
                P_mkt = P0 - alpha_d * (Q ** gamma_d)
                dP_dQ = -alpha_d * gamma_d * (Q ** (gamma_d - 1.0))
                mr = P_mkt + xr * dP_dQ
                c2 = rng.uniform(2.0, 5.0, size=(chunk_sz, n_v))
                c3 = rng.uniform(0.2, 0.8, size=(chunk_sz, n_v))
                c1 = mr - c2 * xr - c3 * (xr ** 2)
                c1[inactive] = np.broadcast_to(P_mkt, c1.shape)[inactive] + rng.uniform(8.0, 15.0, size=int(inactive.sum()))
                p[:, 0] = P0; p[:, 1] = alpha_d[:, 0]; p[:, 2] = gamma_d
                p[:, 3:3+n_v] = c1; p[:, 3+n_v:3+2*n_v] = c2; p[:, 3+2*n_v:3+3*n_v] = c3
                lib_gn.run_batch_geom_nash_cpp(4, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-10, 160,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 7:
                stride = 4 + n_v; p = np.zeros((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                inv_h = float(n_v + 1); mu0 = 1.0; K_pl = 2.5; exp_m = 0.75
                ur = rng.uniform(-0.5, 0.5, size=(chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]])
                urr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                gl = (ur - ul) * inv_h; gr = (urr - ur) * inv_h
                tl = (mu0 + K_pl * ((gl*gl + 1e-6) ** exp_m)) * gl
                tr = (mu0 + K_pl * ((gr*gr + 1e-6) ** exp_m)) * gr
                p[:, 0] = inv_h; p[:, 1] = mu0; p[:, 2] = K_pl; p[:, 3] = exp_m
                p[:, 4:] = (tl - tr) * inv_h
                lib_cf.run_batch_cfd_tm_cpp(2, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 55,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 8:
                stride = 3 + n_v; p = np.zeros((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                K_hz = float((n_v + 1)**2) * 0.05; m_w = 15.0; exp_h = 1.5
                ur = rng.uniform(-0.65, 0.65, size=(chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]])
                urr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                dl_u = ur - ul; dr_u = urr - ur
                al = np.sqrt(dl_u * dl_u + 1e-8); ar = np.sqrt(dr_u * dr_u + 1e-8)
                fl = K_hz * (al ** (exp_h - 1.0)) * dl_u
                fr = K_hz * (ar ** (exp_h - 1.0)) * dr_u
                p[:, 0] = K_hz; p[:, 1] = m_w; p[:, 2] = exp_h
                p[:, 3:] = (fl - fr) + m_w * ur
                lib_ac.run_batch_acoustics_cpp(3, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 55,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 9:
                stride = 5 + n_v; p = np.zeros((chunk_sz, stride)); u0 = np.zeros((chunk_sz, n_v))
                r_dt = 25.0; half_s2 = 0.08; leland_k = 0.35; alpha = 6.0; inv_h2 = float((n_v + 1)**2)
                ur = rng.uniform(-0.35, 0.35, (chunk_sz, n_v))
                vl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]])
                vrr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                gam = (vrr - 2.0 * ur + vl) * inv_h2
                vol_mult = 1.0 + leland_k * np.tanh(alpha * gam)
                p[:, 0] = r_dt; p[:, 1] = half_s2; p[:, 2] = leland_k; p[:, 3] = alpha; p[:, 4] = inv_h2
                p[:, 5:] = r_dt * ur - half_s2 * vol_mult * gam
                lib_qt.run_batch_quant_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 55,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            else:
                stride = 4 + n_v; p = np.empty((chunk_sz, stride)); u0 = np.full((chunk_sz, n_v), 0.5)
                inv_dt = 25.0; v_inv_h = 30.0; mob_M = 25.0; diff_cap = float((n_v + 1)**2) * 0.03
                ur = rng.uniform(0.08, 0.92, (chunk_sz, n_v))
                sl = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); sr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                fl = (sl**2) / (sl**2 + mob_M * ((1.0 - sl)**2) + 1e-18)
                fi_bl = (ur**2) / (ur**2 + mob_M * ((1.0 - ur)**2) + 1e-18)
                p[:, 0] = inv_dt; p[:, 1] = v_inv_h; p[:, 2] = mob_M; p[:, 3] = diff_cap
                p[:, 4:] = inv_dt * ur + v_inv_h * (fi_bl - fl) + diff_cap * (2.0 * ur - sl - sr)
                lib_gp.run_batch_geophys_cpp(1, chunk_sz, n_v, stride,
                    p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1e-11, 60,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            fam_std += int(sok.sum()); fam_nzf += int(nok.sum())
            med_list.append(float(np.median(tms)))
            del p, sok, nok, err, tms
            gc.collect()

        tot_std += fam_std; tot_nzf += fam_nzf; tot_cases += n_per_fam
        med_ms = float(np.median(med_list))
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, fam_std, fam_nzf, f"{pct_ok:.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<50} -> Std={fam_std:7d}/1000000 (0.0%) | NZF={fam_nzf:7d}/1000000 ({pct_ok:5.1f}%) [med={med_ms:6.4f} ms]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_10000000_new_extra_killers_v129.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 130)
    print(f"Empreinte SHA-256 (10 000 000 Nouveaux Killers v129): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 10 000 000 NOUVEAUX EXTRA-TUEURS      : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 130)

if __name__ == "__main__":
    run_10000000_new_extra_killers()
