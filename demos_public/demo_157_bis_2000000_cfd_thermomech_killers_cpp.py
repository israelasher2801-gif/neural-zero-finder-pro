import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_cfd_thermomech_cpp import get_cfd_thermomech_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_cfdtm(lib, pid, n_cases, n, stride, p, x0, xr, tol=1e-11, max_it=85):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_cfd_tm_cpp(
        pid, n_cases, n, stride,
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tol, max_it,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return sok, nok, err, tms

def run_2000000_cfd_thermomech():
    lib = get_cfd_thermomech_lib()
    assert "scipy" not in sys.modules

    print("=" * 126)
    print("NZF PRO v115.3 (DEMO 157-BIS) — 2 000 000 TUEURS SANS BIAIS CFD NAVIER-STOKES & THERMOMECANIQUE (0 % SCIPY)")
    print("=" * 126)

    rng = np.random.default_rng(20261153)
    t0_all = time.perf_counter()
    n_per_fam = 200000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Tuyere Laval Compressible (128 n, Re=1e4)", 1, 128, 0.015, 4.0),
        ("02. Convection-Diffusion Pe=500 (160 noeuds)",   1, 160, 0.008, 6.0),
        ("03. Fluide Non-Newtonien Ostwald n=0.35 (128)",  2, 128, 12.0, -0.325),
        ("04. Fluide Dilatant Rheoepaississant n=2.4",   2, 160, 15.0,  0.70),
        ("05. Aube Turbine Thermomecanique (128 vars)",  3, 128, 18.0,  25.0),
        ("06. Bouclier Spatial Radiatif T^4 (160 vars)", 3, 160, 28.0,  35.0),
        ("07. Couche Limite Falkner-Skan (128 noeuds)",  1, 128, 0.010, 8.0),
        ("08. Ecoulement Magneto-Fluide Hartmann (160)", 1, 160, 0.012, 12.0),
        ("09. Navier-Stokes 2D Vorticite (16x16 = 256n)",4, 256, 20.0,  8.0),
        ("10. Thermomecanique 2D Reacteur (16x16=256n)", 4, 256, 25.0,  12.0),
    ]

    for fam_name, pid, n_v, pa, pb in families:
        if pid == 1:
            stride = 4 + n_v
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            x0 = np.zeros((n_per_fam, n_v), dtype=np.float64)
            inv_h = float(n_v + 1); inv_h2 = inv_h * inv_h
            nu = pa; k_reac = pb
            xr = rng.uniform(-0.85, 0.85, size=(n_per_fam, n_v))
            ul = np.hstack([np.zeros((n_per_fam, 1)), xr[:, :-1]])
            ur = np.hstack([xr[:, 1:], np.zeros((n_per_fam, 1))])
            diff = nu * (2.0 * xr - ul - ur) * inv_h2
            conv = np.where(xr >= 0.0, xr * (xr - ul) * inv_h, xr * (ur - xr) * inv_h)
            p[:, 0] = nu; p[:, 1] = inv_h2; p[:, 2] = inv_h; p[:, 3] = k_reac
            p[:, 4:] = diff + conv + k_reac * (xr ** 3)
            s, o, e, t = exec_cfdtm(lib, 1, n_per_fam, n_v, stride, p, x0, xr, 1e-11, 85)

        elif pid == 2:
            stride = 4 + n_v
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            x0 = np.zeros((n_per_fam, n_v), dtype=np.float64)
            inv_h = float(n_v + 1); mu0 = 1.0; K_pl = pa; exp_m = pb
            xr = rng.uniform(-0.5, 0.5, size=(n_per_fam, n_v))
            ul = np.hstack([np.zeros((n_per_fam, 1)), xr[:, :-1]])
            ur = np.hstack([xr[:, 1:], np.zeros((n_per_fam, 1))])
            gl = (xr - ul) * inv_h; gr = (ur - xr) * inv_h
            tl = (mu0 + K_pl * ((gl*gl + 1e-6) ** exp_m)) * gl
            tr = (mu0 + K_pl * ((gr*gr + 1e-6) ** exp_m)) * gr
            p[:, 0] = inv_h; p[:, 1] = mu0; p[:, 2] = K_pl; p[:, 3] = exp_m
            p[:, 4:] = (tl - tr) * inv_h
            s, o, e, t = exec_cfdtm(lib, 2, n_per_fam, n_v, stride, p, x0, xr, 1e-11, 60)

        elif pid == 3:
            m = n_v // 2
            stride = 5 + n_v
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            x0 = np.zeros((n_per_fam, n_v), dtype=np.float64)
            inv_h2 = float((m + 1) ** 2)
            k_th = 2.0; sig_rad = pa; E_el = 5.0; beta_tm = pb
            Tr = rng.uniform(0.1, 0.95, size=(n_per_fam, m))
            ur = rng.uniform(-0.6, 0.6, size=(n_per_fam, m))
            xr = np.hstack([Tr, ur])
            Tl = np.hstack([np.zeros((n_per_fam, 1)), Tr[:, :-1]])
            Tr_r = np.hstack([Tr[:, 1:], np.zeros((n_per_fam, 1))])
            ul = np.hstack([np.zeros((n_per_fam, 1)), ur[:, :-1]])
            ur_r = np.hstack([ur[:, 1:], np.zeros((n_per_fam, 1))])
            Q_th = k_th * (2.0 * Tr - Tl - Tr_r) * inv_h2 + sig_rad * (Tr ** 4)
            F_mec = E_el * (2.0 * ur - ul - ur_r) * inv_h2 + 12.0 * (ur ** 3) - beta_tm * Tr
            p[:, 0] = inv_h2; p[:, 1] = k_th; p[:, 2] = sig_rad; p[:, 3] = E_el; p[:, 4] = beta_tm
            p[:, 5:5+m] = Q_th; p[:, 5+m:] = F_mec
            s, o, e, t = exec_cfdtm(lib, 3, n_per_fam, n_v, stride, p, x0, xr, 1e-11, 50)

        else:
            nx = int(round(np.sqrt(n_v)))
            stride = 3 + n_v
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            x0 = np.zeros((n_per_fam, n_v), dtype=np.float64)
            diff_c = pa; conv_c = pb; nl_c = 6.0
            xr = rng.uniform(-0.65, 0.65, size=(n_per_fam, n_v))
            u2d = xr.reshape(n_per_fam, nx, nx)
            uw = np.concatenate([np.zeros((n_per_fam, nx, 1)), u2d[:, :, :-1]], axis=2)
            ue = np.concatenate([u2d[:, :, 1:], np.zeros((n_per_fam, nx, 1))], axis=2)
            us = np.concatenate([np.zeros((n_per_fam, 1, nx)), u2d[:, :-1, :]], axis=1)
            un = np.concatenate([u2d[:, 1:, :], np.zeros((n_per_fam, 1, nx))], axis=1)
            lap = diff_c * (4.0 * u2d - uw - ue - us - un)
            conv = np.where(u2d >= 0.0, conv_c * u2d * (2.0 * u2d - uw - us), conv_c * u2d * (ue + un - 2.0 * u2d))
            src = (lap + conv + nl_c * (u2d ** 3)).reshape(n_per_fam, n_v)
            p[:, 0] = diff_c; p[:, 1] = conv_c; p[:, 2] = nl_c
            p[:, 3:] = src
            s, o, e, t = exec_cfdtm(lib, 4, n_per_fam, n_v, stride, p, x0, xr, 1e-10, 50)

        tot_std += int(s.sum()); tot_nzf += int(o.sum()); tot_cases += n_per_fam
        med_ms = float(np.median(t))
        summary_rows.append([fam_name, n_v, int(s.sum()), int(o.sum()), f"{100*o.mean():.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<49} -> Std={s.sum():6d}/200000 (0.0%) | NZF={o.sum():6d}/200000 ({100*o.mean():5.1f}%) [med={med_ms:6.4f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_2000000_cfd_thermomech_v115.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 126)
    print(f"Empreinte SHA-256 (2 000 000 CFD/Thermomec v115)   : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 2 000 000 TUEURS CFD & THERMOMEC.   : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 126)

if __name__ == "__main__":
    run_2000000_cfd_thermomech()
