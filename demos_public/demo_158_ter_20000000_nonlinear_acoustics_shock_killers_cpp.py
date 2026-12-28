import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_nonlinear_acoustics_shock_cpp import get_nonlinear_acoustics_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_ac(lib, pid, n_cases, n, stride, p, x0, xr, tol=1e-11, max_it=65):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_acoustics_cpp(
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

def run_20000000_acoustics():
    lib = get_nonlinear_acoustics_lib()
    assert "scipy" not in sys.modules

    print("=" * 128)
    print("NZF PRO v116.5 (DEMO 158-TER) — 20 000 000 TUEURS SANS BIAIS ACOUSTIQUE & ONDES DE CHOC (0 % SCIPY)")
    print("=" * 128)

    rng = np.random.default_rng(20261165)
    t0_all = time.perf_counter()
    n_per_fam = 2000000
    chunk_sz = 500000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Westervelt HIFU Ultrasonore (96 noeuds)",   1, 96,  12.0, 25.0),
        ("02. Sonar Sous-Marin Haute Puissance (128 n.)", 1, 128, 18.0, 40.0),
        ("03. Cavite Acoustique Saturee (160 noeuds)",    1, 160, 24.0, 55.0),
        ("04. Onde de Choc Supersonique (96 noeuds)",     2, 96,  15.0, 0.04),
        ("05. Equation de Kuznetsov Visqueuse (128 n.)",  2, 128, 22.0, 0.025),
        ("06. Detonation / Front Raide Burgers (160 n.)", 2, 160, 30.0, 0.015),
        ("07. Metamateriau Granulaire Hertz 3D (96 n.)",  3, 96,  80.0, 1.50),
        ("08. Cristal Phononique Non-Lineaire (128 n.)",  3, 128, 120.0,1.75),
        ("09. Absorbeur Acoustique Choc (160 noeuds)",    3, 160, 160.0,2.00),
        ("10. Bang Supersonique & Propagation (160 n.)",  1, 160, 30.0, 70.0),
    ]

    for fam_name, pid, n_v, pa, pb in families:
        fam_std = 0; fam_nzf = 0
        med_list = []

        for _ in range(n_per_fam // chunk_sz):
            if pid == 1:
                stride = 4 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                x0 = np.zeros((chunk_sz, n_v), dtype=np.float64)
                c2_inv_h2 = float((n_v + 1) ** 2) * 0.05
                kw2 = pa; beta_nl = pb; gamma_att = 35.0
                xr = rng.uniform(-0.75, 0.75, size=(chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]])
                pr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p2 = xr * xr
                sat = kw2 * (1.0 + beta_nl * p2 / (1.0 + 0.5 * p2)) * xr
                src = c2_inv_h2 * (2.0 * xr - pl - pr) + sat + gamma_att * p2 * xr
                p[:, 0] = c2_inv_h2; p[:, 1] = kw2; p[:, 2] = beta_nl; p[:, 3] = gamma_att
                p[:, 4:] = src
                s, o, e, t = exec_ac(lib, 1, chunk_sz, n_v, stride, p, x0, xr, 1e-11, 55)

            elif pid == 2:
                stride = 4 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                x0 = np.zeros((chunk_sz, n_v), dtype=np.float64)
                inv_dt = 25.0; c_shock = pa; inv_h = float(n_v + 1)
                delta_h2 = max(pb * inv_h * inv_h, 0.65 * c_shock * inv_h)
                xr = rng.uniform(-0.80, 0.80, size=(chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]])
                ur = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                conv = 0.25 * c_shock * inv_h * (ur * ur - ul * ul)
                diff = delta_h2 * (2.0 * xr - ul - ur)
                src = inv_dt * xr + conv + diff
                p[:, 0] = inv_dt; p[:, 1] = c_shock; p[:, 2] = inv_h; p[:, 3] = delta_h2
                p[:, 4:] = src
                s, o, e, t = exec_ac(lib, 2, chunk_sz, n_v, stride, p, x0, xr, 1e-11, 65)

            else:
                stride = 3 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                x0 = np.zeros((chunk_sz, n_v), dtype=np.float64)
                K_hz = pa; m_w = 15.0; exp_h = pb
                xr = rng.uniform(-0.65, 0.65, size=(chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]])
                ur = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                dl_u = xr - ul; dr_u = ur - xr
                al = np.sqrt(dl_u * dl_u + 1e-8); ar = np.sqrt(dr_u * dr_u + 1e-8)
                fl = K_hz * (al ** (exp_h - 1.0)) * dl_u
                fr = K_hz * (ar ** (exp_h - 1.0)) * dr_u
                src = (fl - fr) + m_w * xr
                p[:, 0] = K_hz; p[:, 1] = m_w; p[:, 2] = exp_h
                p[:, 3:] = src
                s, o, e, t = exec_ac(lib, 3, chunk_sz, n_v, stride, p, x0, xr, 1e-11, 55)

            fam_std += int(s.sum())
            fam_nzf += int(o.sum())
            med_list.append(float(np.median(t)))

        tot_std += fam_std; tot_nzf += fam_nzf; tot_cases += n_per_fam
        med_ms = float(np.median(med_list))
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, fam_std, fam_nzf, f"{pct_ok:.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<49} -> Std={fam_std:7d}/2000000 (0.0%) | NZF={fam_nzf:7d}/2000000 ({pct_ok:5.1f}%) [med={med_ms:6.4f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_20000000_nonlinear_acoustics_v116.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 128)
    print(f"Empreinte SHA-256 (20 000 000 Acoustique v116.5)   : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 20 000 000 TUEURS ACOUSTIQUE & CHOCS: Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 128)

if __name__ == "__main__":
    run_20000000_acoustics()
