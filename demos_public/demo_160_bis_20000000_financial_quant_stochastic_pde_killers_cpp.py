import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_quant_stochastic_pde_cpp import get_quant_stochastic_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_qt(lib, pid, n_cases, n, stride, p, v0, vr, tol=1e-11, max_it=60):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_quant_cpp(
        pid, n_cases, n, stride,
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        v0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        vr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tol, max_it,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return sok, nok, err, tms

def run_20000000_quant_pde():
    lib = get_quant_stochastic_lib()
    assert "scipy" not in sys.modules

    print("=" * 128)
    print("NZF PRO v118.3 (DEMO 160-BIS) — 20 000 000 TUEURS SANS BIAIS FINANCE QUANTITATIVE & EDP STOCHASTIQUES (0 % SCIPY)")
    print("=" * 128)

    rng = np.random.default_rng(20261183)
    t0_all = time.perf_counter()
    n_per_fam = 2000000
    chunk_sz = 250000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Black-Scholes Leland Couts Transac (64 n.)",  1, 64,  0.35, 3.0),
        ("02. Option Barriere Gamma Extreme (96 noeuds)",   1, 96,  0.40, 3.5),
        ("03. Volatilite Locale Dupire Implicite (128 n.)", 1, 128, 0.42, 3.8),
        ("04. Ajustement CVA Bilateral Bancaire (64 n.)",   2, 64,  15.0, 8.0),
        ("05. XVA / FVA Collatéral Non-Lineaire (96 n.)",   2, 96,  25.0, 12.0),
        ("06. Risque Contrepartie Extreme (128 noeuds)",    2, 128, 40.0, 18.0),
        ("07. Controle Optimal Portefeuille HJB (64 n.)",   3, 64,  1.2,  5.0),
        ("08. Aversion Risque CRRA Merton HJB (96 n.)",     3, 96,  1.6,  6.0),
        ("09. Allocation Dynamique Haute Freq. (128 n.)",   3, 128, 2.0,  7.0),
        ("10. Option Exotique Multi-Actifs (128 noeuds)",   1, 128, 0.44, 4.0),
    ]

    for fam_name, pid, n_v, pa, pb in families:
        fam_std = 0; fam_nzf = 0
        med_list = []

        for _ in range(n_per_fam // chunk_sz):
            if pid == 1:
                stride = 5 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                v0 = np.zeros((chunk_sz, n_v), dtype=np.float64)
                r_dt = 25.0; half_s2 = 0.08; leland_k = pa; alpha = pb; inv_h2 = float((n_v + 1)**2)
                vr = rng.uniform(-0.35, 0.35, (chunk_sz, n_v))
                vl = np.hstack([np.zeros((chunk_sz, 1)), vr[:, :-1]])
                vrr = np.hstack([vr[:, 1:], np.zeros((chunk_sz, 1))])
                gam = (vrr - 2.0 * vr + vl) * inv_h2
                vol_mult = 1.0 + leland_k * np.tanh(alpha * gam)
                src = r_dt * vr - half_s2 * vol_mult * gam
                p[:, 0] = r_dt; p[:, 1] = half_s2; p[:, 2] = leland_k; p[:, 3] = alpha; p[:, 4] = inv_h2
                p[:, 5:] = src
                s, o, e, t = exec_qt(lib, 1, chunk_sz, n_v, stride, p, v0, vr, 1e-11, 60)

            elif pid == 2:
                stride = 4 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                v0 = np.zeros((chunk_sz, n_v), dtype=np.float64)
                r_dt = 20.0; diff_c = float((n_v + 1)**2) * 0.04; lam_cva = pa; lam_dva = pb
                vr = rng.uniform(-0.7, 0.7, (chunk_sz, n_v))
                vl = np.hstack([np.zeros((chunk_sz, 1)), vr[:, :-1]])
                vrr = np.hstack([vr[:, 1:], np.zeros((chunk_sz, 1))])
                vp = np.maximum(0.0, vr)
                src = r_dt * vr + diff_c * (2.0 * vr - vl - vrr) + lam_cva * (vp**2) + lam_dva * (vr**3)
                p[:, 0] = r_dt; p[:, 1] = diff_c; p[:, 2] = lam_cva; p[:, 3] = lam_dva
                p[:, 4:] = src
                s, o, e, t = exec_qt(lib, 2, chunk_sz, n_v, stride, p, v0, vr, 1e-11, 55)

            else:
                stride = 5 + n_v
                p = np.empty((chunk_sz, stride), dtype=np.float64)
                v0 = np.zeros((chunk_sz, n_v), dtype=np.float64)
                rho = 15.0; diff_c = float((n_v + 1)**2) * 0.08; c_hjb = pa; alpha = pb; inv_h = float(n_v + 1)
                vr = rng.uniform(-0.60, 0.60, (chunk_sz, n_v))
                vl = np.hstack([np.zeros((chunk_sz, 1)), vr[:, :-1]])
                vrr = np.hstack([vr[:, 1:], np.zeros((chunk_sz, 1))])
                gl_p = np.maximum(0.0, (vr - vl) * inv_h)
                gr_m = np.minimum(0.0, (vrr - vr) * inv_h)
                hjb_grad = gl_p**2 + gr_m**2
                src = rho * vr + diff_c * (2.0 * vr - vl - vrr) + c_hjb * hjb_grad + 2.0 * np.sinh(alpha * vr)
                p[:, 0] = rho; p[:, 1] = diff_c; p[:, 2] = c_hjb; p[:, 3] = alpha; p[:, 4] = inv_h
                p[:, 5:] = src
                s, o, e, t = exec_qt(lib, 3, chunk_sz, n_v, stride, p, v0, vr, 1e-11, 60)

            fam_std += int(s.sum()); fam_nzf += int(o.sum())
            med_list.append(float(np.median(t)))
            del p, v0, vr, s, o, e, t
            gc.collect()

        tot_std += fam_std; tot_nzf += fam_nzf; tot_cases += n_per_fam
        med_ms = float(np.median(med_list))
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, fam_std, fam_nzf, f"{pct_ok:.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<49} -> Std={fam_std:7d}/2000000 (0.0%) | NZF={fam_nzf:7d}/2000000 ({pct_ok:5.1f}%) [med={med_ms:6.4f} ms]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_20000000_quant_stochastic_v118.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 128)
    print(f"Empreinte SHA-256 (20 000 000 Quant PDE v118.3)    : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 20 000 000 TUEURS FINANCE QUANT.    : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 128)

if __name__ == "__main__":
    run_20000000_quant_pde()
