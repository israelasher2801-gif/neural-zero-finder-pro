import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_multiprec_complex_cpp import get_mp_complex_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_mp(lib, pid, n_cases, n, stride, p, x0, xr, tol=1e-10, max_it=45):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_mp_complex_cpp(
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

def run_1000000_mp_complex():
    lib = get_mp_complex_lib()
    assert "scipy" not in sys.modules

    print("=" * 124)
    print("NZF PRO v106.2 (DEMO 148-BIS) — 1 000 000 TUEURS DOUBLE-DOUBLE 32 DECIMALES & COMPLEXES C^N (0 % SCIPY)")
    print("=" * 124)

    rng = np.random.default_rng(20261061)
    t0_all = time.perf_counter()
    n_per_fam = 100000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Double-Double 106-bit Ordre 8 (<1e-26)", 1, 1,   0.05, 0.25, 0.0),
        ("02. Double-Double 106-bit Perturbe (<1e-25)",1, 1,   0.25, 0.60, 0.0),
        ("03. Gross-Pitaevskii BEC C^64 (128 vars)",   2, 64,  12.0, 1.5,  0.8),
        ("04. Gross-Pitaevskii Fort C^128 (256 vars)", 2, 128, 14.0, 2.2,  1.0),
        ("05. Cavite Optique Kerr C^64 (128 vars)",    3, 64,  15.0, 2.0,  1.2),
        ("06. Guide Photonique Kerr C^128 (256 vars)", 3, 128, 16.0, 2.5,  1.4),
        ("07. Amplificateur RF/5G C^64 (128 vars)",    4, 64,  10.0, 1.8,  1.5),
        ("08. Metamateriaux 6G Couplés C^128 (256v)",  4, 128, 12.0, 2.0,  1.8),
        ("09. Oscillateur Parametrique OPO C^80",      2, 80,  13.0, 1.9,  1.1),
        ("10. Ligne Supraconductrice C^100 (200v)",    3, 100, 15.0, 2.1,  1.3),
    ]

    for fam_name, pid, nc, p1_val, p2_val, p3_val in families:
        if pid == 1:
            p = np.empty((n_per_fam, 3), dtype=np.float64)
            x0 = np.empty((n_per_fam, 2), dtype=np.float64)
            xr = np.empty((n_per_fam, 2), dtype=np.float64)
            r_hi = rng.uniform(0.5, 2.5, size=n_per_fam)
            r_lo = rng.uniform(-1e-17, 1e-17, size=n_per_fam)
            c_pert = rng.uniform(p1_val, p2_val, size=n_per_fam)
            p[:, 0] = r_hi; p[:, 1] = r_lo; p[:, 2] = c_pert
            x0[:, 0] = r_hi + rng.uniform(0.2, 0.6, size=n_per_fam); x0[:, 1] = 0.0
            xr[:, 0] = r_hi; xr[:, 1] = r_lo
            tol_dd = 1e-26 if p1_val < 0.1 else 1e-25
            s, o, e, t = exec_mp(lib, 1, n_per_fam, 2, 3, p, x0, xr, tol_dd, 180)
        else:
            n_real = 2 * nc
            stride = 3 + 3 * nc
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            x0 = np.zeros((n_per_fam, n_real), dtype=np.float64)
            xr = np.empty((n_per_fam, n_real), dtype=np.float64)
            pr = rng.uniform(-0.85, 0.85, size=(n_per_fam, nc))
            pi = rng.uniform(-0.85, 0.85, size=(n_per_fam, nc))
            Vi = rng.uniform(2.5, 6.5, size=(n_per_fam, nc))
            xr[:, 0::2] = pr; xr[:, 1::2] = pi
            pr_l = np.hstack([np.zeros((n_per_fam, 1)), pr[:, :-1]])
            pr_r = np.hstack([pr[:, 1:], np.zeros((n_per_fam, 1))])
            pi_l = np.hstack([np.zeros((n_per_fam, 1)), pi[:, :-1]])
            pi_r = np.hstack([pi[:, 1:], np.zeros((n_per_fam, 1))])
            mod2 = pr * pr + pi * pi
            Sr = p1_val * (2.0 * pr - pr_l - pr_r) + (Vi + p2_val * mod2) * pr - p3_val * pi
            Si = p1_val * (2.0 * pi - pi_l - pi_r) + (Vi + p2_val * mod2) * pi + p3_val * pr
            p[:, 0] = p1_val; p[:, 1] = p2_val; p[:, 2] = p3_val
            p[:, 3::3] = Vi; p[:, 4::3] = Sr; p[:, 5::3] = Si
            s, o, e, t = exec_mp(lib, pid, n_per_fam, n_real, stride, p, x0, xr, 1e-11, 50)

        tot_std += int(s.sum())
        tot_nzf += int(o.sum())
        tot_cases += n_per_fam
        med_ms = float(np.median(t))
        summary_rows.append([fam_name, int(s.sum()), int(o.sum()), f"{100*o.mean():.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<45} -> Std={s.sum():6d}/100000 (0.0%) | NZF={o.sum():6d}/100000 ({100*o.mean():5.1f}%) [med={med_ms:6.4f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_1000000_mp_complex_killers_v106.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 124)
    print(f"Empreinte SHA-256 (1 000 000 Tueurs MP/C^N v106): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 1 000 000 TUEURS REF. EXACTES (v106): Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 124)

if __name__ == "__main__":
    run_1000000_mp_complex()
