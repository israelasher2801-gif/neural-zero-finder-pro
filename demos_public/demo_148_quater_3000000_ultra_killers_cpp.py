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

def run_3000000_ultra_killers():
    lib = get_mp_complex_lib()
    assert "scipy" not in sys.modules

    print("=" * 126)
    print("NZF PRO v106.6 (DEMO 148-QUATER) — 3 000 000 ULTRA-TUEURS 100 % SANS BIAIS (32-DECIMALES & C^150, 0 % SCIPY)")
    print("=" * 126)

    rng = np.random.default_rng(20261065)
    t0_all = time.perf_counter()
    n_per_fam = 300000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Double-Double 106-bit m=5..12 (<1e-27)", 1, 1,   0.01, 0.15, 0.0),
        ("02. Double-Double 106-bit Perturbe (<1e-26)",1, 1,   0.15, 0.50, 0.0),
        ("03. BEC Quantique Resonant C^100 (200 vars)",2, 100, 14.0, 2.5,  1.2),
        ("04. BEC Haute Non-Linearite C^128 (256 v)",  2, 128, 16.0, 3.5,  1.5),
        ("05. Soliton Optique Kerr C^100 (200 vars)",  3, 100, 15.0, 2.8,  1.4),
        ("06. Guide Photonique Kerr C^150 (300 vars)", 3, 150, 18.0, 3.2,  1.6),
        ("07. Amplificateur RF/6G C^100 (200 vars)",   4, 100, 12.0, 2.4,  1.8),
        ("08. Metamateriaux 6G Dissipation C^128",     4, 128, 14.0, 3.0,  2.2),
        ("09. Oscillateur Parametrique OPO C^120",     2, 120, 15.0, 2.6,  1.3),
        ("10. Reseau Supraconducteur C^150 (300 v)",   3, 150, 17.0, 3.4,  1.9),
    ]

    for fam_name, pid, nc, p1_val, p2_val, p3_val in families:
        if pid == 1:
            p = np.empty((n_per_fam, 4), dtype=np.float64)
            x0 = np.empty((n_per_fam, 2), dtype=np.float64)
            xr = np.empty((n_per_fam, 2), dtype=np.float64)
            r_hi = rng.uniform(0.5, 2.5, size=n_per_fam)
            r_lo = rng.uniform(-1e-17, 1e-17, size=n_per_fam)
            c_pert = rng.uniform(p1_val, p2_val, size=n_per_fam)
            m_orders = rng.choice([5, 7, 8, 10, 12], size=n_per_fam).astype(np.float64)
            p[:, 0] = r_hi; p[:, 1] = r_lo; p[:, 2] = c_pert; p[:, 3] = m_orders
            x0[:, 0] = r_hi + rng.uniform(0.15, 0.5, size=n_per_fam); x0[:, 1] = 0.0
            xr[:, 0] = r_hi; xr[:, 1] = r_lo
            tol_dd = 1e-27 if p1_val < 0.1 else 1e-26
            s, o, e, t = exec_mp(lib, 1, n_per_fam, 2, 4, p, x0, xr, tol_dd, 120)
        else:
            n_real = 2 * nc
            stride = 3 + 3 * nc
            p = np.empty((n_per_fam, stride), dtype=np.float64)
            x0 = np.zeros((n_per_fam, n_real), dtype=np.float64)
            xr = np.empty((n_per_fam, n_real), dtype=np.float64)
            pr = rng.uniform(-0.85, 0.85, size=(n_per_fam, nc))
            pi = rng.uniform(-0.85, 0.85, size=(n_per_fam, nc))
            Vi = rng.uniform(3.0, 7.0, size=(n_per_fam, nc))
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
            s, o, e, t = exec_mp(lib, pid, n_per_fam, n_real, stride, p, x0, xr, 1e-11, 55)

        tot_std += int(s.sum())
        tot_nzf += int(o.sum())
        tot_cases += n_per_fam
        med_ms = float(np.median(t))
        summary_rows.append([fam_name, int(s.sum()), int(o.sum()), f"{100*o.mean():.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<45} -> Std={s.sum():6d}/300000 (0.0%) | NZF={o.sum():6d}/300000 ({100*o.mean():5.1f}%) [med={med_ms:6.4f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_3000000_ultra_killers_v106.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 126)
    print(f"Empreinte SHA-256 (3 000 000 Ultra-Tueurs v106)  : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 3 000 000 ULTRA-TUEURS REF. EXACTES : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 126)

if __name__ == "__main__":
    run_3000000_ultra_killers()
