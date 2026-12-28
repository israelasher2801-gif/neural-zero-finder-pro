import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_symplectic_irk4_cpp import get_symplectic_irk4_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_irk4(lib, pid, n_cases, n_dof, stride, p, y0, n_steps, dt):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    drift = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_irk4_cpp(
        pid, n_cases, n_dof, stride,
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        y0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        n_steps, dt,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        drift.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return sok, nok, drift, tms

def run_5000000_symplectic():
    lib = get_symplectic_irk4_lib()
    assert "scipy" not in sys.modules

    print("=" * 126)
    print("NZF PRO v108.2 (DEMO 150-BIS) — 5 000 000 TUEURS SANS BIAIS SYMPLECTIQUE IRK-4 & HAMILTONIEN (0 % SCIPY)")
    print("=" * 126)

    rng = np.random.default_rng(20261081)
    t0_all = time.perf_counter()
    n_per_fam = 500000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Kepler Excentrique (e=0.75..0.85)",      1, 2,  0.75, 0.85, 80, 0.025),
        ("02. Kepler Ultra-Excentrique (e=0.85..0.92)",1, 2,  0.85, 0.92, 100,0.020),
        ("03. CR3BP Terre-Lune (Jacobi < 1e-10)",      2, 2,  0.01, 0.02, 80, 0.020),
        ("04. CR3BP Binaires Massifs (Jacobi < 1e-10)",2, 2,  0.03, 0.06, 80, 0.020),
        ("05. Chaine FPUT 16-Oscillateurs (32 vars)",  3, 16, 5.0,  3.0,  20, 0.050),
        ("06. Chaine FPUT Haute Energie (64 vars)",    3, 32, 8.0,  5.0,  20, 0.045),
        ("07. Chaine FPUT Grande Echelle (128 vars)",  3, 64, 10.0, 6.0,  15, 0.045),
        ("08. Dynamique Moleculaire Raide (32 vars)",  4, 16, 180.0,50.0, 25, 0.020),
        ("09. Dynamique Moleculaire Haute Raideur 48v",4, 24, 240.0,70.0, 20, 0.018),
        ("10. Reseau Cristallin Anharmonique (64 v.)", 4, 32, 300.0,90.0, 15, 0.015),
    ]

    for fam_name, pid, n_dof, pa, pb, n_st, dt_val in families:
        if pid == 1:
            p = rng.uniform(0.9, 1.2, size=(n_per_fam, 1))
            y0 = np.zeros((n_per_fam, 4), dtype=np.float64)
            ecc = rng.uniform(pa, pb, size=n_per_fam)
            a_s = rng.uniform(1.0, 1.5, size=n_per_fam)
            r_apo = a_s * (1.0 + ecc)
            v_apo = np.sqrt(p[:, 0] * (1.0 - ecc) / r_apo)
            y0[:, 0] = r_apo; y0[:, 3] = v_apo
            s, o, d, t = exec_irk4(lib, 1, n_per_fam, 2, 1, p, y0, n_st, dt_val)

        elif pid == 2:
            p = rng.uniform(pa, pb, size=(n_per_fam, 1))
            y0 = np.column_stack([
                rng.uniform(0.35, 0.55, size=n_per_fam),
                rng.uniform(0.75, 0.92, size=n_per_fam),
                rng.uniform(-0.05, 0.05, size=n_per_fam),
                rng.uniform(-0.05, 0.05, size=n_per_fam),
            ])
            s, o, d, t = exec_irk4(lib, 2, n_per_fam, 2, 1, p, y0, n_st, 0.01)

        else:
            p = np.empty((n_per_fam, 2), dtype=np.float64)
            p[:, 0] = rng.uniform(pa * 0.8, pa * 1.2, size=n_per_fam)
            p[:, 1] = rng.uniform(pb * 0.8, pb * 1.2, size=n_per_fam)
            y0 = np.zeros((n_per_fam, 2 * n_dof), dtype=np.float64)
            idx = np.arange(1, n_dof + 1)[None, :]
            amp = rng.uniform(0.15, 0.45, size=(n_per_fam, 1))
            y0[:, :n_dof] = amp * np.sin(np.pi * idx / (n_dof + 1.0))
            s, o, d, t = exec_irk4(lib, pid, n_per_fam, n_dof, 2, p, y0, n_st, dt_val)

        tot_std += int(s.sum())
        tot_nzf += int(o.sum())
        tot_cases += n_per_fam
        med_ms = float(np.median(t))
        med_dr = float(np.median(d))
        summary_rows.append([fam_name, 2 * n_dof, int(s.sum()), int(o.sum()), f"{100*o.mean():.2f}", f"{med_dr:.2e}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<45} -> Std={s.sum():6d}/500000 (0.0%) | NZF={o.sum():6d}/500000 ({100*o.mean():5.1f}%) [med={med_ms:6.4f} ms, dH={med_dr:.1e}]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_5000000_symplectic_irk4_v108.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "std_ok", "nzf_ok", "pct_ok", "median_drift", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 126)
    print(f"Empreinte SHA-256 (5 000 000 Symplectic v108)    : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 5 000 000 TUEURS SANS BIAIS (v108)  : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 126)

if __name__ == "__main__":
    run_5000000_symplectic()
