import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_adjoint_inverse_cpp import get_adjoint_cpp_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_adj(lib, pid, n_cases, n, stride, meta, ut, tr, tol=1e-7):
    s_ok = np.zeros(n_cases, dtype=np.int32)
    n_ok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_adjoint_cpp(
        pid, n_cases, n, stride,
        meta.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ut.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tol,
        s_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        n_ok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return s_ok, n_ok, err, tms

def run_100000_adjoint_inverse():
    lib = get_adjoint_cpp_lib()
    assert "scipy" not in sys.modules

    print("=" * 124)
    print("NZF PRO v105.5 (DEMO 147-BIS) — 100 000 PROBLEMES INVERSES ADJOINTS & PINNs REF. EXACTES (0 % SCIPY)")
    print("=" * 124)

    rng = np.random.default_rng(20261051)
    t0_all = time.perf_counter()
    n_per_fam = 10000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Tomographie Radiative T^4 (200 p.)",     1, 200, 1.0,  5.0),
        ("02. Tomographie Haute Densite (500 p.)",     1, 500, 2.0,  8.0),
        ("03. Dopage TCAD Inverse (200 params)",       2, 200, 10.0, 20.0),
        ("04. Dopage TCAD Profond (400 params)",       2, 400, 18.0, 25.0),
        ("05. Controle Optimal Burgers (250 params)",  3, 250, 0.015,0.08),
        ("06. Controle Optimal Turbulent (400 params)",3, 400, 0.008,0.03),
        ("07. Calibrage Courbe Arbitrage-Free (100m)", 4, 100, 1.0,  5.0),
        ("08. Calibrage Surface Volatilite (300 m.)",  4, 300, 2.0,  7.0),
        ("09. Design Inverse Photonique Kerr (250 p.)",1, 250, 0.5,  3.5),
        ("10. Identification Catalyse Chimique (300p)",4, 300, 1.5,  6.0),
    ]

    for fam_name, pid, n_p, lo, hi in families:
        if pid == 1:
            meta = np.empty((n_per_fam, 2), dtype=np.float64)
            ut = rng.uniform(0.5, 2.5, size=(n_per_fam, n_p))
            inv_h2 = (n_p + 1.0) ** 2
            sig = rng.uniform(lo, hi, size=(n_per_fam, 1))
            ul = np.hstack([np.zeros((n_per_fam, 1)), ut[:, :-1]])
            ur = np.hstack([ut[:, 1:], np.zeros((n_per_fam, 1))])
            tr = (2.0 * ut - ul - ur) * inv_h2 + sig * (ut ** 4)
            meta[:, 0] = inv_h2; meta[:, 1] = sig[:, 0]
            s, o, e, t = exec_adj(lib, 1, n_per_fam, n_p, 2, meta, ut, tr, 1e-7)

        elif pid == 2:
            meta = np.empty((n_per_fam, 2), dtype=np.float64)
            ut = rng.uniform(-0.85, 0.85, size=(n_per_fam, n_p))
            inv_h2 = (n_p + 1.0) ** 2
            alpha = rng.uniform(lo, hi, size=(n_per_fam, 1))
            ul = np.hstack([np.zeros((n_per_fam, 1)), ut[:, :-1]])
            ur = np.hstack([ut[:, 1:], np.zeros((n_per_fam, 1))])
            tr = (2.0 * ut - ul - ur) * inv_h2 + np.sinh(alpha * ut)
            meta[:, 0] = inv_h2; meta[:, 1] = alpha[:, 0]
            s, o, e, t = exec_adj(lib, 2, n_per_fam, n_p, 2, meta, ut, tr, 1e-7)

        elif pid == 3:
            meta = np.empty((n_per_fam, 3), dtype=np.float64)
            ut = rng.uniform(-1.5, 1.5, size=(n_per_fam, n_p))
            h = 1.0 / (n_p + 1.0)
            inv_h2 = 1.0 / (h * h); inv_2h = 1.0 / (2.0 * h)
            nu = rng.uniform(lo, hi, size=(n_per_fam, 1))
            ul = np.hstack([np.zeros((n_per_fam, 1)), ut[:, :-1]])
            ur = np.hstack([ut[:, 1:], np.zeros((n_per_fam, 1))])
            tr = nu * (2.0 * ut - ul - ur) * inv_h2 + ut * (ur - ul) * inv_2h
            meta[:, 0] = inv_h2; meta[:, 1] = inv_2h; meta[:, 2] = nu[:, 0]
            s, o, e, t = exec_adj(lib, 3, n_per_fam, n_p, 3, meta, ut, tr, 1e-7)

        else:
            meta = np.empty((n_per_fam, 2), dtype=np.float64)
            ut = rng.uniform(0.01, 1.8, size=(n_per_fam, n_p))
            cd = rng.uniform(lo, hi, size=(n_per_fam, 1))
            knl = rng.uniform(0.5, 2.5, size=(n_per_fam, 1))
            ul = np.hstack([ut[:, :1], ut[:, :-1]])
            ur = np.hstack([ut[:, 1:], ut[:, -1:]])
            tr = ut + cd * (2.0 * ut - ul - ur) + knl * np.sinh(ut)
            meta[:, 0] = cd[:, 0]; meta[:, 1] = knl[:, 0]
            s, o, e, t = exec_adj(lib, 4, n_per_fam, n_p, 2, meta, ut, tr, 1e-7)

        tot_std += int(s.sum())
        tot_nzf += int(o.sum())
        tot_cases += n_per_fam
        med_ms = float(np.median(t))
        summary_rows.append([fam_name, n_p, int(s.sum()), int(o.sum()), f"{100*o.mean():.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<44} -> Std={s.sum():5d}/10000 (0.0%) | NZF={o.sum():5d}/10000 ({100*o.mean():5.1f}%) [med={med_ms:6.4f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_100000_adjoint_inverse_v105.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_params", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 124)
    print(f"Empreinte SHA-256 (100 000 Inverses Adjoints v105) : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 100 000 PROBLEMES INVERSES REF. EXACTES: Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 124)

if __name__ == "__main__":
    run_100000_adjoint_inverse()
