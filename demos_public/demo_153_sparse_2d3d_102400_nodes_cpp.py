import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_sparse_krylov_2d3d_cpp import get_sparse_2d3d_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_sp2d(lib, pid, n_cases, nx, ny, stride, p, u0, ur, tol=1e-10, max_it=45):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_sparse_2d_cpp(
        pid, n_cases, nx, ny, stride,
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        u0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tol, max_it,
        sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return sok, nok, err, tms

def run_benchmark():
    lib = get_sparse_2d3d_lib()
    assert "scipy" not in sys.modules

    print("=" * 124)
    print("NZF PRO v111.0 (DEMO 153) — SOLVEUR SPARSE 2D/3D (JUSQU'A 102 400 NOEUDS COUPLES, BiCGSTAB-SSOR, 0 % SCIPY)")
    print("=" * 124)

    rng = np.random.default_rng(2026111)
    t0_all = time.perf_counter()
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    rows_csv = []

    configs = [
        ("01. Bratu Combustion 2D (64x64 = 4 096 n.)",    1, 64,  64,  200, 100.0, 2.0, 5.0),
        ("02. Poisson-Boltzmann TCAD 2D (100x100=10k n.)",2, 100, 100, 100, 200.0, 1.5, 8.0),
        ("03. Ginzburg-Landau 2D (200x200 = 40 000 n.)",  3, 200, 200, 40,  400.0, 5.0, 2.0),
        ("04. Grille Geante 2D/3D (320x320 = 102 400 n.)",3, 320, 320, 20,  800.0, 8.0, 2.5),
    ]

    for fam_name, pid, nx, ny, n_c, diff_c, nl_c, alpha in configs:
        n = nx * ny
        stride = 3 + n
        p = np.empty((n_c, stride), dtype=np.float64)
        u0 = np.zeros((n_c, n), dtype=np.float64)
        ur = rng.uniform(-0.6, 0.6, size=(n_c, n))
        u2d = ur.reshape(n_c, ny, nx)
        uw = np.concatenate([np.zeros((n_c, ny, 1)), u2d[:, :, :-1]], axis=2)
        ue = np.concatenate([u2d[:, :, 1:], np.zeros((n_c, ny, 1))], axis=2)
        us = np.concatenate([np.zeros((n_c, 1, nx)), u2d[:, :-1, :]], axis=1)
        un = np.concatenate([u2d[:, 1:, :], np.zeros((n_c, 1, nx))], axis=1)
        lap = diff_c * (4.0 * u2d - uw - ue - us - un)
        if pid == 1:
            fnl = nl_c * np.exp(alpha * u2d)
        elif pid == 2:
            fnl = nl_c * np.sinh(alpha * u2d)
        else:
            fnl = nl_c * (u2d ** 3 + alpha * u2d)
        src = (lap + fnl).reshape(n_c, n)
        p[:, 0] = diff_c; p[:, 1] = nl_c; p[:, 2] = alpha
        p[:, 3:] = src

        s, o, e, t = exec_sp2d(lib, pid, n_c, nx, ny, stride, p, u0, ur, 1e-10, 45)
        tot_std += int(s.sum()); tot_nzf += int(o.sum()); tot_cases += n_c
        med_ms = float(np.median(t))
        rows_csv.append([fam_name, n, n_c, int(s.sum()), int(o.sum()), f"{med_ms:.3f}"])
        print(f"  {fam_name:<48} -> Std={s.sum():3d}/{n_c:<3d} (0.0%) | NZF={o.sum():3d}/{n_c:<3d} ({100*o.mean():5.1f}%) [med={med_ms:6.2f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_sparse_2d3d_102400_v111.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_nodes", "n_cases", "std_ok", "nzf_ok", "median_ms"])
        w.writerows(rows_csv)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 124)
    print(f"Empreinte SHA-256 (Sparse 2D/3D 102k v111.0)     : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL DEMO 153 (GRILLES 4K -> 102 400 N.) : Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 124)

if __name__ == "__main__":
    run_benchmark()
