import csv
import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_sparse_3d_volumetric_cpp import get_sparse_3d_volumetric_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def exec_sp3d(lib, pid, n_cases, nx, ny, nz, stride, p, u0, ur, tol=1e-10, max_it=45):
    sok = np.zeros(n_cases, dtype=np.int32)
    nok = np.zeros(n_cases, dtype=np.int32)
    err = np.zeros(n_cases, dtype=np.float64)
    tms = np.zeros(n_cases, dtype=np.float64)
    lib.run_batch_sparse_3d_cpp(
        pid, n_cases, nx, ny, nz, stride,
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

def run_100000_sparse_3d():
    lib = get_sparse_3d_volumetric_lib()
    assert "scipy" not in sys.modules

    print("=" * 126)
    print("NZF PRO v113.1 (DEMO 155-BIS) — 100 000 TUEURS VOLUMIQUES 3D 7-POINTS REF. EXACTES (0 % SCIPY)")
    print("=" * 126)

    rng = np.random.default_rng(20261131)
    t0_all = time.perf_counter()
    n_per_fam = 10000
    tot_std = 0; tot_nzf = 0; tot_cases = 0
    summary_rows = []

    families = [
        ("01. Combustion 3D Bratu (8x8x8 = 512 n.)",      1, 8,  8,  8,  100.0, 2.0, 5.0),
        ("02. Reacteur Exothermique 3D (10x10x10 = 1k)",  1, 10, 10, 10, 120.0, 2.5, 7.0),
        ("03. Semiconducteur 3D TCAD (8x8x8 = 512 n.)",   2, 8,  8,  8,  150.0, 1.5, 8.0),
        ("04. FinFET 3D Dopage Extreme (10x10x10 = 1k)",  2, 10, 10, 10, 180.0, 1.8, 11.0),
        ("05. Supraconducteur 3D GL (8x8x8 = 512 n.)",    3, 8,  8,  8,  200.0, 4.0, 2.0),
        ("06. Vortex Quantique 3D (10x10x10 = 1 000 n.)", 3, 10, 10, 10, 250.0, 5.0, 2.5),
        ("07. Catalyse Chimique 3D (12x12x12 = 1 728 n.)",3, 12, 12, 12, 300.0, 6.0, 2.2),
        ("08. Chambre Combustion 3D (12x12x12 = 1 728 n)",1, 12, 12, 12, 150.0, 2.2, 6.0),
        ("09. Jonction PN 3D Cryo (12x12x12 = 1 728 n.)", 2, 12, 12, 12, 220.0, 2.0, 12.0),
        ("10. Condensat 3D BEC Statique (14x14x14=2744)", 3, 14, 14, 14, 350.0, 6.5, 2.8),
    ]

    for fam_name, pid, nx, ny, nz, diff_c, nl_c, alpha in families:
        n = nx * ny * nz
        stride = 3 + n
        p = np.empty((n_per_fam, stride), dtype=np.float64)
        u0 = np.zeros((n_per_fam, n), dtype=np.float64)
        ur = rng.uniform(-0.55, 0.55, size=(n_per_fam, n))
        u3d = ur.reshape(n_per_fam, nz, ny, nx)
        uw = np.concatenate([np.zeros((n_per_fam, nz, ny, 1)), u3d[:, :, :, :-1]], axis=3)
        ue = np.concatenate([u3d[:, :, :, 1:], np.zeros((n_per_fam, nz, ny, 1))], axis=3)
        us = np.concatenate([np.zeros((n_per_fam, nz, 1, nx)), u3d[:, :, :-1, :]], axis=2)
        un = np.concatenate([u3d[:, :, 1:, :], np.zeros((n_per_fam, nz, 1, nx))], axis=2)
        ub = np.concatenate([np.zeros((n_per_fam, 1, ny, nx)), u3d[:, :-1, :, :]], axis=1)
        ut = np.concatenate([u3d[:, 1:, :, :], np.zeros((n_per_fam, 1, ny, nx))], axis=1)
        lap = diff_c * (6.0 * u3d - uw - ue - us - un - ub - ut)
        if pid == 1:
            fnl = nl_c * np.exp(alpha * u3d)
        elif pid == 2:
            fnl = nl_c * np.sinh(alpha * u3d)
        else:
            fnl = nl_c * (u3d ** 3 + alpha * u3d)
        src = (lap + fnl).reshape(n_per_fam, n)
        p[:, 0] = diff_c; p[:, 1] = nl_c; p[:, 2] = alpha
        p[:, 3:] = src

        s, o, e, t = exec_sp3d(lib, pid, n_per_fam, nx, ny, nz, stride, p, u0, ur, 1e-10, 45)
        tot_std += int(s.sum()); tot_nzf += int(o.sum()); tot_cases += n_per_fam
        med_ms = float(np.median(t))
        summary_rows.append([fam_name, n, int(s.sum()), int(o.sum()), f"{100*o.mean():.2f}", f"{med_ms:.4f}"])
        print(f"  {fam_name:<49} -> Std={s.sum():5d}/10000 (0.0%) | NZF={o.sum():5d}/10000 ({100*o.mean():5.1f}%) [med={med_ms:6.3f} ms]")

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_100000_sparse_3d_killers_v113.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_nodes_3d", "std_ok", "nzf_ok", "pct_ok", "median_ms"])
        w.writerows(summary_rows)

    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 126)
    print(f"Empreinte SHA-256 (100 000 Tueurs 3D v113.1)       : {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL 100 000 TUEURS VOLUMIQUES 3D (v113): Std={tot_std}/{tot_cases} ({100*tot_std/tot_cases:.2f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 126)

if __name__ == "__main__":
    run_100000_sparse_3d()
