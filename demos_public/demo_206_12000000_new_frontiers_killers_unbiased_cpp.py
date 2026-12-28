#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEMO 206 (v179.0) — 12 000 000 ULTRA-TUEURS SANS BIAIS SUR 6 NOUVELLES FILIERES INEDITES
Auteur : Israel Asher | Moteur : NZF PRO (C++ -O3 OpenMP, 0 % SciPy, RAM < 350 Mo)
"""

import os
import sys
import gc
import time
import hashlib
import ctypes
import numpy as np

assert 'scipy' not in sys.modules, "ERREUR CRITIQUE : SciPy detecte dans sys.modules !"

LIB_PATH = os.path.abspath("build/libnzfpro.so")
CSV_OUT = os.path.abspath("resultats_12000000_new_frontiers_v179.csv")


def bind_kernels(lib):
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_int = ctypes.POINTER(ctypes.c_int)
    sig_std = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
               p_dbl, p_dbl, p_dbl, ctypes.c_double, ctypes.c_int,
               p_int, p_int, p_dbl, p_dbl]
    for fn in [
        "run_batch_mp_complex_cpp",
        "run_batch_maxwell_cpp",
        "run_batch_chem_nuclear_cpp",
        "run_batch_acoustics_cpp",
    ]:
        getattr(lib, fn).argtypes = sig_std
        getattr(lib, fn).restype = None

    lib.run_batch_irk4_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        p_dbl, p_dbl, ctypes.c_int, ctypes.c_double,
        p_int, p_int, p_dbl, p_dbl
    ]
    lib.run_batch_irk4_cpp.restype = None


def run_demo_206():
    if not os.path.exists(LIB_PATH):
        raise FileNotFoundError(f"Bibliotheque C ABI introuvable : {LIB_PATH}")

    t0_all = time.perf_counter()
    lib = ctypes.CDLL(LIB_PATH)
    bind_kernels(lib)

    print("=" * 118)
    print("NZF PRO v179.0 (DEMO 206) — 12 000 000 ULTRA-TUEURS SANS BIAIS SUR 6 NOUVELLES FILIERES INEDITES (0 % SCIPY)")
    print("=" * 118)

    rng = np.random.default_rng(2026179)
    digest = hashlib.sha256()
    csv_rows = ["filiere,tests_exact,std_ok,nzf_ok,taux_nzf_pct,mediane_ms"]

    tot_std = 0
    tot_nzf = 0
    tot_tests = 0

    def exec_std_kernel(fn_name, pid, nc, nv, stride, p, x0, xr, tol=1e-11, mit=60):
        p = np.ascontiguousarray(p, dtype=np.float64)
        x0 = np.ascontiguousarray(x0, dtype=np.float64)
        xr = np.ascontiguousarray(xr, dtype=np.float64)
        sok = np.zeros(nc, dtype=np.int32)
        nok = np.zeros(nc, dtype=np.int32)
        err = np.zeros(nc, dtype=np.float64)
        tms = np.zeros(nc, dtype=np.float64)
        getattr(lib, fn_name)(
            pid, nc, nv, stride,
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tol, mit,
            sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return sok, nok, tms

    def run_sector(label, target_n, chunk_n, builder_fn):
        nonlocal tot_std, tot_nzf, tot_tests
        s_sum = 0
        n_sum = 0
        meds = []
        done = 0
        while done < target_n:
            cur = min(chunk_n, target_n - done)
            sok, nok, tms = builder_fn(cur)
            s_sum += int(sok.sum())
            n_sum += int(nok.sum())
            meds.append(float(np.median(tms)))
            digest.update(nok.tobytes())
            done += cur
            del sok, nok, tms
            gc.collect()
        tot_std += s_sum
        tot_nzf += n_sum
        tot_tests += target_n
        pct = 100.0 * n_sum / target_n
        med_ms = float(np.median(meds))
        print(f"  {label:<58} -> Std={s_sum:6d}/{target_n:<7d} | NZF={n_sum:7d}/{target_n:<7d} ({pct:6.2f}%) [med={med_ms:.4f} ms]", flush=True)
        csv_rows.append(f"\"{label}\",{target_n},{s_sum},{n_sum},{pct:.4f},{med_ms:.6f}")

    # 1. Optique Adaptative Extreme ELT (2000 Hz, Multiplicite m=10 Double-Double 106-bit)
    def build_elt(nc):
        npad = nc + 1
        xr = np.ascontiguousarray(rng.uniform(0.55, 2.15, (npad, 1)))
        p = np.ascontiguousarray(np.column_stack([xr[:, 0], np.full(npad, 10.0)]))
        x0 = np.ascontiguousarray(xr + rng.choice([-1.0, 1.0], (npad, 1)) * rng.uniform(0.18, 0.35, (npad, 1)))
        s, o, t = exec_std_kernel("run_batch_mp_complex_cpp", 1, npad, 1, 2, p, x0, xr, 1e-16, 250)
        return s[:nc], o[:nc], t[:nc]

    # 2. Dynamique de Faisceau Synchrotron / CERN (IRK-4 Symplectique Haute Excentricite)
    def build_cern(nc):
        mu = np.ascontiguousarray(rng.uniform(0.95, 1.25, (nc, 1)))
        ecc = rng.uniform(0.88, 0.94, nc)
        r_ap = 1.25 * (1.0 + ecc)
        y0 = np.ascontiguousarray(np.column_stack([
            r_ap, np.zeros(nc), np.zeros(nc), np.sqrt(mu[:, 0] * (1.0 - ecc) / r_ap)
        ]))
        sok = np.zeros(nc, dtype=np.int32)
        nok = np.zeros(nc, dtype=np.int32)
        err = np.zeros(nc, dtype=np.float64)
        tms = np.zeros(nc, dtype=np.float64)
        lib.run_batch_irk4_cpp(
            1, nc, 2, 1,
            mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            100, 0.02,
            sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return sok, nok, tms

    # 3. Gravimetrie Quantique Atomes Froids (Interferometrie Ramsey-Borde 106-bit m=12)
    def build_grav(nc):
        npad = nc + 1
        xr = np.ascontiguousarray(rng.uniform(0.65, 2.35, (npad, 1)))
        p = np.ascontiguousarray(np.column_stack([xr[:, 0], np.full(npad, 12.0)]))
        x0 = np.ascontiguousarray(xr + rng.choice([-1.0, 1.0], (npad, 1)) * rng.uniform(0.20, 0.38, (npad, 1)))
        s, o, t = exec_std_kernel("run_batch_mp_complex_cpp", 1, npad, 1, 2, p, x0, xr, 1e-16, 280)
        return s[:nc], o[:nc], t[:nc]

    # 4. Metamateriaux & Capes Acoustiques (Westervelt Non-Lineaire Couple 96 noeuds, choc raide)
    def build_meta(nc):
        n_ac = 96
        pac = np.zeros((nc, 4 + n_ac))
        pac[:, 0] = ((n_ac + 1) ** 2) * 0.05
        pac[:, 1] = 18.0
        pac[:, 2] = 45.0
        pac[:, 3] = 60.0
        xra = rng.uniform(-0.85, 0.85, (nc, n_ac))
        pl = np.hstack([np.zeros((nc, 1)), xra[:, :-1]])
        pr = np.hstack([xra[:, 1:], np.zeros((nc, 1))])
        p2 = xra * xra
        pac[:, 4:] = pac[:, 0:1] * (2 * xra - pl - pr) + 18.0 * (1.0 + 45.0 * p2 / (1.0 + 0.5 * p2)) * xra + 60.0 * p2 * xra
        x0 = np.full((nc, n_ac), 4.5)
        return exec_std_kernel("run_batch_acoustics_cpp", 1, nc, n_ac, 4 + n_ac, pac, x0, xra, 1e-11, 55)

    # 5. Moteur-Fusee Detonation Rotative RDE (Cinetique Arrhenius Ultra-Raide 96 noeuds)
    def build_rde(nc):
        n_cn = 96
        pcn = np.zeros((nc, 4 + n_cn))
        yrc = rng.uniform(0.10, 1.85, (nc, n_cn))
        pl = np.hstack([np.zeros((nc, 1)), yrc[:, :-1]])
        pr = np.hstack([yrc[:, 1:], np.zeros((nc, 1))])
        pcn[:, 0] = ((n_cn + 1) ** 2) * 0.05
        pcn[:, 1] = 45.0
        pcn[:, 2] = 6.0
        pcn[:, 3] = 28.0
        pcn[:, 4:] = pcn[:, 0:1] * (2 * yrc - pl - pr) + 45.0 * (yrc + 6.0 * yrc * np.sqrt(yrc)) + 28.0 * (yrc ** 2)
        x0 = np.full((nc, n_cn), 8.0)
        return exec_std_kernel("run_batch_chem_nuclear_cpp", 3, nc, n_cn, 4 + n_cn, pcn, x0, yrc, 1e-11, 55)

    # 6. Imagerie Terahertz (THz) Multicouche (Maxwell Sature sinh(10u) 64 noeuds)
    def build_thz(nc):
        n = 64
        xr = rng.uniform(-0.85, 0.85, (nc, n))
        pxm = np.zeros((nc, 3 + n))
        pxm[:, 0] = (n + 1) ** 2
        pxm[:, 1] = 12.0
        pxm[:, 2] = 10.0
        pl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]])
        pr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
        pxm[:, 3:] = (2 * xr - pl - pr) * ((n + 1) ** 2) + 12.0 * np.sinh(10.0 * xr)
        x0 = np.full((nc, n), 3.5)
        return exec_std_kernel("run_batch_maxwell_cpp", 2, nc, n, 3 + n, pxm, x0, xr, 1e-11, 55)

    run_sector("[1/6] Optique Adaptative Extreme ELT (2000 Hz, m=10)", 2_000_000, 250_000, build_elt)
    run_sector("[2/6] Dynamique Faisceau Synchrotron / CERN (IRK-4)", 2_000_000, 200_000, build_cern)
    run_sector("[3/6] Gravimetrie Quantique Atomes Froids (m=12)", 2_000_000, 250_000, build_grav)
    run_sector("[4/6] Metamateriaux & Capes Acoustiques (Westervelt 96n)", 2_000_000, 200_000, build_meta)
    run_sector("[5/6] Moteur-Fusee Detonation Rotative RDE (96n)", 2_000_000, 200_000, build_rde)
    run_sector("[6/6] Imagerie Terahertz THz Multicouche (sinh 10u)", 2_000_000, 200_000, build_thz)

    assert 'scipy' not in sys.modules, "Violation 0 % SciPy !"
    elapsed = time.perf_counter() - t0_all
    sha_sig = digest.hexdigest()[:16]

    with open(CSV_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows) + "\n")

    print("=" * 118)
    print(f"BILAN DEMO 206 (v179.0) : Std={tot_std}/{tot_tests} ({100.0*tot_std/tot_tests:.2f}%) | NZF PRO={tot_nzf}/{tot_tests} ({100.0*tot_nzf/tot_tests:.4f}%)")
    print(f"Temps total C++ OpenMP  : {elapsed:.2f} s | SHA-256 : {sha_sig} | 0 % SciPy")
    print("=" * 118)


if __name__ == "__main__":
    run_demo_206()
