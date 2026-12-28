#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEMO 207 (v180.0) — MEGA-BANC 60 000 000 ULTRA-TUEURS SANS BIAIS SUR 6 NOUVELLES FILIERES INEDITES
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
CSV_OUT = os.path.abspath("resultats_60000000_new_frontiers_v180.csv")


def bind_kernels(lib):
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_int = ctypes.POINTER(ctypes.c_int)
    sig_std = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
               p_dbl, p_dbl, p_dbl, ctypes.c_double, ctypes.c_int,
               p_int, p_int, p_dbl, p_dbl]
    for fn in [
        "run_batch_maxwell_cpp",
        "run_batch_chem_nuclear_cpp",
        "run_batch_geophys_cpp",
        "run_batch_mech_cpp",
        "run_batch_acoustics_cpp",
    ]:
        getattr(lib, fn).argtypes = sig_std
        getattr(lib, fn).restype = None

    lib.run_batch_sparse_2d_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        p_dbl, p_dbl, p_dbl, ctypes.c_double, ctypes.c_int,
        p_int, p_int, p_dbl, p_dbl
    ]
    lib.run_batch_sparse_2d_cpp.restype = None


def run_demo_207():
    if not os.path.exists(LIB_PATH):
        raise FileNotFoundError(f"Bibliotheque C ABI introuvable : {LIB_PATH}")

    t0_all = time.perf_counter()
    lib = ctypes.CDLL(LIB_PATH)
    bind_kernels(lib)

    print("=" * 120)
    print("NZF PRO v180.0 (DEMO 207) — MEGA-BANC 60 000 000 ULTRA-TUEURS SANS BIAIS SUR 6 NOUVELLES FILIERES (0 % SCIPY)")
    print("=" * 120)

    rng = np.random.default_rng(2026180)
    digest = hashlib.sha256()
    csv_rows = ["filiere,tests_exact,std_ok,nzf_ok,taux_nzf_pct,mediane_ms"]

    tot_std = 0
    tot_nzf = 0
    tot_tests = 0

    def exec_std(fn_name, pid, nc, nv, stride, p, x0, xr, tol=1e-11, mit=60):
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
        print(f"  {label:<58} -> Std={s_sum:7d}/{target_n:<8d} | NZF={n_sum:8d}/{target_n:<8d} ({pct:6.2f}%) [med={med_ms:.4f} ms]", flush=True)
        csv_rows.append(f"\"{label}\",{target_n},{s_sum},{n_sum},{pct:.4f},{med_ms:.6f}")

    # 1. Propulsion Ionique & Effet Hall (Plasmas Satellites, sinh(12u), 96n)
    def build_hall(nc):
        n = 96
        xr = rng.uniform(-0.85, 0.85, (nc, n))
        pxm = np.zeros((nc, 3 + n))
        pxm[:, 0] = (n + 1) ** 2
        pxm[:, 1] = 15.0
        pxm[:, 2] = 12.0
        pl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]])
        pr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
        pxm[:, 3:] = (2 * xr - pl - pr) * ((n + 1) ** 2) + 15.0 * np.sinh(12.0 * xr)
        x0 = np.full((nc, n), 3.8)
        return exec_std("run_batch_maxwell_cpp", 2, nc, n, 3 + n, pxm, x0, xr, 1e-11, 95)

    # 2. Capture Directe Carbone DAC & Catalyse Supercritique (128n)
    def build_dac(nc):
        n = 128
        pcn = np.zeros((nc, 4 + n))
        yrc = rng.uniform(0.10, 1.95, (nc, n))
        pl = np.hstack([np.zeros((nc, 1)), yrc[:, :-1]])
        pr = np.hstack([yrc[:, 1:], np.zeros((nc, 1))])
        pcn[:, 0] = ((n + 1) ** 2) * 0.05
        pcn[:, 1] = 55.0
        pcn[:, 2] = 8.0
        pcn[:, 3] = 35.0
        pcn[:, 4:] = pcn[:, 0:1] * (2 * yrc - pl - pr) + 55.0 * (yrc + 8.0 * yrc * np.sqrt(yrc)) + 35.0 * (yrc ** 2)
        x0 = np.full((nc, n), 9.5)
        return exec_std("run_batch_chem_nuclear_cpp", 3, nc, n, 4 + n, pcn, x0, yrc, 1e-11, 95)

    # 3. Sismologie Active & Geothermie Profonde (Hardin-Drnevich 128n)
    def build_geo(nc):
        n = 128
        pgp = np.zeros((nc, 5 + n))
        urg = rng.uniform(-0.85, 0.85, (nc, n))
        ul = np.hstack([np.zeros((nc, 1)), urg[:, :-1]])
        urr = np.hstack([urg[:, 1:], np.zeros((nc, 1))])
        inv_h = float(n + 1)
        G_h = 2.0 * inv_h
        gl = (urg - ul) * inv_h
        gr = (urr - urg) * inv_h
        tl = G_h * gl / (1.0 + 18.0 * np.sqrt(gl * gl + 1e-10))
        tr = G_h * gr / (1.0 + 18.0 * np.sqrt(gr * gr + 1e-10))
        pgp[:, 0] = 22.0
        pgp[:, 1] = G_h
        pgp[:, 2] = inv_h
        pgp[:, 3] = 18.0
        pgp[:, 4] = 65.0
        pgp[:, 5:] = 22.0 * urg + (tl - tr) + 65.0 * (urg ** 3)
        x0 = np.full((nc, n), 5.0)
        return exec_std("run_batch_geophys_cpp", 2, nc, n, 5 + n, pgp, x0, urg, 1e-11, 60)

    # 4. Structures Morphing & Flambage Composite (Mecanique Non-Lineaire 96 DDL)
    def build_morph(nc):
        n = 96
        ur = rng.uniform(-0.85, 0.85, (nc, n))
        pm = np.zeros((nc, 4 + n))
        pm[:, 0] = (n + 1) ** 2
        pm[:, 1] = 1.0
        pm[:, 2] = 6.0
        pm[:, 3] = 45.0
        ul = np.hstack([np.zeros((nc, 1)), ur[:, :-1]])
        urr = np.hstack([ur[:, 1:], np.zeros((nc, 1))])
        pm[:, 4:] = (2 * ur - ul - urr) * ((n + 1) ** 2) - 6.0 * ur + 45.0 * (ur ** 3)
        x0 = np.full((nc, n), 4.8)
        return exec_std("run_batch_mech_cpp", 3, nc, n, 4 + n, pm, x0, ur, 1e-11, 95)

    # 5. Optique Non-Lineaire Femtoseconde & Solitons Kerr 3.2T (128n)
    def build_kerr(nc):
        n = 128
        pac = np.zeros((nc, 4 + n))
        pac[:, 0] = ((n + 1) ** 2) * 0.05
        pac[:, 1] = 22.0
        pac[:, 2] = 55.0
        pac[:, 3] = 75.0
        xra = rng.uniform(-0.85, 0.85, (nc, n))
        pl = np.hstack([np.zeros((nc, 1)), xra[:, :-1]])
        pr = np.hstack([xra[:, 1:], np.zeros((nc, 1))])
        p2 = xra * xra
        pac[:, 4:] = pac[:, 0:1] * (2 * xra - pl - pr) + 22.0 * (1.0 + 55.0 * p2 / (1.0 + 0.5 * p2)) * xra + 75.0 * p2 * xra
        x0 = np.full((nc, n), 5.2)
        return exec_std("run_batch_acoustics_cpp", 1, nc, n, 4 + n, pac, x0, xra, 1e-11, 95)

    # 6. Refroidissement Puces IA 3D-IC (Solveur Sparse 2D 32x32 = 1024n, exp(8u))
    def build_3dic(nc):
        n2 = 1024
        ur2 = rng.uniform(-0.65, 0.65, (nc, n2))
        p2d = np.zeros((nc, 3 + n2))
        p2d[:, 0] = 100.0
        p2d[:, 1] = 4.0
        p2d[:, 2] = 8.0
        u2 = ur2.reshape(nc, 32, 32)
        uw = np.concatenate([np.zeros((nc, 32, 1)), u2[:, :, :-1]], axis=2)
        ue = np.concatenate([u2[:, :, 1:], np.zeros((nc, 32, 1))], axis=2)
        us = np.concatenate([np.zeros((nc, 1, 32)), u2[:, :-1, :]], axis=1)
        un = np.concatenate([u2[:, 1:, :], np.zeros((nc, 1, 32))], axis=1)
        p2d[:, 3:] = (100.0 * (4 * u2 - uw - ue - us - un) + 4.0 * np.exp(8.0 * u2)).reshape(nc, n2)
        x0 = np.full((nc, n2), 3.0)
        s2 = np.zeros(nc, dtype=np.int32)
        o2 = np.zeros(nc, dtype=np.int32)
        e2 = np.zeros(nc, dtype=np.float64)
        t2 = np.zeros(nc, dtype=np.float64)
        lib.run_batch_sparse_2d_cpp(
            1, nc, 32, 32, 3 + n2,
            p2d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ur2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1e-10, 80,
            s2.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            o2.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            e2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            t2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return s2, o2, t2

    run_sector("[1/6] Propulsion Ionique & Effet Hall (sinh 12u, 96n)", 10_000_000, 250_000, build_hall)
    run_sector("[2/6] Capture Carbone DAC & Catalyse Supercritique (128n)", 10_000_000, 250_000, build_dac)
    run_sector("[3/6] Sismologie Active & Geothermie Profonde (128n)", 10_000_000, 250_000, build_geo)
    run_sector("[4/6] Structures Morphing & Flambage Composite (96 DDL)", 10_000_000, 250_000, build_morph)
    run_sector("[5/6] Optique Femtoseconde & Solitons Kerr 3.2T (128n)", 10_000_000, 250_000, build_kerr)
    run_sector("[6/6] Refroidissement Puces IA 3D-IC (Sparse 2D 1024n)", 2_000_000, 20_000, build_3dic)

    assert 'scipy' not in sys.modules, "Violation 0 % SciPy !"
    elapsed = time.perf_counter() - t0_all
    sha_sig = digest.hexdigest()[:16]

    with open(CSV_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows) + "\n")

    print("=" * 120)
    print(f"BILAN DEMO 207 (v180.0) : Std={tot_std}/{tot_tests} ({100.0*tot_std/tot_tests:.2f}%) | NZF PRO={tot_nzf}/{tot_tests} ({100.0*tot_nzf/tot_tests:.4f}%)")
    print(f"Temps total C++ OpenMP  : {elapsed:.2f} s | SHA-256 : {sha_sig} | 0 % SciPy")
    print("=" * 120)


if __name__ == "__main__":
    run_demo_207()
