#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEMO 208 (v181.0) — 30 000 000 ULTRA-TUEURS SANS BIAIS SUR 6 NOUVELLES FILIERES INEDITES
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
CSV_OUT = os.path.abspath("resultats_30000000_new_frontiers_v181.csv")

def bind_kernels(lib):
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_int = ctypes.POINTER(ctypes.c_int)
    sig_std = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
               p_dbl, p_dbl, p_dbl, ctypes.c_double, ctypes.c_int,
               p_int, p_int, p_dbl, p_dbl]
    for fn in [
        "run_batch_chem_nuclear_cpp",
        "run_batch_acoustics_cpp",
        "run_batch_maxwell_cpp",
        "run_batch_mech_cpp",
        "run_batch_spice_dae_cpp",
        "run_batch_cfd_tm_cpp",
    ]:
        getattr(lib, fn).argtypes = sig_std
        getattr(lib, fn).restype = None

def run_demo_208():
    if not os.path.exists(LIB_PATH):
        raise FileNotFoundError(f"Bibliotheque C ABI introuvable : {LIB_PATH}")

    t0_all = time.perf_counter()
    lib = ctypes.CDLL(LIB_PATH)
    bind_kernels(lib)

    print("=" * 120)
    print("NZF PRO v181.0 (DEMO 208) — 30 000 000 ULTRA-TUEURS SANS BIAIS SUR 6 NOUVELLES FILIERES INEDITES (0 % SCIPY)")
    print("=" * 120)

    rng = np.random.default_rng(2026181)
    digest = hashlib.sha256()
    csv_rows = ["filiere,tests_exact,std_ok,nzf_ok,taux_nzf_pct,mediane_ms"]

    tot_std = 0
    tot_nzf = 0
    tot_tests = 0

    def exec_std(fn_name, pid, nc, nv, stride, p, x0, xr, tol=1e-11, mit=95):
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

    # 1. Chimie en Flux & Microfluidique Supercritique (128n)
    def build_flow_chem(nc):
        n = 128
        pcn = np.zeros((nc, 4 + n))
        yrc = rng.uniform(0.10, 1.95, (nc, n))
        pl = np.hstack([np.zeros((nc, 1)), yrc[:, :-1]])
        pr = np.hstack([yrc[:, 1:], np.zeros((nc, 1))])
        pcn[:, 0] = ((n + 1) ** 2) * 0.05
        pcn[:, 1] = 60.0
        pcn[:, 2] = 9.0
        pcn[:, 3] = 40.0
        pcn[:, 4:] = pcn[:, 0:1] * (2 * yrc - pl - pr) + 60.0 * (yrc + 9.0 * yrc * np.sqrt(yrc)) + 40.0 * (yrc ** 2)
        x0 = np.full((nc, n), 9.5)
        return exec_std("run_batch_chem_nuclear_cpp", 3, nc, n, 4 + n, pcn, x0, yrc, 1e-11, 95)

    # 2. Bathymetrie Abyssale Multi-Faisceaux & Acoustique Profonde (128n)
    def build_bathy(nc):
        n = 128
        pac = np.zeros((nc, 4 + n))
        pac[:, 0] = ((n + 1) ** 2) * 0.05
        pac[:, 1] = 24.0
        pac[:, 2] = 60.0
        pac[:, 3] = 80.0
        xra = rng.uniform(-0.85, 0.85, (nc, n))
        pl = np.hstack([np.zeros((nc, 1)), xra[:, :-1]])
        pr = np.hstack([xra[:, 1:], np.zeros((nc, 1))])
        p2 = xra * xra
        pac[:, 4:] = pac[:, 0:1] * (2 * xra - pl - pr) + 24.0 * (1.0 + 60.0 * p2 / (1.0 + 0.5 * p2)) * xra + 80.0 * p2 * xra
        x0 = np.full((nc, n), 5.5)
        return exec_std("run_batch_acoustics_cpp", 1, nc, n, 4 + n, pac, x0, xra, 1e-11, 95)

    # 3. Arcs Electriques Haute Tension & Disjoncteurs THT (sinh 12u, 96n)
    def build_arc_tht(nc):
        n = 96
        xr = rng.uniform(-0.85, 0.85, (nc, n))
        pxm = np.zeros((nc, 3 + n))
        pxm[:, 0] = (n + 1) ** 2
        pxm[:, 1] = 16.0
        pxm[:, 2] = 12.0
        pl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]])
        pr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
        pxm[:, 3:] = (2 * xr - pl - pr) * ((n + 1) ** 2) + 16.0 * np.sinh(12.0 * xr)
        x0 = np.full((nc, n), 3.8)
        return exec_std("run_batch_maxwell_cpp", 2, nc, n, 3 + n, pxm, x0, xr, 1e-11, 100)

    # 4. Impression 3D Metallique Laser LPBF / SLM (Bain de fusion, 96 DDL)
    def build_lpbf(nc):
        n = 96
        ur = rng.uniform(-0.85, 0.85, (nc, n))
        pm = np.zeros((nc, 4 + n))
        pm[:, 0] = (n + 1) ** 2
        pm[:, 1] = 1.0
        pm[:, 2] = 7.0
        pm[:, 3] = 50.0
        ul = np.hstack([np.zeros((nc, 1)), ur[:, :-1]])
        urr = np.hstack([ur[:, 1:], np.zeros((nc, 1))])
        pm[:, 4:] = (2 * ur - ul - urr) * ((n + 1) ** 2) - 7.0 * ur + 50.0 * (ur ** 3)
        x0 = np.full((nc, n), 5.0)
        return exec_std("run_batch_mech_cpp", 3, nc, n, 4 + n, pm, x0, ur, 1e-11, 95)

    # 5. Electrolyseurs Hydrogene Vert PEM / SOEC (Butler-Volmer exp, 96n)
    def build_pem_h2(nc):
        n = 96
        inv_Vt = 38.68
        Is = 1e-12
        p = np.zeros((nc, 3 + n))
        x0 = np.full((nc, n), 2.4)
        xr = rng.uniform(14.0 / inv_Vt, 30.0 / inv_Vt, (nc, n))
        p[:, 0] = 1.0
        p[:, 1] = Is
        p[:, 2] = inv_Vt
        xl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]])
        xrr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
        p[:, 3:] = Is * (np.exp(inv_Vt * xr) - 1.0) + 1.0 * (2 * xr - xl - xrr)
        return exec_std("run_batch_spice_dae_cpp", 1, nc, n, 3 + n, p, x0, xr, 1e-11, 120)

    # 6. Rentree Atmospherique Capsules Spatiales & Bouclier Ablatif (T^4, 128n)
    def build_capsule(nc):
        m = 64
        n_tm = 128
        ptm = np.zeros((nc, 5 + n_tm))
        ptm[:, 0] = (m + 1) ** 2
        ptm[:, 1] = 2.0
        ptm[:, 2] = 24.0
        ptm[:, 3] = 5.0
        ptm[:, 4] = 32.0
        Tr = rng.uniform(0.15, 0.95, (nc, m))
        ur_tm = rng.uniform(-0.65, 0.65, (nc, m))
        xr_tm = np.hstack([Tr, ur_tm])
        Tl = np.hstack([np.zeros((nc, 1)), Tr[:, :-1]])
        Trr = np.hstack([Tr[:, 1:], np.zeros((nc, 1))])
        ul = np.hstack([np.zeros((nc, 1)), ur_tm[:, :-1]])
        urr = np.hstack([ur_tm[:, 1:], np.zeros((nc, 1))])
        ptm[:, 5:5 + m] = 2.0 * (2 * Tr - Tl - Trr) * ((m + 1) ** 2) + 24.0 * (Tr ** 4)
        ptm[:, 5 + m:] = 5.0 * (2 * ur_tm - ul - urr) * ((m + 1) ** 2) + 12.0 * (ur_tm ** 3) - 32.0 * Tr
        x0 = np.full((nc, n_tm), 4.2)
        return exec_std("run_batch_cfd_tm_cpp", 3, nc, n_tm, 5 + n_tm, ptm, x0, xr_tm, 1e-11, 95)

    run_sector("[1/6] Chimie en Flux & Microfluidique Supercritique (128n)", 5_000_000, 250_000, build_flow_chem)
    run_sector("[2/6] Bathymetrie Abyssale Multi-Faisceaux (128n)", 5_000_000, 250_000, build_bathy)
    run_sector("[3/6] Arcs Electriques THT & Disjoncteurs 100kA (96n)", 5_000_000, 250_000, build_arc_tht)
    run_sector("[4/6] Impression 3D Metallique Laser LPBF / SLM (96 DDL)", 5_000_000, 250_000, build_lpbf)
    run_sector("[5/6] Electrolyseurs Hydrogene Vert PEM / SOEC (96n)", 5_000_000, 250_000, build_pem_h2)
    run_sector("[6/6] Rentree Capsules Spatiales & Bouclier Ablatif (128)", 5_000_000, 250_000, build_capsule)

    assert 'scipy' not in sys.modules, "Violation 0 % SciPy !"
    elapsed = time.perf_counter() - t0_all
    sha_sig = digest.hexdigest()[:16]

    with open(CSV_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows) + "\n")

    print("=" * 120)
    print(f"BILAN DEMO 208 (v181.0) : Std={tot_std}/{tot_tests} ({100.0*tot_std/tot_tests:.2f}%) | NZF PRO={tot_nzf}/{tot_tests} ({100.0*tot_nzf/tot_tests:.4f}%)")
    print(f"Temps total C++ OpenMP  : {elapsed:.2f} s | SHA-256 : {sha_sig} | 0 % SciPy")
    print("=" * 120)

if __name__ == "__main__":
    run_demo_208()
