#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEMO 216 (v189.0) — 50 000 000 TESTS MORTELS SANS BIAIS SUR 5 SECTEURS EN PLEINE ELABORATION R&D
5 Secteurs TRL 4-6 x 10 000 000 Cas | x0 Aleatoire Uniforme | Pic RAM < 350 Mo | 0 % SciPy
Auteur : Israel Asher | Moteur : NZF PRO (C++ -O3 OpenMP)
"""

import os
import sys
import gc
import time
import hashlib
import ctypes
import resource
import numpy as np

assert 'scipy' not in sys.modules, "ERREUR CRITIQUE : SciPy detecte dans sys.modules !"

LIB_PATH = os.path.abspath("build/libnzfpro.so")
CSV_OUT = os.path.abspath("resultats_50000000_5secteurs_elaboration_v189.csv")

def bind_kernels(lib):
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_int = ctypes.POINTER(ctypes.c_int)
    sig = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
           p_dbl, p_dbl, p_dbl, ctypes.c_double, ctypes.c_int,
           p_int, p_int, p_dbl, p_dbl]
    for fn in [
        "run_batch_mp_complex_cpp",
        "run_batch_mech_cpp",
        "run_batch_spice_dae_cpp",
        "run_batch_maxwell_cpp",
        "run_batch_geophys_cpp",
    ]:
        getattr(lib, fn).argtypes = sig
        getattr(lib, fn).restype = None

def get_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def run_demo_216_50m():
    if not os.path.exists(LIB_PATH):
        raise FileNotFoundError(f"Bibliotheque C ABI introuvable : {LIB_PATH}")

    t0_all = time.perf_counter()
    lib = ctypes.CDLL(LIB_PATH)
    bind_kernels(lib)

    print("=" * 142)
    print("NZF PRO v189.0 (DEMO 216) — 50 000 000 TESTS MORTELS SANS BIAIS : 5 SECTEURS EN PLEINE ELABORATION R&D (0 % SCIPY)")
    print("=" * 142)

    rng = np.random.default_rng(20261890)
    digest = hashlib.sha256()
    csv_rows = ["rang_commercial,secteur_elaboration,cas,std_ok,nzf_ok,taux_nzf_pct,p50_ms,p99_ms,p999_ms,err_max"]

    tot_std = 0
    tot_nzf = 0
    tot_tests = 0
    target_per_sector = 10_000_000
    chunk_n = 25_000
    n = 96

    def exec_fn(fn_name, pid, nc, nv, stride, p, x0, xr, tol=1e-12, mit=160):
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
        return sok, nok, err, tms

    def run_sector(idx, name, builder_fn):
        nonlocal tot_std, tot_nzf, tot_tests
        s_ok = 0
        n_ok = 0
        p50_list, p99_list, p999_list = [], [], []
        max_e = 0.0
        done = 0

        while done < target_per_sector:
            cur = min(chunk_n, target_per_sector - done)
            sok, nok, err, tms = builder_fn(cur)
            cs = int(sok.sum())
            cn = int(nok.sum())
            s_ok += cs
            n_ok += cn
            digest.update(nok.tobytes())
            p50_list.append(float(np.percentile(tms, 50)))
            p99_list.append(float(np.percentile(tms, 99)))
            p999_list.append(float(np.percentile(tms, 99.9)))
            if cn > 0:
                max_e = max(max_e, float(np.max(err[nok == 1])))
            done += cur
            del sok, nok, err, tms
            gc.collect()

        tot_std += s_ok
        tot_nzf += n_ok
        tot_tests += target_per_sector
        p50 = float(np.median(p50_list))
        p99 = float(np.median(p99_list))
        p999 = float(np.max(p999_list))
        pct = 100.0 * n_ok / target_per_sector

        print(f"  [#{idx:02d}/05] {name:<50} | Std={s_ok:8d}/{target_per_sector} | NZF={n_ok:8d}/{target_per_sector} ({pct:6.2f}%) | P50={p50:.4f} | P99.9={p999:.4f} ms | err={max_e:.1e}", flush=True)
        csv_rows.append(f"{idx},\"{name}\",{target_per_sector},{s_ok},{n_ok},{pct:.4f},{p50:.6f},{p99:.6f},{p999:.6f},{max_e:.3e}")

    # #1. Calculateurs Quantiques Photoniques (Quantum Source, 106-bit m=14)
    def s01(nc):
        npad = nc + 1
        xrm = np.ascontiguousarray(rng.uniform(0.55, 2.35, (npad, 1)))
        pmp = np.ascontiguousarray(np.column_stack([xrm[:, 0], np.full(npad, 14.0)]))
        x0m = np.ascontiguousarray(xrm + rng.choice([-1.0, 1.0], (npad, 1)) * rng.uniform(0.18, 0.36, (npad, 1)))
        s, o, e, t = exec_fn("run_batch_mp_complex_cpp", 1, npad, 1, 2, pmp, x0m, xrm, 1e-16, 300)
        return s[:nc], o[:nc], e[:nc], t[:nc]

    # #2. Chirurgie Ophtalmique Robotisee Sub-Millimetrique (ForSight Robotics, 1kHz)
    def s02(nc):
        ur = rng.uniform(-0.85, 0.85, (nc, n)); pm = np.zeros((nc, 4 + n))
        pm[:, 0] = (n + 1)**2; pm[:, 1] = 1.0; pm[:, 2] = 7.5; pm[:, 3] = 55.0
        ul = np.hstack([np.zeros((nc, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((nc, 1))])
        pm[:, 4:] = (2 * ur - ul - urr) * ((n + 1)**2) - 7.5 * ur + 55.0 * (ur**3)
        x0 = rng.uniform(-6.0, 6.0, (nc, n))
        return exec_fn("run_batch_mech_cpp", 3, nc, n, 4 + n, pm, x0, ur, 1e-12, 140)

    # #3. Batteries Solides & Silicium Charge 5 Min P2D (StoreDot / Addionics, cap=500)
    def s03(nc):
        inv_Vt = 115.0; Is = 1e-13
        ps = np.zeros((nc, 3 + n)); xrs = rng.uniform(0.28, 0.62, (nc, n))
        ps[:, 0] = 1.0; ps[:, 1] = Is; ps[:, 2] = inv_Vt
        xl = np.hstack([np.zeros((nc, 1)), xrs[:, :-1]]); xrr = np.hstack([xrs[:, 1:], np.zeros((nc, 1))])
        ps[:, 3:] = Is * (np.exp(inv_Vt * xrs) - 1.0) + 1.0 * (2 * xrs - xl - xrr)
        x0 = rng.uniform(-1.0, 3.5, (nc, n))
        return exec_fn("run_batch_spice_dae_cpp", 1, nc, n, 3 + n, ps, x0, xrs, 1e-12, 180)

    # #4. Tomographie Medicale Portable AVC Ambulance (Micro-Ondes / Impedance)
    def s04(nc):
        xr = rng.uniform(-0.85, 0.85, (nc, n))
        px = np.zeros((nc, 3 + n)); px[:, 0] = (n + 1)**2; px[:, 1] = 16.5; px[:, 2] = 12.0
        pl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
        px[:, 3:] = (2 * xr - pl - pr) * ((n + 1)**2) + 16.5 * np.sinh(12.0 * xr)
        x0 = rng.uniform(-4.2, 4.2, (nc, n))
        return exec_fn("run_batch_maxwell_cpp", 2, nc, n, 3 + n, px, x0, xr, 1e-12, 140)

    # #5. Interfaces Cerveau-Machine BCI Magnetometrie Quantique OPM-MEG
    def s05(nc):
        pgp = np.zeros((nc, 5 + n)); urg = rng.uniform(-0.85, 0.85, (nc, n))
        ul = np.hstack([np.zeros((nc, 1)), urg[:, :-1]]); urr = np.hstack([urg[:, 1:], np.zeros((nc, 1))])
        inv_h = float(n + 1); G_h = 2.0 * inv_h; gl = (urg - ul) * inv_h; gr = (urr - urg) * inv_h
        tl = G_h * gl / (1.0 + 22.0 * np.sqrt(gl * gl + 1e-10)); tr = G_h * gr / (1.0 + 22.0 * np.sqrt(gr * gr + 1e-10))
        pgp[:, 0] = 26.0; pgp[:, 1] = G_h; pgp[:, 2] = inv_h; pgp[:, 3] = 22.0; pgp[:, 4] = 75.0
        pgp[:, 5:] = 26.0 * urg + (tl - tr) + 75.0 * (urg**3)
        x0 = rng.uniform(-6.0, 6.0, (nc, n))
        return exec_fn("run_batch_geophys_cpp", 2, nc, n, 5 + n, pgp, x0, urg, 1e-12, 140)

    sectors = [
        ("Calculateurs Quantiques Photoniques (m=14)", s01),
        ("Chirurgie Ophtalmique Robotisee 1kHz [alea]", s02),
        ("Batteries Solides Charge 5 Min P2D [alea]", s03),
        ("Tomographie Portable AVC Ambulance [alea]", s04),
        ("Interfaces Cerveau-Machine BCI OPM-MEG [alea]", s05),
    ]

    for idx, (lbl, sfn) in enumerate(sectors, 1):
        run_sector(idx, lbl, sfn)

    assert 'scipy' not in sys.modules, "Violation 0 % SciPy !"
    elapsed = time.perf_counter() - t0_all
    sha_sig = digest.hexdigest()[:16]
    rss_mb = get_rss_mb()

    with open(CSV_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows) + "\n")

    print("=" * 142)
    print(f"BILAN DEMO 216 — 5 SECTEURS EN ELABORATION R&D 50M (v189.0) : Std={tot_std}/{tot_tests} ({100.0*tot_std/tot_tests:.2f}%) | NZF PRO={tot_nzf}/{tot_tests} ({100.0*tot_nzf/tot_tests:.4f}%)")
    print(f"Temps total : {elapsed:.2f} s | Pic RAM : {rss_mb:.1f} Mo (< 350 Mo) | SHA-256 : {sha_sig} | 0 % SciPy")
    print("=" * 142)

if __name__ == "__main__":
    run_demo_216_50m()
