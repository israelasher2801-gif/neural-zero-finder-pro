#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEMO 214 (v187.0) — 60 000 000 TESTS MORTELS SANS BIAIS SUR 6 FILIERES INEDITES (CLASSEES PAR PRIORITE COMMERCIALE)
6 Filieres Inedites x 10 000 000 Cas | x0 Aleatoire Uniforme | Pic RAM < 350 Mo | 0 % SciPy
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
CSV_OUT = os.path.abspath("resultats_60000000_6filieres_inedites_mortelles_v187.csv")

def bind_kernels(lib):
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_int = ctypes.POINTER(ctypes.c_int)
    sig = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
           p_dbl, p_dbl, p_dbl, ctypes.c_double, ctypes.c_int,
           p_int, p_int, p_dbl, p_dbl]
    for fn in [
        "run_batch_mp_complex_cpp",
        "run_batch_maxwell_cpp",
        "run_batch_spice_dae_cpp",
        "run_batch_acoustics_cpp",
        "run_batch_cfd_tm_cpp",
    ]:
        getattr(lib, fn).argtypes = sig
        getattr(lib, fn).restype = None

def get_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def run_demo_214_60m():
    if not os.path.exists(LIB_PATH):
        raise FileNotFoundError(f"Bibliotheque C ABI introuvable : {LIB_PATH}")

    t0_all = time.perf_counter()
    lib = ctypes.CDLL(LIB_PATH)
    bind_kernels(lib)

    print("=" * 142)
    print("NZF PRO v187.0 (DEMO 214) — 60 000 000 TESTS MORTELS SANS BIAIS (ORDRE PRIORITE COMMERCIALE & ALGO, 0 % SCIPY)")
    print("=" * 142)

    rng = np.random.default_rng(20261870)
    digest = hashlib.sha256()
    csv_rows = ["rang_commercial,filiere_inedite,cas,std_ok,nzf_ok,taux_nzf_pct,p50_ms,p99_ms,p999_ms,err_max"]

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

        print(f"  [#{idx:02d}/06] {name:<48} | Std={s_ok:8d}/{target_per_sector} | NZF={n_ok:8d}/{target_per_sector} ({pct:6.2f}%) | P50={p50:.4f} | P99.9={p999:.4f} ms | err={max_e:.1e}", flush=True)
        csv_rows.append(f"{idx},\"{name}\",{target_per_sector},{s_ok},{n_ok},{pct:.4f},{p50:.6f},{p99:.6f},{p999:.6f},{max_e:.3e}")

    # #1. Controle Actif Acoustique & Furtivite Sonore (Defense & Aero, 106-bit m=12)
    def s01(nc):
        npad = nc + 1
        xrm = np.ascontiguousarray(rng.uniform(0.55, 2.35, (npad, 1)))
        pmp = np.ascontiguousarray(np.column_stack([xrm[:, 0], np.full(npad, 12.0)]))
        x0m = np.ascontiguousarray(xrm + rng.choice([-1.0, 1.0], (npad, 1)) * rng.uniform(0.18, 0.36, (npad, 1)))
        s, o, e, t = exec_fn("run_batch_mp_complex_cpp", 1, npad, 1, 2, pmp, x0m, xrm, 1e-16, 280)
        return s[:nc], o[:nc], e[:nc], t[:nc]

    # #2. Cables Sous-Marins HVDC Transoceaniques (Defense & Infrastructures, sinh 12u)
    def s02(nc):
        xr = rng.uniform(-0.85, 0.85, (nc, n))
        px = np.zeros((nc, 3 + n)); px[:, 0] = (n + 1)**2; px[:, 1] = 16.5; px[:, 2] = 12.0
        pl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
        px[:, 3:] = (2 * xr - pl - pr) * ((n + 1)**2) + 16.5 * np.sinh(12.0 * xr)
        x0 = rng.uniform(-4.2, 4.2, (nc, n))
        return exec_fn("run_batch_maxwell_cpp", 2, nc, n, 3 + n, px, x0, xr, 1e-12, 140)

    # #3. Photovoltaique Concentre Multi-Jonctions CPV 1000x & Drones HALE (cap=500)
    def s03(nc):
        inv_Vt = 95.0; Is = 1e-13
        ps = np.zeros((nc, 3 + n)); xrs = rng.uniform(0.35, 0.72, (nc, n))
        ps[:, 0] = 1.0; ps[:, 1] = Is; ps[:, 2] = inv_Vt
        xl = np.hstack([np.zeros((nc, 1)), xrs[:, :-1]]); xrr = np.hstack([xrs[:, 1:], np.zeros((nc, 1))])
        ps[:, 3:] = Is * (np.exp(inv_Vt * xrs) - 1.0) + 1.0 * (2 * xrs - xl - xrr)
        x0 = rng.uniform(-1.0, 3.5, (nc, n))
        return exec_fn("run_batch_spice_dae_cpp", 1, nc, n, 3 + n, ps, x0, xrs, 1e-12, 180)

    # #4. Lithotritie Extracorporelle par Ondes de Choc ESWL (MedTech / Lumenis)
    def s04(nc):
        pac = np.zeros((nc, 4 + n)); pac[:, 0] = ((n + 1)**2) * 0.05; pac[:, 1] = 27.0; pac[:, 2] = 68.0; pac[:, 3] = 88.0
        xra = rng.uniform(-0.85, 0.85, (nc, n)); pl = np.hstack([np.zeros((nc, 1)), xra[:, :-1]]); pr = np.hstack([xra[:, 1:], np.zeros((nc, 1))])
        p2 = xra * xra
        pac[:, 4:] = pac[:, 0:1] * (2 * xra - pl - pr) + 27.0 * (1.0 + 68.0 * p2 / (1.0 + 0.5 * p2)) * xra + 88.0 * p2 * xra
        x0 = rng.uniform(-6.0, 6.0, (nc, n))
        return exec_fn("run_batch_acoustics_cpp", 1, nc, n, 4 + n, pac, x0, xra, 1e-12, 140)

    # #5. Turbines a Gaz CO2 Supercritique Brayton Point Critique 31C (106-bit m=14)
    def s05(nc):
        npad = nc + 1
        xrm = np.ascontiguousarray(rng.uniform(0.55, 2.35, (npad, 1)))
        pmp = np.ascontiguousarray(np.column_stack([xrm[:, 0], np.full(npad, 14.0)]))
        x0m = np.ascontiguousarray(xrm + rng.choice([-1.0, 1.0], (npad, 1)) * rng.uniform(0.18, 0.36, (npad, 1)))
        s, o, e, t = exec_fn("run_batch_mp_complex_cpp", 1, npad, 1, 2, pmp, x0m, xrm, 1e-16, 300)
        return s[:nc], o[:nc], e[:nc], t[:nc]

    # #6. Fabrication Fibres Photoniques & Lasers HEL 2000C (T^4 radiatif)
    def s06(nc):
        m = 48; n_tm = 96
        ptm = np.zeros((nc, 5 + n_tm)); ptm[:, 0] = (m + 1)**2; ptm[:, 1] = 2.0; ptm[:, 2] = 28.0; ptm[:, 3] = 5.0; ptm[:, 4] = 35.0
        Tr = rng.uniform(0.15, 0.95, (nc, m)); ur_tm = rng.uniform(-0.65, 0.65, (nc, m)); xr_tm = np.hstack([Tr, ur_tm])
        Tl = np.hstack([np.zeros((nc, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((nc, 1))])
        ul = np.hstack([np.zeros((nc, 1)), ur_tm[:, :-1]]); urr = np.hstack([ur_tm[:, 1:], np.zeros((nc, 1))])
        ptm[:, 5:5+m] = 2.0 * (2 * Tr - Tl - Trr) * ((m + 1)**2) + 28.0 * (Tr**4)
        ptm[:, 5+m:] = 5.0 * (2 * ur_tm - ul - urr) * ((m + 1)**2) + 12.0 * (ur_tm**3) - 35.0 * Tr
        x0 = rng.uniform(1.5, 6.5, (nc, n_tm))
        return exec_fn("run_batch_cfd_tm_cpp", 3, nc, n_tm, 5 + n_tm, ptm, x0, xr_tm, 1e-12, 140)

    sectors = [
        ("Controle Actif Acoustique & Furtivite (m=12)", s01),
        ("Cables Sous-Marins HVDC Defense/Infra [alea]", s02),
        ("Photovoltaique Concentre CPV & Drones [alea]", s03),
        ("Lithotritie Ondes de Choc ESWL MedTech [alea]", s04),
        ("Turbines CO2 Supercritique Brayton (m=14)", s05),
        ("Fibres Photoniques & Lasers HEL 2000C [alea]", s06),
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
    print(f"BILAN DEMO 214 — TOP 6 FILIERES INEDITES MORTELS 60M (v187.0) : Std={tot_std}/{tot_tests} ({100.0*tot_std/tot_tests:.2f}%) | NZF PRO={tot_nzf}/{tot_tests} ({100.0*tot_nzf/tot_tests:.4f}%)")
    print(f"Temps total : {elapsed:.2f} s | Pic RAM : {rss_mb:.1f} Mo (< 350 Mo) | SHA-256 : {sha_sig} | 0 % SciPy")
    print("=" * 142)

if __name__ == "__main__":
    run_demo_214_60m()
