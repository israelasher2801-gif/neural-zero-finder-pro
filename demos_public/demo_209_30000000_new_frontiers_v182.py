#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEMO 209 (v182.0) — 30 000 000 ULTRA-TUEURS SANS BIAIS SUR 6 NOUVELLES FILIERES INEDITES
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
CSV_OUT = os.path.abspath("resultats_30000000_new_frontiers_v182.csv")

def bind_kernels(lib):
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_int = ctypes.POINTER(ctypes.c_int)
    sig_std = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
               p_dbl, p_dbl, p_dbl, ctypes.c_double, ctypes.c_int,
               p_int, p_int, p_dbl, p_dbl]
    for fn in [
        "run_batch_cfd_tm_cpp",
        "run_batch_maxwell_cpp",
        "run_batch_geophys_cpp",
        "run_batch_mp_complex_cpp",
        "run_batch_acoustics_cpp",
        "run_batch_quant_cpp",
    ]:
        getattr(lib, fn).argtypes = sig_std
        getattr(lib, fn).restype = None

def run_demo_209():
    if not os.path.exists(LIB_PATH):
        raise FileNotFoundError(f"Bibliotheque C ABI introuvable : {LIB_PATH}")

    t0_all = time.perf_counter()
    lib = ctypes.CDLL(LIB_PATH)
    bind_kernels(lib)

    print("=" * 120)
    print("NZF PRO v182.0 (DEMO 209) — 30 000 000 ULTRA-TUEURS SANS BIAIS SUR 6 NOUVELLES FILIERES INEDITES (0 % SCIPY)")
    print("=" * 120)

    rng = np.random.default_rng(2026182)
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

    # 1. Dessalement Osmose Inverse Haute Pression & Membranes (128n)
    def build_desal(nc):
        m = 64
        n_tm = 128
        ptm = np.zeros((nc, 5 + n_tm))
        ptm[:, 0] = (m + 1) ** 2
        ptm[:, 1] = 2.0
        ptm[:, 2] = 26.0
        ptm[:, 3] = 5.0
        ptm[:, 4] = 34.0
        Tr = rng.uniform(0.15, 0.95, (nc, m))
        ur_tm = rng.uniform(-0.65, 0.65, (nc, m))
        xr_tm = np.hstack([Tr, ur_tm])
        Tl = np.hstack([np.zeros((nc, 1)), Tr[:, :-1]])
        Trr = np.hstack([Tr[:, 1:], np.zeros((nc, 1))])
        ul = np.hstack([np.zeros((nc, 1)), ur_tm[:, :-1]])
        urr = np.hstack([ur_tm[:, 1:], np.zeros((nc, 1))])
        ptm[:, 5:5 + m] = 2.0 * (2 * Tr - Tl - Trr) * ((m + 1) ** 2) + 26.0 * (Tr ** 4)
        ptm[:, 5 + m:] = 5.0 * (2 * ur_tm - ul - urr) * ((m + 1) ** 2) + 12.0 * (ur_tm ** 3) - 34.0 * Tr
        x0 = np.full((nc, n_tm), 4.4)
        return exec_std("run_batch_cfd_tm_cpp", 3, nc, n_tm, 5 + n_tm, ptm, x0, xr_tm, 1e-11, 95)

    # 2. Controle Non-Destructif Courants de Foucault Impulsifs (sinh 12u, 96n)
    def build_eddy(nc):
        n = 96
        xr = rng.uniform(-0.85, 0.85, (nc, n))
        pxm = np.zeros((nc, 3 + n))
        pxm[:, 0] = (n + 1) ** 2
        pxm[:, 1] = 17.0
        pxm[:, 2] = 12.0
        pl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]])
        pr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
        pxm[:, 3:] = (2 * xr - pl - pr) * ((n + 1) ** 2) + 17.0 * np.sinh(12.0 * xr)
        x0 = np.full((nc, n), 3.8)
        return exec_std("run_batch_maxwell_cpp", 2, nc, n, 3 + n, pxm, x0, xr, 1e-11, 100)

    # 3. Sismologie Volcanique & Intrusion Magmatique (Hardin-Drnevich 128n)
    def build_volcano(nc):
        n = 128
        pgp = np.zeros((nc, 5 + n))
        urg = rng.uniform(-0.85, 0.85, (nc, n))
        ul = np.hstack([np.zeros((nc, 1)), urg[:, :-1]])
        urr = np.hstack([urg[:, 1:], np.zeros((nc, 1))])
        inv_h = float(n + 1)
        G_h = 2.0 * inv_h
        gl = (urg - ul) * inv_h
        gr = (urr - urg) * inv_h
        tl = G_h * gl / (1.0 + 20.0 * np.sqrt(gl * gl + 1e-10))
        tr = G_h * gr / (1.0 + 20.0 * np.sqrt(gr * gr + 1e-10))
        pgp[:, 0] = 24.0
        pgp[:, 1] = G_h
        pgp[:, 2] = inv_h
        pgp[:, 3] = 20.0
        pgp[:, 4] = 70.0
        pgp[:, 5:] = 24.0 * urg + (tl - tr) + 70.0 * (urg ** 3)
        x0 = np.full((nc, n), 5.2)
        return exec_std("run_batch_geophys_cpp", 2, nc, n, 5 + n, pgp, x0, urg, 1e-11, 95)

    # 4. Optique X Extreme (EUV / Synchrotron) & Miroirs Piezo (106-bit m=14)
    def build_euv_x(nc):
        npad = nc + 1
        xr = np.ascontiguousarray(rng.uniform(0.60, 2.25, (npad, 1)))
        p = np.ascontiguousarray(np.column_stack([xr[:, 0], np.full(npad, 14.0)]))
        x0 = np.ascontiguousarray(xr + rng.choice([-1.0, 1.0], (npad, 1)) * rng.uniform(0.18, 0.34, (npad, 1)))
        s, o, t = exec_std("run_batch_mp_complex_cpp", 1, npad, 1, 2, p, x0, xr, 1e-16, 300)
        return s[:nc], o[:nc], t[:nc]

    # 5. Bio-Impression 3D Tissulaire & Rheologie Hydrogels (128n)
    def build_bioprint(nc):
        n = 128
        pac = np.zeros((nc, 4 + n))
        pac[:, 0] = ((n + 1) ** 2) * 0.05
        pac[:, 1] = 25.0
        pac[:, 2] = 65.0
        pac[:, 3] = 85.0
        xra = rng.uniform(-0.85, 0.85, (nc, n))
        pl = np.hstack([np.zeros((nc, 1)), xra[:, :-1]])
        pr = np.hstack([xra[:, 1:], np.zeros((nc, 1))])
        p2 = xra * xra
        pac[:, 4:] = pac[:, 0:1] * (2 * xra - pl - pr) + 25.0 * (1.0 + 65.0 * p2 / (1.0 + 0.5 * p2)) * xra + 85.0 * p2 * xra
        x0 = np.full((nc, n), 5.5)
        return exec_std("run_batch_acoustics_cpp", 1, nc, n, 4 + n, pac, x0, xra, 1e-11, 95)

    # 6. Stabilite Dynamique Reseaux 100 % Onduleurs Grid-Forming (128n)
    def build_grid_inv(nc):
        n_qt = 128
        pqt = np.zeros((nc, 4 + n_qt))
        vrq = rng.uniform(-0.85, 0.85, (nc, n_qt))
        vl = np.hstack([np.zeros((nc, 1)), vrq[:, :-1]])
        vrr = np.hstack([vrq[:, 1:], np.zeros((nc, 1))])
        pqt[:, 0] = 25.0
        pqt[:, 1] = ((n_qt + 1) ** 2) * 0.04
        pqt[:, 2] = 35.0
        pqt[:, 3] = 18.0
        pqt[:, 4:] = 25.0 * vrq + pqt[:, 1:2] * (2 * vrq - vl - vrr) + 35.0 * (np.maximum(0.0, vrq) ** 2) + 18.0 * (vrq ** 3)
        x0 = np.full((nc, n_qt), 5.0)
        return exec_std("run_batch_quant_cpp", 2, nc, n_qt, 4 + n_qt, pqt, x0, vrq, 1e-11, 95)

    run_sector("[1/6] Dessalement Osmose Inverse & Membranes (128n)", 5_000_000, 250_000, build_desal)
    run_sector("[2/6] Courants de Foucault Impulsifs Titane (96n)", 5_000_000, 250_000, build_eddy)
    run_sector("[3/6] Sismologie Volcanique & Intrusion Magma (128n)", 5_000_000, 250_000, build_volcano)
    run_sector("[4/6] Optique X Extreme EUV & Miroirs Piezo (m=14)", 5_000_000, 250_000, build_euv_x)
    run_sector("[5/6] Bio-Impression 3D & Rheologie Hydrogels (128n)", 5_000_000, 250_000, build_bioprint)
    run_sector("[6/6] Reseaux Electriques 100 % Onduleurs Grid-Forming", 5_000_000, 250_000, build_grid_inv)

    assert 'scipy' not in sys.modules, "Violation 0 % SciPy !"
    elapsed = time.perf_counter() - t0_all
    sha_sig = digest.hexdigest()[:16]

    with open(CSV_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows) + "\n")

    print("=" * 120)
    print(f"BILAN DEMO 209 (v182.0) : Std={tot_std}/{tot_tests} ({100.0*tot_std/tot_tests:.2f}%) | NZF PRO={tot_nzf}/{tot_tests} ({100.0*tot_nzf/tot_tests:.4f}%)")
    print(f"Temps total C++ OpenMP  : {elapsed:.2f} s | SHA-256 : {sha_sig} | 0 % SciPy")
    print("=" * 120)

if __name__ == "__main__":
    run_demo_209()
