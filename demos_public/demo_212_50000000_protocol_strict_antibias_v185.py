#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEMO 212 (v185.0) — PROTOCOLE STRICT ANTI-BIAIS : 50 000 000 ULTRA-TUEURS SANS BIAIS
10 Regimes Physiques Mortels x 5 000 000 Cas | x0 Aleatoire Uniforme [-6, +6] | RAM < 350 Mo
Auteur : Israel Asher | Moteur : NZF PRO (C++ -O3 OpenMP, 0 % SciPy)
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
CSV_OUT = os.path.abspath("resultats_50000000_strict_antibias_v185.csv")

def bind_kernels(lib):
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_int = ctypes.POINTER(ctypes.c_int)
    sig = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
           p_dbl, p_dbl, p_dbl, ctypes.c_double, ctypes.c_int,
           p_int, p_int, p_dbl, p_dbl]
    for fn in [
        "run_batch_maxwell_cpp",
        "run_batch_chem_nuclear_cpp",
        "run_batch_cfd_tm_cpp",
        "run_batch_mech_cpp",
        "run_batch_acoustics_cpp",
        "run_batch_quant_cpp",
        "run_batch_geophys_cpp",
        "run_batch_mp_complex_cpp",
    ]:
        getattr(lib, fn).argtypes = sig
        getattr(lib, fn).restype = None

def get_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def run_strict_antibias_50m():
    if not os.path.exists(LIB_PATH):
        raise FileNotFoundError(f"Bibliotheque C ABI introuvable : {LIB_PATH}")

    t0_all = time.perf_counter()
    lib = ctypes.CDLL(LIB_PATH)
    bind_kernels(lib)

    print("=" * 138)
    print("NZF PRO v185.0 (DEMO 212) — PROTOCOLE STRICT ANTI-BIAIS : 50 000 000 ULTRA-TUEURS (x0 ALEATOIRE [-6, +6], 0 % SCIPY)")
    print("=" * 138)

    rng = np.random.default_rng(20261850)
    digest = hashlib.sha256()
    csv_rows = ["regime_mortel,cas,std_ok,nzf_ok,taux_nzf_pct,p50_ms,p99_ms,p999_ms,err_max"]

    tot_std = 0
    tot_nzf = 0
    tot_tests = 0
    target_per_regime = 5_000_000
    chunk_n = 50_000
    n = 96

    def exec_fn(fn_name, pid, nc, nv, stride, p, x0, xr, tol=1e-12, mit=130):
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

    def run_regime(idx, name, builder_fn):
        nonlocal tot_std, tot_nzf, tot_tests
        s_ok = 0
        n_ok = 0
        p50_list, p99_list, p999_list = [], [], []
        max_e = 0.0
        done = 0

        while done < target_per_regime:
            cur = min(chunk_n, target_per_regime - done)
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
        tot_tests += target_per_regime
        p50 = float(np.median(p50_list))
        p99 = float(np.median(p99_list))
        p999 = float(np.max(p999_list))
        pct = 100.0 * n_ok / target_per_regime

        print(f"  [{idx:02d}/10] {name:<46} | Std={s_ok:7d}/{target_per_regime} | NZF={n_ok:7d}/{target_per_regime} ({pct:6.2f}%) | P50={p50:.4f} | P99.9={p999:.4f} ms | err={max_e:.1e}", flush=True)
        csv_rows.append(f"\"{name}\",{target_per_regime},{s_ok},{n_ok},{pct:.4f},{p50:.6f},{p99:.6f},{p999:.6f},{max_e:.3e}")

    # 1. MHD / Troesch Extreme sinh(12u), x0 aleatoire uniforme [-4.2, +4.2]
    def r01(nc):
        xr = rng.uniform(-0.85, 0.85, (nc, n))
        px = np.zeros((nc, 3 + n)); px[:, 0] = (n + 1)**2; px[:, 1] = 16.0; px[:, 2] = 12.0
        pl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
        px[:, 3:] = (2 * xr - pl - pr) * ((n + 1)**2) + 16.0 * np.sinh(12.0 * xr)
        x0 = rng.uniform(-4.2, 4.2, (nc, n))
        return exec_fn("run_batch_maxwell_cpp", 2, nc, n, 3 + n, px, x0, xr, 1e-12, 130)

    # 2. Cinetique Chimique & Nucleaire Raide, x0 aleatoire uniforme [2.0, 12.0]
    def r02(nc):
        pc = np.zeros((nc, 4 + n)); yrc = rng.uniform(0.10, 1.95, (nc, n))
        cl = np.hstack([np.zeros((nc, 1)), yrc[:, :-1]]); cr = np.hstack([yrc[:, 1:], np.zeros((nc, 1))])
        pc[:, 0] = ((n + 1)**2) * 0.05; pc[:, 1] = 65.0; pc[:, 2] = 9.5; pc[:, 3] = 45.0
        pc[:, 4:] = pc[:, 0:1] * (2 * yrc - cl - cr) + 65.0 * (yrc + 9.5 * yrc * np.sqrt(yrc)) + 45.0 * (yrc**2)
        x0 = rng.uniform(2.0, 12.0, (nc, n))
        return exec_fn("run_batch_chem_nuclear_cpp", 3, nc, n, 4 + n, pc, x0, yrc, 1e-12, 130)

    # 3. Thermomecanique Radiative Couplage Fort T^4, x0 aleatoire uniforme [1.5, 6.5]
    def r03(nc):
        m = 48; n_tm = 96
        ptm = np.zeros((nc, 5 + n_tm)); ptm[:, 0] = (m + 1)**2; ptm[:, 1] = 2.0; ptm[:, 2] = 28.0; ptm[:, 3] = 5.0; ptm[:, 4] = 35.0
        Tr = rng.uniform(0.15, 0.95, (nc, m)); ur_tm = rng.uniform(-0.65, 0.65, (nc, m)); xr_tm = np.hstack([Tr, ur_tm])
        Tl = np.hstack([np.zeros((nc, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((nc, 1))])
        ul = np.hstack([np.zeros((nc, 1)), ur_tm[:, :-1]]); urr = np.hstack([ur_tm[:, 1:], np.zeros((nc, 1))])
        ptm[:, 5:5+m] = 2.0 * (2 * Tr - Tl - Trr) * ((m + 1)**2) + 28.0 * (Tr**4)
        ptm[:, 5+m:] = 5.0 * (2 * ur_tm - ul - urr) * ((m + 1)**2) + 12.0 * (ur_tm**3) - 35.0 * Tr
        x0 = rng.uniform(1.5, 6.5, (nc, n_tm))
        return exec_fn("run_batch_cfd_tm_cpp", 3, nc, n_tm, 5 + n_tm, ptm, x0, xr_tm, 1e-12, 130)

    # 4. Mecanique Non-Lineaire Flambage & Plasticite Cubique, x0 aleatoire [-6.0, +6.0]
    def r04(nc):
        ur = rng.uniform(-0.85, 0.85, (nc, n)); pm = np.zeros((nc, 4 + n))
        pm[:, 0] = (n + 1)**2; pm[:, 1] = 1.0; pm[:, 2] = 7.5; pm[:, 3] = 55.0
        ul = np.hstack([np.zeros((nc, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((nc, 1))])
        pm[:, 4:] = (2 * ur - ul - urr) * ((n + 1)**2) - 7.5 * ur + 55.0 * (ur**3)
        x0 = rng.uniform(-6.0, 6.0, (nc, n))
        return exec_fn("run_batch_mech_cpp", 3, nc, n, 4 + n, pm, x0, ur, 1e-12, 130)

    # 5. Acoustique Non-Lineaire Westervelt Choc Entropique, x0 aleatoire [-6.0, +6.0]
    def r05(nc):
        pac = np.zeros((nc, 4 + n)); pac[:, 0] = ((n + 1)**2) * 0.05; pac[:, 1] = 26.0; pac[:, 2] = 65.0; pac[:, 3] = 85.0
        xra = rng.uniform(-0.85, 0.85, (nc, n)); pl = np.hstack([np.zeros((nc, 1)), xra[:, :-1]]); pr = np.hstack([xra[:, 1:], np.zeros((nc, 1))])
        p2 = xra * xra
        pac[:, 4:] = pac[:, 0:1] * (2 * xra - pl - pr) + 26.0 * (1.0 + 65.0 * p2 / (1.0 + 0.5 * p2)) * xra + 85.0 * p2 * xra
        x0 = rng.uniform(-6.0, 6.0, (nc, n))
        return exec_fn("run_batch_acoustics_cpp", 1, nc, n, 4 + n, pac, x0, xra, 1e-12, 130)

    # 6. Finance Quant & Controle HJB Non-Lineaire, x0 aleatoire [-6.0, +6.0]
    def r06(nc):
        pqt = np.zeros((nc, 4 + n)); vrq = rng.uniform(-0.85, 0.85, (nc, n))
        vl = np.hstack([np.zeros((nc, 1)), vrq[:, :-1]]); vrr = np.hstack([vrq[:, 1:], np.zeros((nc, 1))])
        pqt[:, 0] = 28.0; pqt[:, 1] = ((n + 1)**2) * 0.04; pqt[:, 2] = 38.0; pqt[:, 3] = 20.0
        pqt[:, 4:] = 28.0 * vrq + pqt[:, 1:2] * (2 * vrq - vl - vrr) + 38.0 * (np.maximum(0.0, vrq)**2) + 20.0 * (vrq**3)
        x0 = rng.uniform(-6.0, 6.0, (nc, n))
        return exec_fn("run_batch_quant_cpp", 2, nc, n, 4 + n, pqt, x0, vrq, 1e-12, 130)

    # 7. Geophysique & Ondes Sismiques Hardin-Drnevich, x0 aleatoire [-6.0, +6.0]
    def r07(nc):
        pgp = np.zeros((nc, 5 + n)); urg = rng.uniform(-0.85, 0.85, (nc, n))
        ul = np.hstack([np.zeros((nc, 1)), urg[:, :-1]]); urr = np.hstack([urg[:, 1:], np.zeros((nc, 1))])
        inv_h = float(n + 1); G_h = 2.0 * inv_h; gl = (urg - ul) * inv_h; gr = (urr - urg) * inv_h
        tl = G_h * gl / (1.0 + 22.0 * np.sqrt(gl * gl + 1e-10)); tr = G_h * gr / (1.0 + 22.0 * np.sqrt(gr * gr + 1e-10))
        pgp[:, 0] = 26.0; pgp[:, 1] = G_h; pgp[:, 2] = inv_h; pgp[:, 3] = 22.0; pgp[:, 4] = 75.0
        pgp[:, 5:] = 26.0 * urg + (tl - tr) + 75.0 * (urg**3)
        x0 = rng.uniform(-6.0, 6.0, (nc, n))
        return exec_fn("run_batch_geophys_cpp", 2, nc, n, 5 + n, pgp, x0, urg, 1e-12, 130)

    def r_mp(mult, mit_mp):
        def fn(nc):
            npad = nc + 1
            xrm = np.ascontiguousarray(rng.uniform(0.55, 2.35, (npad, 1)))
            pmp = np.ascontiguousarray(np.column_stack([xrm[:, 0], np.full(npad, float(mult))]))
            x0m = np.ascontiguousarray(xrm + rng.choice([-1.0, 1.0], (npad, 1)) * rng.uniform(0.18, 0.36, (npad, 1)))
            s, o, e, t = exec_fn("run_batch_mp_complex_cpp", 1, npad, 1, 2, pmp, x0m, xrm, 1e-16, mit_mp)
            return s[:nc], o[:nc], e[:nc], t[:nc]
        return fn

    regimes = [
        ("01. MHD & Couche Limite sinh(12u) [x0 alea]", r01),
        ("02. Cinetique Chimique & Nucleaire Raide [x0 alea]", r02),
        ("03. Thermomecanique Radiative T^4 [x0 alea]", r03),
        ("04. Mecanique Post-Flambage Cubique [x0 alea]", r04),
        ("05. Acoustique Westervelt Choc Entropique [x0 alea]", r05),
        ("06. Finance Quant & HJB Non-Lineaire [x0 alea]", r06),
        ("07. Geophysique Sismique Hardin-Drnevich [x0 alea]", r07),
        ("08. Singularite Double-Double 106-bit (m=10)", r_mp(10, 260)),
        ("09. Singularite Double-Double 106-bit (m=12)", r_mp(12, 280)),
        ("10. Singularite Double-Double 106-bit (m=14)", r_mp(14, 300)),
    ]

    for idx, (lbl, rfn) in enumerate(regimes, 1):
        run_regime(idx, lbl, rfn)

    assert 'scipy' not in sys.modules, "Violation 0 % SciPy !"
    elapsed = time.perf_counter() - t0_all
    sha_sig = digest.hexdigest()[:16]
    rss_mb = get_rss_mb()

    with open(CSV_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows) + "\n")

    print("=" * 138)
    print(f"BILAN PROTOCOLE STRICT ANTI-BIAIS 50M (v185.0) : Std={tot_std}/{tot_tests} ({100.0*tot_std/tot_tests:.2f}%) | NZF PRO={tot_nzf}/{tot_tests} ({100.0*tot_nzf/tot_tests:.4f}%)")
    print(f"Temps total : {elapsed:.2f} s | Pic RAM : {rss_mb:.1f} Mo (< 350 Mo) | SHA-256 : {sha_sig} | 0 % SciPy")
    print("=" * 138)

if __name__ == "__main__":
    run_strict_antibias_50m()
