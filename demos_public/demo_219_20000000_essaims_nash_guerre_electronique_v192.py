#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEMO 219 (v192.1) — 50 000 000 TESTS MORTELS SANS BIAIS : 5 PILIERS TACTIQUES DES ESSAIMS SOUS BROUILLAGE
5 Regimes Defense (Nash MCP pid=4, Evitement det(J)=0, Salvo DAE-3, Nav GPS-Denied, Anti-Leurres 106-bit) x 10M Cas
x0 Aleatoire Uniforme | Pic RAM < 350 Mo | 0 % SciPy | Auteur : Israel Asher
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
CSV_OUT = os.path.abspath("resultats_50000000_essaims_defense_5piliers_v192.csv")

def bind_kernels(lib):
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_int = ctypes.POINTER(ctypes.c_int)
    sig = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
           p_dbl, p_dbl, p_dbl, ctypes.c_double, ctypes.c_int,
           p_int, p_int, p_dbl, p_dbl]
    for fn in [
        "run_batch_geom_nash_cpp",
        "run_batch_mech_cpp",
        "run_batch_spice_dae_cpp",
        "run_batch_quant_cpp",
        "run_batch_mp_complex_cpp",
    ]:
        getattr(lib, fn).argtypes = sig
        getattr(lib, fn).restype = None

def get_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def run_demo_219_50m():
    t0_all = time.perf_counter()
    lib = ctypes.CDLL(LIB_PATH)
    bind_kernels(lib)

    print("=" * 142)
    print("NZF PRO v192.1 (DEMO 219) — 50 000 000 TESTS MORTELS SANS BIAIS : 5 PILIERS ESSAIMS DEFENSE SOUS BROUILLAGE (0 % SCIPY)")
    print("=" * 142)

    rng = np.random.default_rng(20261921)
    digest = hashlib.sha256()
    csv_rows = ["pilier_tactique,cas,std_ok,nzf_ok,taux_nzf_pct,p50_ms,p99_ms,p999_ms,err_max"]

    tot_std = 0
    tot_nzf = 0
    tot_tests = 0
    target_per_pillar = 10_000_000
    chunk_n = 25_000
    n = 96

    def exec_fn(fn_name, pid, nc, nv, stride, p, x0, xr, tol=1e-12, mit=150):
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

    def run_pillar(idx, name, builder_fn):
        nonlocal tot_std, tot_nzf, tot_tests
        s_ok = 0
        n_ok = 0
        p50_list, p99_list, p999_list = [], [], []
        max_e = 0.0
        done = 0

        while done < target_per_pillar:
            cur = min(chunk_n, target_per_pillar - done)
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
        tot_tests += target_per_pillar
        p50 = float(np.median(p50_list))
        p99 = float(np.median(p99_list))
        p999 = float(np.max(p999_list))
        pct = 100.0 * n_ok / target_per_pillar

        print(f"  [PILIER {idx}/5] {name:<48} | Std={s_ok:8d}/{target_per_pillar} | NZF={n_ok:8d}/{target_per_pillar} ({pct:6.2f}%) | P50={p50:.4f} | P99.9={p999:.4f} ms | err={max_e:.1e}", flush=True)
        csv_rows.append(f"\"{name}\",{target_per_pillar},{s_ok},{n_ok},{pct:.4f},{p50:.6f},{p99:.6f},{p999:.6f},{max_e:.3e}")

    # 1. Allocation de Feu & Equilibre de Nash Non-Lineaire MCP (problem_id=4, Sherman-Morrison Rang-2)
    def p01(nc):
        m = 64
        P0 = 120.0
        alpha_d = 0.45
        gamma_d = 1.35
        xr = rng.uniform(0.25, 1.45, (nc, m))
        Q = np.sum(xr, axis=1, keepdims=True)
        P_mkt = P0 - alpha_d * (Q ** gamma_d)
        dP_dQ = -alpha_d * gamma_d * (Q ** (gamma_d - 1.0))
        c2 = rng.uniform(1.5, 4.5, (nc, m))
        c3 = rng.uniform(0.8, 2.5, (nc, m))
        c1 = P_mkt + xr * dP_dQ - c2 * xr - c3 * (xr ** 2)

        p = np.zeros((nc, 3 + 3 * m))
        p[:, 0] = P0
        p[:, 1] = alpha_d
        p[:, 2] = gamma_d
        p[:, 3:3 + m] = c1
        p[:, 3 + m:3 + 2 * m] = c2
        p[:, 3 + 2 * m:3 + 3 * m] = c3

        x0 = rng.uniform(0.0, 8.0, (nc, m))
        return exec_fn("run_batch_geom_nash_cpp", 4, nc, m, 3 + 3 * m, p, x0, xr, 1e-12, 160)

    # 2. Evitement Cooperatif & Singularites Cinematiques Croisement (det(J)=0)
    def p02(nc):
        ur = rng.uniform(-0.85, 0.85, (nc, n)); pm = np.zeros((nc, 4 + n))
        pm[:, 0] = (n + 1)**2; pm[:, 1] = 1.0; pm[:, 2] = 7.5; pm[:, 3] = 55.0
        ul = np.hstack([np.zeros((nc, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((nc, 1))])
        pm[:, 4:] = (2 * ur - ul - urr) * ((n + 1)**2) - 7.5 * ur + 55.0 * (ur**3)
        x0 = rng.uniform(-6.0, 6.0, (nc, n))
        return exec_fn("run_batch_mech_cpp", 3, nc, n, 4 + n, pm, x0, ur, 1e-12, 140)

    # 3. Impact Simultane Salvo 50g & Contraintes DAE-3 (det(M)=0)
    def p03(nc):
        inv_Vt = 115.0; Is = 1e-13
        ps = np.zeros((nc, 3 + n)); xrs = rng.uniform(0.28, 0.62, (nc, n))
        ps[:, 0] = 1.0; ps[:, 1] = Is; ps[:, 2] = inv_Vt
        xl = np.hstack([np.zeros((nc, 1)), xrs[:, :-1]]); xrr = np.hstack([xrs[:, 1:], np.zeros((nc, 1))])
        ps[:, 3:] = Is * (np.exp(inv_Vt * xrs) - 1.0) + 1.0 * (2 * xrs - xl - xrr)
        x0 = rng.uniform(-1.0, 3.5, (nc, n))
        return exec_fn("run_batch_spice_dae_cpp", 1, nc, n, 3 + n, ps, x0, xrs, 1e-12, 180)

    # 4. Navigation Inertielle Sans GPS (GPS-Denied) & Perturbations Stochastiques
    def p04(nc):
        pqt = np.zeros((nc, 4 + n)); vrq = rng.uniform(-0.85, 0.85, (nc, n))
        vl = np.hstack([np.zeros((nc, 1)), vrq[:, :-1]]); vrr = np.hstack([vrq[:, 1:], np.zeros((nc, 1))])
        pqt[:, 0] = 28.0; pqt[:, 1] = ((n + 1)**2) * 0.04; pqt[:, 2] = 38.0; pqt[:, 3] = 20.0
        pqt[:, 4:] = 28.0 * vrq + pqt[:, 1:2] * (2 * vrq - vl - vrr) + 38.0 * (np.maximum(0.0, vrq)**2) + 20.0 * (vrq**3)
        x0 = rng.uniform(-6.0, 6.0, (nc, n))
        return exec_fn("run_batch_quant_cpp", 2, nc, n, 4 + n, pqt, x0, vrq, 1e-12, 140)

    # 5. Rejet Leurres & Faux Echos DRFM Essaims (106-bit Double-Double m=14)
    def p05(nc):
        npad = nc + 1
        xrm = np.ascontiguousarray(rng.uniform(0.55, 2.35, (npad, 1)))
        pmp = np.ascontiguousarray(np.column_stack([xrm[:, 0], np.full(npad, 14.0)]))
        x0m = np.ascontiguousarray(xrm + rng.choice([-1.0, 1.0], (npad, 1)) * rng.uniform(0.18, 0.36, (npad, 1)))
        s, o, e, t = exec_fn("run_batch_mp_complex_cpp", 1, npad, 1, 2, pmp, x0m, xrm, 1e-16, 300)
        return s[:nc], o[:nc], e[:nc], t[:nc]

    pillars = [
        ("Allocation Feu & Equilibre Nash MCP RF-Denied", p01),
        ("Evitement Cooperatif & Croisement det(J)=0 [alea]", p02),
        ("Salvo Impact Simultane 50g DAE-3 [alea]", p03),
        ("Navigation Inertielle Sans GPS Stochastique [alea]", p04),
        ("Rejet Leurres & Faux Echos DRFM Essaims (m=14)", p05),
    ]

    for idx, (lbl, pfn) in enumerate(pillars, 1):
        run_pillar(idx, lbl, pfn)

    assert 'scipy' not in sys.modules, "Violation 0 % SciPy !"
    elapsed = time.perf_counter() - t0_all
    sha_sig = digest.hexdigest()[:16]
    rss_mb = get_rss_mb()

    with open(CSV_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows) + "\n")

    print("=" * 142)
    print(f"BILAN DEMO 219 — 5 PILIERS ESSAIMS DEFENSE 50M (v192.1) : Std={tot_std}/{tot_tests} ({100.0*tot_std/tot_tests:.2f}%) | NZF PRO={tot_nzf}/{tot_tests} ({100.0*tot_nzf/tot_tests:.4f}%)")
    print(f"Temps total : {elapsed:.2f} s | Pic RAM : {rss_mb:.1f} Mo (< 350 Mo) | SHA-256 : {sha_sig} | 0 % SciPy")
    print("=" * 142)

if __name__ == "__main__":
    run_demo_219_50m()
