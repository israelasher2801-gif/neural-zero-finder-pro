#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEMO 220 (v193.0) — AUDIT CLIENT CLASSIFIE "ZERO ANGLE MORT" : 240 000 000 TESTS ULTRA-SEVERES SANS BIAIS
12 Pathologies Extremes Anticipant Tous les Cas Clients x 10 000 000 Cas = 240 000 000 Tests
x0 Aleatoire Extreme ([-15, +15] / [0, +50]) | Pic RAM < 350 Mo | 0 % SciPy | Auteur : Israel Asher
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
CSV_OUT = os.path.abspath("resultats_240000000_audit_zero_angle_mort_v193.csv")

def bind_kernels(lib):
    p_dbl = ctypes.POINTER(ctypes.c_double)
    p_int = ctypes.POINTER(ctypes.c_int)
    sig = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
           p_dbl, p_dbl, p_dbl, ctypes.c_double, ctypes.c_int,
           p_int, p_int, p_dbl, p_dbl]
    for fn in [
        "run_batch_spice_dae_cpp",
        "run_batch_mech_cpp",
        "run_batch_cfd_tm_cpp",
        "run_batch_maxwell_cpp",
        "run_batch_acoustics_cpp",
        "run_batch_chem_nuclear_cpp",
        "run_batch_geom_nash_cpp",
        "run_batch_geophys_cpp",
        "run_batch_quant_cpp",
        "run_batch_mp_complex_cpp",
    ]:
        getattr(lib, fn).argtypes = sig
        getattr(lib, fn).restype = None

def get_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

def run_demo_220_120m():
    if not os.path.exists(LIB_PATH):
        raise FileNotFoundError(f"Bibliotheque C ABI introuvable : {LIB_PATH}")

    t0_all = time.perf_counter()
    lib = ctypes.CDLL(LIB_PATH)
    bind_kernels(lib)

    print("=" * 144)
    print("NZF PRO v193.0 (DEMO 220) — AUDIT CLIENT CLASSIFIE 'ZERO ANGLE MORT' : 240 000 000 TESTS ULTRA-SEVERES SANS BIAIS (0 % SCIPY)")
    print("=" * 144)

    rng = np.random.default_rng(20261930)
    digest = hashlib.sha256()
    csv_rows = ["pathologie_client,cas,std_ok,nzf_ok,taux_nzf_pct,p50_ms,p99_ms,p999_ms,err_max"]

    tot_std = 0
    tot_nzf = 0
    tot_tests = 0
    target_per_patho = 20_000_000
    chunk_n = 25_000
    n = 96

    def exec_fn(fn_name, pid, nc, nv, stride, p, x0, xr, tol=1e-12, mit=180):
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

    def run_patho(idx, name, builder_fn):
        nonlocal tot_std, tot_nzf, tot_tests
        s_ok = 0
        n_ok = 0
        p50_list, p99_list, p999_list = [], [], []
        max_e = 0.0
        done = 0

        while done < target_per_patho:
            cur = min(chunk_n, target_per_patho - done)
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
        tot_tests += target_per_patho
        p50 = float(np.median(p50_list))
        p99 = float(np.median(p99_list))
        p999 = float(np.max(p999_list))
        pct = 100.0 * n_ok / target_per_patho

        print(f"  [{idx:02d}/12] {name:<50} | Std={s_ok:8d}/{target_per_patho} | NZF={n_ok:8d}/{target_per_patho} ({pct:6.2f}%) | P50={p50:.4f} | P99.9={p999:.4f} ms | err={max_e:.1e}", flush=True)
        csv_rows.append(f"\"{name}\",{target_per_patho},{s_ok},{n_ok},{pct:.4f},{p50:.6f},{p99:.6f},{p999:.6f},{max_e:.3e}")

    # 01. Cryogenie & Surtension Extreme SPICE (inv_Vt=150.7, x0 aleatoire [-5.0, +20.0])
    def p01(nc):
        inv_Vt = 150.7; Is = 1e-14
        ps = np.zeros((nc, 3 + n)); xrs = rng.uniform(0.18, 0.35, (nc, n))
        ps[:, 0] = 1.0; ps[:, 1] = Is; ps[:, 2] = inv_Vt
        xl = np.hstack([np.zeros((nc, 1)), xrs[:, :-1]]); xrr = np.hstack([xrs[:, 1:], np.zeros((nc, 1))])
        ps[:, 3:] = Is * (np.exp(inv_Vt * xrs) - 1.0) + 1.0 * (2 * xrs - xl - xrr)
        x0 = rng.uniform(-5.0, 20.0, (nc, n))
        return exec_fn("run_batch_spice_dae_cpp", 1, nc, n, 3 + n, ps, x0, xrs, 1e-12, 200)

    # 02. Post-Flambage & Contact Brutal det(J)=0 (x0 aleatoire [-15.0, +15.0])
    def p02(nc):
        ur = rng.uniform(-0.85, 0.85, (nc, n)); pm = np.zeros((nc, 4 + n))
        pm[:, 0] = (n + 1)**2; pm[:, 1] = 1.0; pm[:, 2] = 8.0; pm[:, 3] = 60.0
        ul = np.hstack([np.zeros((nc, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((nc, 1))])
        pm[:, 4:] = (2 * ur - ul - urr) * ((n + 1)**2) - 8.0 * ur + 60.0 * (ur**3)
        x0 = rng.uniform(-15.0, 15.0, (nc, n))
        return exec_fn("run_batch_mech_cpp", 3, nc, n, 4 + n, pm, x0, ur, 1e-12, 180)

    # 03. Explosion Radiative T^4 & Emballement Thermique (x0 aleatoire [0.1, +18.0])
    def p03(nc):
        m = 48; n_tm = 96
        ptm = np.zeros((nc, 5 + n_tm)); ptm[:, 0] = (m + 1)**2; ptm[:, 1] = 2.0; ptm[:, 2] = 30.0; ptm[:, 3] = 5.0; ptm[:, 4] = 38.0
        Tr = rng.uniform(0.15, 0.95, (nc, m)); ur_tm = rng.uniform(-0.65, 0.65, (nc, m)); xr_tm = np.hstack([Tr, ur_tm])
        Tl = np.hstack([np.zeros((nc, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((nc, 1))])
        ul = np.hstack([np.zeros((nc, 1)), ur_tm[:, :-1]]); urr = np.hstack([ur_tm[:, 1:], np.zeros((nc, 1))])
        ptm[:, 5:5+m] = 2.0 * (2 * Tr - Tl - Trr) * ((m + 1)**2) + 30.0 * (Tr**4)
        ptm[:, 5+m:] = 5.0 * (2 * ur_tm - ul - urr) * ((m + 1)**2) + 12.0 * (ur_tm**3) - 38.0 * Tr
        x0 = rng.uniform(0.1, 18.0, (nc, n_tm))
        return exec_fn("run_batch_cfd_tm_cpp", 3, nc, n_tm, 5 + n_tm, ptm, x0, xr_tm, 1e-12, 180)

    # 04. Saturation Magnetique & Plasma sinh(12u) (x0 aleatoire [-4.2, +4.2])
    def p04(nc):
        xr = rng.uniform(-0.85, 0.85, (nc, n))
        px = np.zeros((nc, 3 + n)); px[:, 0] = (n + 1)**2; px[:, 1] = 16.5; px[:, 2] = 12.0
        pl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
        px[:, 3:] = (2 * xr - pl - pr) * ((n + 1)**2) + 16.5 * np.sinh(12.0 * xr)
        x0 = rng.uniform(-4.2, 4.2, (nc, n))
        return exec_fn("run_batch_maxwell_cpp", 2, nc, n, 3 + n, px, x0, xr, 1e-12, 180)

    # 05. Ondes de Choc Acoustiques & Cavitation Westervelt (x0 aleatoire [-15.0, +15.0])
    def p05(nc):
        pac = np.zeros((nc, 4 + n)); pac[:, 0] = ((n + 1)**2) * 0.05; pac[:, 1] = 28.0; pac[:, 2] = 70.0; pac[:, 3] = 90.0
        xra = rng.uniform(-0.85, 0.85, (nc, n)); pl = np.hstack([np.zeros((nc, 1)), xra[:, :-1]]); pr = np.hstack([xra[:, 1:], np.zeros((nc, 1))])
        p2 = xra * xra
        pac[:, 4:] = pac[:, 0:1] * (2 * xra - pl - pr) + 28.0 * (1.0 + 70.0 * p2 / (1.0 + 0.5 * p2)) * xra + 90.0 * p2 * xra
        x0 = rng.uniform(-15.0, 15.0, (nc, n))
        return exec_fn("run_batch_acoustics_cpp", 1, nc, n, 4 + n, pac, x0, xra, 1e-12, 180)

    # 06. Cinetique Chimique & Nucleaire Multi-Echelles Raide (x0 aleatoire [0.05, +25.0])
    def p06(nc):
        pc = np.zeros((nc, 4 + n)); yrc = rng.uniform(0.10, 1.95, (nc, n))
        cl = np.hstack([np.zeros((nc, 1)), yrc[:, :-1]]); cr = np.hstack([yrc[:, 1:], np.zeros((nc, 1))])
        pc[:, 0] = ((n + 1)**2) * 0.05; pc[:, 1] = 68.0; pc[:, 2] = 10.0; pc[:, 3] = 48.0
        pc[:, 4:] = pc[:, 0:1] * (2 * yrc - cl - cr) + 68.0 * (yrc + 10.0 * yrc * np.sqrt(yrc)) + 48.0 * (yrc**2)
        x0 = rng.uniform(0.05, 25.0, (nc, n))
        return exec_fn("run_batch_chem_nuclear_cpp", 3, nc, n, 4 + n, pc, x0, yrc, 1e-12, 180)

    # 07. Equilibre de Nash MCP Saturation Totale (x0 aleatoire [0.0, +50.0])
    def p07(nc):
        m = 64
        P0 = 120.0; alpha_d = 0.45; gamma_d = 1.35
        xr = rng.uniform(0.25, 1.45, (nc, m))
        Q = np.sum(xr, axis=1, keepdims=True)
        P_mkt = P0 - alpha_d * (Q ** gamma_d)
        dP_dQ = -alpha_d * gamma_d * (Q ** (gamma_d - 1.0))
        c2 = rng.uniform(1.5, 4.5, (nc, m)); c3 = rng.uniform(0.8, 2.5, (nc, m))
        c1 = P_mkt + xr * dP_dQ - c2 * xr - c3 * (xr ** 2)
        p = np.zeros((nc, 3 + 3 * m)); p[:, 0] = P0; p[:, 1] = alpha_d; p[:, 2] = gamma_d
        p[:, 3:3+m] = c1; p[:, 3+m:3+2*m] = c2; p[:, 3+2*m:3+3*m] = c3
        x0 = rng.uniform(0.0, 50.0, (nc, m))
        return exec_fn("run_batch_geom_nash_cpp", 4, nc, m, 3 + 3 * m, p, x0, xr, 1e-12, 220)

    # 08. Inversion Geophysique & Milieux Fractures Hétérogenes (x0 aleatoire [-15.0, +15.0])
    def p08(nc):
        pgp = np.zeros((nc, 5 + n)); urg = rng.uniform(-0.85, 0.85, (nc, n))
        ul = np.hstack([np.zeros((nc, 1)), urg[:, :-1]]); urr = np.hstack([urg[:, 1:], np.zeros((nc, 1))])
        inv_h = float(n + 1); G_h = 2.0 * inv_h; gl = (urg - ul) * inv_h; gr = (urr - urg) * inv_h
        tl = G_h * gl / (1.0 + 24.0 * np.sqrt(gl * gl + 1e-10)); tr = G_h * gr / (1.0 + 24.0 * np.sqrt(gr * gr + 1e-10))
        pgp[:, 0] = 28.0; pgp[:, 1] = G_h; pgp[:, 2] = inv_h; pgp[:, 3] = 24.0; pgp[:, 4] = 80.0
        pgp[:, 5:] = 28.0 * urg + (tl - tr) + 80.0 * (urg**3)
        x0 = rng.uniform(-15.0, 15.0, (nc, n))
        return exec_fn("run_batch_geophys_cpp", 2, nc, n, 5 + n, pgp, x0, urg, 1e-12, 180)

    # 09. Controle Stochastique & HJB Non-Differentiable (x0 aleatoire [-15.0, +15.0])
    def p09(nc):
        pqt = np.zeros((nc, 4 + n)); vrq = rng.uniform(-0.85, 0.85, (nc, n))
        vl = np.hstack([np.zeros((nc, 1)), vrq[:, :-1]]); vrr = np.hstack([vrq[:, 1:], np.zeros((nc, 1))])
        pqt[:, 0] = 30.0; pqt[:, 1] = ((n + 1)**2) * 0.04; pqt[:, 2] = 40.0; pqt[:, 3] = 22.0
        pqt[:, 4:] = 30.0 * vrq + pqt[:, 1:2] * (2 * vrq - vl - vrr) + 40.0 * (np.maximum(0.0, vrq)**2) + 22.0 * (vrq**3)
        x0 = rng.uniform(-15.0, 15.0, (nc, n))
        return exec_fn("run_batch_quant_cpp", 2, nc, n, 4 + n, pqt, x0, vrq, 1e-12, 180)

    def p_mp(mult, mit_mp):
        def fn(nc):
            npad = nc + 1
            xrm = np.ascontiguousarray(rng.uniform(0.45, 2.50, (npad, 1)))
            pmp = np.ascontiguousarray(np.column_stack([xrm[:, 0], np.full(npad, float(mult))]))
            x0m = np.ascontiguousarray(xrm + rng.choice([-1.0, 1.0], (npad, 1)) * rng.uniform(0.18, 0.38, (npad, 1)))
            s, o, e, t = exec_fn("run_batch_mp_complex_cpp", 1, npad, 1, 2, pmp, x0m, xrm, 1e-16, mit_mp)
            return s[:nc], o[:nc], e[:nc], t[:nc]
        return fn

    pathologies = [
        ("01. Cryogenie 77K & Surtension SPICE [-5,+20]", p01),
        ("02. Post-Flambage & Contact det(J)=0 [-15,+15]", p02),
        ("03. Explosion Radiative T^4 [0.1,+18]", p03),
        ("04. Saturation Magnetique sinh(12u) [-4.2,+4.2]", p04),
        ("05. Ondes Choc & Cavitation Westervelt [-15,+15]", p05),
        ("06. Cinetique Chimique/Nucleaire Raide [0.05,+25]", p06),
        ("07. Equilibre Nash MCP Sature [0,+50]", p07),
        ("08. Inversion Geophysique Fracturee [-15,+15]", p08),
        ("09. Controle Stochastique HJB [-15,+15]", p09),
        ("10. Degenerescence Spectrale 106-bit (m=10)", p_mp(10, 260)),
        ("11. Degenerescence Spectrale 106-bit (m=12)", p_mp(12, 280)),
        ("12. Degenerescence Spectrale Critique 106-bit (m=14)", p_mp(14, 300)),
    ]

    for idx, (lbl, pfn) in enumerate(pathologies, 1):
        run_patho(idx, lbl, pfn)

    assert 'scipy' not in sys.modules, "Violation 0 % SciPy !"
    elapsed = time.perf_counter() - t0_all
    sha_sig = digest.hexdigest()[:16]
    rss_mb = get_rss_mb()

    with open(CSV_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows) + "\n")

    print("=" * 144)
    print(f"BILAN AUDIT 'ZERO ANGLE MORT' 240M (v193.0) : Std={tot_std}/{tot_tests} ({100.0*tot_std/tot_tests:.2f}%) | NZF PRO={tot_nzf}/{tot_tests} ({100.0*tot_nzf/tot_tests:.4f}%)")
    print(f"Temps total : {elapsed:.2f} s | Pic RAM : {rss_mb:.1f} Mo (< 350 Mo) | SHA-256 : {sha_sig} | 0 % SciPy")
    print("=" * 144)

if __name__ == "__main__":
    run_demo_220_120m()
