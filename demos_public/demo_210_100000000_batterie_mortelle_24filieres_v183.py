#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEMO 210 (v183.0) — MEGA-BATTERIE MORTELLE 100 000 000 TESTS SANS BIAIS SUR 24 NOUVELLES FILIERES
24 Nouvelles Filieres Inedites (Demos 206-209) | x0 Aleatoire Asymetrique | Tol = 1e-13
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
CSV_OUT = os.path.abspath("resultats_100000000_batterie_mortelle_24filieres_v183.csv")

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
        "run_batch_geophys_cpp",
        "run_batch_mech_cpp",
        "run_batch_spice_dae_cpp",
        "run_batch_cfd_tm_cpp",
        "run_batch_quant_cpp",
    ]:
        getattr(lib, fn).argtypes = sig_std
        getattr(lib, fn).restype = None

def run_megabatterie_100m():
    if not os.path.exists(LIB_PATH):
        raise FileNotFoundError(f"Bibliotheque C ABI introuvable : {LIB_PATH}")

    t0_all = time.perf_counter()
    lib = ctypes.CDLL(LIB_PATH)
    bind_kernels(lib)

    print("=" * 124)
    print("NZF PRO v183.0 (DEMO 210) — MEGA-BATTERIE MORTELLE 100 000 000 TESTS SANS BIAIS SUR 24 NOUVELLES FILIERES (0 % SCIPY)")
    print("=" * 124)

    rng = np.random.default_rng(2026183)
    digest = hashlib.sha256()
    csv_rows = ["filiere,tests_mortels,std_ok,nzf_ok,taux_nzf_pct,mediane_ms"]

    tot_std = 0
    tot_nzf = 0
    tot_tests = 0

    def exec_std(fn_name, pid, nc, nv, stride, p, x0, xr, tol=1e-13, mit=115):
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

    def run_killer(idx, label, builder_fn, target_n, chunk_n=250_000):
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
        print(f"  [{idx:02d}/24] {label:<50} -> Std={s_sum:7d}/{target_n:<8d} | NZF={n_sum:8d}/{target_n:<8d} ({pct:6.2f}%) [med={med_ms:.4f} ms]", flush=True)
        csv_rows.append(f"\"{label}\",{target_n},{s_sum},{n_sum},{pct:.4f},{med_ms:.6f}")

    def m_mp(mult):
        def b(nc):
            npad = nc + 1
            xr = np.ascontiguousarray(rng.uniform(0.55, 2.35, (npad, 1)))
            p = np.ascontiguousarray(np.column_stack([xr[:, 0], np.full(npad, float(mult))]))
            x0 = np.ascontiguousarray(xr + rng.choice([-1.0, 1.0], (npad, 1)) * rng.uniform(0.22, 0.45, (npad, 1)))
            s, o, t = exec_std("run_batch_mp_complex_cpp", 1, npad, 1, 2, p, x0, xr, 1e-16, 320)
            return s[:nc], o[:nc], t[:nc]
        return b

    def m_maxwell(gain, freq):
        def b(nc):
            n = 96
            xr = rng.uniform(-0.88, 0.88, (nc, n))
            pxm = np.zeros((nc, 3 + n))
            pxm[:, 0] = (n + 1) ** 2; pxm[:, 1] = gain; pxm[:, 2] = freq
            pl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
            pxm[:, 3:] = (2 * xr - pl - pr) * ((n + 1) ** 2) + gain * np.sinh(freq * xr)
            x0 = xr + rng.choice([-1.0, 1.0], (nc, n)) * rng.uniform(2.8, 4.5, (nc, n))
            return exec_std("run_batch_maxwell_cpp", 2, nc, n, 3 + n, pxm, x0, xr, 1e-13, 120)
        return b

    def m_chem(c1, c2, c3):
        def b(nc):
            n = 128
            pcn = np.zeros((nc, 4 + n))
            yrc = rng.uniform(0.10, 1.98, (nc, n))
            pl = np.hstack([np.zeros((nc, 1)), yrc[:, :-1]]); pr = np.hstack([yrc[:, 1:], np.zeros((nc, 1))])
            pcn[:, 0] = ((n + 1) ** 2) * 0.05; pcn[:, 1] = c1; pcn[:, 2] = c2; pcn[:, 3] = c3
            pcn[:, 4:] = pcn[:, 0:1] * (2 * yrc - pl - pr) + c1 * (yrc + c2 * yrc * np.sqrt(yrc)) + c3 * (yrc ** 2)
            x0 = yrc + rng.uniform(5.0, 12.0, (nc, n))
            return exec_std("run_batch_chem_nuclear_cpp", 3, nc, n, 4 + n, pcn, x0, yrc, 1e-13, 110)
        return b

    def m_acoust(a1, a2, a3):
        def b(nc):
            n = 128
            pac = np.zeros((nc, 4 + n))
            pac[:, 0] = ((n + 1) ** 2) * 0.05; pac[:, 1] = a1; pac[:, 2] = a2; pac[:, 3] = a3
            xra = rng.uniform(-0.88, 0.88, (nc, n))
            pl = np.hstack([np.zeros((nc, 1)), xra[:, :-1]]); pr = np.hstack([xra[:, 1:], np.zeros((nc, 1))])
            p2 = xra * xra
            pac[:, 4:] = pac[:, 0:1] * (2 * xra - pl - pr) + a1 * (1.0 + a2 * p2 / (1.0 + 0.5 * p2)) * xra + a3 * p2 * xra
            x0 = xra + rng.choice([-1.0, 1.0], (nc, n)) * rng.uniform(4.0, 8.5, (nc, n))
            return exec_std("run_batch_acoustics_cpp", 1, nc, n, 4 + n, pac, x0, xra, 1e-13, 110)
        return b

    def m_geophys(g1, g2, g3):
        def b(nc):
            n = 128
            pgp = np.zeros((nc, 5 + n))
            urg = rng.uniform(-0.88, 0.88, (nc, n))
            ul = np.hstack([np.zeros((nc, 1)), urg[:, :-1]]); urr = np.hstack([urg[:, 1:], np.zeros((nc, 1))])
            inv_h = float(n + 1); G_h = 2.0 * inv_h
            gl = (urg - ul) * inv_h; gr = (urr - urg) * inv_h
            tl = G_h * gl / (1.0 + g2 * np.sqrt(gl * gl + 1e-10)); tr = G_h * gr / (1.0 + g2 * np.sqrt(gr * gr + 1e-10))
            pgp[:, 0] = g1; pgp[:, 1] = G_h; pgp[:, 2] = inv_h; pgp[:, 3] = g2; pgp[:, 4] = g3
            pgp[:, 5:] = g1 * urg + (tl - tr) + g3 * (urg ** 3)
            x0 = urg + rng.choice([-1.0, 1.0], (nc, n)) * rng.uniform(4.0, 8.0, (nc, n))
            return exec_std("run_batch_geophys_cpp", 2, nc, n, 5 + n, pgp, x0, urg, 1e-13, 110)
        return b

    def m_mech(k1, k3):
        def b(nc):
            n = 96
            ur = rng.uniform(-0.88, 0.88, (nc, n))
            pm = np.zeros((nc, 4 + n))
            pm[:, 0] = (n + 1) ** 2; pm[:, 1] = 1.0; pm[:, 2] = k1; pm[:, 3] = k3
            ul = np.hstack([np.zeros((nc, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((nc, 1))])
            pm[:, 4:] = (2 * ur - ul - urr) * ((n + 1) ** 2) - k1 * ur + k3 * (ur ** 3)
            x0 = ur + rng.choice([-1.0, 1.0], (nc, n)) * rng.uniform(4.0, 8.0, (nc, n))
            return exec_std("run_batch_mech_cpp", 3, nc, n, 4 + n, pm, x0, ur, 1e-13, 110)
        return b

    def m_spice():
        def b(nc):
            n = 96; inv_Vt = 38.68; Is = 1e-12
            p = np.zeros((nc, 3 + n))
            xr = rng.uniform(14.0 / inv_Vt, 31.0 / inv_Vt, (nc, n))
            p[:, 0] = 1.0; p[:, 1] = Is; p[:, 2] = inv_Vt
            xl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]]); xrr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
            p[:, 3:] = Is * (np.exp(inv_Vt * xr) - 1.0) + 1.0 * (2 * xr - xl - xrr)
            x0 = xr + rng.uniform(1.8, 3.2, (nc, n))
            return exec_std("run_batch_spice_dae_cpp", 1, nc, n, 3 + n, p, x0, xr, 1e-13, 130)
        return b

    def m_cfd(rad, coup):
        def b(nc):
            m = 64; n_tm = 128
            ptm = np.zeros((nc, 5 + n_tm))
            ptm[:, 0] = (m + 1) ** 2; ptm[:, 1] = 2.0; ptm[:, 2] = rad; ptm[:, 3] = 5.0; ptm[:, 4] = coup
            Tr = rng.uniform(0.15, 0.96, (nc, m)); ur_tm = rng.uniform(-0.68, 0.68, (nc, m))
            xr_tm = np.hstack([Tr, ur_tm])
            Tl = np.hstack([np.zeros((nc, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((nc, 1))])
            ul = np.hstack([np.zeros((nc, 1)), ur_tm[:, :-1]]); urr = np.hstack([ur_tm[:, 1:], np.zeros((nc, 1))])
            ptm[:, 5:5 + m] = 2.0 * (2 * Tr - Tl - Trr) * ((m + 1) ** 2) + rad * (Tr ** 4)
            ptm[:, 5 + m:] = 5.0 * (2 * ur_tm - ul - urr) * ((m + 1) ** 2) + 12.0 * (ur_tm ** 3) - coup * Tr
            x0 = xr_tm + rng.uniform(3.0, 6.0, (nc, n_tm))
            return exec_std("run_batch_cfd_tm_cpp", 3, nc, n_tm, 5 + n_tm, ptm, x0, xr_tm, 1e-13, 110)
        return b

    def m_quant(q1, q2, q3):
        def b(nc):
            n_qt = 128
            pqt = np.zeros((nc, 4 + n_qt))
            vrq = rng.uniform(-0.88, 0.88, (nc, n_qt))
            vl = np.hstack([np.zeros((nc, 1)), vrq[:, :-1]]); vrr = np.hstack([vrq[:, 1:], np.zeros((nc, 1))])
            pqt[:, 0] = q1; pqt[:, 1] = ((n_qt + 1) ** 2) * 0.04; pqt[:, 2] = q2; pqt[:, 3] = q3
            pqt[:, 4:] = q1 * vrq + pqt[:, 1:2] * (2 * vrq - vl - vrr) + q2 * (np.maximum(0.0, vrq) ** 2) + q3 * (vrq ** 3)
            x0 = vrq + rng.choice([-1.0, 1.0], (nc, n_qt)) * rng.uniform(4.0, 8.0, (nc, n_qt))
            return exec_std("run_batch_quant_cpp", 2, nc, n_qt, 4 + n_qt, pqt, x0, vrq, 1e-13, 110)
        return b

    # 24 filieres x 4 166 666 / 4 166 668 = 100 000 000 tests exacts
    suite = [
        ("Optique Adaptative Extreme ELT (m=12)", m_mp(12), 4_166_668),
        ("Synchrotron Relativiste / CERN (m=13)", m_mp(13), 4_166_668),
        ("Gravimetrie Quantique Atomes Froids (m=14)", m_mp(14), 4_166_668),
        ("Metamateriaux & Capes Acoustiques", m_acoust(20.0, 50.0, 70.0), 4_166_668),
        ("Moteur-Fusee Detonation Rotative RDE", m_chem(50.0, 7.0, 32.0), 4_166_668),
        ("Imagerie Terahertz THz Multicouche", m_maxwell(14.0, 11.0), 4_166_668),
        ("Propulsion Ionique & Effet Hall", m_maxwell(16.0, 12.0), 4_166_668),
        ("Capture Directe Carbone DAC", m_chem(58.0, 8.5, 38.0), 4_166_668),
        ("Sismologie Active & Geothermie Profonde", m_geophys(24.0, 19.0, 68.0), 4_166_666),
        ("Structures Morphing & Flambage Composite", m_mech(6.5, 48.0), 4_166_666),
        ("Optique Femtoseconde & Solitons Kerr 3.2T", m_acoust(23.0, 58.0, 78.0), 4_166_666),
        ("Refroidissement Puces IA 3D-IC Thermique", m_cfd(22.0, 30.0), 4_166_666),
        ("Chimie en Flux & Microfluidique Supercritique", m_chem(64.0, 9.5, 44.0), 4_166_666),
        ("Bathymetrie Abyssale Multi-Faisceaux", m_acoust(26.0, 64.0, 84.0), 4_166_666),
        ("Arcs Electriques THT & Disjoncteurs 100kA", m_maxwell(18.0, 12.5), 4_166_666),
        ("Impression 3D Metallique Laser LPBF / SLM", m_mech(7.5, 55.0), 4_166_666),
        ("Electrolyseurs Hydrogene Vert PEM / SOEC", m_spice(), 4_166_666),
        ("Rentree Capsules Spatiales & Bouclier Ablatif", m_cfd(28.0, 36.0), 4_166_666),
        ("Dessalement Osmose Inverse & Membranes", m_cfd(26.0, 34.0), 4_166_666),
        ("Courants de Foucault Impulsifs Titane", m_maxwell(17.0, 12.0), 4_166_666),
        ("Sismologie Volcanique & Intrusion Magma", m_geophys(24.0, 20.0, 70.0), 4_166_666),
        ("Optique X Extreme EUV & Miroirs Piezo (m=14)", m_mp(14), 4_166_666),
        ("Bio-Impression 3D & Rheologie Hydrogels", m_acoust(25.0, 65.0, 85.0), 4_166_666),
        ("Reseaux Electriques 100 % Onduleurs Grid-Forming", m_quant(25.0, 35.0, 18.0), 4_166_666),
    ]

    for idx, (lbl, fn, n_target) in enumerate(suite, 1):
        run_killer(idx, lbl, fn, n_target)

    assert 'scipy' not in sys.modules, "Violation 0 % SciPy !"
    elapsed = time.perf_counter() - t0_all
    sha_sig = digest.hexdigest()[:16]

    with open(CSV_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows) + "\n")

    print("=" * 124)
    print(f"BILAN MEGA-BATTERIE MORTELLE 100M (v183.0) : Std={tot_std}/{tot_tests} ({100.0*tot_std/tot_tests:.2f}%) | NZF PRO={tot_nzf}/{tot_tests} ({100.0*tot_nzf/tot_tests:.4f}%)")
    print(f"Temps total C++ OpenMP : {elapsed:.2f} s | SHA-256 : {sha_sig} | 0 % SciPy")
    print("=" * 124)

if __name__ == "__main__":
    run_megabatterie_100m()
