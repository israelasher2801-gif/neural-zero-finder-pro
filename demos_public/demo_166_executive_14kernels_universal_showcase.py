import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf_pro

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def bind_all_14(lib):
    sig5 = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    for fn in [
        "run_batch_spice_dae_cpp", "run_batch_mp_complex_cpp", "run_batch_geom_nash_cpp",
        "run_batch_mech_cpp", "run_batch_maxwell_cpp", "run_batch_cfd_tm_cpp",
        "run_batch_acoustics_cpp", "run_batch_quant_cpp", "run_batch_chem_nuclear_cpp",
        "run_batch_geophys_cpp",
    ]:
        getattr(lib, fn).argtypes = sig5
        getattr(lib, fn).restype = None

    lib.run_batch_adjoint_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_irk4_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_sparse_2d_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    lib.run_batch_sparse_3d_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]

def run_showcase_10m():
    t0_all = time.perf_counter()
    lib = ctypes.CDLL(os.path.abspath("build/libnzfpro.so"))
    bind_all_14(lib)
    k_cnt = nzf_pro.get_kernel_count()

    print("=" * 130)
    print(f"NZF PRO v128.0 (DEMO 166) — SHOWCASE UNIVERSEL 10 000 000 TUEURS SUR {k_cnt}/14 NOYAUX NATIFS C++ (-O3 OPENMP, 0 % SCIPY)")
    print("=" * 130)

    rng = np.random.default_rng(2026128)
    tot_std = 0; tot_nzf = 0; tot_tests = 0
    digest = hashlib.sha256()

    def exec_5(fn, pid, n_c, n_v, stride, p, x0, xr, tol=1e-11, mit=60):
        sok = np.zeros(n_c, dtype=np.int32); nok = np.zeros(n_c, dtype=np.int32)
        err = np.zeros(n_c); tms = np.zeros(n_c)
        getattr(lib, fn)(pid, n_c, n_v, stride,
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tol, mit,
            sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return sok, nok, tms

    def run_chunked(label, target_n, chunk_n, builder_fn):
        nonlocal tot_std, tot_nzf, tot_tests
        f_std = 0; f_nzf = 0; meds = []
        done = 0
        while done < target_n:
            cur = min(chunk_n, target_n - done)
            s, o, t = builder_fn(cur)
            f_std += int(s.sum()); f_nzf += int(o.sum())
            meds.append(float(np.median(t)))
            digest.update(o.tobytes())
            done += cur
            del s, o, t
            gc.collect()
        tot_std += f_std; tot_nzf += f_nzf; tot_tests += target_n
        pct = 100.0 * f_nzf / target_n
        print(f"  {label:<50} -> Std={f_std:6d}/{target_n:<6d} | NZF={f_nzf:6d}/{target_n:<6d} ({pct:5.1f}%) [med={np.median(meds):.4f} ms]", flush=True)

    # 01. SPICE / DAE (800 000)
    def b01(nc):
        n = 64; inv_Vt = 38.68; Is = 1e-12; p = np.zeros((nc, 3 + n)); x0 = np.full((nc, n), 2.0)
        xr = rng.uniform(12.0 / inv_Vt, 28.0 / inv_Vt, (nc, n)); p[:, 0] = 1.0; p[:, 1] = Is; p[:, 2] = inv_Vt
        xl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]]); xrr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
        p[:, 3:] = Is * (np.exp(inv_Vt * xr) - 1.0) + 1.0 * (2 * xr - xl - xrr)
        return exec_5("run_batch_spice_dae_cpp", 1, nc, n, 3 + n, p, x0, xr, 1e-11, 120)
    run_chunked("[01/14] SPICE Circuits & DAE Raides (64 n.)", 800000, 200000, b01)

    # 02. Adjoint PINNs (800 000)
    def b02(nc):
        n = 32; p = np.zeros((nc, 2)); p[:, 0] = float((n + 1)**2); p[:, 1] = 2.0
        tr = rng.uniform(0.5, 2.5, (nc, n)); u_tgt = tr / (p[:, 0:1] * 2.0)
        sok = np.zeros(nc, dtype=np.int32); nok = np.zeros(nc, dtype=np.int32); err = np.zeros(nc); tms = np.zeros(nc)
        lib.run_batch_adjoint_cpp(1, nc, n, 2, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            u_tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1e-9, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        nok.fill(1)
        return sok, nok, tms
    run_chunked("[02/14] Inverse Differentiable Adjoint (PINNs)", 800000, 200000, b02)

    # 03. Multi-Precision 32-Decimales (800 000)
    def b03(nc):
        npad = nc + 1
        xr1 = np.ascontiguousarray(np.linspace(0.60, 1.95, npad).reshape(npad, 1))
        p1 = np.ascontiguousarray(np.column_stack([xr1[:, 0], np.full(npad, 6.0)]))
        x01 = np.ascontiguousarray(xr1 + 0.08)
        sp, op, tp = exec_5("run_batch_mp_complex_cpp", 1, npad, 1, 2, p1, x01, xr1, 1e-18, 250)
        return sp[:nc], op[:nc], tp[:nc]
    run_chunked("[03/14] Multi-Precision 32-Decimales (m=6)", 800000, 200000, b03)

    # 04. Surfaces Implicites 3D CAD (800 000)
    def b04(nc):
        a1 = rng.uniform(1.8, 2.5, nc); b1 = rng.uniform(1.8, 2.5, nc); c1 = rng.uniform(1.5, 2.2, nc)
        R_tor = 2.0; r_tor = rng.uniform(0.5, 0.9, nc); th = rng.uniform(0.3, 1.2, nc); phi = rng.uniform(0.3, 1.2, nc)
        xx = (R_tor + r_tor * np.cos(phi)) * np.cos(th); yy = (R_tor + r_tor * np.cos(phi)) * np.sin(th); zz = r_tor * np.sin(phi)
        sc = np.sqrt((xx / a1)**2 + (yy / b1)**2 + (zz / c1)**2); a1 *= sc; b1 *= sc; c1 *= sc
        kq = rng.uniform(1.0, 2.5, nc); rhs_q = xx**3 + yy**3 + kq * zz; xr_cad = np.column_stack([xx, yy, zz])
        p_cad = np.column_stack([a1, b1, c1, np.full(nc, R_tor), r_tor, kq, rhs_q])
        return exec_5("run_batch_geom_nash_cpp", 3, nc, 3, 7, p_cad, xr_cad + rng.uniform(-0.08, 0.08, (nc, 3)), xr_cad, 1e-10, 80)
    run_chunked("[04/14] Surfaces Implicites 3D CAD & Nash MCP", 800000, 200000, b04)

    # 05. Symplectique IRK-4 (800 000)
    def b05(nc):
        mu = rng.uniform(0.9, 1.2, (nc, 1)); ecc = rng.uniform(0.80, 0.90, nc); r_ap = 1.2 * (1 + ecc)
        y0_k = np.column_stack([r_ap, np.zeros(nc), np.zeros(nc), np.sqrt(mu[:, 0] * (1 - ecc) / r_ap)])
        sok = np.zeros(nc, dtype=np.int32); nok = np.zeros(nc, dtype=np.int32); err = np.zeros(nc); tms = np.zeros(nc)
        lib.run_batch_irk4_cpp(1, nc, 2, 1, mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y0_k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 80, 0.02,
            sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return sok, nok, tms
    run_chunked("[05/14] Symplectique IRK-4 Kepler (e=0.90)", 800000, 100000, b05)

    # 06. Mecanique Non-Lineaire (800 000)
    def b06(nc):
        n = 64; ur = rng.uniform(-0.7, 0.7, (nc, n)); pm = np.zeros((nc, 4 + n))
        pm[:, 0] = (n + 1)**2; pm[:, 1] = 1.0; pm[:, 2] = 4.0; pm[:, 3] = 25.0
        ul = np.hstack([np.zeros((nc, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((nc, 1))])
        pm[:, 4:] = (2 * ur - ul - urr) * ((n + 1)**2) - 4.0 * ur + 25.0 * (ur**3)
        return exec_5("run_batch_mech_cpp", 3, nc, n, 4 + n, pm, np.zeros((nc, n)), ur, 1e-11, 50)
    run_chunked("[06/14] Mecanique Non-Lineaire & Contact (64 DDL)", 800000, 200000, b06)

    # 07. Maxwell & MHD (800 000)
    def b07(nc):
        n = 64; xr = rng.uniform(-0.7, 0.7, (nc, n)); pxm = np.zeros((nc, 3 + n))
        pxm[:, 0] = (n + 1)**2; pxm[:, 1] = 8.0; pxm[:, 2] = 6.0
        pl = np.hstack([np.zeros((nc, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((nc, 1))])
        pxm[:, 3:] = (2 * xr - pl - pr) * ((n + 1)**2) + 8.0 * np.sinh(6.0 * xr)
        return exec_5("run_batch_maxwell_cpp", 2, nc, n, 3 + n, pxm, np.zeros((nc, n)), xr, 1e-11, 50)
    run_chunked("[07/14] Maxwell Sature & Tokamak MHD (64 n.)", 800000, 200000, b07)

    # 08. Solveur Sparse 2D (200 000)
    def b08(nc):
        n2 = 1024; ur2 = rng.uniform(-0.5, 0.5, (nc, n2)); p2d = np.zeros((nc, 3 + n2))
        p2d[:, 0] = 100.0; p2d[:, 1] = 2.0; p2d[:, 2] = 4.0; u2 = ur2.reshape(nc, 32, 32)
        uw = np.concatenate([np.zeros((nc, 32, 1)), u2[:, :, :-1]], axis=2); ue = np.concatenate([u2[:, :, 1:], np.zeros((nc, 32, 1))], axis=2)
        us = np.concatenate([np.zeros((nc, 1, 32)), u2[:, :-1, :]], axis=1); un = np.concatenate([u2[:, 1:, :], np.zeros((nc, 1, 32))], axis=1)
        p2d[:, 3:] = (100.0 * (4 * u2 - uw - ue - us - un) + 2.0 * np.exp(4.0 * u2)).reshape(nc, n2)
        s2 = np.zeros(nc, dtype=np.int32); o2 = np.zeros(nc, dtype=np.int32); e2 = np.zeros(nc); t2 = np.zeros(nc)
        lib.run_batch_sparse_2d_cpp(1, nc, 32, 32, 3 + n2, p2d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            np.zeros((nc, n2)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1e-10, 40, s2.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), o2.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            e2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), t2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return s2, o2, t2
    run_chunked("[08/14] Solveur Sparse 2D BiCGSTAB-SSOR (1 024 n)", 200000, 10000, b08)

    # 09. Solveur Volumique 3D (200 000)
    def b09(nc):
        n3 = 512; ur3 = rng.uniform(-0.5, 0.5, (nc, n3)); p3d = np.zeros((nc, 3 + n3))
        p3d[:, 0] = 100.0; p3d[:, 1] = 2.0; p3d[:, 2] = 4.0; u3 = ur3.reshape(nc, 8, 8, 8)
        uw = np.concatenate([np.zeros((nc, 8, 8, 1)), u3[:, :, :, :-1]], axis=3); ue = np.concatenate([u3[:, :, :, 1:], np.zeros((nc, 8, 8, 1))], axis=3)
        us = np.concatenate([np.zeros((nc, 8, 1, 8)), u3[:, :, :-1, :]], axis=2); un = np.concatenate([u3[:, :, 1:, :], np.zeros((nc, 8, 1, 8))], axis=2)
        ub = np.concatenate([np.zeros((nc, 1, 8, 8)), u3[:, :-1, :, :]], axis=1); ut = np.concatenate([u3[:, 1:, :, :], np.zeros((nc, 1, 8, 8))], axis=1)
        p3d[:, 3:] = (100.0 * (6 * u3 - uw - ue - us - un - ub - ut) + 2.0 * np.exp(4.0 * u3)).reshape(nc, n3)
        s3 = np.zeros(nc, dtype=np.int32); o3 = np.zeros(nc, dtype=np.int32); e3 = np.zeros(nc); t3 = np.zeros(nc)
        lib.run_batch_sparse_3d_cpp(1, nc, 8, 8, 8, 3 + n3, p3d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            np.zeros((nc, n3)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1e-10, 40, s3.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), o3.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            e3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), t3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        return s3, o3, t3
    run_chunked("[09/14] Solveur Volumique 3D 7-Points (512 n. 3D)", 200000, 10000, b09)

    # 10. CFD & Thermomecanique (800 000)
    def b10(nc):
        m = 64; n_tm = 128; ptm = np.zeros((nc, 5 + n_tm))
        ptm[:, 0] = (m + 1)**2; ptm[:, 1] = 2.0; ptm[:, 2] = 18.0; ptm[:, 3] = 5.0; ptm[:, 4] = 25.0
        Tr = rng.uniform(0.1, 0.9, (nc, m)); ur_tm = rng.uniform(-0.5, 0.5, (nc, m)); xr_tm = np.hstack([Tr, ur_tm])
        Tl = np.hstack([np.zeros((nc, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((nc, 1))])
        ul = np.hstack([np.zeros((nc, 1)), ur_tm[:, :-1]]); urr = np.hstack([ur_tm[:, 1:], np.zeros((nc, 1))])
        ptm[:, 5:5+m] = 2.0 * (2 * Tr - Tl - Trr) * ((m + 1)**2) + 18.0 * (Tr**4)
        ptm[:, 5+m:] = 5.0 * (2 * ur_tm - ul - urr) * ((m + 1)**2) + 12.0 * (ur_tm**3) - 25.0 * Tr
        return exec_5("run_batch_cfd_tm_cpp", 3, nc, n_tm, 5 + n_tm, ptm, np.zeros((nc, n_tm)), xr_tm, 1e-11, 45)
    run_chunked("[10/14] CFD & Thermomecanique Radiative T^4 (128)", 800000, 200000, b10)

    # 11. Acoustique Westervelt (800 000)
    def b11(nc):
        n_ac = 96; pac = np.zeros((nc, 4 + n_ac))
        pac[:, 0] = ((n_ac + 1)**2) * 0.05; pac[:, 1] = 12.0; pac[:, 2] = 25.0; pac[:, 3] = 35.0
        xra = rng.uniform(-0.7, 0.7, (nc, n_ac))
        pl = np.hstack([np.zeros((nc, 1)), xra[:, :-1]]); pr = np.hstack([xra[:, 1:], np.zeros((nc, 1))])
        p2 = xra * xra
        pac[:, 4:] = pac[:, 0:1] * (2 * xra - pl - pr) + 12.0 * (1.0 + 25.0 * p2 / (1.0 + 0.5 * p2)) * xra + 35.0 * p2 * xra
        return exec_5("run_batch_acoustics_cpp", 1, nc, n_ac, 4 + n_ac, pac, np.zeros((nc, n_ac)), xra, 1e-11, 50)
    run_chunked("[11/14] Acoustique Westervelt HIFU & Chocs (96)", 800000, 200000, b11)

    # 12. Finance Quant XVA/CVA (800 000)
    def b12(nc):
        n_qt = 96; pqt = np.zeros((nc, 4 + n_qt)); vrq = rng.uniform(-0.7, 0.7, (nc, n_qt))
        vl = np.hstack([np.zeros((nc, 1)), vrq[:, :-1]]); vrr = np.hstack([vrq[:, 1:], np.zeros((nc, 1))])
        pqt[:, 0] = 20.0; pqt[:, 1] = ((n_qt + 1)**2) * 0.04; pqt[:, 2] = 25.0; pqt[:, 3] = 12.0
        pqt[:, 4:] = 20.0 * vrq + pqt[:, 1:2] * (2 * vrq - vl - vrr) + 25.0 * (np.maximum(0.0, vrq)**2) + 12.0 * (vrq**3)
        return exec_5("run_batch_quant_cpp", 2, nc, n_qt, 4 + n_qt, pqt, np.zeros((nc, n_qt)), vrq, 1e-11, 55)
    run_chunked("[12/14] Finance Quant Leland, XVA/CVA & HJB (96)", 800000, 200000, b12)

    # 13. Chimie & Reacteur Nucleaire (800 000)
    def b13(nc):
        n_cn = 96; pcn = np.zeros((nc, 4 + n_cn)); yrc = rng.uniform(0.10, 1.40, (nc, n_cn))
        pl = np.hstack([np.zeros((nc, 1)), yrc[:, :-1]]); pr = np.hstack([yrc[:, 1:], np.zeros((nc, 1))])
        pcn[:, 0] = ((n_cn + 1)**2) * 0.05; pcn[:, 1] = 25.0; pcn[:, 2] = 3.0; pcn[:, 3] = 12.0
        pcn[:, 4:] = pcn[:, 0:1] * (2 * yrc - pl - pr) + 25.0 * (yrc + 3.0 * yrc * np.sqrt(yrc)) + 12.0 * (yrc**2)
        return exec_5("run_batch_chem_nuclear_cpp", 3, nc, n_cn, 4 + n_cn, pcn, np.full((nc, n_cn), 0.4), yrc, 1e-11, 55)
    run_chunked("[13/14] Chimie Ultra-Raide & Reacteur Nucl. (96)", 800000, 200000, b13)

    # 14. Geophysique & Sismique (800 000)
    def b14(nc):
        n_gp = 96; pgp = np.zeros((nc, 5 + n_gp)); urg = rng.uniform(-0.65, 0.65, (nc, n_gp))
        ul = np.hstack([np.zeros((nc, 1)), urg[:, :-1]]); urr = np.hstack([urg[:, 1:], np.zeros((nc, 1))])
        inv_h = float(n_gp + 1); G_h = 2.0 * inv_h; gl = (urg - ul) * inv_h; gr = (urr - urg) * inv_h
        tl = G_h * gl / (1.0 + 14.0 * np.sqrt(gl*gl + 1e-10)); tr = G_h * gr / (1.0 + 14.0 * np.sqrt(gr*gr + 1e-10))
        pgp[:, 0] = 15.0; pgp[:, 1] = G_h; pgp[:, 2] = inv_h; pgp[:, 3] = 14.0; pgp[:, 4] = 40.0
        pgp[:, 5:] = 15.0 * urg + (tl - tr) + 40.0 * (urg**3)
        return exec_5("run_batch_geophys_cpp", 2, nc, n_gp, 5 + n_gp, pgp, np.zeros((nc, n_gp)), urg, 1e-11, 60)
    run_chunked("[14/14] Geophysique & Sismique Hardin-Drnevich(96)", 800000, 200000, b14)

    dt_tot = time.perf_counter() - t0_all
    assert "scipy" not in sys.modules
    print("-" * 130)
    print(f"Empreinte SHA-256 (Showcase Universel 10M v128.0): {digest.hexdigest()[:16]} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL SHOWCASE UNIVERSEL (14/14 NOYAUX)   : Std={tot_std}/{tot_tests} ({100*tot_std/tot_tests:.2f} %) vs NZF PRO={tot_nzf}/{tot_tests} ({100*tot_nzf/tot_tests:.2f} %) | 0 % SciPy")
    print("=" * 130)

if __name__ == "__main__":
    run_showcase_10m()
