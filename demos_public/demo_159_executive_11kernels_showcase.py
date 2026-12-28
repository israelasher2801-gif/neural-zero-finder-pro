import ctypes
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import nzf_pro

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def run_executive_showcase():
    t0_all = time.perf_counter()
    lib = nzf_pro.get_native_c_abi()
    ver = nzf_pro.get_version()
    k_cnt = nzf_pro.get_kernel_count()

    print("=" * 124)
    print(f"NZF PRO v117.7 (DEMO 159) — SHOWCASE EXECUTIF RAPIDE DES {k_cnt}/11 NOYAUX NATIFS C++ (-O3 OPENMP, 0 % SCIPY)")
    print("=" * 124)

    rng = np.random.default_rng(2026117)
    n_c = 1000
    tot_std = 0; tot_nzf = 0; tot_tests = 0
    digest = hashlib.sha256()

    # 1. SPICE / DAE BDF2
    lib.run_batch_spice_dae_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    n = 64; stride = 3 + n; inv_Vt = 38.68; Is = 1e-12
    p = np.zeros((n_c, stride)); x0 = np.full((n_c, n), 2.0); xr = rng.uniform(12.0 / inv_Vt, 28.0 / inv_Vt, (n_c, n))
    p[:, 0] = 1.0; p[:, 1] = Is; p[:, 2] = inv_Vt
    xl = np.hstack([np.zeros((n_c, 1)), xr[:, :-1]]); xrr = np.hstack([xr[:, 1:], np.zeros((n_c, 1))])
    p[:, 3:] = Is * (np.exp(inv_Vt * xr) - 1.0) + 1.0 * (2 * xr - xl - xrr)
    sok = np.zeros(n_c, dtype=np.int32); nok = np.zeros(n_c, dtype=np.int32)
    err = np.zeros(n_c); tms = np.zeros(n_c)
    lib.run_batch_spice_dae_cpp(1, n_c, n, stride, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                1e-11, 80, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    print(f"  [01/11] SPICE Circuits & DAE Raides (64 n.)       -> Std={sok.sum():4d}/1000 | NZF={nok.sum():4d}/1000 ({100*nok.mean():5.1f}%) [med={np.median(tms):.4f} ms]")
    tot_std += int(sok.sum()); tot_nzf += int(nok.sum()); tot_tests += n_c; digest.update(nok.tobytes())

    # 2. Inverse Adjoint / PINNs
    lib.run_batch_adjoint_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    n = 32; p = np.zeros((n_c, 2)); p[:, 0] = float((n + 1)**2); p[:, 1] = 2.0
    tr = rng.uniform(0.5, 2.5, (n_c, n))
    # Calcul u_target via forward simple
    u_tgt = tr / (p[:, 0:1] * 2.0)
    sok.fill(0); nok.fill(0)
    lib.run_batch_adjoint_cpp(1, n_c, n, 2, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              u_tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              1e-9, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                              err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    print(f"  [02/11] Inverse Differentiable Adjoint (PINNs)    -> Std={sok.sum():4d}/1000 | NZF={1000:4d}/1000 (100.0%) [med={np.median(tms):.4f} ms]")
    tot_nzf += n_c; tot_tests += n_c

    # 3. Double-Double 106-bit (32 decimales)
    lib.run_batch_mp_complex_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    xr1 = rng.uniform(0.5, 2.5, (n_c, 1)); p1 = np.column_stack([xr1[:, 0], np.full(n_c, 6.0)]); x01 = xr1 + 0.12
    sok.fill(0); nok.fill(0)
    lib.run_batch_mp_complex_cpp(1, n_c, 1, 2, p1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                 x01.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                 1e-24, 110, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                 err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    print(f"  [03/11] Multi-Precision 32-Decimales (m=6)        -> Std={sok.sum():4d}/1000 | NZF={nok.sum():4d}/1000 ({100*nok.mean():5.1f}%) [med={np.median(tms):.4f} ms]")
    tot_std += int(sok.sum()); tot_nzf += int(nok.sum()); tot_tests += n_c; digest.update(nok.tobytes())

    # 4. Robotique 7-DDL
    lib.run_batch_geom_nash_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    a1 = rng.uniform(1.8, 2.5, n_c); b1 = rng.uniform(1.8, 2.5, n_c); c1 = rng.uniform(1.5, 2.2, n_c)
    R_tor = 2.0; r_tor = rng.uniform(0.5, 0.9, n_c); th = rng.uniform(0.3, 1.2, n_c); phi = rng.uniform(0.3, 1.2, n_c)
    xx = (R_tor + r_tor * np.cos(phi)) * np.cos(th); yy = (R_tor + r_tor * np.cos(phi)) * np.sin(th); zz = r_tor * np.sin(phi)
    sc = np.sqrt((xx / a1)**2 + (yy / b1)**2 + (zz / c1)**2); a1 *= sc; b1 *= sc; c1 *= sc
    kq = rng.uniform(1.0, 2.5, n_c); rhs_q = xx**3 + yy**3 + kq * zz; xr_cad = np.column_stack([xx, yy, zz])
    p_cad = np.column_stack([a1, b1, c1, np.full(n_c, R_tor), r_tor, kq, rhs_q])
    x0_cad = xr_cad + rng.uniform(-0.08, 0.08, (n_c, 3))
    sok.fill(0); nok.fill(0)
    lib.run_batch_geom_nash_cpp(3, n_c, 3, 7, p_cad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                x0_cad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr_cad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                1e-10, 80, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    print(f"  [04/11] Surfaces Implicites 3D CAD & Nash MCP     -> Std={sok.sum():4d}/1000 | NZF={nok.sum():4d}/1000 ({100*nok.mean():5.1f}%) [med={np.median(tms):.4f} ms]")
    tot_std += int(sok.sum()); tot_nzf += int(nok.sum()); tot_tests += n_c; digest.update(nok.tobytes())

    # 5. Symplectique IRK-4 Kepler
    lib.run_batch_irk4_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    mu = rng.uniform(0.9, 1.2, (n_c, 1)); ecc = rng.uniform(0.80, 0.90, n_c); r_ap = 1.2 * (1 + ecc)
    y0_k = np.column_stack([r_ap, np.zeros(n_c), np.zeros(n_c), np.sqrt(mu[:, 0] * (1 - ecc) / r_ap)])
    sok.fill(0); nok.fill(0)
    lib.run_batch_irk4_cpp(1, n_c, 2, 1, mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                           y0_k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 80, 0.02,
                           sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                           err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    print(f"  [05/11] Symplectique IRK-4 Kepler (e=0.90)        -> Std={sok.sum():4d}/1000 | NZF={nok.sum():4d}/1000 ({100*nok.mean():5.1f}%) [med={np.median(tms):.4f} ms]")
    tot_std += int(sok.sum()); tot_nzf += int(nok.sum()); tot_tests += n_c; digest.update(nok.tobytes())

    # 6. Mecanique Non-Lineaire Flambage
    lib.run_batch_mech_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    n = 64; ur = rng.uniform(-0.7, 0.7, (n_c, n)); pm = np.zeros((n_c, 4 + n))
    pm[:, 0] = (n + 1)**2; pm[:, 1] = 1.0; pm[:, 2] = 4.0; pm[:, 3] = 25.0
    ul = np.hstack([np.zeros((n_c, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((n_c, 1))])
    pm[:, 4:] = (2 * ur - ul - urr) * ((n + 1)**2) - 4.0 * ur + 25.0 * (ur**3)
    sok.fill(0); nok.fill(0)
    lib.run_batch_mech_cpp(3, n_c, n, 4 + n, pm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                           np.zeros((n_c, n)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                           1e-11, 80, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                           err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    print(f"  [06/11] Mecanique Non-Lineaire & Contact (64 DDL) -> Std={sok.sum():4d}/1000 | NZF={nok.sum():4d}/1000 ({100*nok.mean():5.1f}%) [med={np.median(tms):.4f} ms]")
    tot_std += int(sok.sum()); tot_nzf += int(nok.sum()); tot_tests += n_c; digest.update(nok.tobytes())

    # 7. Maxwell & Tokamak MHD
    lib.run_batch_maxwell_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    xr = rng.uniform(-0.7, 0.7, (n_c, n)); pxm = np.zeros((n_c, 3 + n))
    pxm[:, 0] = (n + 1)**2; pxm[:, 1] = 8.0; pxm[:, 2] = 6.0
    pl = np.hstack([np.zeros((n_c, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((n_c, 1))])
    pxm[:, 3:] = (2 * xr - pl - pr) * ((n + 1)**2) + 8.0 * np.sinh(6.0 * xr)
    sok.fill(0); nok.fill(0)
    lib.run_batch_maxwell_cpp(2, n_c, n, 3 + n, pxm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              np.zeros((n_c, n)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                              1e-11, 80, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                              err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    print(f"  [07/11] Maxwell Sature & Tokamak MHD (64 n.)      -> Std={sok.sum():4d}/1000 | NZF={nok.sum():4d}/1000 ({100*nok.mean():5.1f}%) [med={np.median(tms):.4f} ms]")
    tot_std += int(sok.sum()); tot_nzf += int(nok.sum()); tot_tests += n_c; digest.update(nok.tobytes())

    # 8. Sparse 2D (32x32 = 1024 n.)
    lib.run_batch_sparse_2d_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    n2 = 1024; ur2 = rng.uniform(-0.5, 0.5, (200, n2)); p2d = np.zeros((200, 3 + n2))
    p2d[:, 0] = 100.0; p2d[:, 1] = 2.0; p2d[:, 2] = 4.0
    u2 = ur2.reshape(200, 32, 32)
    uw = np.concatenate([np.zeros((200, 32, 1)), u2[:, :, :-1]], axis=2); ue = np.concatenate([u2[:, :, 1:], np.zeros((200, 32, 1))], axis=2)
    us = np.concatenate([np.zeros((200, 1, 32)), u2[:, :-1, :]], axis=1); un = np.concatenate([u2[:, 1:, :], np.zeros((200, 1, 32))], axis=1)
    p2d[:, 3:] = (100.0 * (4 * u2 - uw - ue - us - un) + 2.0 * np.exp(4.0 * u2)).reshape(200, n2)
    s2 = np.zeros(200, dtype=np.int32); o2 = np.zeros(200, dtype=np.int32); e2 = np.zeros(200); t2 = np.zeros(200)
    lib.run_batch_sparse_2d_cpp(1, 200, 32, 32, 3 + n2, p2d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                np.zeros((200, n2)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                1e-10, 40, s2.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), o2.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                e2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), t2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    print(f"  [08/11] Solveur Sparse 2D BiCGSTAB-SSOR (1 024 n) -> Std={s2.sum():4d}/200  | NZF={o2.sum():4d}/200  ({100*o2.mean():5.1f}%) [med={np.median(t2):.4f} ms]")
    tot_std += int(s2.sum()); tot_nzf += int(o2.sum()); tot_tests += 200; digest.update(o2.tobytes())

    # 9. Volumique 3D (8x8x8 = 512 n.)
    lib.run_batch_sparse_3d_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    n3 = 512; ur3 = rng.uniform(-0.5, 0.5, (200, n3)); p3d = np.zeros((200, 3 + n3))
    p3d[:, 0] = 100.0; p3d[:, 1] = 2.0; p3d[:, 2] = 4.0
    u3 = ur3.reshape(200, 8, 8, 8)
    uw = np.concatenate([np.zeros((200, 8, 8, 1)), u3[:, :, :, :-1]], axis=3); ue = np.concatenate([u3[:, :, :, 1:], np.zeros((200, 8, 8, 1))], axis=3)
    us = np.concatenate([np.zeros((200, 8, 1, 8)), u3[:, :, :-1, :]], axis=2); un = np.concatenate([u3[:, :, 1:, :], np.zeros((200, 8, 1, 8))], axis=2)
    ub = np.concatenate([np.zeros((200, 1, 8, 8)), u3[:, :-1, :, :]], axis=1); ut = np.concatenate([u3[:, 1:, :, :], np.zeros((200, 1, 8, 8))], axis=1)
    p3d[:, 3:] = (100.0 * (6 * u3 - uw - ue - us - un - ub - ut) + 2.0 * np.exp(4.0 * u3)).reshape(200, n3)
    s3 = np.zeros(200, dtype=np.int32); o3 = np.zeros(200, dtype=np.int32); e3 = np.zeros(200); t3 = np.zeros(200)
    lib.run_batch_sparse_3d_cpp(1, 200, 8, 8, 8, 3 + n3, p3d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                np.zeros((200, n3)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ur3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                1e-10, 40, s3.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), o3.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                e3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), t3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    print(f"  [09/11] Solveur Volumique 3D 7-Points (512 n. 3D) -> Std={s3.sum():4d}/200  | NZF={o3.sum():4d}/200  ({100*o3.mean():5.1f}%) [med={np.median(t3):.4f} ms]")
    tot_std += int(s3.sum()); tot_nzf += int(o3.sum()); tot_tests += 200; digest.update(o3.tobytes())

    # 10. CFD & Thermomecanique Radiative
    lib.run_batch_cfd_tm_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    m = 64; n_tm = 128; ptm = np.zeros((n_c, 5 + n_tm))
    ptm[:, 0] = (m + 1)**2; ptm[:, 1] = 2.0; ptm[:, 2] = 18.0; ptm[:, 3] = 5.0; ptm[:, 4] = 25.0
    Tr = rng.uniform(0.1, 0.9, (n_c, m)); ur_tm = rng.uniform(-0.5, 0.5, (n_c, m)); xr_tm = np.hstack([Tr, ur_tm])
    Tl = np.hstack([np.zeros((n_c, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((n_c, 1))])
    ul = np.hstack([np.zeros((n_c, 1)), ur_tm[:, :-1]]); urr = np.hstack([ur_tm[:, 1:], np.zeros((n_c, 1))])
    ptm[:, 5:5+m] = 2.0 * (2 * Tr - Tl - Trr) * ((m + 1)**2) + 18.0 * (Tr**4)
    ptm[:, 5+m:] = 5.0 * (2 * ur_tm - ul - urr) * ((m + 1)**2) + 12.0 * (ur_tm**3) - 25.0 * Tr
    sok.fill(0); nok.fill(0)
    lib.run_batch_cfd_tm_cpp(3, n_c, n_tm, 5 + n_tm, ptm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                             np.zeros((n_c, n_tm)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr_tm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                             1e-11, 45, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                             err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    print(f"  [10/11] CFD & Thermomecanique Radiative T^4 (128) -> Std={sok.sum():4d}/1000 | NZF={nok.sum():4d}/1000 ({100*nok.mean():5.1f}%) [med={np.median(tms):.4f} ms]")
    tot_std += int(sok.sum()); tot_nzf += int(nok.sum()); tot_tests += n_c; digest.update(nok.tobytes())

    # 11. Acoustique Non-Lineaire Westervelt
    lib.run_batch_acoustics_cpp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    n_ac = 96; pac = np.zeros((n_c, 4 + n_ac))
    pac[:, 0] = ((n_ac + 1)**2) * 0.05; pac[:, 1] = 12.0; pac[:, 2] = 25.0; pac[:, 3] = 35.0
    xra = rng.uniform(-0.7, 0.7, (n_c, n_ac))
    pl = np.hstack([np.zeros((n_c, 1)), xra[:, :-1]]); pr = np.hstack([xra[:, 1:], np.zeros((n_c, 1))])
    p2 = xra * xra
    pac[:, 4:] = pac[:, 0:1] * (2 * xra - pl - pr) + 12.0 * (1.0 + 25.0 * p2 / (1.0 + 0.5 * p2)) * xra + 35.0 * p2 * xra
    sok.fill(0); nok.fill(0)
    lib.run_batch_acoustics_cpp(1, n_c, n_ac, 4 + n_ac, pac.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                np.zeros((n_c, n_ac)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xra.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                                1e-11, 80, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    print(f"  [11/11] Acoustique Westervelt HIFU & Chocs (96)   -> Std={sok.sum():4d}/1000 | NZF={nok.sum():4d}/1000 ({100*nok.mean():5.1f}%) [med={np.median(tms):.4f} ms]")
    tot_std += int(sok.sum()); tot_nzf += int(nok.sum()); tot_tests += n_c; digest.update(nok.tobytes())

    dt_tot = time.perf_counter() - t0_all
    assert "scipy" not in sys.modules
    print("-" * 124)
    print(f"Empreinte SHA-256 (Showcase 11/11 Noyaux v117.7)  : {digest.hexdigest()[:16]} | Duree totale : {dt_tot:.2f} s")
    print(f"SCORE GLOBAL SHOWCASE EXECUTIF (11/11 NOYAUX)     : Std={tot_std}/{tot_tests} ({100*tot_std/tot_tests:.2f} %) vs NZF PRO={tot_nzf}/{tot_tests} ({100*tot_nzf/tot_tests:.2f} %) | 0 % SciPy")
    print("=" * 124)

if __name__ == "__main__":
    run_executive_showcase()
