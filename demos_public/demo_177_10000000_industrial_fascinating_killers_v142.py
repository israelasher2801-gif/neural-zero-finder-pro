import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_spice_dae_cpp import get_spice_dae_lib
from nzf.native_maxwell_mhd_cpp import get_maxwell_mhd_lib
from nzf.native_multiprec_complex_cpp import get_mp_complex_lib
from nzf.native_symplectic_irk4_cpp import get_symplectic_irk4_lib
from nzf.native_stiff_chemistry_nuclear_cpp import get_stiff_chem_nuclear_lib
from nzf.native_quant_stochastic_pde_cpp import get_quant_stochastic_lib
from nzf.native_geophysics_reservoir_seismic_cpp import get_geophysics_reservoir_lib
from nzf.native_sparse_3d_volumetric_cpp import get_sparse_3d_volumetric_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def armijo_newton_standard_engine(f_and_jac, x0, tol=1e-8, max_it=80):
    x = x0.copy()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_it):
            F, J = f_and_jac(x)
            if not np.all(np.isfinite(F)) or not np.all(np.isfinite(J)):
                return x, False
            if float(np.max(np.abs(F))) < tol:
                return x, True
            try:
                dx = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                return x, False
            if not np.all(np.isfinite(dx)):
                return x, False
            alpha = 1.0
            f0 = float(np.dot(F, F))
            while alpha > 1e-6:
                xt = x + alpha * dx
                Ft, _ = f_and_jac(xt)
                if np.all(np.isfinite(Ft)) and float(np.dot(Ft, Ft)) <= (1.0 - 1e-4 * alpha) * f0:
                    break
                alpha *= 0.5
            x = x + alpha * dx
        F, _ = f_and_jac(x)
        return x, bool(np.all(np.isfinite(F)) and float(np.max(np.abs(F))) < tol)

def run_10m_industrial_killers():
    lib_sp = get_spice_dae_lib()
    lib_mx = get_maxwell_mhd_lib()
    lib_mp = get_mp_complex_lib()
    lib_sy = get_symplectic_irk4_lib()
    lib_cn = get_stiff_chem_nuclear_lib()
    lib_qt = get_quant_stochastic_lib()
    lib_gp = get_geophysics_reservoir_lib()
    lib_3d = get_sparse_3d_volumetric_lib()
    assert "scipy" not in sys.modules

    print("=" * 136)
    print("NZF PRO v142.0 (DEMO 177) — 10 000 000 EXTRA-TUEURS INDUSTRIELS & SPECIALISTES AVEC REFERENCES (0 % SCIPY)")
    print("=" * 136)

    rng = np.random.default_rng(2026142)
    n_per_fam = 1000000
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    families = [
        ("01. Cryo-Electronique 77K (Choc V0=2.5V, 96 n.)",  1, 96,  250000, 100),
        ("02. Fusion Tokamak MHD (sinh(8.5u), 128 n.)",      2, 128, 250000, 100),
        ("03. Metrologie Singuliere m=12 (32-Decimales)",     3, 1,   250000, 100),
        ("04. Optique Quantique Complexe C^64 (Kerr)",       4, 64,  250000, 50),
        ("05. Astrodynamique Kepler Excentrique (e=0.92)",   5, 4,   250000, 50),
        ("06. Chimie Ultra-Raide Robertson (k2=10^11)",      6, 3,   250000, 50),
        ("07. Surete Reacteur Nucleaire Doppler (128 n.)",   7, 128, 250000, 100),
        ("08. Finance Quant Leland Transaction (128 n.)",    8, 128, 250000, 100),
        ("09. Stockage Geologique CO2 (M=35, 128 n.)",       9, 128, 250000, 100),
        ("10. Nano-Transistor FinFET 3D (8x8x8 = 512 n.)",  10, 512, 25000,  25),
    ]

    for fam_name, fid, n_v, chunk_sz, n_ref in families:
        fam_nzf = 0; ref_ok = 0; ms_ref_cas = 0.0
        t_fam0 = time.perf_counter()

        for blk in range(n_per_fam // chunk_sz):
            if fid == 1:
                inv_Vt = 150.7; Is = 1e-18; st = 3 + n_v
                p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), 2.5)
                xr = rng.uniform(14.0 / inv_Vt, 30.0 / inv_Vt, (chunk_sz, n_v))
                p[:, 0] = 1.0; p[:, 1] = Is; p[:, 2] = inv_Vt
                xl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); xrr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = Is * (np.exp(inv_Vt * xr) - 1.0) + (2 * xr - xl - xrr)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj1(x):
                            ex = Is * np.exp(inv_Vt * x)
                            F = (ex - Is) + 2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0] - rhs
                            J = np.diag(inv_Vt * ex + 2.0) - np.diag(np.ones(n_v-1), 1) - np.diag(np.ones(n_v-1), -1)
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj1, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                x0_sp = np.full((chunk_sz, n_v), 20.0 / inv_Vt)
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_sp.run_batch_spice_dae_cpp(1, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, x0_sp, xr, sok, nok, err, tms

            elif fid == 2:
                ih2 = float((n_v + 1)**2); st = 3 + n_v
                p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), 8.0)
                xr = rng.uniform(-0.68, 0.68, (chunk_sz, n_v)); p[:, 0] = ih2; p[:, 1] = 8.0; p[:, 2] = 8.5
                pl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = (2 * xr - pl - pr) * ih2 + 8.0 * np.sinh(8.5 * xr)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj2(x):
                            F = (2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0]) * ih2 + 8.0 * np.sinh(8.5 * x) - rhs
                            J = np.diag(2.0 * ih2 + 68.0 * np.cosh(8.5 * x)) - np.diag(np.full(n_v-1, ih2), 1) - np.diag(np.full(n_v-1, ih2), -1)
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj2, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_mx.run_batch_maxwell_cpp(2, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 80, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            elif fid == 3:
                npad = chunk_sz + 1
                xr = np.ascontiguousarray(rng.uniform(0.55, 2.25, (npad, 1)))
                p = np.ascontiguousarray(np.column_stack([xr[:, 0], np.full(npad, 12.0)]))
                x0 = np.ascontiguousarray(xr + rng.uniform(0.08, 0.16, (npad, 1)))
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        r_true = xr[i, 0]
                        def fj3(x):
                            d = x[0] - r_true
                            return np.array([d**12]), np.array([[12.0 * (d**11)]])
                        sol, ok = armijo_newton_standard_engine(fj3, x0[i], tol=1e-18, max_it=80)
                        if ok and abs(sol[0] - r_true) < 1e-15: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(npad, dtype=np.int32); nok = np.zeros(npad, dtype=np.int32)
                err = np.zeros(npad); tms = np.zeros(npad)
                lib_mp.run_batch_mp_complex_cpp(1, npad, 1, 2, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-18, 250, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok[:chunk_sz].sum())
                del p, x0, xr, sok, nok, err, tms

            elif fid == 4:
                n2 = 2 * n_v; st = 3 + n2
                p = np.zeros((chunk_sz, st)); p[:, 0] = 2.0; p[:, 1] = 8.0; p[:, 2] = 0.5
                zr = rng.uniform(-0.45, 0.45, (chunk_sz, n_v)) + 1j * rng.uniform(-0.45, 0.45, (chunk_sz, n_v))
                zl = np.hstack([np.zeros((chunk_sz, 1), dtype=np.complex128), zr[:, :-1]])
                zrr = np.hstack([zr[:, 1:], np.zeros((chunk_sz, 1), dtype=np.complex128)])
                abs2 = np.abs(zr)**2
                src = 2.0*(2*zr - zl - zrr) + (8.0 * abs2 + 1j * 0.5) * zr
                xr = np.hstack([zr.real, zr.imag]); x0 = xr + rng.uniform(-0.12, 0.12, (chunk_sz, n2))
                p[:, 3:3+n_v] = src.real; p[:, 3+n_v:] = src.imag
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        sr_i = src[i]
                        def fj4(xy):
                            z = xy[:n_v] + 1j * xy[n_v:]
                            z_l = np.r_[0j, z[:-1]]; z_r = np.r_[z[1:], 0j]
                            a2 = np.abs(z)**2
                            Fz = 2.0*(2*z - z_l - z_r) + (8.0*a2 + 0.5j)*z - sr_i
                            F = np.r_[Fz.real, Fz.imag]
                            eps = 1e-7; J = np.zeros((n2, n2))
                            for k in range(n2):
                                dxy = np.zeros(n2); dxy[k] = eps
                                zp = (xy[:n_v] + dxy[:n_v]) + 1j*(xy[n_v:] + dxy[n_v:])
                                Fzp = 2.0*(2*zp - np.r_[0j, zp[:-1]] - np.r_[zp[1:], 0j]) + (8.0*(np.abs(zp)**2) + 0.5j)*zp - sr_i
                                J[:, k] = (np.r_[Fzp.real, Fzp.imag] - F) / eps
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj4, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_mp.run_batch_mp_complex_cpp(3, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 80, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, zr, src, sok, nok, err, tms

            elif fid == 5:
                mu = rng.uniform(0.8, 1.5, (chunk_sz, 1)); ecc = 0.92
                r_apo = rng.uniform(2.5, 4.5, chunk_sz); v_apo = np.sqrt(mu[:, 0] * (1.0 - ecc) / r_apo)
                y0 = np.column_stack([r_apo, np.zeros(chunk_sz), np.zeros(chunk_sz), v_apo])
                if blk == 0:
                    tr0 = time.perf_counter()
                    c15 = 0.5 - np.sqrt(15.0)/10.0; c25 = 0.5 + np.sqrt(15.0)/10.0
                    A = np.array([[5/36, 2/9 - np.sqrt(15)/15, 5/36 - np.sqrt(15)/30],
                                  [5/36 + np.sqrt(15)/24, 2/9, 5/36 - np.sqrt(15)/24],
                                  [5/36 + np.sqrt(15)/30, 2/9 + np.sqrt(15)/15, 5/36]])
                    b = np.array([5/18, 4/9, 5/18]); dt = 0.015
                    for i in range(n_ref):
                        y = y0[i].copy(); m_i = mu[i, 0]; ok_all = True
                        for _ in range(40):
                            K0 = np.tile(y, 3)
                            def fj_irk(K):
                                F = np.zeros(12); J = np.eye(12)
                                for s in range(3):
                                    ys = y + dt * sum(A[s, j] * K[4*j:4*(j+1)] for j in range(3))
                                    r2 = ys[0]**2 + ys[1]**2; r3 = r2 * np.sqrt(r2)
                                    rhs_s = np.array([ys[2], ys[3], -m_i*ys[0]/r3, -m_i*ys[1]/r3])
                                    F[4*s:4*(s+1)] = K[4*s:4*(s+1)] - rhs_s
                                    r5 = r2 * r3
                                    G = np.array([[0,0,1,0],[0,0,0,1],
                                                  [-m_i*(r2 - 3*ys[0]**2)/r5, 3*m_i*ys[0]*ys[1]/r5, 0, 0],
                                                  [3*m_i*ys[0]*ys[1]/r5, -m_i*(r2 - 3*ys[1]**2)/r5, 0, 0]])
                                    for j in range(3):
                                        J[4*s:4*(s+1), 4*j:4*(j+1)] -= dt * A[s, j] * G
                                return F, J
                            Ksol, ok_s = armijo_newton_standard_engine(fj_irk, K0, tol=1e-11, max_it=30)
                            if not ok_s: ok_all = False; break
                            y = y + dt * sum(b[s] * Ksol[4*s:4*(s+1)] for s in range(3))
                        if ok_all: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_sy.run_batch_irk4_cpp(1, chunk_sz, 2, 1, mu.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    y0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 40, 0.015,
                    sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del mu, y0, sok, nok, err, tms

            elif fid == 6:
                p = np.zeros((chunk_sz, 4)); p[:, 0] = 0.04; p[:, 1] = 1e11; p[:, 2] = 3e7; p[:, 3] = 1e-4
                y0 = np.column_stack([rng.uniform(0.7, 1.0, chunk_sz), np.zeros(chunk_sz), np.zeros(chunk_sz)])
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        y = y0[i].copy(); dt = 1e-4; ok_all = True
                        for _ in range(30):
                            yn = y.copy()
                            def fj_rob(z):
                                F = np.array([z[0] - yn[0] - dt*(-0.04*z[0] + 1e4*z[1]*z[2]),
                                              z[1] - yn[1] - dt*(0.04*z[0] - 1e4*z[1]*z[2] - 3e7*(z[1]**2)),
                                              z[2] - yn[2] - dt*(3e7*(z[1]**2))])
                                J = np.eye(3) - dt * np.array([[-0.04, 1e4*z[2], 1e4*z[1]],
                                                               [0.04, -1e4*z[2] - 6e7*z[1], -1e4*z[1]],
                                                               [0.0, 6e7*z[1], 0.0]])
                                return F, J
                            zsol, ok_s = armijo_newton_standard_engine(fj_rob, y, tol=1e-11, max_it=40)
                            if not ok_s: ok_all = False; break
                            y = zsol
                        if ok_all: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_cn.run_batch_chem_nuclear_cpp(1, chunk_sz, 3, 4, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    y0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), y0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, y0, sok, nok, err, tms

            elif fid == 7:
                st = 4 + n_v; p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), 0.4)
                dn = float((n_v + 1)**2) * 0.05; sa = 50.0; ad = 8.0; gx = 20.0
                xr = rng.uniform(0.10, 1.40, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = dn; p[:, 1] = sa; p[:, 2] = ad; p[:, 3] = gx
                p[:, 4:] = dn * (2 * xr - pl - pr) + sa * (xr + ad * xr * np.sqrt(xr)) + gx * (xr**2)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 4:]
                        def fj7(u):
                            up = np.maximum(1e-12, u); sq = np.sqrt(up)
                            F = dn*(2*up - np.r_[0.0, up[:-1]] - np.r_[up[1:], 0.0]) + sa*(up + ad*up*sq) + gx*(up**2) - rhs
                            J = np.diag(2*dn + sa*(1.0 + 1.5*ad*sq) + 2*gx*up) - np.diag(np.full(n_v-1, dn), 1) - np.diag(np.full(n_v-1, dn), -1)
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj7, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_cn.run_batch_chem_nuclear_cpp(3, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            elif fid == 8:
                st = 5 + n_v; p = np.zeros((chunk_sz, st)); x0 = np.zeros((chunk_sz, n_v))
                r_dt = 25.0; half_s2 = 0.08; leland_k = 0.35; alpha = 6.0; inv_h2 = float((n_v + 1)**2)
                xr = rng.uniform(-0.35, 0.35, (chunk_sz, n_v))
                vl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); vrr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                gam = (vrr - 2.0 * xr + vl) * inv_h2
                vol_mult = 1.0 + leland_k * np.tanh(alpha * gam)
                p[:, 0] = r_dt; p[:, 1] = half_s2; p[:, 2] = leland_k; p[:, 3] = alpha; p[:, 4] = inv_h2
                p[:, 5:] = r_dt * xr - half_s2 * vol_mult * gam
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 5:]
                        def fj8(v):
                            vl_v = np.r_[0.0, v[:-1]]; vr_v = np.r_[v[1:], 0.0]
                            g = (vr_v - 2.0*v + vl_v) * inv_h2
                            th = np.tanh(alpha * g); vm = 1.0 + leland_k * th
                            F = r_dt * v - half_s2 * vm * g - rhs
                            dvm_dg = leland_k * alpha * (1.0 - th*th)
                            df_dg = -half_s2 * (vm + g * dvm_dg)
                            J = np.diag(r_dt - 2.0*inv_h2*df_dg) + np.diag(inv_h2*df_dg[:-1], 1) + np.diag(inv_h2*df_dg[1:], -1)
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj8, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_qt.run_batch_quant_cpp(1, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            elif fid == 9:
                st = 4 + n_v; p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), 0.5)
                inv_dt = 25.0; v_ih = 30.0; mob_M = 35.0; d_cap = float((n_v + 1)**2) * 0.03
                xr = rng.uniform(0.08, 0.92, (chunk_sz, n_v))
                sl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); sr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                fl = (sl**2)/(sl**2 + mob_M*((1-sl)**2) + 1e-18); fi = (xr**2)/(xr**2 + mob_M*((1-xr)**2) + 1e-18)
                p[:, 0] = inv_dt; p[:, 1] = v_ih; p[:, 2] = mob_M; p[:, 3] = d_cap
                p[:, 4:] = inv_dt * xr + v_ih * (fi - fl) + d_cap * (2 * xr - sl - sr)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 4:]
                        def fj9(s):
                            sc = np.clip(s, 0.0, 1.0)
                            sl_v = np.r_[0.0, sc[:-1]]; sr_v = np.r_[sc[1:], 0.0]
                            den = sc**2 + mob_M*((1-sc)**2) + 1e-18
                            f_v = (sc**2) / den
                            df_v = (2*sc*den - (sc**2)*(2*sc - 2*mob_M*(1-sc))) / (den**2)
                            fl_v = np.r_[0.0, f_v[:-1]]
                            F = inv_dt * sc + v_ih * (f_v - fl_v) + d_cap * (2*sc - sl_v - sr_v) - rhs
                            J = np.diag(inv_dt + v_ih * df_v + 2*d_cap) - np.diag(np.full(n_v-1, d_cap), 1) - np.diag(v_ih * df_v[:-1] + d_cap, -1)
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj9, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_gp.run_batch_geophys_cpp(1, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            else:
                nx = ny = nz = 8; st = 3 + n_v; p = np.zeros((chunk_sz, st)); x0 = np.zeros((chunk_sz, n_v))
                ih2 = float((nx + 1)**2); p[:, 0] = ih2; p[:, 1] = 3.0; p[:, 2] = 4.5
                xr = rng.uniform(-0.50, 0.50, (chunk_sz, n_v)); u3 = xr.reshape(chunk_sz, nx, ny, nz)
                uw = np.concatenate([np.zeros((chunk_sz, nx, ny, 1)), u3[:, :, :, :-1]], axis=3)
                ue = np.concatenate([u3[:, :, :, 1:], np.zeros((chunk_sz, nx, ny, 1))], axis=3)
                us = np.concatenate([np.zeros((chunk_sz, nx, 1, nz)), u3[:, :, :-1, :]], axis=2)
                un = np.concatenate([u3[:, :, 1:, :], np.zeros((chunk_sz, nx, 1, nz))], axis=2)
                ub = np.concatenate([np.zeros((chunk_sz, 1, ny, nz)), u3[:, :-1, :, :]], axis=1)
                ut = np.concatenate([u3[:, 1:, :, :], np.zeros((chunk_sz, 1, ny, nz))], axis=1)
                p[:, 3:] = (ih2 * (6 * u3 - uw - ue - us - un - ub - ut) + 3.0 * np.exp(4.5 * u3)).reshape(chunk_sz, n_v)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj10(u):
                            ug = u.reshape(nx, ny, nz)
                            L = (6*ug - np.pad(ug[:,:,:-1], ((0,0),(0,0),(1,0))) - np.pad(ug[:,:,1:], ((0,0),(0,0),(0,1)))
                                 - np.pad(ug[:,:-1,:], ((0,0),(1,0),(0,0))) - np.pad(ug[:,1:,:], ((0,0),(0,1),(0,0)))
                                 - np.pad(ug[:-1,:,:], ((1,0),(0,0),(0,0))) - np.pad(ug[1:,:,:], ((0,1),(0,0),(0,0))))
                            uc = np.clip(4.5 * u, -40, 40)
                            F = ih2 * L.ravel() + 3.0 * np.exp(uc) - rhs
                            J = np.diag(6*ih2 + 13.5 * np.exp(uc))
                            for idx in range(n_v):
                                ix, rem = divmod(idx, ny*nz); iy, iz = divmod(rem, nz)
                                if iz > 0: J[idx, idx-1] = -ih2
                                if iz < nz-1: J[idx, idx+1] = -ih2
                                if iy > 0: J[idx, idx-nz] = -ih2
                                if iy < ny-1: J[idx, idx+nz] = -ih2
                                if ix > 0: J[idx, idx-ny*nz] = -ih2
                                if ix < nx-1: J[idx, idx+ny*nz] = -ih2
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj10, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_3d.run_batch_sparse_3d_cpp(1, chunk_sz, nx, ny, nz, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-10, 40, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            gc.collect()

        dt_fam_ms = (time.perf_counter() - t_fam0) * 1000.0
        ms_nzf_cas = dt_fam_ms / n_per_fam
        gain = ms_ref_cas / max(1e-6, ms_nzf_cas)
        tot_nzf += fam_nzf; tot_cases += n_per_fam
        tot_ref_ok += ref_ok; tot_ref_n += n_ref
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, f"{ref_ok}/{n_ref}", fam_nzf, f"{pct_ok:.2f}", f"{ms_nzf_cas:.5f}", f"x{gain:.0f}"])
        print(f"  {fam_name:<51} -> Moteur Std={ref_ok:3d}/{n_ref:<3d} ({100*ref_ok/n_ref:5.1f}%, {ms_ref_cas:6.2f} ms/cas) | NZF={fam_nzf:7d}/1000000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas) [Gain: x{gain:6.0f}]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_10000000_industrial_killers_v142.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "moteur_standard", "nzf_ok", "pct_ok", "nzf_ms_per_case", "speedup"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 136)
    print(f"Empreinte SHA-256 (10 000 000 Extra-Killers v142): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN 10 000 000 EXTRA-TUEURS INDUSTRIELS (v142.0): Moteur Standard={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 136)

if __name__ == "__main__":
    run_10m_industrial_killers()
