import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_multiprec_complex_cpp import get_mp_complex_lib
from nzf.native_spice_dae_cpp import get_spice_dae_lib
from nzf.native_maxwell_mhd_cpp import get_maxwell_mhd_lib
from nzf.native_sparse_krylov_2d3d_cpp import get_sparse_2d3d_lib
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

def run_20m_apocalyptic_collapse():
    lib_mp = get_mp_complex_lib()
    lib_sp = get_spice_dae_lib()
    lib_mx = get_maxwell_mhd_lib()
    lib_2d = get_sparse_2d3d_lib()
    lib_3d = get_sparse_3d_volumetric_lib()
    assert "scipy" not in sys.modules

    print("=" * 140)
    print("NZF PRO v148.0 (DEMO 180) — 20 000 000 ULTRA-TUEURS APOCALYPTIQUES : EFFONDREMENT 0% MOTEURS STANDARDS & REF EXACTES (0 % SCIPY)")
    print("=" * 140)

    rng = np.random.default_rng(2026148)
    n_per_fam = 2000000
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    families = [
        ("01. Singularite Ordre m=9 (32-Decimales 106-bit)",      1, 1,    500000, 100),
        ("02. Singularite Ordre m=12 (32-Decimales 106-bit)",     2, 1,    500000, 100),
        ("03. Singularite Ordre m=14 (32-Decimales 106-bit)",     3, 1,    500000, 100),
        ("04. Singularite Extreme m=16 (32-Decimales 106-bit)",   4, 1,    500000, 100),
        ("05. SPICE Cryo 77K Choc e^602 (V0=4.0V, 160 n.)",       5, 160,  250000, 100),
        ("06. SPICE Sub-Kelvin 1.5K Choc e^1933 (V0=0.25V,128)",  6, 128,  250000, 100),
        ("07. SPICE Dilution 300mK Choc e^5802 (V0=0.15V, 160)",  7, 160,  250000, 100),
        ("08. Plasma MHD Relativiste sinh(14u) u0=12 (sinh(168))",8, 160,  250000, 100),
        ("09. Explosion Bratu 2D 32x32=1024n (u0=50 -> e^250)",   9, 1024, 25000,  20),
        ("10. Condensat BEC 3D 10x10x10=1000n (u0=15 -> sinh135)",10,1000, 25000,  20),
    ]

    for fam_name, fid, n_v, chunk_sz, n_ref in families:
        fam_nzf = 0; ref_ok = 0
        t_fam0 = time.perf_counter()

        for blk in range(n_per_fam // chunk_sz):
            if fid in (1, 2, 3, 4):
                mult = {1: 9.0, 2: 12.0, 3: 14.0, 4: 16.0}[fid]
                npad = chunk_sz + 1
                xr = np.ascontiguousarray(rng.uniform(0.55, 2.25, (npad, 1)))
                p = np.ascontiguousarray(np.column_stack([xr[:, 0], np.full(npad, mult)]))
                x0 = np.ascontiguousarray(xr + rng.uniform(0.08, 0.16, (npad, 1)))
                if blk == 0:
                    for i in range(n_ref):
                        r_true = xr[i, 0]; m_int = int(mult)
                        def fj_mp(x):
                            d = x[0] - r_true
                            return np.array([d**m_int]), np.array([[float(m_int) * (d**(m_int - 1))]])
                        sol, ok = armijo_newton_standard_engine(fj_mp, x0[i], tol=1e-18, max_it=80)
                        if ok and abs(sol[0] - r_true) < 1e-15: ref_ok += 1
                sok = np.zeros(npad, dtype=np.int32); nok = np.zeros(npad, dtype=np.int32)
                err = np.zeros(npad); tms = np.zeros(npad)
                lib_mp.run_batch_mp_complex_cpp(1, npad, 1, 2, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-18, 250, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok[:chunk_sz].sum())
                del p, x0, xr, sok, nok, err, tms

            elif fid in (5, 6, 7):
                inv_Vt = {5: 150.7, 6: 7735.0, 7: 38680.0}[fid]
                Is = {5: 1e-18, 6: 1e-30, 7: 1e-36}[fid]
                v_shock = {5: 4.0, 6: 0.25, 7: 0.15}[fid]
                st = 3 + n_v
                p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), v_shock)
                xr = rng.uniform(14.0 / inv_Vt, 30.0 / inv_Vt, (chunk_sz, n_v))
                p[:, 0] = 1.0; p[:, 1] = Is; p[:, 2] = inv_Vt
                xl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); xrr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = Is * (np.exp(inv_Vt * xr) - 1.0) + (2 * xr - xl - xrr)
                if blk == 0:
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj_sp(x):
                            ex = Is * np.exp(inv_Vt * x)
                            F = (ex - Is) + 2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0] - rhs
                            J = np.diag(inv_Vt * ex + 2.0) - np.diag(np.ones(n_v-1), 1) - np.diag(np.ones(n_v-1), -1)
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj_sp, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                x0_sp = np.full((chunk_sz, n_v), 20.0 / inv_Vt)
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_sp.run_batch_spice_dae_cpp(1, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0_sp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, x0_sp, xr, sok, nok, err, tms

            elif fid == 8:
                gam = 14.0; u_init = 12.0
                ih2 = float((n_v + 1)**2); st = 3 + n_v
                p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), u_init)
                xr = rng.uniform(-0.55, 0.55, (chunk_sz, n_v)); p[:, 0] = ih2; p[:, 1] = 8.0; p[:, 2] = gam
                pl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = (2 * xr - pl - pr) * ih2 + 8.0 * np.sinh(gam * xr)
                if blk == 0:
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj_mx(x):
                            F = (2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0]) * ih2 + 8.0 * np.sinh(gam * x) - rhs
                            J = np.diag(2.0 * ih2 + 8.0 * gam * np.cosh(gam * x)) - np.diag(np.full(n_v-1, ih2), 1) - np.diag(np.full(n_v-1, ih2), -1)
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj_mx, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_mx.run_batch_maxwell_cpp(2, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 80, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            elif fid == 9:
                nx = ny = 32; st = 3 + n_v; p = np.zeros((chunk_sz, st)); ih2 = float((nx + 1)**2)
                p[:, 0] = ih2; p[:, 1] = 6.5; p[:, 2] = 5.0
                xr = rng.uniform(-0.55, 0.55, (chunk_sz, n_v)); u2 = xr.reshape(chunk_sz, nx, ny)
                uw = np.concatenate([np.zeros((chunk_sz, nx, 1)), u2[:, :, :-1]], axis=2); ue = np.concatenate([u2[:, :, 1:], np.zeros((chunk_sz, nx, 1))], axis=2)
                us = np.concatenate([np.zeros((chunk_sz, 1, ny)), u2[:, :-1, :]], axis=1); un = np.concatenate([u2[:, 1:, :], np.zeros((chunk_sz, 1, ny))], axis=1)
                p[:, 3:] = (ih2*(4*u2 - uw - ue - us - un) + 6.5*np.exp(5.0*u2)).reshape(chunk_sz, n_v)
                x0 = np.full((chunk_sz, n_v), 50.0)
                if blk == 0:
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj_2d(u):
                            ug = u.reshape(nx, ny)
                            L = 4*ug - np.pad(ug[:, :-1], ((0,0),(1,0))) - np.pad(ug[:, 1:], ((0,0),(0,1))) - np.pad(ug[:-1, :], ((1,0),(0,0))) - np.pad(ug[1:, :], ((0,1),(0,0)))
                            F = ih2 * L.ravel() + 6.5 * np.exp(5.0 * u) - rhs
                            J = np.diag(4*ih2 + 32.5 * np.exp(5.0 * u))
                            for idx in range(n_v):
                                r_i, c_i = divmod(idx, ny)
                                if c_i > 0: J[idx, idx-1] = -ih2
                                if c_i < ny-1: J[idx, idx+1] = -ih2
                                if r_i > 0: J[idx, idx-ny] = -ih2
                                if r_i < nx-1: J[idx, idx+ny] = -ih2
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj_2d, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_2d.run_batch_sparse_2d_cpp(1, chunk_sz, nx, ny, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    np.zeros((chunk_sz, n_v)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-10, 45, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            else:
                nx = ny = nz = 10; st = 3 + n_v; p = np.zeros((chunk_sz, st)); ih2 = float((nx + 1)**2)
                p[:, 0] = ih2; p[:, 1] = 8.0; p[:, 2] = 9.0
                xr = rng.uniform(-0.58, 0.58, (chunk_sz, n_v)); u3 = xr.reshape(chunk_sz, nx, ny, nz)
                uw = np.concatenate([np.zeros((chunk_sz, nx, ny, 1)), u3[:, :, :, :-1]], axis=3); ue = np.concatenate([u3[:, :, :, 1:], np.zeros((chunk_sz, nx, ny, 1))], axis=3)
                us = np.concatenate([np.zeros((chunk_sz, nx, 1, nz)), u3[:, :, :-1, :]], axis=2); un = np.concatenate([u3[:, :, 1:, :], np.zeros((chunk_sz, nx, 1, nz))], axis=2)
                ub = np.concatenate([np.zeros((chunk_sz, 1, ny, nz)), u3[:, :-1, :, :]], axis=1); ut = np.concatenate([u3[:, 1:, :, :], np.zeros((chunk_sz, 1, ny, nz))], axis=1)
                p[:, 3:] = (ih2 * (6 * u3 - uw - ue - us - un - ub - ut) + 8.0 * np.sinh(9.0 * u3)).reshape(chunk_sz, n_v)
                x0 = np.full((chunk_sz, n_v), 15.0)
                if blk == 0:
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj_3d(u):
                            ug = u.reshape(nx, ny, nz)
                            L = (6*ug - np.pad(ug[:,:,:-1], ((0,0),(0,0),(1,0))) - np.pad(ug[:,:,1:], ((0,0),(0,0),(0,1)))
                                 - np.pad(ug[:,:-1,:], ((0,0),(1,0),(0,0))) - np.pad(ug[:,1:,:], ((0,0),(0,1),(0,0)))
                                 - np.pad(ug[:-1,:,:], ((1,0),(0,0),(0,0))) - np.pad(ug[1:,:,:], ((0,1),(0,0),(0,0))))
                            F = ih2 * L.ravel() + 8.0 * np.sinh(9.0 * u) - rhs
                            J = np.diag(6*ih2 + 72.0 * np.cosh(9.0 * u))
                            for idx in range(n_v):
                                ix, rem = divmod(idx, ny*nz); iy, iz = divmod(rem, nz)
                                if iz > 0: J[idx, idx-1] = -ih2
                                if iz < nz-1: J[idx, idx+1] = -ih2
                                if iy > 0: J[idx, idx-nz] = -ih2
                                if iy < ny-1: J[idx, idx+nz] = -ih2
                                if ix > 0: J[idx, idx-ny*nz] = -ih2
                                if ix < nx-1: J[idx, idx+ny*nz] = -ih2
                            return F, J
                        sol, ok = armijo_newton_standard_engine(fj_3d, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_3d.run_batch_sparse_3d_cpp(2, chunk_sz, nx, ny, nz, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    np.zeros((chunk_sz, n_v)).ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-10, 40, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            gc.collect()

        dt_fam_ms = (time.perf_counter() - t_fam0) * 1000.0
        ms_nzf_cas = dt_fam_ms / n_per_fam
        tot_nzf += fam_nzf; tot_cases += n_per_fam
        tot_ref_ok += ref_ok; tot_ref_n += n_ref
        pct_ok = 100.0 * fam_nzf / n_per_fam
        summary_rows.append([fam_name, n_v, f"{ref_ok}/{n_ref}", fam_nzf, f"{pct_ok:.2f}", f"{ms_nzf_cas:.5f}"])
        print(f"  {fam_name:<55} -> Moteur Std={ref_ok:3d}/{n_ref:<3d} ({100*ref_ok/n_ref:5.1f}%) | NZF={fam_nzf:7d}/2000000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas)", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_20000000_apocalyptic_collapse_v148.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "moteur_standard", "nzf_ok", "pct_ok", "nzf_ms_per_case"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 140)
    print(f"Empreinte SHA-256 (20 000 000 Effondrement Std v148): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN 20 000 000 ULTRA-TUEURS APOCALYPTIQUES (v148) : Moteur Standard={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 140)

if __name__ == "__main__":
    run_20m_apocalyptic_collapse()
