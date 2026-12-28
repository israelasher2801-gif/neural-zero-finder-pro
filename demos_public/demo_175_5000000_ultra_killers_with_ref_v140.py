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
from nzf.native_cfd_thermomech_cpp import get_cfd_thermomech_lib
from nzf.native_geophysics_reservoir_seismic_cpp import get_geophysics_reservoir_lib
from nzf.native_nonlinear_acoustics_shock_cpp import get_nonlinear_acoustics_lib
from nzf.native_nonlinear_mechanics_cpp import get_nonlinear_mech_lib
from nzf.native_stiff_chemistry_nuclear_cpp import get_stiff_chem_nuclear_lib
from nzf.native_quant_stochastic_pde_cpp import get_quant_stochastic_lib
from nzf.native_sparse_3d_volumetric_cpp import get_sparse_3d_volumetric_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def armijo_newton_ref(f_and_jac, x0, tol=1e-8, max_it=80):
    x = x0.copy()
    for _ in range(max_it):
        F, J = f_and_jac(x)
        if float(np.max(np.abs(F))) < tol:
            return x, True
        try:
            dx = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(J + 1e-6 * np.eye(len(x)), -F, rcond=None)[0]
        alpha = 1.0
        f0 = float(np.dot(F, F))
        while alpha > 1e-6:
            xt = x + alpha * dx
            Ft, _ = f_and_jac(xt)
            if float(np.dot(Ft, Ft)) <= (1.0 - 1e-4 * alpha) * f0:
                break
            alpha *= 0.5
        x = x + alpha * dx
    F, _ = f_and_jac(x)
    return x, float(np.max(np.abs(F))) < tol

def run_5m_ultra_killers():
    lib_sp = get_spice_dae_lib()
    lib_mx = get_maxwell_mhd_lib()
    lib_cf = get_cfd_thermomech_lib()
    lib_gp = get_geophysics_reservoir_lib()
    lib_ac = get_nonlinear_acoustics_lib()
    lib_mc = get_nonlinear_mech_lib()
    lib_cn = get_stiff_chem_nuclear_lib()
    lib_qt = get_quant_stochastic_lib()
    lib_3d = get_sparse_3d_volumetric_lib()
    assert "scipy" not in sys.modules

    print("=" * 132)
    print("NZF PRO v140.0 (DEMO 175) — 5 000 000 ULTRA-TUEURS SANS BIAIS AVEC REFERENCES & BASELINE GLOBALISEE (0 % SCIPY)")
    print("=" * 132)

    rng = np.random.default_rng(2026140)
    n_per_fam = 500000
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    families = [
        ("01. SPICE Cryo 77K Ultra-Raide (96 n.)",          1, 96,  250000, 100),
        ("02. Tokamak MHD Grad-Shafranov (128 n.)",         2, 128, 250000, 100),
        ("03. Thermomecanique Radiative T^4 (128 v.)",      3, 128, 250000, 100),
        ("04. Reservoir Geothermique CO2 (M=30, 128 n.)",   4, 128, 250000, 100),
        ("05. Sismique Liquefaction Hardin-Drnevich(128)",  5, 128, 250000, 100),
        ("06. Acoustique Focalisee HIFU Westervelt (128)",  6, 128, 250000, 100),
        ("07. Contact Signorini & Hyperelasticite (128)",   7, 128, 250000, 100),
        ("08. Reacteur Nucleaire Effet Doppler (128 n.)",   8, 128, 250000, 100),
        ("09. Finance Quant Controle Optimal HJB (128)",    9, 128, 250000, 100),
        ("10. Transistor FinFET 3D Boltzmann (8x8x8=512)", 10, 512, 25000,  25),
    ]

    for fam_name, fid, n_v, chunk_sz, n_ref in families:
        fam_nzf = 0; ref_ok = 0; ms_ref_cas = 0.0
        t_fam0 = time.perf_counter()

        for blk in range(n_per_fam // chunk_sz):
            sok = np.zeros(chunk_sz, dtype=np.int32)
            nok = np.zeros(chunk_sz, dtype=np.int32)
            err = np.zeros(chunk_sz, dtype=np.float64)
            tms = np.zeros(chunk_sz, dtype=np.float64)

            if fid == 1:
                inv_Vt = 150.7; Is = 1e-18; st = 3 + n_v
                p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), 0.32)
                xr = rng.uniform(14.0 / inv_Vt, 30.0 / inv_Vt, (chunk_sz, n_v))
                p[:, 0] = 1.0; p[:, 1] = Is; p[:, 2] = inv_Vt
                xl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); xrr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = Is * (np.exp(inv_Vt * xr) - 1.0) + (2 * xr - xl - xrr)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj(x):
                            ex = Is * np.exp(np.clip(inv_Vt * x, -50, 80))
                            F = (ex - Is) + 2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0] - rhs
                            J = np.diag(inv_Vt * ex + 2.0) - np.diag(np.ones(n_v-1), 1) - np.diag(np.ones(n_v-1), -1)
                            return F, J
                        sol, ok = armijo_newton_ref(fj, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                lib_sp.run_batch_spice_dae_cpp(1, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 2:
                ih2 = float((n_v + 1)**2); st = 3 + n_v
                p = np.zeros((chunk_sz, st)); x0 = np.zeros((chunk_sz, n_v))
                xr = rng.uniform(-0.72, 0.72, (chunk_sz, n_v)); p[:, 0] = ih2; p[:, 1] = 8.0; p[:, 2] = 7.2
                pl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = (2 * xr - pl - pr) * ih2 + 8.0 * np.sinh(7.2 * xr)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj(x):
                            xc = np.clip(7.2 * x, -40, 40)
                            F = (2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0]) * ih2 + 8.0 * np.sinh(xc) - rhs
                            J = np.diag(2.0 * ih2 + 57.6 * np.cosh(xc)) - np.diag(np.full(n_v-1, ih2), 1) - np.diag(np.full(n_v-1, ih2), -1)
                            return F, J
                        sol, ok = armijo_newton_ref(fj, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                lib_mx.run_batch_maxwell_cpp(2, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 3:
                m = n_v // 2; st = 5 + n_v; p = np.zeros((chunk_sz, st)); x0 = np.zeros((chunk_sz, n_v))
                ih2 = float((m + 1)**2); Tr = rng.uniform(0.1, 0.9, (chunk_sz, m)); ur_v = rng.uniform(-0.5, 0.5, (chunk_sz, m))
                xr = np.hstack([Tr, ur_v])
                Tl = np.hstack([np.zeros((chunk_sz, 1)), Tr[:, :-1]]); Trr = np.hstack([Tr[:, 1:], np.zeros((chunk_sz, 1))])
                ul = np.hstack([np.zeros((chunk_sz, 1)), ur_v[:, :-1]]); urr = np.hstack([ur_v[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = ih2; p[:, 1] = 2.0; p[:, 2] = 24.0; p[:, 3] = 5.0; p[:, 4] = 30.0
                p[:, 5:5+m] = 2.0 * (2 * Tr - Tl - Trr) * ih2 + 24.0 * (Tr**4)
                p[:, 5+m:] = 5.0 * (2 * ur_v - ul - urr) * ih2 + 12.0 * (ur_v**3) - 30.0 * Tr
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhsT = p[i, 5:5+m]; rhsU = p[i, 5+m:]
                        def fj(x):
                            T = x[:m]; U = x[m:]
                            FT = 2.0*(2*T - np.r_[0.0, T[:-1]] - np.r_[T[1:], 0.0])*ih2 + 24.0*(T**4) - rhsT
                            FU = 5.0*(2*U - np.r_[0.0, U[:-1]] - np.r_[U[1:], 0.0])*ih2 + 12.0*(U**3) - 30.0*T - rhsU
                            JTT = np.diag(4.0*ih2 + 96.0*(T**3)) - np.diag(np.full(m-1, 2.0*ih2), 1) - np.diag(np.full(m-1, 2.0*ih2), -1)
                            JUU = np.diag(10.0*ih2 + 36.0*(U**2)) - np.diag(np.full(m-1, 5.0*ih2), 1) - np.diag(np.full(m-1, 5.0*ih2), -1)
                            J = np.block([[JTT, np.zeros((m, m))], [-30.0*np.eye(m), JUU]])
                            return np.r_[FT, FU], J
                        sol, ok = armijo_newton_ref(fj, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                lib_cf.run_batch_cfd_tm_cpp(3, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 50, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 4:
                st = 4 + n_v; p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), 0.5)
                inv_dt = 25.0; v_ih = 30.0; mob_M = 30.0; d_cap = float((n_v + 1)**2) * 0.03
                xr = rng.uniform(0.08, 0.92, (chunk_sz, n_v))
                sl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); sr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                fl = (sl**2)/(sl**2 + mob_M*((1-sl)**2) + 1e-18); fi = (xr**2)/(xr**2 + mob_M*((1-xr)**2) + 1e-18)
                p[:, 0] = inv_dt; p[:, 1] = v_ih; p[:, 2] = mob_M; p[:, 3] = d_cap
                p[:, 4:] = inv_dt * xr + v_ih * (fi - fl) + d_cap * (2 * xr - sl - sr)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 4:]
                        def fj(s):
                            sc = np.clip(s, 0.0, 1.0)
                            sl_v = np.r_[0.0, sc[:-1]]; sr_v = np.r_[sc[1:], 0.0]
                            den = sc**2 + mob_M*((1-sc)**2) + 1e-18
                            f_v = (sc**2) / den
                            df_v = (2*sc*den - (sc**2)*(2*sc - 2*mob_M*(1-sc))) / (den**2)
                            fl_v = np.r_[0.0, f_v[:-1]]
                            F = inv_dt * sc + v_ih * (f_v - fl_v) + d_cap * (2*sc - sl_v - sr_v) - rhs
                            J = np.diag(inv_dt + v_ih * df_v + 2*d_cap) - np.diag(np.full(n_v-1, d_cap), 1) - np.diag(v_ih * df_v[:-1] + d_cap, -1)
                            return F, J
                        sol, ok = armijo_newton_ref(fj, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                lib_gp.run_batch_geophys_cpp(1, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 5:
                st = 5 + n_v; p = np.zeros((chunk_sz, st)); x0 = np.zeros((chunk_sz, n_v))
                rho_w = 15.0; inv_h = float(n_v + 1); G_h = 2.0 * inv_h; beta_hd = 25.0; damp_s = 55.0
                xr = rng.uniform(-0.65, 0.65, (chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); urr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                gl = (xr - ul) * inv_h; gr = (urr - xr) * inv_h
                tl = G_h * gl / (1.0 + beta_hd * np.sqrt(gl*gl + 1e-10)); tr = G_h * gr / (1.0 + beta_hd * np.sqrt(gr*gr + 1e-10))
                p[:, 0] = rho_w; p[:, 1] = G_h; p[:, 2] = inv_h; p[:, 3] = beta_hd; p[:, 4] = damp_s
                p[:, 5:] = rho_w * xr + (tl - tr) + damp_s * (xr**3)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 5:]
                        def fj(u):
                            ul_v = np.r_[0.0, u[:-1]]; ur_v = np.r_[u[1:], 0.0]
                            gl_v = (u - ul_v)*inv_h; gr_v = (ur_v - u)*inv_h
                            sl_s = np.sqrt(gl_v*gl_v + 1e-10); sr_s = np.sqrt(gr_v*gr_v + 1e-10)
                            dl = 1.0 + beta_hd*sl_s; dr = 1.0 + beta_hd*sr_s
                            F = rho_w*u + G_h*(gl_v/dl - gr_v/dr) + damp_s*(u**3) - rhs
                            dtl = G_h * inv_h * (dl - beta_hd*(gl_v**2)/sl_s) / (dl**2)
                            dtr = G_h * inv_h * (dr - beta_hd*(gr_v**2)/sr_s) / (dr**2)
                            J = np.diag(rho_w + dtl + dtr + 3*damp_s*(u**2)) - np.diag(dtl[1:], -1) - np.diag(dtr[:-1], 1)
                            return F, J
                        sol, ok = armijo_newton_ref(fj, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                lib_gp.run_batch_geophys_cpp(2, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 6:
                st = 4 + n_v; p = np.zeros((chunk_sz, st)); x0 = np.zeros((chunk_sz, n_v))
                c2_ih2 = float((n_v + 1)**2) * 0.05; p[:, 0] = c2_ih2; p[:, 1] = 20.0; p[:, 2] = 45.0; p[:, 3] = 35.0
                xr = rng.uniform(-0.72, 0.72, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p2 = xr * xr; p[:, 4:] = c2_ih2 * (2 * xr - pl - pr) + 20.0 * (1.0 + 45.0 * p2 / (1.0 + 0.5 * p2)) * xr + 35.0 * p2 * xr
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 4:]
                        def fj(u):
                            u2 = u*u; den = 1.0 + 0.5*u2
                            F = c2_ih2*(2*u - np.r_[0.0, u[:-1]] - np.r_[u[1:], 0.0]) + 20.0*(1.0 + 45.0*u2/den)*u + 35.0*u2*u - rhs
                            d_nl = 20.0*(1.0 + 45.0*(3*u2*den - u2*u2)/(den**2)) + 105.0*u2
                            J = np.diag(2*c2_ih2 + d_nl) - np.diag(np.full(n_v-1, c2_ih2), 1) - np.diag(np.full(n_v-1, c2_ih2), -1)
                            return F, J
                        sol, ok = armijo_newton_ref(fj, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                lib_ac.run_batch_acoustics_cpp(1, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 7:
                st = 4 + 2 * n_v; p = np.zeros((chunk_sz, st)); x0 = np.zeros((chunk_sz, n_v))
                xr = rng.uniform(-0.5, 0.7, (chunk_sz, n_v)); gap = rng.uniform(0.15, 0.45, (chunk_sz, n_v))
                ul = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); urr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                fc = 500.0 * (np.maximum(0.0, xr - gap) ** 2)
                p[:, 0] = 50.0; p[:, 1] = 2.5; p[:, 2] = 4.0; p[:, 3] = 500.0
                p[:, 4:4+n_v] = gap; p[:, 4+n_v:] = 50.0 * (2 * xr - ul - urr) + 2.5 * np.sinh(4.0 * xr) + fc
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        g_i = p[i, 4:4+n_v]; rhs = p[i, 4+n_v:]
                        def fj(u):
                            uc = np.clip(4.0*u, -40, 40); pen = np.maximum(0.0, u - g_i)
                            F = 50.0*(2*u - np.r_[0.0, u[:-1]] - np.r_[u[1:], 0.0]) + 2.5*np.sinh(uc) + 500.0*(pen**2) - rhs
                            J = np.diag(100.0 + 10.0*np.cosh(uc) + 1000.0*pen) - np.diag(np.full(n_v-1, 50.0), 1) - np.diag(np.full(n_v-1, 50.0), -1)
                            return F, J
                        sol, ok = armijo_newton_ref(fj, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                lib_mc.run_batch_mech_cpp(4, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 55, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 8:
                st = 4 + n_v; p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), 0.4)
                dn = float((n_v + 1)**2) * 0.05; sa = 50.0; ad = 6.5; gx = 20.0
                xr = rng.uniform(0.10, 1.40, (chunk_sz, n_v))
                pl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 0] = dn; p[:, 1] = sa; p[:, 2] = ad; p[:, 3] = gx
                p[:, 4:] = dn * (2 * xr - pl - pr) + sa * (xr + ad * xr * np.sqrt(xr)) + gx * (xr**2)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 4:]
                        def fj(u):
                            up = np.maximum(1e-12, u); sq = np.sqrt(up)
                            F = dn*(2*up - np.r_[0.0, up[:-1]] - np.r_[up[1:], 0.0]) + sa*(up + ad*up*sq) + gx*(up**2) - rhs
                            J = np.diag(2*dn + sa*(1.0 + 1.5*ad*sq) + 2*gx*up) - np.diag(np.full(n_v-1, dn), 1) - np.diag(np.full(n_v-1, dn), -1)
                            return F, J
                        sol, ok = armijo_newton_ref(fj, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                lib_cn.run_batch_chem_nuclear_cpp(3, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

            elif fid == 9:
                st = 5 + n_v; p = np.zeros((chunk_sz, st)); x0 = np.zeros((chunk_sz, n_v))
                rho = 15.0; dc = float((n_v + 1)**2) * 0.08; ch = 2.5; al = 8.0; ih = float(n_v + 1)
                xr = rng.uniform(-0.60, 0.60, (chunk_sz, n_v))
                vl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); vrr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                glp = np.maximum(0.0, (xr - vl) * ih); grm = np.minimum(0.0, (vrr - xr) * ih)
                p[:, 0] = rho; p[:, 1] = dc; p[:, 2] = ch; p[:, 3] = al; p[:, 4] = ih
                p[:, 5:] = rho * xr + dc * (2 * xr - vl - vrr) + ch * (glp**2 + grm**2) + 2.0 * np.sinh(al * xr)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 5:]
                        def fj(v):
                            vl_v = np.r_[0.0, v[:-1]]; vr_v = np.r_[v[1:], 0.0]
                            gp_v = np.maximum(0.0, (v - vl_v)*ih); gm_v = np.minimum(0.0, (vr_v - v)*ih)
                            vc = np.clip(al*v, -40, 40)
                            F = rho*v + dc*(2*v - vl_v - vr_v) + ch*(gp_v**2 + gm_v**2) + 2.0*np.sinh(vc) - rhs
                            J = np.diag(rho + 2*dc + 2*ch*ih*(gp_v - gm_v) + 2*al*np.cosh(vc)) - np.diag(dc + 2*ch*ih*gp_v[1:], -1) - np.diag(dc - 2*ch*ih*gm_v[:-1], 1)
                            return F, J
                        sol, ok = armijo_newton_ref(fj, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                lib_qt.run_batch_quant_cpp(3, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 60, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))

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
                        def fj(u):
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
                        sol, ok = armijo_newton_ref(fj, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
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
        print(f"  {fam_name:<49} -> Ref={ref_ok:3d}/{n_ref:<3d} ({ms_ref_cas:6.2f} ms/cas) | NZF={fam_nzf:6d}/500000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas) [Gain: x{gain:6.0f}]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_5000000_ultra_killers_v140.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "ref_globalise", "nzf_ok", "pct_ok", "nzf_ms_per_case", "speedup"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 132)
    print(f"Empreinte SHA-256 (5 000 000 Ultra-Killers v140.0): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN 5 000 000 ULTRA-TUEURS AVEC REF (v140.0)    : Ref Globalise={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 132)

if __name__ == "__main__":
    run_5m_ultra_killers()
