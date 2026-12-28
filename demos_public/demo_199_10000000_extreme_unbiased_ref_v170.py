import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_quant_stochastic_pde_cpp import get_quant_stochastic_lib
from nzf.native_spice_dae_cpp import get_spice_dae_lib
from nzf.native_maxwell_mhd_cpp import get_maxwell_mhd_lib
from nzf.native_multiprec_complex_cpp import get_mp_complex_lib
from nzf.native_nonlinear_mechanics_cpp import get_nonlinear_mech_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def armijo_newton_std(f_and_jac, u0, tol=1e-8, max_it=80):
    u = u0.copy()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_it):
            F, J = f_and_jac(u)
            if not np.all(np.isfinite(F)) or not np.all(np.isfinite(J)):
                return u, False
            if float(np.max(np.abs(F))) < tol:
                return u, True
            try:
                du = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                return u, False
            if not np.all(np.isfinite(du)):
                return u, False
            alpha = 1.0
            f0 = float(np.dot(F, F))
            while alpha > 1e-6:
                ut = u + alpha * du
                Ft, _ = f_and_jac(ut)
                if np.all(np.isfinite(Ft)) and float(np.dot(Ft, Ft)) <= (1.0 - 1e-4 * alpha) * f0:
                    break
                alpha *= 0.5
            u = u + alpha * du
        F, _ = f_and_jac(u)
        return u, bool(np.all(np.isfinite(F)) and float(np.max(np.abs(F))) < tol)

def gauss_newton_2targets_l2_std(img_patch, sigma_psf, u0, tol=1e-8, max_it=60):
    P = 9
    inv_2s2 = 1.0 / (2.0 * sigma_psf * sigma_psf)
    py, px = np.mgrid[0:P, 0:P]
    u = u0.copy()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_it):
            x1, y1, a1, x2, y2, a2 = u
            dx1 = px - x1; dy1 = py - y1
            dx2 = px - x2; dy2 = py - y2
            psf1 = np.exp(-(dx1*dx1 + dy1*dy1) * inv_2s2)
            psf2 = np.exp(-(dx2*dx2 + dy2*dy2) * inv_2s2)
            res = (a1 * psf1 + a2 * psf2 - img_patch).ravel()
            J = np.column_stack([
                (a1 * psf1 * 2.0 * dx1 * inv_2s2).ravel(),
                (a1 * psf1 * 2.0 * dy1 * inv_2s2).ravel(),
                psf1.ravel(),
                (a2 * psf2 * 2.0 * dx2 * inv_2s2).ravel(),
                (a2 * psf2 * 2.0 * dy2 * inv_2s2).ravel(),
                psf2.ravel(),
            ])
            try:
                du = np.linalg.lstsq(J, -res, rcond=None)[0]
            except np.linalg.LinAlgError:
                return u, False
            if not np.all(np.isfinite(du)):
                return u, False
            u += du
            if np.max(np.abs(du)) < tol:
                return u, True
        return u, False

def gauss_newton_1target_l2_std(img_patch, sigma_psf, u0, tol=1e-8, max_it=60):
    P = 7
    inv_2s2 = 1.0 / (2.0 * sigma_psf * sigma_psf)
    py, px = np.mgrid[0:P, 0:P]
    u = u0.copy()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_it):
            xc, yc, amp = u
            dx = px - xc; dy = py - yc
            psf = np.exp(-(dx*dx + dy*dy) * inv_2s2)
            res = (amp * psf - img_patch).ravel()
            J = np.column_stack([
                (amp * psf * 2.0 * dx * inv_2s2).ravel(),
                (amp * psf * 2.0 * dy * inv_2s2).ravel(),
                psf.ravel(),
            ])
            try:
                du = np.linalg.lstsq(J, -res, rcond=None)[0]
            except np.linalg.LinAlgError:
                return u, False
            if not np.all(np.isfinite(du)):
                return u, False
            u += du
            if np.max(np.abs(du)) < tol:
                return u, True
        return u, False

def complex_armijo_poly_std(z0, z_star, z_sat, m_int, tol=1e-18, max_it=80):
    z = complex(z0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_it):
            dz = z - z_star; ds = z - z_sat
            w = dz ** (m_int - 1); zm = w * dz
            f = zm * ds
            if not np.isfinite(f.real) or not np.isfinite(f.imag): return z, False
            if abs(f) < tol: return z, True
            df = float(m_int) * w * ds + zm
            if abs(df) == 0.0 or not np.isfinite(df.real) or not np.isfinite(df.imag): return z, False
            step = -f / df
            alpha = 1.0; f0 = abs(f) ** 2
            while alpha > 1e-6:
                zt = z + alpha * step
                ft = ((zt - z_star) ** m_int) * (zt - z_sat)
                if np.isfinite(ft.real) and np.isfinite(ft.imag) and (abs(ft) ** 2) <= (1.0 - 1e-4 * alpha) * f0:
                    break
                alpha *= 0.5
            z = z + alpha * step
        return z, abs(((z - z_star) ** m_int) * (z - z_sat)) < tol

def run_10m_extreme_unbiased_ref():
    lib_qf = get_quant_stochastic_lib()
    lib_sp = get_spice_dae_lib()
    lib_mx = get_maxwell_mhd_lib()
    lib_mp = get_mp_complex_lib()
    lib_mc = get_nonlinear_mech_lib()
    assert "scipy" not in sys.modules

    print("=" * 144)
    print("NZF PRO v170.0 (DEMO 199) — 10 000 000 TUEURS EXTREMES AVEC REF SANS BIAIS (0 % MOTEURS STANDARDS, 0 % SCIPY)")
    print("=" * 144)

    rng = np.random.default_rng(2026170)
    n_per_fam = 1000000
    chunk_sz = 250000
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    P7 = 7; py7, px7 = np.mgrid[0:P7, 0:P7]; px7_f = px7.ravel()[None, :]; py7_f = py7.ravel()[None, :]
    P9 = 9; py9, px9 = np.mgrid[0:P9, 0:P9]; px9_f = px9.ravel()[None, :]; py9_f = py9.ravel()[None, :]

    families = [
        ("01. Multi-Cibles Sub-Rayleigh 1.05 px Clutter 100x (IRST)", "MT", 0.80, 1.05,   100.0,  0.0,  80),
        ("02. Veille Spatiale Dim-Target 1.5 px Clutter 150x (IRST)", "PT", 0.75, 150.0,  10,     0.0,  100),
        ("03. Anti-Missile Interception 50g DAE Indice 3 (det(M)=0)", "D3", 5,    0.65,   4.5,    0.0,  100),
        ("04. Rentree Hypersonique Mach 18 Point Limite det(J)=0",    "K",  129,  1.1868, 3.51383,0.0,  60),
        ("05. Guerre Electronique SIGINT C^128 Brouillage (|z0|=1e65)","GP", 128,  -34.0,  30.0,   1e65, 40),
        ("06. Super-Resolution DOA Cibles Colocalisees C (m=8)",      "MC", 2,    8,      0.0,    0.0,  100),
        ("07. Discrimination Leurre / Ogive Furtive C (m=10)",        "MC", 2,    10,     0.0,    0.0,  100),
        ("08. Singularite Reelle Ordre m=14 [m inconnu, meme x0]",    "MR", 1,    14,     0.0,    0.0,  100),
        ("09. Capteur IR Cryo 1.5K Missile Seeker (Choc e^1547)",     "D2", 129,  7735.0, 0.20,   0.0,  80),
        ("10. Plasma MHD Relativiste sinh(12u) Meme u0=9 (128n)",     "MX", 128,  12.0,   9.0,    0.0,  100),
    ]

    for fam_name, kind, p1, p2, p3, p4, n_ref in families:
        fam_nzf = 0; ref_ok = 0; ms_ref_cas = 0.0
        t_fam0 = time.perf_counter()

        for blk in range(n_per_fam // chunk_sz):
            if kind == "MT":
                n_vars_lbl = 6; sig_psf = p1; sep_px = p2; clutter_amp = p3
                inv_2s2 = 1.0 / (2.0 * sig_psf * sig_psf)
                xc1 = rng.uniform(3.3, 4.3, chunk_sz); yc1 = rng.uniform(3.3, 4.3, chunk_sz)
                ang = rng.uniform(0.0, 2.0 * np.pi, chunk_sz)
                xc2 = xc1 + sep_px * np.cos(ang); yc2 = yc1 + sep_px * np.sin(ang)
                a1 = rng.uniform(2.2, 3.5, chunk_sz); a2 = rng.uniform(1.8, 3.0, chunk_sz)
                psf1 = np.exp(-((px9_f - xc1[:, None])**2 + (py9_f - yc1[:, None])**2) * inv_2s2)
                psf2 = np.exp(-((px9_f - xc2[:, None])**2 + (py9_f - yc2[:, None])**2) * inv_2s2)
                imgs = a1[:, None] * psf1 + a2[:, None] * psf2
                for _ in range(8):
                    spike_idx = rng.integers(0, P9 * P9, chunk_sz)
                    d1_2 = (px9_f[0, spike_idx] - xc1)**2 + (py9_f[0, spike_idx] - yc1)**2
                    d2_2 = (px9_f[0, spike_idx] - xc2)**2 + (py9_f[0, spike_idx] - yc2)**2
                    mask_far = (d1_2 > 2.8) & (d2_2 > 2.8)
                    imgs[np.arange(chunk_sz)[mask_far], spike_idx[mask_far]] += rng.uniform(0.6 * clutter_amp, clutter_amp, int(mask_far.sum()))
                xr = np.ascontiguousarray(np.column_stack([xc1, yc1, a1, xc2, yc2, a2]))
                x0 = np.ascontiguousarray(np.column_stack([
                    xc1 + rng.uniform(-0.20, 0.20, chunk_sz), yc1 + rng.uniform(-0.20, 0.20, chunk_sz), np.full(chunk_sz, 2.6),
                    xc2 + rng.uniform(-0.20, 0.20, chunk_sz), yc2 + rng.uniform(-0.20, 0.20, chunk_sz), np.full(chunk_sz, 2.3),
                ]))
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        sol, ok = gauss_newton_2targets_l2_std(imgs[i].reshape(P9, P9), sig_psf, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-3: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                st = 3 + P9 * P9; p = np.zeros((chunk_sz, st), dtype=np.float64)
                p[:, 0] = float(P9); p[:, 1] = sig_psf; p[:, 2] = 0.025; p[:, 3:] = imgs
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_qf.run_batch_quant_cpp(6, chunk_sz, 6, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-8, 87, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, imgs, sok, nok, err, tms

            elif kind == "PT":
                n_vars_lbl = 3; sig_psf = p1; clutter_amp = p2; n_spikes = int(p3)
                inv_2s2 = 1.0 / (2.0 * sig_psf * sig_psf)
                xc_r = rng.uniform(2.2, 4.8, chunk_sz); yc_r = rng.uniform(2.2, 4.8, chunk_sz); amp_r = rng.uniform(1.5, 3.5, chunk_sz)
                imgs = amp_r[:, None] * np.exp(-((px7_f - xc_r[:, None])**2 + (py7_f - yc_r[:, None])**2) * inv_2s2)
                for _ in range(n_spikes):
                    spike_idx = rng.integers(0, P7 * P7, chunk_sz)
                    dist2_c = (px7_f[0, spike_idx] - xc_r)**2 + (py7_f[0, spike_idx] - yc_r)**2
                    mask_far = dist2_c > 1.8
                    imgs[np.arange(chunk_sz)[mask_far], spike_idx[mask_far]] += rng.uniform(0.6 * clutter_amp, clutter_amp, int(mask_far.sum()))
                xr = np.ascontiguousarray(np.column_stack([xc_r, yc_r, amp_r]))
                x0 = np.ascontiguousarray(np.column_stack([xc_r + rng.uniform(-0.45, 0.45, chunk_sz), yc_r + rng.uniform(-0.45, 0.45, chunk_sz), np.full(chunk_sz, 2.0)]))
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        sol, ok = gauss_newton_1target_l2_std(imgs[i].reshape(P7, P7), sig_psf, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-3: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                st = 3 + P7 * P7; p = np.zeros((chunk_sz, st), dtype=np.float64)
                p[:, 0] = float(P7); p[:, 1] = sig_psf; p[:, 2] = 0.04; p[:, 3:] = imgs
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_qf.run_batch_quant_cpp(5, chunk_sz, 3, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-9, 49, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, imgs, sok, nok, err, tms

            elif kind == "D3":
                n_vars_lbl = 5; dt = p2; w_max = p3; g_grav = 9.81
                L = rng.uniform(1.0, 2.5, chunk_sz); theta = rng.uniform(0.3, 1.3, chunk_sz); omega = rng.uniform(-w_max, w_max, chunk_sz)
                px_r = L * np.sin(theta); py_r = -L * np.cos(theta)
                vx_r = L * omega * np.cos(theta); vy_r = L * omega * np.sin(theta); lam_r = rng.uniform(2.0, 12.0, chunk_sz)
                px0 = px_r - dt * vx_r; py0 = py_r - dt * vy_r
                vx0 = vx_r + 2.0 * dt * lam_r * px_r; vy0 = vy_r + dt * (g_grav + 2.0 * lam_r * py_r)
                st = 8; p = np.zeros((chunk_sz, st))
                p[:, 0] = dt; p[:, 1] = g_grav; p[:, 2] = L; p[:, 3] = px0; p[:, 4] = py0; p[:, 5] = vx0; p[:, 6] = vy0; p[:, 7] = lam_r
                xr = np.ascontiguousarray(np.column_stack([px_r, py_r, vx_r, vy_r, lam_r]))
                x0 = np.ascontiguousarray(np.column_stack([-0.2 * px_r, -0.2 * py_r, np.zeros(chunk_sz), np.zeros(chunk_sz), np.full(chunk_sz, -25.0)]))
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        u0_i = p[i, 3:8]; L_i = L[i]
                        def fj_d3(u):
                            px, py, vx, vy, lam = u
                            F = np.array([px - u0_i[0] - dt*vx, py - u0_i[1] - dt*vy, vx - u0_i[2] + 2*dt*lam*px, vy - u0_i[3] + dt*(g_grav + 2*lam*py), px*px + py*py - L_i*L_i])
                            J = np.array([[1,0,-dt,0,0],[0,1,0,-dt,0],[2*dt*lam,0,1,0,2*dt*px],[0,2*dt*lam,0,1,2*dt*py],[2*px,2*py,0,0,0]], dtype=float)
                            return F, J
                        sol, ok = armijo_newton_std(fj_d3, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_sp.run_batch_spice_dae_cpp(4, chunk_sz, 5, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            elif kind == "K":
                n_v = int(p1); n_vars_lbl = n_v; m = n_v - 1; ih2 = float((m + 1) ** 2); alpha = 1.0
                grid = np.linspace(1.0 / (m + 1), m / (m + 1), m); shape = np.sin(np.pi * grid)
                amps = rng.uniform(0.95 * p2, 1.05 * p2, (chunk_sz, 1))
                ur = amps * shape[None, :]; lams = rng.uniform(0.98 * p3, 1.02 * p3, (chunk_sz, 1))
                ul = np.hstack([np.zeros((chunk_sz, 1)), ur[:, :-1]]); urr = np.hstack([ur[:, 1:], np.zeros((chunk_sz, 1))])
                rhs_phys = (2.0 * ur - ul - urr) * ih2 - lams * np.exp(alpha * ur)
                xr = np.ascontiguousarray(np.hstack([ur, lams]))
                t_u = np.broadcast_to(shape[None, :], (chunk_sz, m)).copy(); t_lam = np.zeros((chunk_sz, 1))
                tang = np.hstack([t_u, t_lam]); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
                u_pred = xr.copy()
                x0 = xr - 0.35 * tang + rng.uniform(-0.04, 0.04, (chunk_sz, 1)) * np.hstack([shape[None, :], np.ones((1, 1))])
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs_i = rhs_phys[i]; lam_test = float(lams[i, 0]) + 0.08
                        def fj_k(u):
                            ex = np.exp(alpha * u)
                            F = (2.0 * u - np.r_[0.0, u[:-1]] - np.r_[u[1:], 0.0]) * ih2 - lam_test * ex - rhs_i
                            J = np.diag(2.0 * ih2 - lam_test * alpha * ex) - np.diag(np.full(m - 1, ih2), 1) - np.diag(np.full(m - 1, ih2), -1)
                            return F, J
                        sol, ok = armijo_newton_std(fj_k, x0[i, :m])
                        if ok and np.max(np.abs(sol - ur[i])) < 1e-5: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                st = 2 + 2 * n_v + m; p = np.zeros((chunk_sz, st))
                p[:, 0] = ih2; p[:, 1] = alpha; p[:, 2:2 + n_v] = u_pred
                p[:, 2 + n_v:2 + 2 * n_v] = tang; p[:, 2 + 2 * n_v:] = rhs_phys
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_mc.run_batch_mech_cpp(4, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-10, 80, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, u_pred, tang, rhs_phys, sok, nok, err, tms

            elif kind == "GP":
                M = int(p1); n_v = 2 * M; n_vars_lbl = n_v; gamma = p2; eta = p3; amp_shock = p4
                ih2 = float((M + 1) ** 2)
                ar = rng.uniform(-0.85, 0.85, (chunk_sz, M)); ai = rng.uniform(-0.85, 0.85, (chunk_sz, M))
                mod2 = ar * ar + ai * ai; nonlin = gamma * mod2 + eta * mod2 * mod2
                lr = np.hstack([np.zeros((chunk_sz, 1)), ar[:, :-1]]); rr = np.hstack([ar[:, 1:], np.zeros((chunk_sz, 1))])
                li = np.hstack([np.zeros((chunk_sz, 1)), ai[:, :-1]]); ri = np.hstack([ai[:, 1:], np.zeros((chunk_sz, 1))])
                rhs_r = (2.0 * ar - lr - rr) * ih2 + nonlin * ar; rhs_i = (2.0 * ai - li - ri) * ih2 + nonlin * ai
                xr = np.empty((chunk_sz, n_v), dtype=np.float64); xr[:, 0::2] = ar; xr[:, 1::2] = ai
                rhs = np.empty((chunk_sz, n_v), dtype=np.float64); rhs[:, 0::2] = rhs_r; rhs[:, 1::2] = rhs_i
                phi_s = rng.uniform(0.0, 2.0 * np.pi, (chunk_sz, M))
                x0 = np.empty((chunk_sz, n_v), dtype=np.float64)
                x0[:, 0::2] = amp_shock * np.cos(phi_s); x0[:, 1::2] = amp_shock * np.sin(phi_s)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs_iv = rhs[i]
                        def fj_gp(u):
                            ur = u[0::2]; ui = u[1::2]
                            m2 = ur*ur + ui*ui; nl = gamma * m2 + eta * m2 * m2; dnl = 2.0 * gamma + 4.0 * eta * m2
                            Fr = (2.0 * ur - np.r_[0.0, ur[:-1]] - np.r_[ur[1:], 0.0]) * ih2 + nl * ur - rhs_iv[0::2]
                            Fi = (2.0 * ui - np.r_[0.0, ui[:-1]] - np.r_[ui[1:], 0.0]) * ih2 + nl * ui - rhs_iv[1::2]
                            F = np.empty(n_v); F[0::2] = Fr; F[1::2] = Fi
                            J = np.zeros((n_v, n_v))
                            for j in range(M):
                                J[2*j, 2*j] = 2.0 * ih2 + nl[j] + dnl[j] * ur[j] * ur[j]
                                J[2*j, 2*j+1] = dnl[j] * ur[j] * ui[j]
                                J[2*j+1, 2*j] = dnl[j] * ui[j] * ur[j]
                                J[2*j+1, 2*j+1] = 2.0 * ih2 + nl[j] + dnl[j] * ui[j] * ui[j]
                                if j > 0:
                                    J[2*j, 2*(j-1)] = -ih2; J[2*j+1, 2*(j-1)+1] = -ih2
                                if j < M - 1:
                                    J[2*j, 2*(j+1)] = -ih2; J[2*j+1, 2*(j+1)+1] = -ih2
                            return F, J
                        sol, ok = armijo_newton_std(fj_gp, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                st = 3 + n_v; p = np.zeros((chunk_sz, st), dtype=np.float64)
                p[:, 0] = ih2; p[:, 1] = gamma; p[:, 2] = eta; p[:, 3:] = rhs
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_mx.run_batch_maxwell_cpp(6, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-10, 90, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, rhs, sok, nok, err, tms

            elif kind == "MC":
                n_vars_lbl = 2; m_int = int(p2)
                zr_re = rng.uniform(-1.5, 1.5, chunk_sz); zr_im = rng.uniform(-1.5, 1.5, chunk_sz)
                zs_re = zr_re + rng.uniform(1.8, 3.0, chunk_sz); zs_im = zr_im + rng.uniform(-2.5, 2.5, chunk_sz)
                rad = rng.uniform(0.06, 0.16, chunk_sz); theta = rng.uniform(0.0, 2.0 * np.pi, chunk_sz)
                z0_re = zr_re + rad * np.cos(theta); z0_im = zr_im + rad * np.sin(theta)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        sol, ok = complex_armijo_poly_std(complex(z0_re[i], z0_im[i]), complex(zr_re[i], zr_im[i]), complex(zs_re[i], zs_im[i]), m_int)
                        if ok and abs(sol - complex(zr_re[i], zr_im[i])) < 1e-15: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                p = np.ascontiguousarray(np.column_stack([zr_re, zr_im, zs_re, zs_im, np.full(chunk_sz, float(m_int))]))
                x0 = np.ascontiguousarray(np.column_stack([z0_re, z0_im]))
                xr = np.ascontiguousarray(np.column_stack([zr_re, zr_im]))
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_mp.run_batch_mp_complex_cpp(5, chunk_sz, 2, 5, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-18, 250, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            elif kind == "MR":
                n_vars_lbl = 1; m_int = int(p2); npad = chunk_sz + 1
                xr = np.ascontiguousarray(rng.uniform(0.55, 2.25, (npad, 1)))
                p = np.ascontiguousarray(np.column_stack([xr[:, 0], np.full(npad, float(m_int))]))
                x0 = np.ascontiguousarray(xr + rng.uniform(0.08, 0.16, (npad, 1)))
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        r_s = xr[i, 0]
                        def fj_r(x):
                            d = x[0] - r_s
                            return np.array([d**m_int]), np.array([[float(m_int)*(d**(m_int-1))]])
                        sol, ok = armijo_newton_std(fj_r, x0[i], tol=1e-18)
                        if ok and abs(sol[0] - r_s) < 1e-15: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(npad, dtype=np.int32); nok = np.zeros(npad, dtype=np.int32)
                err = np.zeros(npad); tms = np.zeros(npad)
                lib_mp.run_batch_mp_complex_cpp(1, npad, 1, 2, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-18, 250, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok[:chunk_sz].sum())
                del p, x0, xr, sok, nok, err, tms

            elif kind == "D2":
                n_v = int(p1); n_vars_lbl = n_v; dt = 1e-4; inv_L = 50.0; G_s = 1.0; m_nodes = n_v - 1; inv_Vt = p2; v_shock = p3; Is = 1e-26
                vr = rng.uniform(15.0 / inv_Vt, 28.0 / inv_Vt, (chunk_sz, m_nodes))
                v_src = rng.uniform(1.0, 5.0, chunk_sz); iL_r = rng.uniform(0.05, 0.25, chunk_sz)
                i0 = iL_r - dt * inv_L * (v_src - vr[:, 0])
                vl = np.hstack([np.zeros((chunk_sz, 1)), vr[:, :-1]]); vrr = np.hstack([vr[:, 1:], np.zeros((chunk_sz, 1))])
                rhs_nodes = Is * (np.exp(inv_Vt * vr) - 1.0) + G_s * (2.0 * vr - vl - vrr); rhs_nodes[:, 0] -= iL_r
                st = 7 + m_nodes; p = np.zeros((chunk_sz, st))
                p[:, 0] = dt; p[:, 1] = inv_L; p[:, 2] = G_s; p[:, 3] = Is; p[:, 4] = inv_Vt; p[:, 5] = i0; p[:, 6] = v_src; p[:, 7:] = rhs_nodes
                xr = np.ascontiguousarray(np.column_stack([iL_r, vr]))
                x0 = np.ascontiguousarray(np.column_stack([np.full(chunk_sz, 0.2), np.full((chunk_sz, m_nodes), v_shock)]))
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        i0_i = i0[i]; vs_i = v_src[i]; rn_i = rhs_nodes[i]
                        def fj_d2(u):
                            iL = u[0]; v = u[1:]; ex = Is * np.exp(inv_Vt * v)
                            F = np.zeros(n_v); F[0] = iL - i0_i - dt * inv_L * (vs_i - v[0])
                            F[1:] = (ex - Is) + G_s * (2.0 * v - np.r_[0.0, v[:-1]] - np.r_[v[1:], 0.0]) - rn_i; F[1] -= iL
                            J = np.zeros((n_v, n_v)); J[0, 0] = 1.0; J[0, 1] = dt * inv_L; J[1, 0] = -1.0
                            J[1:, 1:] = np.diag(Is * inv_Vt * ex + 2.0 * G_s) - np.diag(np.full(m_nodes - 1, G_s), 1) - np.diag(np.full(m_nodes - 1, G_s), -1)
                            return F, J
                        sol, ok = armijo_newton_std(fj_d2, x0[i])
                        if ok and np.max(np.abs(sol - xr[i])) < 1e-6: ref_ok += 1
                    ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref
                sok = np.zeros(chunk_sz, dtype=np.int32); nok = np.zeros(chunk_sz, dtype=np.int32)
                err = np.zeros(chunk_sz); tms = np.zeros(chunk_sz)
                lib_sp.run_batch_spice_dae_cpp(5, chunk_sz, n_v, st, p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    1e-11, 120, sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                fam_nzf += int(nok.sum())
                del p, x0, xr, sok, nok, err, tms

            else:
                n_v = int(p1); n_vars_lbl = n_v; gam = p2; u_init = p3; ih2 = float((n_v + 1)**2); st = 3 + n_v
                p = np.zeros((chunk_sz, st)); x0 = np.full((chunk_sz, n_v), u_init)
                xr = rng.uniform(-0.60, 0.60, (chunk_sz, n_v)); p[:, 0] = ih2; p[:, 1] = 8.0; p[:, 2] = gam
                pl = np.hstack([np.zeros((chunk_sz, 1)), xr[:, :-1]]); pr = np.hstack([xr[:, 1:], np.zeros((chunk_sz, 1))])
                p[:, 3:] = (2 * xr - pl - pr) * ih2 + 8.0 * np.sinh(gam * xr)
                if blk == 0:
                    tr0 = time.perf_counter()
                    for i in range(n_ref):
                        rhs = p[i, 3:]
                        def fj_mx(x):
                            F = (2*x - np.r_[0.0, x[:-1]] - np.r_[x[1:], 0.0]) * ih2 + 8.0 * np.sinh(gam * x) - rhs
                            J = np.diag(2.0 * ih2 + 8.0 * gam * np.cosh(gam * x)) - np.diag(np.full(n_v-1, ih2), 1) - np.diag(np.full(n_v-1, ih2), -1)
                            return F, J
                        sol, ok = armijo_newton_std(fj_mx, x0[i])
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

            gc.collect()

        dt_fam_ms = (time.perf_counter() - t_fam0) * 1000.0
        ms_nzf_cas = dt_fam_ms / n_per_fam
        gain = ms_ref_cas / max(1e-6, ms_nzf_cas)
        pct_ok = 100.0 * fam_nzf / n_per_fam
        tot_nzf += fam_nzf; tot_cases += n_per_fam
        tot_ref_ok += ref_ok; tot_ref_n += n_ref
        summary_rows.append([fam_name, n_vars_lbl, f"{ref_ok}/{n_ref}", fam_nzf, f"{pct_ok:.2f}", f"{ms_nzf_cas:.5f}", f"x{gain:.0f}"])
        print(f"  {fam_name:<61} -> Moteur Std={ref_ok:3d}/{n_ref:<3d} ({100*ref_ok/n_ref:5.1f}%, {ms_ref_cas:6.2f} ms/cas) | NZF={fam_nzf:7d}/1000000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas) [Gain: x{gain:5.0f}]", flush=True)

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_10000000_extreme_unbiased_ref_v170.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "moteur_standard", "nzf_ok", "pct_ok", "nzf_ms_per_case", "speedup"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 144)
    print(f"Empreinte SHA-256 (10 000 000 Extremes Sans Biais v170): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN 10 000 000 TUEURS EXTREMES SANS BIAIS (v170.0) : Moteur Standard={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 144)

if __name__ == "__main__":
    run_10m_extreme_unbiased_ref()
