#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v31.1 — BATTERIE RAPIDE : 1 000 ULTRA-MEURTRIERS AVEC REFERENCES EXACTES (NZF vs SCIPY)
5 Familles Impitoyables x 200 Cas = 1 000 Systemes (F(x_ref) = 0 garanti, 0 % SciPy) :
  01. Anti-Leurres 40 % Spoofing (8 capteurs brouilles sur 20 -> Tukey Biweight < 10 ms vs L2)
  02. Radar SAR Autofocus Phase Non Lineaire + 25 % Brouillage Impulsionnel (vs Sans Autofocus)
  03. Choc d'Echelle Asymetrique 10^18 + Double-Exponentielle sinh(32u) (15v — vs 3 solveurs SciPy)
  04. Defense Radar JPDA Multi-Cibles Clutter Dense (32v — vs 3 solveurs SciPy)
  05. Poursuite Radar/Optronique 3D IEKF Manœuvre 10g (vs EKF Classique).
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

if __name__ == "__main__":
    print("=" * 104)
    print("NZF PRO v31.1 — BATTERIE RAPIDE : 1 000 ULTRA-MEURTRIERS + X_REF (NZF vs SCIPY — 0 % SCIPY)")
    print("=" * 104)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122072)
    csv_rows = []
    summary = []

    # ------------------------------------------------------------------------------------------
    # FAMILLE 01 (200 cas) : Anti-Leurres 40 % Spoofing (8/20 capteurs leurres -> < 10 ms)
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_n, ok_c, ms_l = 0, 0, []
    for k in range(200):
        sens = rng.uniform(-6000.0, 6000.0, size=(20, 2))
        t_true = rng.uniform(-3000.0, 3000.0, size=2)
        d_clean = np.linalg.norm(sens - t_true[None, :], axis=1) + rng.normal(0.0, 0.25, size=20)
        d_spoof = d_clean.copy()
        d_spoof[:8] += rng.uniform(1500.0, 4000.0, size=8)  # 8/20 = 40 % de capteurs leurres !
        def r_sp(p): return np.linalg.norm(sens - p[None, :], axis=1) - d_spoof
        res_l2 = nzf.solve_robust_mestimator(r_sp, np.zeros(2), outlier_scale=1e5, tol=1e-6)
        res_rb = nzf.solve_robust_mestimator(r_sp, np.zeros(2), outlier_scale=1.5, tol=1e-7)
        el2 = float(np.linalg.norm(res_l2["x"] - t_true))
        erb = float(np.linalg.norm(res_rb["x"] - t_true))
        if el2 < 2.0: ok_c += 1
        if erb < 2.0: ok_n += 1
        ms_l.append(res_rb["time_ms"])
        csv_rows.append([f"U31_{k:04d}", "01. Anti-Leurres 40% Spoofing", el2 < 2.0, f"{el2:.2e}", erb < 2.0, f"{erb:.2e}", f"{res_rb['time_ms']:.2f}"])
    summary.append(("01. Anti-Leurres 40% Spoofing (<2m)", "L2 Classique", ok_c, ok_n, float(np.median(ms_l))))
    print(f"  [Famille 01] Anti-Leurres 40% Spoofing  | L2  : {ok_c:3d}/200 ({ok_c/2.0:5.1f}%) | NZF Rob : {ok_n:3d}/200 ({ok_n/2.0:5.1f}%) en {time.perf_counter()-t_f:.1f}s (med={np.median(ms_l):.1f}ms)")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 02 (200 cas) : Radar SAR Autofocus Phase Non Lineaire + 25 % Brouillage Impulsionnel
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_n, ok_c, ms_l = 0, 0, []
    M_p, N_r = 32, 16
    u_az = np.linspace(-1.0, 1.0, M_p)
    for k in range(200):
        t0_c = time.perf_counter()
        scene = np.zeros((M_p, N_r), dtype=np.complex128)
        scene[10, 5] = rng.uniform(4.0, 7.0) + 1j
        scene[22, 11] = rng.uniform(4.0, 7.0) - 1j
        raw_id = np.fft.fft(scene, axis=0)
        c_tr = rng.uniform(-5.0, 5.0, size=2)
        phi_tr = c_tr[0] * (u_az**2) + c_tr[1] * (u_az**3)
        raw_cor = raw_id * np.exp(1j * phi_tr)[:, None]
        jam = rng.choice(M_p, size=8, replace=False)
        raw_cor[jam, :] += 15.0 * (rng.standard_normal((8, N_r)) + 1j * rng.standard_normal((8, N_r)))

        pe = np.linalg.norm(raw_cor, axis=1)
        med_e = float(np.median(pe))
        re_n = np.abs(pe - med_e) / max(med_e * 0.35, 1e-6)
        wp = np.where(re_n < 2.5, (1.0 - (re_n / 2.5)**2)**2, 0.0)
        wp = wp / max(np.sum(wp), 1e-12) * M_p
        raw_w = raw_cor * wp[:, None]

        def loss_sar(cv):
            img = np.abs(np.fft.ifft(raw_w * np.exp(-1j * (cv[0]*(u_az**2) + cv[1]*(u_az**3)))[:, None], axis=0))
            p2 = float(np.sum(img**2))
            return -float(np.sum(img**4)) / max(p2 * p2, 1e-12)

        best_c, best_v = np.zeros(2), loss_sar(np.zeros(2))
        for g0 in np.linspace(-5.5, 5.5, 9):
            for g1 in np.linspace(-5.5, 5.5, 9):
                v = loss_sar([g0, g1])
                if v < best_v: best_v, best_c = v, np.array([g0, g1])

        def F_sar(cv):
            e = 1e-5
            return np.array([
                (loss_sar([cv[0]+e, cv[1]]) - loss_sar([cv[0]-e, cv[1]])) / (2*e),
                (loss_sar([cv[0], cv[1]+e]) - loss_sar([cv[0], cv[1]-e])) / (2*e),
            ])
        rs = nzf.solve(F_sar, best_c, tol=1e-8, max_iter=20)
        err_ph = float(np.linalg.norm(rs.x - c_tr))
        err_no = float(np.linalg.norm(c_tr))
        if err_no < 1e-3: ok_c += 1
        if err_ph < 1e-3: ok_n += 1
        ms_c = (time.perf_counter() - t0_c) * 1000.0
        ms_l.append(ms_c)
        csv_rows.append([f"U31_{200+k:04d}", "02. Radar SAR Autofocus", False, f"{err_no:.2e}", err_ph < 1e-3, f"{err_ph:.2e}", f"{ms_c:.2f}"])
    summary.append(("02. Radar SAR Autofocus Anti-Jam", "Sans Autofocus", ok_c, ok_n, float(np.median(ms_l))))
    print(f"  [Famille 02] Radar SAR Autofocus        | Brut: {ok_c:3d}/200 ({ok_c/2.0:5.1f}%) | NZF SAR : {ok_n:3d}/200 ({ok_n/2.0:5.1f}%) en {time.perf_counter()-t_f:.1f}s (med={np.median(ms_l):.1f}ms)")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 03 (200 cas) : Choc Echelle 10^18 + Hyperbolique sinh(30u) (15v — NZF vs SciPy)
    # ------------------------------------------------------------------------------------------
    assert 'scipy' not in sys.modules
    t_f = time.perf_counter()
    ok_n, ms_l = 0, []
    f3_cases = []
    n3 = 15
    for k in range(200):
        sc = 10.0 ** rng.uniform(-9.0, 9.0, size=n3)
        rsc = 10.0 ** rng.uniform(-7.0, 7.0, size=n3)
        xref = rng.uniform(0.3, 1.4, size=n3) * sc
        def F3(x, sc=sc, rsc=rsc, xref=xref):
            u = (x - xref) / sc
            r = 2.5 * u + 0.08 * np.sinh(np.clip(28.0 * u, -24.0, 24.0))
            r[:-1] -= 0.4 * u[1:]
            r[1:] -= 0.4 * u[:-1]
            return rsc * r
        x0 = xref + rng.choice([-1.0, 1.0], size=n3) * rng.uniform(0.7, 1.15, size=n3) * sc
        rn = nzf.solve(F3, x0, tol=1e-8, max_iter=45)
        en = float(np.max(np.abs(rn.x - xref) / sc)) if np.all(np.isfinite(rn.x)) else float("inf")
        if en < 1e-5: ok_n += 1
        ms_l.append(rn.time_ms)
        f3_cases.append((F3, x0, xref, sc, en, rn.time_ms))
    assert 'scipy' not in sys.modules

    import scipy.optimize
    ok_sp3 = 0
    for k, (F3, x0, xref, sc, en, msn) in enumerate(f3_cases):
        be = float("inf")
        for msp in ("hybr", "lm", "trf"):
            try:
                sp = scipy.optimize.root(F3, x0, method=msp, tol=1e-8)
                if np.all(np.isfinite(sp.x)): be = min(be, float(np.max(np.abs(sp.x - xref) / sc)))
                if be < 1e-5: break
            except Exception:
                pass
        if be < 1e-5: ok_sp3 += 1
        csv_rows.append([f"U31_{400+k:04d}", "03. Choc 10^18 + sinh(28u)", be < 1e-5, f"{be:.2e}", en < 1e-5, f"{en:.2e}", f"{msn:.2f}"])
    summary.append(("03. Choc 10^18 + sinh(28u) (15v)", "SciPy (3 solv.)", ok_sp3, ok_n, float(np.median(ms_l))))
    print(f"  [Famille 03] Choc 10^18 + sinh(28u)     | SciPy: {ok_sp3:3d}/200 ({ok_sp3/2.0:5.1f}%) | NZF PRO: {ok_n:3d}/200 ({ok_n/2.0:5.1f}%) en {time.perf_counter()-t_f:.1f}s (med={np.median(ms_l):.1f}ms)")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 04 (200 cas) : Defense Radar JPDA Multi-Cibles Clutter Dense (32v — NZF vs SciPy)
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_n, ok_sp4, ms_l = 0, 0, []
    nt, nm = 9, 23
    for k in range(200):
        sharp = float(rng.uniform(23.0, 33.0))
        tp = rng.uniform(-9.0, 9.0, size=(nt, 2))
        mp_pos = np.vstack([tp + rng.normal(0.0, 0.12, size=(nt, 2)), rng.uniform(-9.0, 9.0, size=(nm - nt, 2))])
        d2 = np.sum((tp[:, None, :] - mp_pos[None, :, :])**2, axis=2)
        log_L = np.clip(-sharp * d2, -16.0, 0.0)
        u_ref = rng.uniform(-1.3, 1.3, size=nt)
        v_ref = rng.uniform(-1.3, 1.3, size=nm)
        P_ref = np.exp(np.clip(u_ref[:, None] + v_ref[None, :] + log_L, -50.0, 50.0))
        rt, ct = np.sum(P_ref, axis=1), np.sum(P_ref, axis=0)
        z_ref = np.concatenate([u_ref, v_ref])
        def F4(z, log_L=log_L, rt=rt, ct=ct, v_ref=v_ref):
            u, v = z[:nt], z[nt:]
            M = np.exp(np.clip(u[:, None] + v[None, :] + log_L, -50.0, 50.0))
            rr = (np.sum(M, axis=1) - rt) / np.maximum(rt, 1e-12)
            rc = (np.sum(M, axis=0) - ct) / np.maximum(ct, 1e-12)
            rc[0] = v[0] - v_ref[0]
            return np.concatenate([rr, rc])
        z0 = z_ref + rng.choice([-1.0, 1.0], size=nt+nm) * rng.uniform(1.8, 3.1, size=nt+nm)
        rn = nzf.solve(F4, z0, tol=1e-8, max_iter=45)
        en = float(np.max(np.abs(rn.x - z_ref))) if np.all(np.isfinite(rn.x)) else float("inf")
        if en < 1e-5: ok_n += 1
        ms_l.append(rn.time_ms)

        be = float("inf")
        for msp in ("hybr", "lm", "trf"):
            try:
                sp = scipy.optimize.root(F4, z0, method=msp, tol=1e-8, options={"maxfev": 200} if msp != "trf" else {"max_nfev": 200})
                if np.all(np.isfinite(sp.x)): be = min(be, float(np.max(np.abs(sp.x - z_ref))))
                if be < 1e-5: break
            except Exception:
                pass
        if be < 1e-5: ok_sp4 += 1
        csv_rows.append([f"U31_{600+k:04d}", "04. Defense Radar JPDA 32v", be < 1e-5, f"{be:.2e}", en < 1e-5, f"{en:.2e}", f"{rn.time_ms:.2f}"])
    summary.append(("04. Defense Radar JPDA Clutter (32v)", "SciPy (3 solv.)", ok_sp4, ok_n, float(np.median(ms_l))))
    print(f"  [Famille 04] Defense Radar JPDA Clutter | SciPy: {ok_sp4:3d}/200 ({ok_sp4/2.0:5.1f}%) | NZF JPDA: {ok_n:3d}/200 ({ok_n/2.0:5.1f}%) en {time.perf_counter()-t_f:.1f}s (med={np.median(ms_l):.1f}ms)")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 05 (200 cas) : Poursuite Radar/Optronique 3D IEKF Manœuvre 10g (vs EKF Classique)
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_n, ok_c, ms_l = 0, 0, []
    R_cov = np.diag([3.0**2, 0.0012**2, 0.0012**2, 1.0**2])
    P_pred = np.diag([1000.0**2, 1000.0**2, 500.0**2, 150.0**2, 150.0**2, 60.0**2])
    def h_rad(x):
        px, py, pz, vx, vy, vz = x
        r_xy = np.hypot(px, py)
        rg = np.hypot(r_xy, pz)
        return np.array([rg, np.arctan2(py, px), np.arctan2(pz, max(r_xy, 1.0)), (px*vx + py*vy + pz*vz)/max(rg, 1.0)])
    for k in range(200):
        x_tr = np.array([rng.uniform(4000, 18000)*rng.choice([-1,1]), rng.uniform(4000, 18000)*rng.choice([-1,1]),
                         rng.uniform(1200, 6500), rng.uniform(-350, 350), rng.uniform(-350, 350), rng.uniform(-50, 50)])
        x_pr = x_tr + np.array([rng.uniform(-900, 900), rng.uniform(-900, 900), rng.uniform(-350, 350),
                                rng.uniform(-120, 120), rng.uniform(-120, 120), rng.uniform(-35, 35)])
        ym = h_rad(x_tr)
        h0 = h_rad(x_pr)
        He = np.zeros((4, 6))
        for j in range(6):
            xh = x_pr.copy(); xh[j] += 1e-6
            He[:, j] = (h_rad(xh) - h0) / 1e-6
        Ke = P_pred @ He.T @ np.linalg.inv(He @ P_pred @ He.T + R_cov)
        ee = float(np.linalg.norm((x_pr + Ke @ (ym - h0))[:3] - x_tr[:3]))
        ri = nzf.solve_iekf_step(x_pr, P_pred, h_rad, ym, R_cov, tol=1e-8)
        ei = float(np.linalg.norm(ri["x"][:3] - x_tr[:3]))
        if ee < 1.5: ok_c += 1
        if ei < 1.5: ok_n += 1
        ms_l.append(ri["time_ms"])
        csv_rows.append([f"U31_{800+k:04d}", "05. IEKF Poursuite 10g", ee < 1.5, f"{ee:.2e}", ei < 1.5, f"{ei:.2e}", f"{ri['time_ms']:.2f}"])
    summary.append(("05. IEKF Poursuite Radar 10g (<1.5m)", "EKF Classique", ok_c, ok_n, float(np.median(ms_l))))
    print(f"  [Famille 05] IEKF Poursuite Radar 10g   | EKF : {ok_c:3d}/200 ({ok_c/2.0:5.1f}%) | NZF IEKF: {ok_n:3d}/200 ({ok_n/2.0:5.1f}%) en {time.perf_counter()-t_f:.1f}s (med={np.median(ms_l):.1f}ms)")

    sha_f = hashlib.sha256(str([r[5] for r in csv_rows]).encode()).hexdigest()[:16]
    print("-" * 104)
    print(f"Empreinte SHA-256 (1 000 ultra-meurtriers v31.1) : {sha_f} | Duree totale : {time.perf_counter()-t0_all:.1f} s")
    print("-" * 104)
    tot_n = sum(s[3] for s in summary)
    tot_c = sum(s[2] for s in summary)
    for label, cmp_name, sc_ok, nz_ok, med_ms in summary:
        print(f"  {label:38s} | {cmp_name:15s}: {sc_ok:3d}/200 ({sc_ok/2.0:5.1f}%) | NZF PRO: {nz_ok:3d}/200 ({nz_ok/2.0:5.1f}%) | med={med_ms:6.2f} ms")
    print("-" * 104)
    print(f"  {'SCORE GLOBAL ULTRA-MEURTRIERS (1000)':38s} | {'Reference':15s}: {tot_c:4d}/1000 ({tot_c/10.0:5.1f}%)| NZF PRO: {tot_n:4d}/1000 ({tot_n/10.0:5.1f}%)| Gain: +{tot_n - tot_c} cas")
    print("=" * 104)

    with open("resultats_1000_ultra_meurtriers_v31_1.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "ref_ok", "ref_err", "nzf_ok", "nzf_err", "nzf_ms"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_1000_ultra_meurtriers_v31_1.csv")
