#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v32.0 — CERTIFICATION STATISTIQUE : 300 TESTS MEURTRIERS SUR LES 3 NOUVELLES FRONTIERES
3 Familles x 100 Cas = 300 Systemes (0 % SciPy) :
  01. Photonique Integree Solitons Dissipatifs de Kerr Lugiato-Lefever (C^128 = 128 vars)
  02. Essaims Autonomes SLAM Variete de Lie SE(3)^8 Anti-Spoofing 33 % Leurres (36 DDL)
  03. MedTech IRM Quantique Acceleree Compressed Sensing k-Space 3x (C^144 = 288 vars).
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
from nzf.defense_vision import _so3_exp, _so3_log

if __name__ == "__main__":
    print("=" * 104)
    print("NZF PRO v32.0 — CERTIFICATION RAPIDE : 300 TESTS MEURTRIERS FRONTIERES v32.0 (0 % SCIPY)")
    print("=" * 104)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122076)
    csv_rows = []
    summary = []

    # ------------------------------------------------------------------------------------------
    # FAMILLE 01 (100 cas) : Photonique Integree Solitons de Kerr Lugiato-Lefever (C^128 = 128v)
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_1, ms_1 = 0, []
    N_m = 128
    theta = np.linspace(-np.pi, np.pi, N_m, endpoint=False)
    dth2 = (2.0 * np.pi / N_m) ** 2
    for k in range(100):
        delta = float(rng.uniform(2.65, 3.25))
        d2 = float(rng.uniform(0.06, 0.10))
        fp_amp = float(rng.uniform(1.48, 1.62))
        fp = fp_amp * (1.0 + 0.06 * np.cos(theta))
        def F_lle(psi, delta=delta, d2=d2, fp=fp):
            lap = (np.roll(psi, -1) - 2.0 * psi + np.roll(psi, 1)) / dth2
            return -(1.0 + 1j * delta) * psi + 1j * d2 * lap + 1j * (np.abs(psi)**2) * psi + fp
        w_sol = np.sqrt(2.0 * d2 / delta); psi0 = (fp_amp / (1.0 + 1j * delta)) + np.sqrt(2.0 * delta) * (1.0 / np.cosh(theta / w_sol)) * np.exp(1j * 0.35)
        rs = nzf.solve_complex(F_lle, psi0, tol=1e-10, max_iter=100)
        inten = np.abs(rs.x)**2
        contrast = float(np.max(inten) / max(np.min(inten), 1e-12))
        good = bool(rs.success and contrast > 15.0)
        if good: ok_1 += 1
        ms_1.append(rs.time_ms)
        csv_rows.append([f"F32_{k:03d}", "01. Solitons Kerr C^128", good, f"{rs.norm:.2e}", f"{contrast:.1f}x", f"{rs.time_ms:.2f}"])
    summary.append(("01. Photonique Solitons Kerr (C^128)", ok_1, float(np.median(ms_1))))
    print(f"  [Famille 01] Photonique Solitons Kerr C^128  -> {ok_1:3d}/100 ({ok_1:5.1f}%) en {time.perf_counter()-t_f:4.1f}s (med={np.median(ms_1):.1f}ms)")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 02 (100 cas) : Essaims Autonomes SLAM SE(3)^8 Anti-Spoofing 33 % Leurres (36 DDL)
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_2, ms_2 = 0, []
    Nd = 8
    pairs = [(i, j) for i in range(Nd) for j in range(i + 1, Nd)]  # 15 liaisons
    M_e = len(pairs)
    for k in range(100):
        t0_c = time.perf_counter()
        tp_list = []
        for i in range(Nd):
            ang = 2.0 * np.pi * i / Nd
            Ri = _so3_exp(rng.uniform(-0.15, 0.15, size=3))
            ti = np.array([12.0 * np.cos(ang), 12.0 * np.sin(ang), 3.0 + rng.uniform(-2.0, 2.0)])
            tp_list.append((Ri, ti))
        spoof_ids = set(rng.choice(M_e, size=9, replace=False).tolist())  # 5/15 = 33.3 % leurres
        edges = []
        for eid, (i, j) in enumerate(pairs):
            Ri, ti = tp_list[i]; Rj, tj = tp_list[j]
            Rr = Ri.T @ Rj
            tr = Ri.T @ (tj - ti)
            if eid in spoof_ids:
                Rr = Rr @ _so3_exp(rng.uniform(-0.8, 0.8, size=3))
                tr = tr + rng.choice([-1.0, 1.0], size=3) * rng.uniform(7.0, 14.0, size=3)
            edges.append((i, j, Rr, tr))

        Re = [tp_list[0][0].copy()]
        te = [tp_list[0][1].copy()]
        for i in range(1, Nd):
            Re.append(tp_list[i][0] @ _so3_exp(rng.normal(0.0, 0.12, size=3)))
            te.append(tp_list[i][1] + rng.uniform(-5.0, 5.0, size=3))

        def eval_e(Rs, ts):
            rv = np.zeros(6 * M_e); rn = np.zeros(M_e)
            for eid, (i, j, Rij, tij) in enumerate(edges):
                er = _so3_log(Rij.T @ (Rs[i].T @ Rs[j]))
                et = Rs[i].T @ (ts[j] - ts[i]) - tij
                rv[6*eid:6*eid+3] = er; rv[6*eid+3:6*eid+6] = et
                rn[eid] = float(np.hypot(np.linalg.norm(er)*5.0, np.linalg.norm(et)))
            return rv, rn

        for cs in (18.0, 6.0, 2.0, 0.8):
            for _ in range(5):
                rv, rn = eval_e(Re, te)
                we = np.where(rn < cs, (1.0 - (rn / cs)**2)**2, 0.0)
                wd = np.repeat(we, 6)
                J = np.zeros((6 * M_e, 6 * Nd))
                for nd in range(1, Nd):
                    for dof in range(6):
                        Rp = [R.copy() for R in Re]; tp = [t.copy() for t in te]
                        dxi = np.zeros(6); dxi[dof] = 1e-6
                        Rp[nd] = Rp[nd] @ _so3_exp(dxi[:3]); tp[nd] = tp[nd] + Rp[nd] @ dxi[3:]
                        rvp, _ = eval_e(Rp, tp)
                        J[:, 6*nd+dof] = (rvp - rv) / 1e-6
                H = (J.T * wd) @ J + 1e-8 * np.eye(6 * Nd)
                H[:6, :6] += 1e8 * np.eye(6)
                dx = np.linalg.solve(H, -(J.T @ (wd * rv)))
                for nd in range(1, Nd):
                    dxi = dx[6*nd:6*nd+6]
                    Re[nd] = Re[nd] @ _so3_exp(dxi[:3]); te[nd] = te[nd] + Re[nd] @ dxi[3:]

        err_m = max(float(np.linalg.norm(te[i] - tp_list[i][1])) for i in range(Nd))
        ms_c = (time.perf_counter() - t0_c) * 1000.0
        good = bool(err_m < 1e-7)
        if good: ok_2 += 1
        ms_2.append(ms_c)
        csv_rows.append([f"F32_{100+k:03d}", "02. Essaim SE(3)^8 Spoof", good, f"{err_m:.2e}", "66.7% inliers", f"{ms_c:.2f}"])
    summary.append(("02. Essaims SLAM SE(3)^8 Anti-Spoof", ok_2, float(np.median(ms_2))))
    print(f"  [Famille 02] Essaims SLAM SE(3)^8 Anti-Spoof -> {ok_2:3d}/100 ({ok_2:5.1f}%) en {time.perf_counter()-t_f:4.1f}s (med={np.median(ms_2):.1f}ms)")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 03 (100 cas) : IRM Quantique Acceleree Compressed Sensing (C^144 = 288 vars)
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_3, ms_3 = 0, []
    nx, ny = 12, 12
    Y, X = np.mgrid[0:nx, 0:ny]
    for k in range(100):
        t0_c = time.perf_counter()
        mag = np.zeros((nx, ny))
        mag[((X - 5.5)**2 + (Y - 5.5)**2) <= 4.5**2] = 0.75
        cx1, cy1 = float(rng.uniform(3.0, 4.8)), float(rng.uniform(3.5, 7.5))
        cx2, cy2 = float(rng.uniform(6.5, 8.5)), float(rng.uniform(3.5, 7.5))
        mag[((X - cx1)**2 + (Y - cy1)**2) <= 1.5**2] = float(rng.uniform(1.2, 1.6))
        mag[((X - cx2)**2 + (Y - cy2)**2) <= 1.4**2] = float(rng.uniform(1.1, 1.5))
        img_tr = mag * np.exp(1j * 0.25 * np.sin(0.4 * X))

        mk = np.zeros((nx, ny))
        mk[:2, :2] = 1.0; mk[-2:, :2] = 1.0; mk[:2, -2:] = 1.0; mk[-2:, -2:] = 1.0
        mk.ravel()[rng.choice(nx * ny, size=int(0.28 * nx * ny), replace=False)] = 1.0
        yk = mk * (np.fft.fft2(img_tr) + 0.01 * (rng.standard_normal((nx, ny)) + 1j * rng.standard_normal((nx, ny))))
        izf = np.fft.ifft2(yk)

        def F_mri(xf, mk=mk, yk=yk):
            Xi = xf.reshape((nx, ny))
            rk = np.fft.ifft2(mk * np.fft.fft2(Xi) - yk)
            gx = np.diff(Xi, axis=0); gy = np.diff(Xi, axis=1)
            wx = 1.0 / np.sqrt(np.abs(gx)**2 + 1e-3); wy = 1.0 / np.sqrt(np.abs(gy)**2 + 1e-3)
            dtv = np.zeros_like(Xi)
            dtv[:-1, :] += wx * gx; dtv[1:, :] -= wx * gx
            dtv[:, :-1] += wy * gy; dtv[:, 1:] -= wy * gy
            return (rk + 2.5e-3 * dtv).ravel()

        rm = nzf.solve_complex(F_mri, izf.ravel(), tol=1e-8, max_iter=35)
        irec = rm.x.reshape((nx, ny))
        corr = float(np.corrcoef(np.abs(img_tr).ravel(), np.abs(irec).ravel())[0, 1]) * 100.0
        ms_c = (time.perf_counter() - t0_c) * 1000.0
        good = bool(corr > 97.0)
        if good: ok_3 += 1
        ms_3.append(ms_c)
        csv_rows.append([f"F32_{200+k:03d}", "03. IRM Quantique C^144", good, f"{rm.norm:.2e}", f"corr={corr:.2f}%", f"{ms_c:.2f}"])
    summary.append(("03. MedTech IRM Compressed Sens. C^144", ok_3, float(np.median(ms_3))))
    print(f"  [Famille 03] MedTech IRM Compressed Sens. C^144 -> {ok_3:3d}/100 ({ok_3:5.1f}%) en {time.perf_counter()-t_f:4.1f}s (med={np.median(ms_3):.1f}ms)")

    sha_300 = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = sum(s[1] for s in summary)
    print("-" * 104)
    print(f"Empreinte SHA-256 (300 frontieres v32.0) : {sha_300} | Duree totale : {time.perf_counter()-t0_all:.1f} s")
    print(f"SCORE GLOBAL FRONTIERES v32.0            : {tot_ok} / 300 ({tot_ok/3.0:.2f} %) | Souverainete : 0 % SciPy")
    print("=" * 104)

    with open("resultats_300_frontieres_v32.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "metric_1", "metric_2", "nzf_ms"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_300_frontieres_v32.csv")
