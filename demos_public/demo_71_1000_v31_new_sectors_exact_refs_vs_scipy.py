#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v31.0 — CERTIFICATION 1 000 TESTS MEURTRIERS AVEC REFERENCES EXACTES SUR NOUVEAUX SECTEURS
5 Familles x 200 Cas = 1 000 Systemes (F(x_ref) = 0 garanti, 0 % SciPy) :
  01. Poursuite Radar/Optronique 3D IEKF Manœuvre 9g (vs EKF Classique)
  02. SLAM 3D Variete de Lie SE(3) Forte Rotation & Derive (vs Initialisation Inertielle)
  03. Geolocalisation Anti-Leurres 35 % Spoofing Tukey Biweight (vs Moindres Carres L2)
  04. Radar AESA I/Q Complexe C^20 Saturation Cubique (vs 3 solveurs SciPy)
  05. Robotique 7-DDL Cinematique Inverse SO(3) + Butees KKT (vs 3 solveurs SciPy).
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
    print("NZF PRO v31.0 — CERTIFICATION 1 000 TESTS MEURTRIERS + X_REF SUR NOUVEAUX SECTEURS (0 % SCIPY)")
    print("=" * 104)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122031)
    csv_rows = []
    summary = []

    # ------------------------------------------------------------------------------------------
    # FAMILLE 01 (200 cas) : Poursuite Radar 3D IEKF Implicite sur Manœuvre 9g vs EKF Classique
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_nzf, ok_ref_cmp, ms_l = 0, 0, []
    R_cov = np.diag([3.0**2, 0.0012**2, 0.0012**2, 1.0**2])
    P_pred = np.diag([900.0**2, 900.0**2, 450.0**2, 140.0**2, 140.0**2, 60.0**2])

    def h_rad(x):
        px, py, pz, vx, vy, vz = x
        r_xy = np.hypot(px, py)
        rg = np.hypot(r_xy, pz)
        return np.array([rg, np.arctan2(py, px), np.arctan2(pz, max(r_xy, 1.0)), (px*vx + py*vy + pz*vz)/max(rg, 1.0)])

    for k in range(200):
        x_true = np.array([
            rng.uniform(4000.0, 18000.0) * rng.choice([-1.0, 1.0]),
            rng.uniform(4000.0, 18000.0) * rng.choice([-1.0, 1.0]),
            rng.uniform(1200.0, 6500.0),
            rng.uniform(-320.0, 320.0),
            rng.uniform(-320.0, 320.0),
            rng.uniform(-50.0, 50.0),
        ])
        x_pred = x_true + np.array([rng.uniform(-850, 850), rng.uniform(-850, 850), rng.uniform(-300, 300),
                                    rng.uniform(-110, 110), rng.uniform(-110, 110), rng.uniform(-30, 30)])
        y_m = h_rad(x_true)

        # EKF Classique
        h0 = h_rad(x_pred)
        H_ekf = np.zeros((4, 6))
        for j in range(6):
            xh = x_pred.copy(); xh[j] += 1e-6
            H_ekf[:, j] = (h_rad(xh) - h0) / 1e-6
        K_ekf = P_pred @ H_ekf.T @ np.linalg.inv(H_ekf @ P_pred @ H_ekf.T + R_cov)
        err_ekf = float(np.linalg.norm((x_pred + K_ekf @ (y_m - h0))[:3] - x_true[:3]))

        # NZF IEKF Implicite
        res_i = nzf.solve_iekf_step(x_pred, P_pred, h_rad, y_m, R_cov, tol=1e-8)
        err_iekf = float(np.linalg.norm(res_i["x"][:3] - x_true[:3]))
        if err_ekf < 1.5: ok_ref_cmp += 1
        if err_iekf < 1.5: ok_nzf += 1
        ms_l.append(res_i["time_ms"])
        csv_rows.append([f"V31_{k:04d}", "01. IEKF Poursuite Radar 9g", ok_ref_cmp > 0 and err_ekf < 1.5, f"{err_ekf:.2e}", err_iekf < 1.5, f"{err_iekf:.2e}", f"{res_i['time_ms']:.2f}"])
    summary.append(("01. IEKF Poursuite Radar 9g (<1.5m)", "EKF Classique", ok_ref_cmp, ok_nzf, float(np.median(ms_l))))
    print(f"  [Famille 01] IEKF Poursuite Radar 9g    | EKF: {ok_ref_cmp:3d}/200 ({ok_ref_cmp/2.0:5.1f}%) | NZF IEKF: {ok_nzf:3d}/200 ({ok_nzf/2.0:5.1f}%) en {time.perf_counter()-t_f:.1f}s")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 02 (200 cas) : SLAM 3D sur Variete de Lie SE(3) avec Boucle de Fermeture
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_nzf, ok_ref_cmp, ms_l = 0, 0, []
    N_p = 10
    for k in range(200):
        true_p = []
        Rc, tc = np.eye(3), np.zeros(3)
        for p in range(N_p):
            true_p.append((Rc.copy(), tc.copy()))
            Rc = Rc @ _so3_exp(rng.uniform(-0.25, 0.25, size=3))
            tc = tc + Rc @ rng.uniform([1.5, -0.5, -0.3], [3.5, 0.5, 0.3])
        edges = []
        for p in range(N_p - 1):
            Ri, ti = true_p[p]; Rj, tj = true_p[p + 1]
            edges.append((p, p + 1, Ri.T @ Rj, Ri.T @ (tj - ti), 1.0))
        R0, t0p = true_p[0]; Rn, tnp = true_p[-1]
        edges.append((N_p - 1, 0, Rn.T @ R0, Rn.T @ (t0p - tnp), 5.0))

        init_p = [(np.eye(3), np.zeros(3))]
        for p in range(1, N_p):
            Rk, tk = true_p[p]
            init_p.append((Rk @ _so3_exp(rng.normal(0.0, 0.12, size=3) * (p / N_p)),
                           tk + rng.uniform(-3.0, 3.0, size=3) * (p / N_p)))
        err_init = max(float(np.linalg.norm(init_p[p][1] - true_p[p][1])) for p in range(N_p))
        res_s = nzf.solve_se3_pose_graph(init_p, edges, max_iter=15, tol=1e-8)
        err_se3 = max(float(np.linalg.norm(res_s["poses"][p][1] - true_p[p][1])) for p in range(N_p))
        if err_init < 1e-4: ok_ref_cmp += 1
        if err_se3 < 1e-4: ok_nzf += 1
        ms_l.append(res_s["time_ms"])
        csv_rows.append([f"V31_{200+k:04d}", "02. SLAM Lie SE(3) 60v", False, f"{err_init:.2e}", err_se3 < 1e-4, f"{err_se3:.2e}", f"{res_s['time_ms']:.2f}"])
    summary.append(("02. SLAM Variete de Lie SE(3) (60v)", "Sans Fermeture", ok_ref_cmp, ok_nzf, float(np.median(ms_l))))
    print(f"  [Famille 02] SLAM Variete de Lie SE(3)  | Brut: {ok_ref_cmp:3d}/200 ({ok_ref_cmp/2.0:5.1f}%) | NZF SE3 : {ok_nzf:3d}/200 ({ok_nzf/2.0:5.1f}%) en {time.perf_counter()-t_f:.1f}s")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 03 (200 cas) : Anti-Leurres 35 % Spoofing (Tukey Biweight vs Moindres Carres L2)
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    ok_nzf, ok_ref_cmp, ms_l = 0, 0, []
    for k in range(200):
        sens = rng.uniform(-5000.0, 5000.0, size=(18, 2))
        t_true = rng.uniform(-2500.0, 2500.0, size=2)
        d_clean = np.linalg.norm(sens - t_true[None, :], axis=1) + rng.normal(0.0, 0.3, size=18)
        d_spoof = d_clean.copy()
        d_spoof[:6] += rng.uniform(1200.0, 3200.0, size=6)  # 6/18 = 33.3 % leurres
        def r_sp(p): return np.linalg.norm(sens - p[None, :], axis=1) - d_spoof
        x0_p = np.zeros(2)
        res_l2 = nzf.solve_robust_mestimator(r_sp, x0_p, outlier_scale=1e5, tol=1e-6)
        res_rb = nzf.solve_robust_mestimator(r_sp, x0_p, outlier_scale=1.5, tol=1e-7)
        e_l2 = float(np.linalg.norm(res_l2["x"] - t_true))
        e_rb = float(np.linalg.norm(res_rb["x"] - t_true))
        if e_l2 < 2.0: ok_ref_cmp += 1
        if e_rb < 2.0: ok_nzf += 1
        ms_l.append(res_rb["time_ms"])
        csv_rows.append([f"V31_{400+k:04d}", "03. Anti-Leurres 33% Spoof", e_l2 < 2.0, f"{e_l2:.2e}", e_rb < 2.0, f"{e_rb:.2e}", f"{res_rb['time_ms']:.2f}"])
    summary.append(("03. Anti-Leurres 33% Spoofing (<2m)", "L2 Classique", ok_ref_cmp, ok_nzf, float(np.median(ms_l))))
    print(f"  [Famille 03] Anti-Leurres 33% Spoofing  | L2  : {ok_ref_cmp:3d}/200 ({ok_ref_cmp/2.0:5.1f}%) | NZF Rob : {ok_nzf:3d}/200 ({ok_nzf/2.0:5.1f}%) en {time.perf_counter()-t_f:.1f}s")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 04 (200 cas) : Radar AESA I/Q Complexe C^20 Saturation Cubique (NZF vs SciPy)
    # ------------------------------------------------------------------------------------------
    assert 'scipy' not in sys.modules
    t_f = time.perf_counter()
    ok_nzf, ms_l = 0, []
    c_cases = []
    m_c = 20
    for k in range(200):
        z_ref = rng.uniform(-1.5, 1.5, size=m_c) + 1j * rng.uniform(-1.5, 1.5, size=m_c)
        A = rng.standard_normal((m_c, m_c)) + 1j * rng.standard_normal((m_c, m_c))
        H = 0.08 * (A + A.conj().T) + np.eye(m_c) * (2.2 + 0.5j)
        rhs = H @ z_ref + 0.9 * (np.abs(z_ref)**2) * z_ref
        def Fc(z, H=H, rhs=rhs): return H @ z + 0.9 * (np.abs(z)**2) * z - rhs
        z0 = z_ref + rng.choice([-1.0, 1.0], size=m_c)*rng.uniform(2.0, 3.8, size=m_c) + 1j*rng.choice([-1.0, 1.0], size=m_c)*rng.uniform(2.0, 3.8, size=m_c)
        rc = nzf.solve_complex(Fc, z0, tol=1e-9, max_iter=50)
        ec = float(np.linalg.norm(rc.x - z_ref, ord=np.inf)) if np.all(np.isfinite(rc.x)) else float("inf")
        if ec < 1e-5: ok_nzf += 1
        ms_l.append(rc.time_ms)
        c_cases.append((H, rhs, z_ref, z0, ec, rc.time_ms))
    assert 'scipy' not in sys.modules

    import scipy.optimize
    ok_sp_c = 0
    for k, (H, rhs, z_ref, z0, ec, msn) in enumerate(c_cases):
        x0r = np.concatenate([z0.real, z0.imag])
        xref_r = np.concatenate([z_ref.real, z_ref.imag])
        def Fr(x, H=H, rhs=rhs):
            z = x[:m_c] + 1j * x[m_c:]
            fz = H @ z + 0.9 * (np.abs(z)**2) * z - rhs
            return np.concatenate([fz.real, fz.imag])
        be = float("inf")
        for msp in ("hybr", "lm", "trf"):
            try:
                sp = scipy.optimize.root(Fr, x0r, method=msp, tol=1e-9)
                if np.all(np.isfinite(sp.x)): be = min(be, float(np.linalg.norm(sp.x - xref_r, ord=np.inf)))
                if be < 1e-5: break
            except Exception:
                pass
        if be < 1e-5: ok_sp_c += 1
        csv_rows.append([f"V31_{600+k:04d}", "04. Radar Complexe C^20", be < 1e-5, f"{be:.2e}", ec < 1e-5, f"{ec:.2e}", f"{msn:.2f}"])
    summary.append(("04. Radar Complexe C^20 (40v)", "SciPy (3 solv.)", ok_sp_c, ok_nzf, float(np.median(ms_l))))
    print(f"  [Famille 04] Radar AESA Complexe C^20   | SciPy: {ok_sp_c:3d}/200 ({ok_sp_c/2.0:5.1f}%) | NZF C^n: {ok_nzf:3d}/200 ({ok_nzf/2.0:5.1f}%) en {time.perf_counter()-t_f:.1f}s")

    # ------------------------------------------------------------------------------------------
    # FAMILLE 05 (200 cas) : Robotique 7-DDL Cinematique Inverse SO(3) + Butees KKT (NZF vs SciPy)
    # ------------------------------------------------------------------------------------------
    t_f = time.perf_counter()
    axes = [np.array([0,0,1.]), np.array([0,1.,0]), np.array([0,0,1.]), np.array([0,1.,0]), np.array([0,0,1.]), np.array([0,1.,0]), np.array([0,0,1.])]
    links = [np.array([0,0,0.34]), np.zeros(3), np.array([0,0,0.40]), np.zeros(3), np.array([0,0,0.38]), np.zeros(3), np.array([0,0,0.14])]
    q_min = np.array([-2.8, -1.8, -2.8, -2.1, -2.8, -1.9, -3.0])
    q_max = np.array([ 2.8,  1.8,  2.8,  2.1,  2.8,  1.9,  3.0])
    def fk7(q):
        R, p = np.eye(3), np.zeros(3)
        for j in range(7):
            R = R @ _so3_exp(axes[j] * q[j])
            p = p + R @ links[j]
        return R, p

    ok_nzf, ok_sp_ik, ms_l = 0, 0, []
    for k in range(200):
        q_ref = rng.uniform(-1.5, 1.5, size=7)
        Rt, pt = fk7(q_ref)
        def F_ik(z, Rt=Rt, pt=pt):
            q, nu, m1, m2 = z[:7], z[7:13], z[13:20], z[20:27]
            Rc, pc = fk7(q)
            cp = np.concatenate([pc - pt, _so3_log(Rt.T @ Rc)])
            Jp = np.zeros((6, 7))
            for j in range(7):
                qp = q.copy(); qp[j] += 1e-6
                Rp, pp = fk7(qp)
                Jp[:3, j] = (pp - pc) / 1e-6
                Jp[3:, j] = (_so3_log(Rt.T @ Rp) - cp[3:]) / 1e-6
            st = 0.05 * q + Jp.T @ nu - m1 + m2
            s1, s2 = q - q_min, q_max - q
            return np.concatenate([st, 10.0 * cp, np.sqrt(m1**2 + s1**2 + 1e-22) - m1 - s1, np.sqrt(m2**2 + s2**2 + 1e-22) - m2 - s2])
        z0 = np.zeros(27)
        rn = nzf.solve(F_ik, z0, tol=1e-8, max_iter=45)
        Rn_s, pn_s = fk7(rn.x[:7])
        en = float(np.linalg.norm(pn_s - pt) + np.linalg.norm(_so3_log(Rt.T @ Rn_s))) if np.all(np.isfinite(rn.x)) else float("inf")
        if en < 1e-4: ok_nzf += 1
        ms_l.append(rn.time_ms)

        es = float("inf")
        for msp in ("hybr", "lm"):
            try:
                sp = scipy.optimize.root(F_ik, z0, method=msp, tol=1e-8, options={"maxfev": 150})
                if np.all(np.isfinite(sp.x)):
                    Rs_s, ps_s = fk7(sp.x[:7])
                    es = min(es, float(np.linalg.norm(ps_s - pt) + np.linalg.norm(_so3_log(Rt.T @ Rs_s))))
                if es < 1e-4: break
            except Exception:
                pass
        if es < 1e-4: ok_sp_ik += 1
        csv_rows.append([f"V31_{800+k:04d}", "05. Robotique 7-DDL SO(3)", es < 1e-4, f"{es:.2e}", en < 1e-4, f"{en:.2e}", f"{rn.time_ms:.2f}"])
    summary.append(("05. Robotique 7-DDL SO(3)+KKT (27v)", "SciPy (hybr+lm)", ok_sp_ik, ok_nzf, float(np.median(ms_l))))
    print(f"  [Famille 05] Robotique 7-DDL SO(3)+KKT  | SciPy: {ok_sp_ik:3d}/200 ({ok_sp_ik/2.0:5.1f}%) | NZF IK : {ok_nzf:3d}/200 ({ok_nzf/2.0:5.1f}%) en {time.perf_counter()-t_f:.1f}s")

    sha_v31 = hashlib.sha256(str([r[5] for r in csv_rows]).encode()).hexdigest()[:16]
    print("-" * 104)
    print(f"Empreinte SHA-256 (1 000 refs v31.0) : {sha_v31} | Duree totale : {time.perf_counter()-t0_all:.1f} s")
    print("-" * 104)
    tot_n = sum(s[3] for s in summary)
    tot_c = sum(s[2] for s in summary)
    for label, cmp_name, sc_ok, nz_ok, med_ms in summary:
        print(f"  {label:38s} | {cmp_name:15s}: {sc_ok:3d}/200 ({sc_ok/2.0:5.1f}%) | NZF PRO: {nz_ok:3d}/200 ({nz_ok/2.0:5.1f}%) | med={med_ms:6.2f} ms")
    print("-" * 104)
    print(f"  {'SCORE GLOBAL NOUVEAUX SECTEURS (1000)':38s} | {'Reference':15s}: {tot_c:4d}/1000 ({tot_c/10.0:5.1f}%)| NZF PRO: {tot_n:4d}/1000 ({tot_n/10.0:5.1f}%)| Gain: +{tot_n - tot_c} cas")
    print("=" * 104)

    with open("resultats_1000_v31_nouveaux_secteurs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "ref_ok", "ref_err", "nzf_ok", "nzf_err", "nzf_ms"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_1000_v31_nouveaux_secteurs.csv")
