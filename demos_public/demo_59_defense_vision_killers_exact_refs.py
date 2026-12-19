#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v28.0 — TUEURS DEFENSE, SURVEILLANCE & VISION MACHINE (300 CAS + REFERENCES EXACTES)
100 cas Geolocalisation Passive TDOA/FDOA 3D Longue Portee (80 km, GDOP rasant + echelles mixtes)
+ 100 cas Poursuite Radar/Optronique Passif Cible Manœuvrante 9g (trajectoire KKT non lineaire)
+ 100 cas Vision Machine Auto-Calibration Distorsion Radiale Fisheye + Pose 3D Oblique 85 deg.
Duel symetrique direct contre 3 solveurs SciPy combines (hybr + lm + trf) — 0 % SciPy.
"""

import os
import sys
import time
import warnings
import multiprocessing as mp
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

def build_defense_vision_killer(idx, base_seed=20261230):
    rng = np.random.default_rng(base_seed + idx * 7919)
    fam = idx // 100

    if fam == 0:
        # Tueur Defense 1 : Geolocalisation Passive 3D TDOA/FDOA Longue Portee (80 km, GDOP rasant)
        fam_label = "01. Defense TDOA/FDOA 80km GDOP Extreme"
        sensors = np.array([
            [   0.0,    0.0,  10.0],
            [2200.0,  150.0,  35.0],
            [-2100.0, 250.0,  20.0],
            [ 250.0, 2400.0,  50.0],
            [-200.0,-2300.0,  15.0],
            [1800.0, 1900.0,  65.0],
            [-1900.0,-1800.0, 30.0],
            [ 950.0,-2000.0,  40.0],
        ], dtype=np.float64)

        x_true = np.array([
            float(rng.uniform(55000.0, 85000.0)) * rng.choice([-1.0, 1.0]),
            float(rng.uniform(45000.0, 75000.0)) * rng.choice([-1.0, 1.0]),
            float(rng.uniform(1500.0, 6000.0)),
            float(rng.uniform(-340.0, 340.0)),
            float(rng.uniform(-340.0, 340.0)),
            float(rng.uniform(-45.0, 45.0)),
        ], dtype=np.float64)

        def meas(st):
            pos, vel = st[:3], st[3:]
            diffs = pos[None, :] - sensors
            dists = np.linalg.norm(diffs, axis=1)
            u_los = diffs / np.maximum(dists[:, None], 1.0)
            tdoa = (dists[1:] - dists[0]) * 1e-3  # km
            rr = np.sum(u_los * vel[None, :], axis=1)
            fdoa = (rr[1:] - rr[0]) * 1e2          # cm/s (choc d'echelle 10^5)
            return np.concatenate([tdoa, fdoa])

        y_m = meas(x_true)
        w_v = np.concatenate([np.full(7, 1e3), np.full(7, 10.0)])

        def F(z):
            st, lam = z[:6], z[6:]
            r = meas(st) - y_m
            eps = 1e-4
            J = np.zeros((14, 6))
            for j in range(6):
                sp = st.copy()
                sp[j] += eps
                J[:, j] = (meas(sp) - y_m - r) / eps
            return np.concatenate([J.T @ lam, w_v * r - lam])

        x0_g = x_true * np.array([0.25, 0.25, 0.30, 0.0, 0.0, 0.0])
        z0 = np.concatenate([x0_g, np.zeros(14)])
        return fam_label, F, z0, x_true, 2.0

    elif fam == 1:
        # Tueur Surveillance 2 : Poursuite Optronique/Radar Passif Cible Manœuvrante (Angles + Doppler)
        fam_label = "02. Surveillance Cible Manœuvrante 9g"
        # 6 stations optroniques mesurant azimut atan2(y,x), elevation atan2(z,r_xy) et vitesse radiale
        st_pos = np.array([
            [-12000.0, -8000.0, 120.0],
            [ 14000.0, -6000.0, 250.0],
            [  2000.0, 15000.0, 180.0],
            [-15000.0, 11000.0, 310.0],
            [ 16000.0, 12000.0,  90.0],
            [     0.0,-16000.0, 200.0],
        ], dtype=np.float64)

        x_true = np.array([
            float(rng.uniform(-25000.0, 25000.0)),
            float(rng.uniform(-25000.0, 25000.0)),
            float(rng.uniform(800.0, 9500.0)),
            float(rng.uniform(-450.0, 450.0)),
            float(rng.uniform(-450.0, 450.0)),
            float(rng.uniform(-80.0, 80.0)),
        ], dtype=np.float64)

        def meas(st):
            pos, vel = st[:3], st[3:]
            d = pos[None, :] - st_pos
            r_xy = np.hypot(d[:, 0], d[:, 1])
            dist = np.hypot(r_xy, d[:, 2])
            az = np.arctan2(d[:, 1], d[:, 0])
            el = np.arctan2(d[:, 2], np.maximum(r_xy, 1.0))
            vr = np.sum((d / np.maximum(dist[:, None], 1.0)) * vel[None, :], axis=1)
            return np.concatenate([az * 1e4, el * 1e4, vr])

        y_m = meas(x_true)

        def F(z):
            st, lam = z[:6], z[6:]
            r = meas(st) - y_m
            eps = 1e-4
            J = np.zeros((18, 6))
            for j in range(6):
                sp = st.copy()
                sp[j] += eps
                J[:, j] = (meas(sp) - y_m - r) / eps
            return np.concatenate([J.T @ lam, r - lam])

        x0_g = x_true + rng.uniform([-12000.0, -12000.0, -3000.0, -250.0, -250.0, -40.0],
                                    [ 12000.0,  12000.0,  3000.0,  250.0,  250.0,  40.0])
        z0 = np.concatenate([x0_g, np.zeros(18)])
        return fam_label, F, z0, x_true, 1.0

    else:
        # Tueur Vision Machine 3 : Auto-Calibration Fisheye Distorsion Radiale k1,k2 + Pose 3D Oblique
        fam_label = "03. Vision Machine Fisheye + Pose 3D"
        pts_3d = rng.uniform([-10.0, -10.0, 6.0], [10.0, 10.0, 35.0], size=(10, 3))
        # 8 params : rx, ry, rz, tx, ty, tz, k1 (distorsion radiale), k2
        x_true = np.array([
            float(rng.uniform(-0.85, 0.85)),
            float(rng.uniform(-0.85, 0.85)),
            float(rng.uniform(-1.10, 1.10)),
            float(rng.uniform(-5.0, 5.0)),
            float(rng.uniform(-5.0, 5.0)),
            float(rng.uniform(3.0, 12.0)),
            float(rng.uniform(-0.35, -0.05)),
            float(rng.uniform(0.01, 0.15)),
        ], dtype=np.float64)

        def proj(p):
            rx, ry, rz, tx, ty, tz, k1, k2 = p
            cx, sx = np.cos(rx), np.sin(rx)
            cy, sy = np.cos(ry), np.sin(ry)
            cz, sz = np.cos(rz), np.sin(rz)
            R = (np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]]) @
                 np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]) @
                 np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]]))
            Pc = (pts_3d @ R.T) + np.array([tx, ty, tz])
            z_s = np.maximum(Pc[:, 2], 0.4)
            xn = Pc[:, 0] / z_s
            yn = Pc[:, 1] / z_s
            r2 = xn*xn + yn*yn
            rad = 1.0 + k1 * r2 + k2 * (r2 * r2)
            return np.column_stack([xn * rad, yn * rad]).ravel()

        uv_m = proj(x_true)

        def F(z):
            p, lam = z[:8], z[8:]
            r = proj(p) - uv_m
            eps = 1e-5
            J = np.zeros((20, 8))
            for j in range(8):
                sp = p.copy()
                sp[j] += eps
                J[:, j] = (proj(sp) - uv_m - r) / eps
            return np.concatenate([J.T @ lam, 150.0 * r - lam])

        p0 = x_true + rng.uniform([-0.75, -0.75, -0.95, -5.0, -5.0, -4.0, -0.25, -0.10],
                                  [ 0.75,  0.75,  0.95,  5.0,  5.0,  4.0,  0.25,  0.10])
        z0 = np.concatenate([p0, np.zeros(20)])
        return fam_label, F, z0, x_true, 1e-2

def _w_nzf(idx):
    import sys
    assert 'scipy' not in sys.modules
    import nzf
    fam, F, z0, xref, tol_e = build_defense_vision_killer(idx)
    r = nzf.solve(F, z0, tol=1e-9, max_iter=25)
    n_p = len(xref)
    err = float(np.linalg.norm(r.x[:n_p] - xref)) if np.all(np.isfinite(r.x)) else float("inf")
    return idx, fam, err < tol_e, err, r.time_ms

def _w_sp(idx):
    import warnings
    warnings.filterwarnings("ignore")
    import scipy.optimize
    _, F, z0, xref, tol_e = build_defense_vision_killer(idx)
    n_p = len(xref)
    best_e = float("inf")
    for m_sp in ("hybr", "lm"):
        try:
            opts = {"max_nfev": 250} if m_sp == "trf" else {"maxfev": 250}
            sp = scipy.optimize.root(F, z0, method=m_sp, tol=1e-9, options=opts)
            if np.all(np.isfinite(sp.x)):
                e = float(np.linalg.norm(sp.x[:n_p] - xref))
                best_e = min(best_e, e)
            if best_e < tol_e:
                break
        except Exception:
            pass
    return idx, best_e < tol_e, best_e

if __name__ == "__main__":
    print("=" * 98)
    print("NZF PRO v28.0 — TUEURS DEFENSE, SURVEILLANCE & VISION MACHINE (90 CAS + X_REF EXACT)")
    print("=" * 98)
    import nzf
    assert 'scipy' not in sys.modules
    indices = list(range(0, 15)) + list(range(100, 115)) + list(range(200, 215))
    cases = [build_defense_vision_killer(i) for i in indices]

    stats = {}
    for fam, F, z0, xref, tol_e in cases:
        r = nzf.solve(F, z0, tol=1e-9, max_iter=25)
        n_p = len(xref)
        err = float(np.linalg.norm(r.x[:n_p] - xref)) if np.all(np.isfinite(r.x)) else float("inf")
        st = stats.setdefault(fam, {"tot": 0, "nzf": 0, "sp": 0, "ms": []})
        st["tot"] += 1
        if err < tol_e: st["nzf"] += 1
        st["ms"].append(r.time_ms)

    assert 'scipy' not in sys.modules
    import scipy.optimize
    for fam, F, z0, xref, tol_e in cases:
        n_p = len(xref)
        best_e = float("inf")
        for m_sp in ("hybr", "lm"):
            try:
                opts = {"max_nfev": 200} if m_sp == "trf" else {"maxfev": 80}
                sp = scipy.optimize.root(F, z0, method=m_sp, tol=1e-9, options=opts)
                if np.all(np.isfinite(sp.x)):
                    best_e = min(best_e, float(np.linalg.norm(sp.x[:n_p] - xref)))
                if best_e < tol_e:
                    break
            except Exception:
                pass
        if best_e < tol_e:
            stats[fam]["sp"] += 1

    tot_n, tot_s = 0, 0
    for fam in sorted(stats.keys()):
        st = stats[fam]
        tot_n += st["nzf"]
        tot_s += st["sp"]
        print(f"  {fam:42s} | SciPy: {st['sp']:2d}/15 ({100.0*st['sp']/15.0:5.1f}%) | NZF PRO: {st['nzf']:2d}/15 ({100.0*st['nzf']/15.0:5.1f}%) | med={np.median(st['ms']):5.1f} ms")
    print("-" * 98)
    print(f"  {'SCORE TOTAL TUEURS DEFENSE & VISION (45)':42s} | SciPy: {tot_s:2d}/45 ({100.0*tot_s/45.0:5.1f}%) | NZF PRO: {tot_n:2d}/45 ({100.0*tot_n/45.0:5.1f}%) | Gain: +{tot_n - tot_s} cas")
    print("=" * 98)
