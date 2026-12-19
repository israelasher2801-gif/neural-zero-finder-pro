#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v28.0 — BATTERIE DEFENSE & VISION MACHINE : 100 SCENARIOS AVEC REFERENCES EXACTES
50 scenarios Geolocalisation Passive 3D TDOA/FDOA (cibles manœuvrantes longue portee, GDOP rasant)
+ 50 scenarios Calibration Camera / Pose 3D PnP Non Lineaire (Vision Machine & Guidage Optronique).
Duel symetrique direct contre 3 solveurs SciPy combines (hybr + lm + trf) — 0 % SciPy.
"""

import sys
import time
import warnings
import numpy as np
from demo_56_defense_tdoa_fdoa_geolocation import build_tdoa_fdoa_kkt_case

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_vision_pnp_pose_case(seed=3000):
    rng = np.random.default_rng(seed)
    # 8 amers 3D dans le repere monde (m)
    pts_3d = rng.uniform([-8.0, -8.0, 12.0], [8.0, 8.0, 45.0], size=(8, 3))
    # Pose vraie de la camera / capteur optronique : rotation (rx, ry, rz) + translation (tx, ty, tz)
    pose_true = np.array([
        float(rng.uniform(-0.45, 0.45)),
        float(rng.uniform(-0.45, 0.45)),
        float(rng.uniform(-0.65, 0.65)),
        float(rng.uniform(-4.0, 4.0)),
        float(rng.uniform(-4.0, 4.0)),
        float(rng.uniform(2.0, 10.0)),
    ], dtype=np.float64)

    def project(pose):
        rx, ry, rz, tx, ty, tz = pose
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)
        Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
        Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
        Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
        R = Rz @ Ry @ Rx
        Pc = (pts_3d @ R.T) + np.array([tx, ty, tz])
        z_safe = np.maximum(Pc[:, 2], 0.5)
        uv = Pc[:, :2] / z_safe[:, None]
        return uv.ravel()

    uv_meas = project(pose_true)

    def F_pnp_kkt(z):
        pose = z[:6]
        lam = z[6:]
        r = project(pose) - uv_meas
        eps = 1e-5
        J = np.zeros((16, 6))
        for j in range(6):
            sp = pose.copy()
            sp[j] += eps
            J[:, j] = (project(sp) - uv_meas - r) / eps
        return np.concatenate([J.T @ lam, 100.0 * r - lam])

    p0 = pose_true + rng.uniform([-0.55, -0.55, -0.75, -5.0, -5.0, -5.0], [0.55, 0.55, 0.75, 5.0, 5.0, 5.0])
    z0 = np.concatenate([p0, np.zeros(16)])
    return F_pnp_kkt, z0, pose_true

if __name__ == "__main__":
    print("=" * 96)
    print("NZF PRO v28.0 — BATTERIE DEFENSE & VISION MACHINE : 100 SCENARIOS AVEC REFERENCES EXACTES")
    print("=" * 96)

    cases = []
    for i in range(50):
        F, z0, xref = build_tdoa_fdoa_kkt_case(seed=5000 + i)
        cases.append(("01. Defense TDOA/FDOA 3D Passif", F, z0, xref, 1.0))
    for i in range(50):
        F, z0, xref = build_vision_pnp_pose_case(seed=8000 + i)
        cases.append(("02. Vision Machine Pose 3D PnP", F, z0, xref, 1e-3))

    nzf_res = []
    for fam, F, z0, xref, tol_err in cases:
        r = nzf.solve(F, z0, tol=1e-9)
        err = float(np.linalg.norm(r.x[:6] - xref)) if np.all(np.isfinite(r.x)) else float("inf")
        nzf_res.append((fam, F, z0, xref, tol_err, err < tol_err, err, r.time_ms))

    assert 'scipy' not in sys.modules

    import scipy.optimize
    stats = {}
    for fam, F, z0, xref, tol_err, ok_n, err_n, ms_n in nzf_res:
        best_s = float("inf")
        for m_sp in ("hybr", "lm", "trf"):
            try:
                sp = scipy.optimize.root(F, z0, method=m_sp, tol=1e-9)
                if np.all(np.isfinite(sp.x)):
                    e = float(np.linalg.norm(sp.x[:6] - xref))
                    best_s = min(best_s, e)
                if best_s < tol_err:
                    break
            except Exception:
                pass
        st = stats.setdefault(fam, {"tot": 0, "nzf": 0, "sp": 0, "ms": []})
        st["tot"] += 1
        if ok_n: st["nzf"] += 1
        if best_s < tol_err: st["sp"] += 1
        st["ms"].append(ms_n)

    tot_n, tot_s = 0, 0
    for fam, st in stats.items():
        tot_n += st["nzf"]
        tot_s += st["sp"]
        print(f"  {fam:36s} | SciPy (3 solveurs): {st['sp']:2d}/50 ({2*st['sp']:5.1f}%) | NZF PRO: {st['nzf']:2d}/50 ({2*st['nzf']:5.1f}%) | med={np.median(st['ms']):5.1f} ms")
    print("-" * 96)
    print(f"  {'SCORE TOTAL DEFENSE & VISION (100)':36s} | SciPy (3 solveurs): {tot_s:3d}/100 ({tot_s:5.1f}%)| NZF PRO: {tot_n:3d}/100 ({tot_n:5.1f}%)| Gain: +{tot_n - tot_s} cas")
    print("=" * 96)
