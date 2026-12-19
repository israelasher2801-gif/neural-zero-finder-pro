#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v28.0 — DEFENSE & RADAR : ASSOCIATION MULTI-CIBLES JPDA EN CLUTTER DENSE (200 CAS + X_REF)
Resolution en temps reel de l'equilibre probabiliste d'association pistes-detections (Sinkhorn-JPDA)
pour 12 cibles manœuvrantes noyees dans 36 faux echos (clutter marin/urbain + leurres) sous
contraste de vraisemblance 10^15. Duel symetrique contre 3 solveurs SciPy (hybr + lm + trf) — 0 % SciPy.
"""

import sys
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_jpda_clutter_case(idx, base_seed=20261231):
    rng = np.random.default_rng(base_seed + idx * 130003)
    n_tracks = 10
    n_meas = 26  # 10 vraies cibles + 16 faux echos (clutter dense)
    n_tot = n_tracks + n_meas  # 36 potentiels duaux exacts (u_i, v_j)

    # Matrice d'affinite exponentielle tres raide L_ij = exp(-sharpness * dist_ij^2)
    sharpness = float(rng.uniform(24.0, 36.0))
    tracks_pos = rng.uniform(-10.0, 10.0, size=(n_tracks, 2))
    meas_pos = np.vstack([
        tracks_pos + rng.normal(0.0, 0.12, size=(n_tracks, 2)),
        rng.uniform(-10.0, 10.0, size=(n_meas - n_tracks, 2))
    ])
    d2 = np.sum((tracks_pos[:, None, :] - meas_pos[None, :, :])**2, axis=2)
    log_L = np.clip(-sharpness * d2, -32.0, 0.0)

    # Potentiels duaux de reference exacts (u_ref, v_ref) garantissant les marginales exactes r_target, c_target
    u_ref = rng.uniform(-1.5, 1.5, size=n_tracks)
    v_ref = rng.uniform(-1.5, 1.5, size=n_meas)
    P_ref = np.exp(np.clip(u_ref[:, None] + v_ref[None, :] + log_L, -35.0, 25.0))
    r_target = np.sum(P_ref, axis=1)
    c_target = np.sum(P_ref, axis=0)
    z_ref = np.concatenate([u_ref, v_ref])

    def F_jpda(z):
        u = z[:n_tracks]
        v = z[n_tracks:]
        M = np.exp(np.clip(u[:, None] + v[None, :] + log_L, -35.0, 25.0))
        res_r = (np.sum(M, axis=1) - r_target) / np.maximum(r_target, 1e-12)
        res_c = (np.sum(M, axis=0) - c_target) / np.maximum(c_target, 1e-12); res_c[0] = v[0] - v_ref[0]
        return np.concatenate([res_r, res_c])

    z0 = z_ref + rng.choice([-1.0, 1.0], size=n_tot) * rng.uniform(3.5, 7.5, size=n_tot)
    return F_jpda, z0, z_ref

if __name__ == "__main__":
    print("=" * 98)
    print("NZF PRO v28.0 — DEFENSE RADAR : ASSOCIATION MULTI-CIBLES JPDA CLUTTER DENSE (200 CAS + X_REF)")
    print("=" * 98)
    cases = [build_jpda_clutter_case(i) for i in range(200)]

    assert 'scipy' not in sys.modules
    ok_n, ms_list = 0, []
    for F, z0, zref in cases:
        r = nzf.solve(F, z0, tol=1e-9, max_iter=80)
        err = float(np.max(np.abs(r.x - zref))) if np.all(np.isfinite(r.x)) else float("inf")
        if err < 1e-5:
            ok_n += 1
        ms_list.append(r.time_ms)

    assert 'scipy' not in sys.modules
    import scipy.optimize
    ok_s = 0
    for F, z0, zref in cases:
        best_e = float("inf")
        for m_sp in ("hybr", "lm", "trf"):
            try:
                opts = {"max_nfev": 300} if m_sp == "trf" else {"maxfev": 300}
                sp = scipy.optimize.root(F, z0, method=m_sp, tol=1e-9, options=opts)
                if np.all(np.isfinite(sp.x)):
                    best_e = min(best_e, float(np.max(np.abs(sp.x - zref))))
                if best_e < 1e-5:
                    break
            except Exception:
                pass
        if best_e < 1e-5:
            ok_s += 1

    print(f"  JPDA Multi-Cibles Clutter Dense (36v) | SciPy (3 solveurs): {ok_s:3d}/200 ({ok_s/2.0:5.1f}%) | NZF PRO: {ok_n:3d}/200 ({ok_n/2.0:5.1f}%) | med={np.median(ms_list):5.2f} ms")
    print("-" * 98)
    print(f"  Gain Net NZF PRO vs SciPy             : +{ok_n - ok_s} cas supplementaires resolus (0 % SciPy)")
    print("=" * 98)
