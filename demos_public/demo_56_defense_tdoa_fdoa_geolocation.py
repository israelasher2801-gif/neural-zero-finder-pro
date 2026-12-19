#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v28.0 — DEFENSE & VIGILANCE : GEOLOCALISATION PASSIVE 3D TDOA / FDOA (KKT 1ER ORDRE)
Estimation simultanee de la position 3D (x, y, z) et du vecteur vitesse (vx, vy, vz) d'une cible
aerienne manœuvrante par differences de temps d'arrivee (TDOA) et decalages Doppler (FDOA)
sur 8 capteurs passifs en geometrie rasante (GDOP extreme). Duel direct vs SciPy (0 % SciPy).
"""

import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_tdoa_fdoa_kkt_case(seed=2026):
    rng = np.random.default_rng(seed)
    sensors = np.array([
        [   0.0,    0.0,  15.0],
        [3500.0,  200.0,  45.0],
        [-3200.0, 400.0,  30.0],
        [ 400.0, 3800.0,  60.0],
        [-300.0,-3600.0,  25.0],
        [2800.0, 2900.0,  80.0],
        [-2900.0,-2700.0, 40.0],
        [1500.0,-3100.0,  55.0],
    ], dtype=np.float64)

    x_true = np.array([
        float(rng.uniform(28000.0, 45000.0)) * rng.choice([-1.0, 1.0]),
        float(rng.uniform(22000.0, 42000.0)) * rng.choice([-1.0, 1.0]),
        float(rng.uniform(3500.0, 8500.0)),
        float(rng.uniform(-260.0, 260.0)),
        float(rng.uniform(-260.0, 260.0)),
        float(rng.uniform(-35.0, 35.0)),
    ], dtype=np.float64)

    def meas_model(state):
        pos = state[:3]
        vel = state[3:]
        diffs = pos[None, :] - sensors
        dists = np.linalg.norm(diffs, axis=1)
        u_los = diffs / dists[:, None]
        tdoa = dists[1:] - dists[0]
        rr = np.sum(u_los * vel[None, :], axis=1)
        fdoa = rr[1:] - rr[0]
        return np.concatenate([tdoa, fdoa])

    y_meas = meas_model(x_true)
    w_vec = np.concatenate([np.ones(7), np.full(7, 40.0)])

    # Systeme KKT du premier ordre (sans elevation au carre du conditionnement J^T J)
    def F_geoloc_kkt(z):
        state = z[:6]
        lam = z[6:]
        r = meas_model(state) - y_meas
        eps = 1e-4
        J = np.zeros((14, 6))
        for j in range(6):
            sp = state.copy()
            sp[j] += eps
            J[:, j] = (meas_model(sp) - y_meas - r) / eps
        return np.concatenate([J.T @ lam, w_vec * r - lam])

    x0_guess = x_true.copy()
    x0_guess[:3] *= 0.45
    x0_guess[3:] = 0.0
    z0 = np.concatenate([x0_guess, np.zeros(14)])
    return F_geoloc_kkt, z0, x_true

if __name__ == "__main__":
    print("=" * 94)
    print("NZF PRO v28.0 — DEFENSE & SURVEILLANCE : GEOLOCALISATION PASSIVE 3D TDOA / FDOA")
    print("=" * 94)
    F_geo, z0, x_true = build_tdoa_fdoa_kkt_case(seed=2026)

    res_nzf = nzf.solve(F_geo, z0, tol=1e-9)
    assert 'scipy' not in sys.modules

    pos_err_nzf = float(np.linalg.norm(res_nzf.x[:3] - x_true[:3]))
    vel_err_nzf = float(np.linalg.norm(res_nzf.x[3:6] - x_true[3:]))

    import scipy.optimize
    t0 = time.perf_counter()
    best_sp_err = float("inf")
    ok_sp = False
    for m_sp in ("hybr", "lm", "trf"):
        try:
            sp = scipy.optimize.root(F_geo, z0, method=m_sp, tol=1e-9)
            if np.all(np.isfinite(sp.x)):
                pe = float(np.linalg.norm(sp.x[:3] - x_true[:3]))
                best_sp_err = min(best_sp_err, pe)
                if pe < 1.0:
                    ok_sp = True
                    break
        except Exception:
            pass
    ms_sp = (time.perf_counter() - t0) * 1000.0

    print(f"Cible Longue Portee ({np.linalg.norm(x_true[:3])/1000.0:.1f} km, GDOP rasant 8 capteurs passifs) :")
    print(f"  -> SciPy (hybr + lm + trf)      : {'OK' if ok_sp else 'ECHEC TOTAL':11s} | err_pos = {best_sp_err:9.2f} m | {ms_sp:6.1f} ms")
    print(f"  -> NZF PRO v28.0 (0 % SciPy)    : {'CONVERGE' if res_nzf.success else 'ECHEC':11s} | err_pos = {pos_err_nzf:9.2e} m | {res_nzf.time_ms:6.1f} ms")
    print(f"  -> Precision vecteur vitesse    : err_vel = {vel_err_nzf:.2e} m/s (residu={res_nzf.norm:.2e})")
    print("=" * 94)
