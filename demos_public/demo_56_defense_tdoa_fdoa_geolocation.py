#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v28.0 — DEFENSE & VIGILANCE : GEOLOCALISATION PASSIVE 3D TDOA / FDOA (6 DDL)
Estimation simultanee de la position 3D (x, y, z) et du vecteur vitesse (vx, vy, vz) d'une cible
aerienne manœuvrante par differences de temps d'arrivee (TDOA) et decalages Doppler (FDOA)
sur un reseau de 8 capteurs passifs en geometrie rasante (GDOP extreme). Duel vs SciPy (0 % SciPy).
"""

import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_tdoa_fdoa_target_tracking():
    # 8 capteurs passifs au sol (geometrie rasante : capteurs dans un rayon de 4 km, cible a 42 km)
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

    # Etat reel de la cible furtive : position (m) et vitesse (m/s)
    x_true = np.array([38500.0, -24200.0, 4800.0, -210.0, 145.0, -18.0], dtype=np.float64)

    def meas_model(state):
        pos = state[:3]
        vel = state[3:]
        diffs = pos[None, :] - sensors
        dists = np.linalg.norm(diffs, axis=1)
        u_los = diffs / dists[:, None]
        # TDOA par rapport au capteur de reference 0 (en metres)
        tdoa = dists[1:] - dists[0]
        # FDOA (vitesse radiale differentielle en m/s)
        rr = np.sum(u_los * vel[None, :], axis=1)
        fdoa = rr[1:] - rr[0]
        return np.concatenate([tdoa, fdoa])

    y_meas = meas_model(x_true)

    # Equations normales non lineaires (Gauss-Newton / stationnarite moindres carres exacte)
    def F_geoloc(state):
        r = meas_model(state) - y_meas
        eps = 1e-5
        J = np.zeros((len(r), 6))
        for j in range(6):
            sp = state.copy()
            sp[j] += eps
            J[:, j] = (meas_model(sp) - y_meas - r) / eps
        # Ponderation multi-echelle TDOA (m) vs FDOA (m/s)
        W = np.diag(np.concatenate([np.ones(7), np.full(7, 50.0)]))
        return J.T @ W @ r

    # Depart a froid tres eloigne (estimation initiale grossiere a 15 km de la cible)
    x0 = np.array([15000.0, -8000.0, 1200.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return F_geoloc, x0, x_true

if __name__ == "__main__":
    print("=" * 94)
    print("NZF PRO v28.0 — DEFENSE & SURVEILLANCE : GEOLOCALISATION PASSIVE 3D TDOA / FDOA")
    print("=" * 94)
    F_geo, x0, x_true = build_tdoa_fdoa_target_tracking()

    res_nzf = nzf.solve(F_geo, x0, tol=1e-10)
    assert 'scipy' not in sys.modules

    pos_err_nzf = float(np.linalg.norm(res_nzf.x[:3] - x_true[:3]))
    vel_err_nzf = float(np.linalg.norm(res_nzf.x[3:] - x_true[3:]))

    import scipy.optimize
    t0 = time.perf_counter()
    best_sp_err = float("inf")
    ok_sp = False
    for m_sp in ("hybr", "lm", "trf"):
        try:
            sp = scipy.optimize.root(F_geo, x0, method=m_sp, tol=1e-10)
            if np.all(np.isfinite(sp.x)):
                pe = float(np.linalg.norm(sp.x[:3] - x_true[:3]))
                best_sp_err = min(best_sp_err, pe)
                if pe < 1.0:
                    ok_sp = True
                    break
        except Exception:
            pass
    ms_sp = (time.perf_counter() - t0) * 1000.0

    print(f"Cible Longue Portee (45,7 km, GDOP rasant 8 capteurs passifs, 6 DDL) :")
    print(f"  -> SciPy (hybr + lm + trf)      : {'OK' if ok_sp else 'ECHEC TOTAL':11s} | err_pos = {best_sp_err:9.2f} m | {ms_sp:6.1f} ms")
    print(f"  -> NZF PRO v28.0 (0 % SciPy)    : {'CONVERGE' if res_nzf.success else 'ECHEC':11s} | err_pos = {pos_err_nzf:9.2e} m | {res_nzf.time_ms:6.1f} ms")
    print(f"  -> Precision vecteur vitesse    : err_vel = {vel_err_nzf:.2e} m/s (residu={res_nzf.norm:.2e})")
    print("=" * 94)
