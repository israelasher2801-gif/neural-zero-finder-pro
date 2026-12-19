#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v28.0 — RADAR, CLUTTER NON-GAUSSIEN & GUERRE ELECTRONIQUE (200 CAS + X_REF EXACT)
100 cas Estimation Maximum de Vraisemblance Clutter Radar Weibull/Log-Normal + Seuil CFAR
+ 100 cas Formation de Voies Adaptative Robuste Antenne AESA (Equation Seculaire MVDR Diagonal Loading).
Duel symetrique direct contre 3 solveurs SciPy combines (hybr + lm + trf) — 0 % SciPy.
"""

import sys
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_radar_clutter_case(idx, base_seed=20261231):
    rng = np.random.default_rng(base_seed + idx * 104729)
    fam = idx // 100

    if fam == 0:
        fam_label = "01. Radar CFAR Clutter Weibull (3v)"
        c_true = float(rng.uniform(0.65, 2.8))
        b_true = float(rng.uniform(5.0, 80.0))
        p_fa = 1e-6
        t_true = b_true * ((-np.log(p_fa)) ** (1.0 / c_true))
        x_ref = np.array([c_true, b_true, t_true], dtype=np.float64)

        u_uni = rng.uniform(0.02, 0.98, size=64)
        samples = b_true * ((-np.log(u_uni)) ** (1.0 / c_true))
        mean_log_s = float(np.mean(np.log(samples)))

        def F(x):
            c = max(x[0], 0.05)
            b = max(x[1], 1e-3)
            T = x[2]
            sc = np.maximum(samples / b, 1e-12)
            sc_c = np.exp(np.clip(c * np.log(sc), -30.0, 30.0))
            eq1 = (1.0 / c) + mean_log_s - np.log(b) - float(np.mean(sc_c * np.log(sc)))
            eq2 = float(np.mean(sc_c)) - 1.0
            eq3 = (T / b) - ((-np.log(p_fa)) ** (1.0 / c))
            pen = 1e4 * max(0.0, 0.05 - x[0]) + 1e4 * max(0.0, 1e-3 - x[1])
            return np.array([eq1 + pen, eq2 + pen, eq3], dtype=np.float64)

        r_ref = nzf.solve(F, x_ref, tol=1e-13)
        x_ref_exact = r_ref.x

        x0 = np.array([
            float(rng.uniform(0.3, 4.5)),
            float(np.mean(samples) * rng.uniform(0.2, 3.0)),
            float(np.max(samples) * rng.uniform(0.3, 2.5)),
        ], dtype=np.float64)
        return fam_label, F, x0, x_ref_exact, np.maximum(np.abs(x_ref_exact), 1.0)

    else:
        fam_label = "02. Antenne AESA Beamforming Brouillage"
        n_ant = 16
        eigvals = 10.0 ** rng.uniform(-2.0, 4.0, size=n_ant)
        z_proj = rng.uniform(0.5, 3.0, size=n_ant)
        gamma_true = float(10.0 ** rng.uniform(-1.0, 2.5))
        delta_target = float(np.sum((z_proj ** 2) / ((eigvals + gamma_true) ** 2)))
        u_ref = np.array([np.log(gamma_true)], dtype=np.float64)

        def F(u):
            g = float(np.exp(np.clip(u[0], -20.0, 20.0)))
            val = float(np.sum((z_proj ** 2) / ((eigvals + g) ** 2)))
            return np.array([(val - delta_target) / max(delta_target, 1e-12)], dtype=np.float64)

        u0 = np.array([u_ref[0] + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(3.5, 7.5))], dtype=np.float64)
        return fam_label, F, u0, u_ref, np.ones(1)

if __name__ == "__main__":
    print("=" * 98)
    print("NZF PRO v28.0 — RADAR CFAR CLUTTER NON-GAUSSIEN & BEAMFORMING AESA (200 CAS + X_REF)")
    print("=" * 98)
    cases_cache = [build_radar_clutter_case(i) for i in range(200)]

    assert 'scipy' not in sys.modules
    stats = {}
    for fam, F, x0, xref, sc in cases_cache:
        r = nzf.solve(F, x0, tol=1e-9, max_iter=80)
        err = float(np.max(np.abs(r.x - xref) / sc)) if np.all(np.isfinite(r.x)) else float("inf")
        st = stats.setdefault(fam, {"tot": 0, "nzf": 0, "sp": 0, "ms": []})
        st["tot"] += 1
        if err < 1e-5: st["nzf"] += 1
        st["ms"].append(r.time_ms)

    assert 'scipy' not in sys.modules
    import scipy.optimize
    for fam, F, x0, xref, sc in cases_cache:
        best_e = float("inf")
        for m_sp in ("hybr", "lm", "trf"):
            try:
                sp = scipy.optimize.root(F, x0, method=m_sp, tol=1e-9)
                if np.all(np.isfinite(sp.x)):
                    best_e = min(best_e, float(np.max(np.abs(sp.x - xref) / sc)))
                if best_e < 1e-5:
                    break
            except Exception:
                pass
        if best_e < 1e-5:
            stats[fam]["sp"] += 1

    tot_n, tot_s = 0, 0
    for fam in sorted(stats.keys()):
        st = stats[fam]
        tot_n += st["nzf"]
        tot_s += st["sp"]
        print(f"  {fam:42s} | SciPy: {st['sp']:3d}/100 ({st['sp']:5.1f}%) | NZF PRO: {st['nzf']:3d}/100 ({st['nzf']:5.1f}%) | med={np.median(st['ms']):5.2f} ms")
    print("-" * 98)
    print(f"  {'SCORE TOTAL RADAR & CLUTTER (200)':42s} | SciPy: {tot_s:3d}/200 ({tot_s/2.0:5.1f}%) | NZF PRO: {tot_n:3d}/200 ({tot_n/2.0:5.1f}%) | Gain: +{tot_n - tot_s} cas")
    print("=" * 98)
