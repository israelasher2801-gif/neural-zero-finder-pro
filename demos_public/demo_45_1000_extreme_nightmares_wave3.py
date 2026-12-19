#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.3.0 — VAGUE III : 1 000 NOUVEAUX CAUCHEMARS PHYSIQUES & FINANCIERS + X_REF
5 Familles x 200 Cas = 1 000 Systemes Extremes (F(x_ref) = 0 garanti).
Protocole 100 % Anti-Biais : Meme F(x)=0, meme depart a froid x0, 0 % SciPy dans la phase NZF.
"""

import os
import csv
import sys
import time
import hashlib
import warnings
import numpy as np
from concurrent.futures import ProcessPoolExecutor

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

def build_wave3_nightmare(idx, base_seed=20261222):
    rng = np.random.default_rng(base_seed + idx * 1299709)
    fam = idx // 200

    if fam == 0:
        # Famille 1 (200 cas) : AC Power Flow proche blackout + echelle 10^10 (40 vars)
        fam_label = "01. Smart Grid AC Blackout + Echelle"
        n = 40
        x_ref = rng.uniform(-0.7, 0.7, size=n)
        scales = 10.0 ** rng.uniform(-4.0, 4.0, size=n)
        gain_sin = float(rng.uniform(1.1, 1.35))

        def F(x):
            u = (x - x_ref) / scales
            diffs = np.diff(np.concatenate([[0.0], u]))
            flows = np.sin(gain_sin * diffs) + 0.12 * np.sinh(np.clip(16.0 * diffs, -24.0, 24.0))
            res = np.zeros(n)
            res[:-1] = flows[:-1] - flows[1:] + 0.35 * u[:-1]
            res[-1] = flows[-1] + 0.35 * u[-1]
            return res / scales

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.45, 0.85, size=n) * scales
        return f"W3_{idx:04d}_GridBlackout", fam_label, F, x0, x_ref, scales

    elif fam == 1:
        # Famille 2 (200 cas) : Hydrogene PEM Arrhenius + Courbe en S diphasique (35 vars)
        fam_label = "02. Hydrogene PEM Arrhenius Diphasique"
        n = 35
        x_ref = rng.uniform(-0.5, 0.5, size=n)
        ea_rt = float(rng.uniform(24.0, 34.0))

        def F(x):
            u = x - x_ref
            arrh = np.exp(np.clip(ea_rt * u, -28.0, 28.0)) - 1.0
            two_phase = np.tanh(20.0 * u)
            res = 1.8 * u + 0.25 * arrh + 0.4 * two_phase
            res[:-1] -= 0.4 * u[1:]
            res[1:] -= 0.4 * u[:-1]
            return res

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.3, size=n)
        return f"W3_{idx:04d}_PEM_Arrh", fam_label, F, x0, x_ref, np.ones(n)

    elif fam == 2:
        # Famille 3 (200 cas) : Flambement Non Lineaire Euler-Bernoulli Raide (40 vars)
        fam_label = "03. Flambement Euler-Bernoulli Raide"
        n = 40
        x_ref = rng.uniform(-0.6, 0.6, size=n)
        k_buck = float(rng.uniform(22.0, 32.0))
        h2 = 1.0 / ((n + 1) ** 2)

        def F(x):
            u = x - x_ref
            lap = np.zeros(n)
            lap[0] = 2.0 * u[0] - u[1]
            lap[1:-1] = 2.0 * u[1:-1] - u[:-2] - u[2:]
            lap[-1] = 2.0 * u[-1] - u[-2]
            return lap / h2 + 0.12 * (np.exp(np.clip(k_buck * u, -26.0, 26.0)) - np.exp(np.clip(-k_buck * u, -26.0, 26.0)))

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.2, size=n)
        return f"W3_{idx:04d}_Buckling", fam_label, F, x0, x_ref, np.ones(n)

    elif fam == 3:
        # Famille 4 (200 cas) : Ecoulement Turbulent Forchheimer + Barriere Exp (45 vars)
        fam_label = "04. Forchheimer Turbulent + Exp(26u)"
        n = 45
        x_ref = rng.uniform(-0.7, 0.7, size=n)
        beta_f = float(rng.uniform(22.0, 30.0))

        def F(x):
            u = x - x_ref
            forch = np.abs(u) * u + 0.1 * (np.exp(np.clip(beta_f * u, -26.0, 26.0)) - 1.0)
            res = 2.2 * u + forch
            res[:-1] -= 0.5 * u[1:]
            res[1:] -= 0.5 * u[:-1]
            return res

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.8, 1.3, size=n)
        return f"W3_{idx:04d}_Forchheimer", fam_label, F, x0, x_ref, np.ones(n)

    else:
        # Famille 5 (200 cas) : Finance Quantitative EDP Leland Krach Non Lisse (40 vars)
        fam_label = "05. Finance Leland Krach Non Lisse"
        n = 40
        x_ref = rng.uniform(-0.5, 0.5, size=n)
        leland_k = float(rng.uniform(24.0, 34.0))

        def F(x):
            u = x - x_ref
            gamma_jump = np.where(u >= 0.0, 1.8, 0.3) * u
            tail_risk = 0.08 * (np.exp(np.clip(leland_k * np.abs(u), 0.0, 26.0)) - 1.0) * np.sign(u)
            res = gamma_jump + tail_risk
            res[:-1] -= 0.35 * u[1:]
            res[1:] -= 0.35 * u[:-1]
            return res

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.2, size=n)
        return f"W3_{idx:04d}_LelandCrash", fam_label, F, x0, x_ref, np.ones(n)

def run_nzf_w3(idx):
    import sys
    assert 'scipy' not in sys.modules
    import nzf
    cid, fam_label, F, x0, x_ref, scales = build_wave3_nightmare(idx)
    r = nzf.solve(F, x0, tol=1e-8, max_iter=150)
    rel_err = float(np.max(np.abs(r.x - x_ref) / np.maximum(1e-12, scales))) if np.all(np.isfinite(r.x)) else float("inf")
    ok = bool(np.isfinite(rel_err) and rel_err < 1e-5)
    return idx, cid, fam_label, len(x0), ok, rel_err, r.time_ms, float(np.sum(x_ref))

def run_scipy_w3(idx):
    import warnings
    warnings.filterwarnings("ignore")
    import scipy.optimize
    _, _, F, x0, x_ref, scales = build_wave3_nightmare(idx)
    t0 = time.perf_counter()
    best_err = float("inf")
    for m_sp in ("hybr", "lm", "trf"):
        try:
            opts = {"max_nfev": 800} if m_sp == "trf" else {"maxfev": 800}
            sp = scipy.optimize.root(F, x0, method=m_sp, tol=1e-8, options=opts)
            if np.all(np.isfinite(sp.x)):
                e = float(np.max(np.abs(sp.x - x_ref) / np.maximum(1e-12, scales)))
                if e < best_err:
                    best_err = e
            if best_err < 1e-5:
                break
        except Exception:
            pass
    ms = (time.perf_counter() - t0) * 1000.0
    ok = bool(np.isfinite(best_err) and best_err < 1e-5)
    return idx, ok, best_err, ms

if __name__ == "__main__":
    print("=" * 102)
    print("NZF PRO v25.3.0 — VAGUE III : 1 000 NOUVEAUX CAUCHEMARS PHYSIQUES & FINANCIERS (NZF vs SCIPY)")
    print("=" * 102)

    n_workers = min(16, os.cpu_count() or 4)
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        nzf_out = list(ex.map(run_nzf_w3, range(1000), chunksize=10))

    assert 'scipy' not in sys.modules, "Violation de souverainete apres phase NZF !"
    sha_w3 = hashlib.sha256(str([round(x[7], 6) for x in nzf_out]).encode()).hexdigest()[:16]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        sp_out = list(ex.map(run_scipy_w3, range(1000), chunksize=10))

    dt_tot = time.perf_counter() - t_start
    print(f"Empreinte SHA-256 Vague III (1 000 refs exactes) : {sha_w3} | Temps audit ({n_workers} workers) : {dt_tot:.2f} s")
    print("-" * 102)
    print(f"  {'Famille Physique/Finance (200 cas / fam)':40s} | {'SciPy (3 solveurs)':18s} | {'NZF PRO v25.3':17s} | {'Mediane NZF':11s}")
    print("-" * 102)

    stats = {}
    csv_rows = []
    for (idx, cid, fam_label, nv, ok_n, err_n, ms_n, _), (_, ok_s, err_s, ms_s) in zip(nzf_out, sp_out):
        st = stats.setdefault(fam_label, {"tot": 0, "nzf": 0, "sp": 0, "ms_n": []})
        st["tot"] += 1
        if ok_n: st["nzf"] += 1
        if ok_s: st["sp"] += 1
        st["ms_n"].append(ms_n)
        csv_rows.append([cid, fam_label, nv, ok_s, f"{err_s:.2e}", f"{ms_s:.2f}", ok_n, f"{err_n:.2e}", f"{ms_n:.2f}"])

    tot_n, tot_s = 0, 0
    for fam_label in sorted(stats.keys()):
        st = stats[fam_label]
        tot_n += st["nzf"]
        tot_s += st["sp"]
        med_ms = float(np.median(st["ms_n"]))
        print(f"  {fam_label:40s} | {st['sp']:3d} / {st['tot']:3d} ({100.0*st['sp']/st['tot']:5.1f}%) | {st['nzf']:3d} / {st['tot']:3d} ({100.0*st['nzf']/st['tot']:5.1f}%) | {med_ms:7.2f} ms")

    print("-" * 102)
    print(f"  {'SCORE TOTAL VAGUE III (1 000 + X_REF)':40s} | {tot_s:4d} / 1000 ({tot_s/10.0:5.1f}%)| {tot_n:4d} / 1000 ({tot_n/10.0:5.1f}%)| Gain: +{tot_n - tot_s} cas")
    print("=" * 102)

    with open("resultats_1000_cauchemars_wave3_v253.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "n_vars", "scipy_ok", "scipy_rel_err", "scipy_ms", "nzf_ok", "nzf_rel_err", "nzf_ms"])
        w.writerows(csv_rows)
    print("Rapport CSV detaille exporte : resultats_1000_cauchemars_wave3_v253.csv")
