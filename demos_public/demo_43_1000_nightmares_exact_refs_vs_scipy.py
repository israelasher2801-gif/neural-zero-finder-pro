#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.3.0 — BATTERIE DE 1 000 CAUCHEMARS AVEC REFERENCES EXACTES (x_ref)
5 Familles x 200 Cas = 1 000 Systemes Pathologiques (F(x_ref) = 0 garanti).
Protocole 100 % Anti-Biais :
  - Meme F(x)=0, meme depart a froid x0 (0 continuation).
  - Phase 1 : 1 000 resolutions 100 % Souveraines NZF PRO (assert 'scipy' not in sys.modules).
  - Phase 2 : Duel symetrique contre 3 solveurs SciPy combines (hybr + lm + trf).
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

def build_nightmare_case(idx, base_seed=20261220):
    rng = np.random.default_rng(base_seed + idx * 7919)
    fam = idx // 200
    n = int(rng.integers(6, 14))

    if fam == 0:
        # Famille 1 (200 cas) : Choc d'echelle 10^14 + jonction exponentielle TCAD raide
        fam_label = "01. Choc Echelle 10^14 + Jonction Exp"
        exps = rng.uniform(-6.5, 6.5, size=n)
        scales = 10.0 ** exps
        row_scales = 10.0 ** rng.uniform(-5.5, 6.5, size=n)
        x_ref = rng.uniform(0.3, 1.5, size=n) * scales
        alpha = float(rng.uniform(26.0, 40.0))
        M = rng.standard_normal((n, n)) * 0.35 + np.eye(n) * 2.4

        def F(x):
            u = (x - x_ref) / scales
            return row_scales * (M @ u + 0.3 * (np.exp(np.clip(alpha * u, -32.0, 32.0)) - 1.0))

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.5, size=n) * scales
        return f"N{idx:04d}_TCAD_Scale", fam_label, F, x0, x_ref, scales

    elif fam == 1:
        # Famille 2 (200 cas) : Batteries Li-Ion -20C Butler-Volmer haute surtension sinh(30*du)
        fam_label = "02. Batterie -20C Butler-Volmer Sinh"
        x_ref = rng.uniform(-0.8, 0.8, size=n)
        bv_gain = float(rng.uniform(24.0, 36.0))
        A_bv = rng.standard_normal((n, n)) * 0.25 + np.eye(n) * 1.8

        def F(x):
            d = x - x_ref
            return A_bv @ d + 0.05 * np.sinh(np.clip(bv_gain * d, -28.0, 28.0))

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.9, 1.6, size=n)
        return f"N{idx:04d}_LiIon_BV", fam_label, F, x0, x_ref, np.ones(n)

    elif fam == 2:
        # Famille 3 (200 cas) : Jacobienne singuliere rang deficient au depart (x^5 + sin^5)
        fam_label = "03. Jacobienne Singuliere x^5+sin^5"
        x_ref = rng.uniform(0.45, 1.55, size=n)
        A_s = rng.standard_normal((n, n)) * 0.25 + np.eye(n) * 1.6

        def F(x):
            return (x ** 5 - x_ref ** 5) + 0.6 * (np.sin(x) ** 5 - np.sin(x_ref) ** 5) + 0.12 * (A_s @ (x - x_ref))

        x0 = np.zeros(n)
        return f"N{idx:04d}_Sing_X5", fam_label, F, x0, x_ref, np.ones(n)

    elif fam == 3:
        # Famille 4 (200 cas) : Vallee courbe Rosenbrock + saturation plateau tanh(25*d)
        fam_label = "04. Rosenbrock + Plateau Tanh(25d)"
        x_ref = rng.uniform(-1.3, 1.3, size=n)
        k_ros = float(rng.uniform(50.0, 150.0))

        def F(x):
            d = x - x_ref
            r = np.zeros(n)
            r[:-1] = k_ros * (d[1:] - d[:-1]**2) * (-2.0 * d[:-1]) + 0.3 * np.tanh(25.0 * d[:-1]) + 0.05 * d[:-1]
            r[1:] += k_ros * (d[1:] - d[:-1]**2)
            r[-1] += np.tanh(25.0 * d[-1]) + 0.05 * d[-1]
            return r

        x0 = x_ref + rng.uniform(-1.7, 1.7, size=n)
        return f"N{idx:04d}_Rosen_Tanh", fam_label, F, x0, x_ref, np.ones(n)

    else:
        # Famille 5 (200 cas) : Systemes KKT sous contraintes (Fischer-Burmeister exact)
        fam_label = "05. KKT Contraintes Fischer-Burmeister"
        m = max(4, n // 2)
        x_ref = np.zeros(m)
        mu_ref = np.zeros(m)
        act = np.arange(m) < (m // 2)
        x_ref[act] = 1.0
        x_ref[~act] = rng.uniform(0.1, 0.75, size=int(np.sum(~act)))
        mu_ref[act] = rng.uniform(0.8, 4.0, size=int(np.sum(act)))
        qd = rng.uniform(1.5, 4.0, size=m)
        c_lin = qd * x_ref + 0.25 * np.exp(x_ref) + mu_ref

        def F(z):
            x = z[:m]
            mu = z[m:]
            stat = qd * x + 0.25 * np.exp(np.clip(x, -20.0, 20.0)) - c_lin + mu
            g_sl = 1.0 - x
            comp = np.sqrt(mu * mu + g_sl * g_sl + 1e-24) - mu - g_sl
            return np.concatenate([stat, comp])

        z_ref = np.concatenate([x_ref, mu_ref])
        z0 = np.concatenate([np.full(m, 0.4), np.full(m, 0.4)])
        return f"N{idx:04d}_KKT_Exact", fam_label, F, z0, z_ref, np.ones(2 * m)

def eval_nzf_worker(idx):
    import sys
    assert 'scipy' not in sys.modules
    import nzf
    cid, fam_label, F, x0, x_ref, scales = build_nightmare_case(idx)
    r = nzf.solve(F, x0, tol=1e-8)
    rel_err = float(np.max(np.abs(r.x - x_ref) / np.maximum(1e-12, scales))) if np.all(np.isfinite(r.x)) else float("inf")
    ok = bool(np.isfinite(rel_err) and rel_err < 1e-5)
    return idx, cid, fam_label, len(x0), ok, rel_err, r.time_ms, float(np.sum(x_ref))

def eval_scipy_worker(idx):
    import warnings
    warnings.filterwarnings("ignore")
    import scipy.optimize
    _, _, F, x0, x_ref, scales = build_nightmare_case(idx)
    t0 = time.perf_counter()
    best_err = float("inf")
    for m_sp in ("hybr", "lm", "trf"):
        try:
            sp = scipy.optimize.root(F, x0, method=m_sp, tol=1e-8)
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
    print("NZF PRO v25.3.0 — BATTERIE DE 1 000 CAUCHEMARS AVEC REFERENCES EXACTES (NZF vs SCIPY)")
    print("=" * 102)

    n_workers = min(16, os.cpu_count() or 4)
    t_start = time.perf_counter()

    # Phase 1 : Execution parallele 100 % Souveraine NZF PRO (0 % SciPy dans chaque processus)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        nzf_out = list(ex.map(eval_nzf_worker, range(1000), chunksize=25))

    assert 'scipy' not in sys.modules, "Violation de souverainete apres phase NZF !"
    sha_master = hashlib.sha256(str([round(x[7], 6) for x in nzf_out]).encode()).hexdigest()[:16]

    # Phase 2 : Duel symetrique SciPy (3 solveurs combines : hybr + lm + trf)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        sp_out = list(ex.map(eval_scipy_worker, range(1000), chunksize=25))

    dt_total = time.perf_counter() - t_start
    print(f"Empreinte SHA-256 des 1 000 references exactes : {sha_master} | Temps total audit ({n_workers} workers) : {dt_total:.2f} s")
    print("-" * 102)
    print(f"  {'Famille Cauchemar (200 cas / famille)':40s} | {'SciPy (3 solveurs)':18s} | {'NZF PRO v25.3':17s} | {'Mediane NZF':11s}")
    print("-" * 102)

    stats = {}
    csv_rows = []
    for (idx, cid, fam_label, n_v, ok_n, err_n, ms_n, _), (_, ok_s, err_s, ms_s) in zip(nzf_out, sp_out):
        st = stats.setdefault(fam_label, {"tot": 0, "nzf": 0, "sp": 0, "ms_n": []})
        st["tot"] += 1
        if ok_n: st["nzf"] += 1
        if ok_s: st["sp"] += 1
        st["ms_n"].append(ms_n)
        csv_rows.append([cid, fam_label, n_v, ok_s, f"{err_s:.2e}", f"{ms_s:.2f}", ok_n, f"{err_n:.2e}", f"{ms_n:.2f}"])

    tot_n, tot_s = 0, 0
    for fam_label in sorted(stats.keys()):
        st = stats[fam_label]
        tot_n += st["nzf"]
        tot_s += st["sp"]
        med_ms = float(np.median(st["ms_n"]))
        print(f"  {fam_label:40s} | {st['sp']:3d} / {st['tot']:3d} ({100.0*st['sp']/st['tot']:5.1f}%) | {st['nzf']:3d} / {st['tot']:3d} ({100.0*st['nzf']/st['tot']:5.1f}%) | {med_ms:7.2f} ms")

    print("-" * 102)
    print(f"  {'SCORE TOTAL (1 000 CAUCHEMARS + X_REF)':40s} | {tot_s:4d} / 1000 ({tot_s/10.0:5.1f}%)| {tot_n:4d} / 1000 ({tot_n/10.0:5.1f}%)| Gain: +{tot_n - tot_s} cas")
    print("=" * 102)

    with open("resultats_1000_cauchemars_ref_v253.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "n_vars", "scipy_ok", "scipy_rel_err", "scipy_ms", "nzf_ok", "nzf_rel_err", "nzf_ms"])
        w.writerows(csv_rows)
    print("Rapport CSV detaille exporte : resultats_1000_cauchemars_ref_v253.csv")
