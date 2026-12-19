#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v28.0 — BANC D'EPREUVE : 500 ULTRA-MEURTRIERS AVEC REFERENCES EXACTES (NZF vs SCIPY)
5 Familles x 100 Cas = 500 Systemes Extremes (F(x_ref) = 0 garanti).
Protocole 100 % Anti-Biais : Meme F(x)=0, meme depart a froid x0, 0 % SciPy dans la phase NZF.
"""

import os
import csv
import sys
import time
import hashlib
import warnings
import multiprocessing as mp
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

def build_deadly_case(idx, base_seed=20261229):
    rng = np.random.default_rng(base_seed + idx * 15485863)
    fam = idx // 100

    if fam == 0:
        fam_label = "01. Double-Exp Ultra-Raide (35v)"
        n = 35
        x_ref = rng.uniform(-0.7, 0.7, size=n)
        alpha = float(rng.uniform(26.0, 34.0))
        d_main = rng.uniform(2.5, 4.5, size=n)
        d_off = rng.uniform(-0.7, -0.3, size=n - 1)

        def F(x):
            u = x - x_ref
            res = d_main * u + 0.08 * (np.exp(np.clip(alpha * u, -26.0, 26.0)) - np.exp(np.clip(-alpha * u, -26.0, 26.0)))
            res[:-1] += d_off * u[1:]
            res[1:] += d_off * u[:-1]
            return res

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.8, 1.3, size=n)
        return f"D{idx:03d}_DoubleExp", fam_label, F, x0, x_ref, np.ones(n)

    elif fam == 1:
        fam_label = "02. Choc 10^16 + Piege Oscillatoire"
        n = 12
        scales = 10.0 ** rng.uniform(-8.0, 8.0, size=n)
        row_scales = 10.0 ** rng.uniform(-6.0, 7.0, size=n)
        x_ref = rng.uniform(0.3, 1.4, size=n) * scales
        M = rng.standard_normal((n, n)) * 0.22 + np.eye(n) * 2.8

        def F(x):
            u = (x - x_ref) / scales
            osc = 0.22 * np.sin(28.0 * u) + 0.28 * (np.exp(np.clip(26.0 * u, -27.0, 27.0)) - 1.0)
            return row_scales * (M @ u + osc)

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.65, 1.25, size=n) * scales
        return f"D{idx:03d}_Scale16Osc", fam_label, F, x0, x_ref, scales

    elif fam == 2:
        fam_label = "03. Hydrogene PEM Arrhenius Diphasique"
        n = 30
        x_ref = rng.uniform(-0.5, 0.5, size=n)
        ea_rt = float(rng.uniform(26.0, 34.0))

        def F(x):
            u = x - x_ref
            arrh = np.exp(np.clip(ea_rt * u, -27.0, 27.0)) - 1.0
            two_phase = np.tanh(22.0 * u)
            res = 1.9 * u + 0.25 * arrh + 0.4 * two_phase
            res[:-1] -= 0.4 * u[1:]
            res[1:] -= 0.4 * u[:-1]
            return res

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.25, size=n)
        return f"D{idx:03d}_PEM_Arrh", fam_label, F, x0, x_ref, np.ones(n)

    elif fam == 3:
        fam_label = "04. Finance Leland Krach Non Lisse"
        n = 35
        x_ref = rng.uniform(-0.5, 0.5, size=n)
        leland_k = float(rng.uniform(26.0, 34.0))

        def F(x):
            u = x - x_ref
            gamma_jump = np.where(u >= 0.0, 1.8, 0.3) * u
            tail_risk = 0.08 * (np.exp(np.clip(leland_k * np.abs(u), 0.0, 26.0)) - 1.0) * np.sign(u)
            res = gamma_jump + tail_risk
            res[:-1] -= 0.35 * u[1:]
            res[1:] -= 0.35 * u[:-1]
            return res

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.2, size=n)
        return f"D{idx:03d}_LelandCrash", fam_label, F, x0, x_ref, np.ones(n)

    else:
        fam_label = "05. Nash Multi-Agents KKT (24v)"
        m = 6
        q_ref = rng.uniform(0.4, 0.95, size=m)
        mu_ref = np.zeros(m)
        act = np.arange(m) < 2
        q_ref[act] = 1.0
        mu_ref[act] = rng.uniform(0.5, 2.5, size=2)
        c_quad = rng.uniform(2.0, 4.5, size=m)
        Q_tot_ref = float(np.sum(q_ref))
        c_lin = (50.0 - 1.5 * Q_tot_ref - 1.5 * q_ref) - c_quad * q_ref - 0.3 * np.exp(q_ref) - mu_ref

        def F(z):
            q = z[:m]
            mu = z[m:]
            Qt = float(np.sum(q))
            mr = (50.0 - 1.5 * Qt) - 1.5 * q
            mc = c_lin + c_quad * q + 0.3 * np.exp(np.clip(q, -20.0, 20.0))
            stat = (mc - mr) + mu
            slack = 1.0 - q
            comp = np.sqrt(mu * mu + slack * slack + 1e-24) - mu - slack
            return np.concatenate([stat, comp])

        z_ref = np.concatenate([q_ref, mu_ref])
        z0 = np.concatenate([np.full(m, 0.5), np.full(m, 0.5)])
        return f"D{idx:03d}_NashKKT", fam_label, F, z0, z_ref, np.ones(2 * m)

def _worker_nzf(idx):
    import sys
    assert 'scipy' not in sys.modules
    import nzf
    cid, fam_label, F, x0, x_ref, scales = build_deadly_case(idx)
    r = nzf.solve(F, x0, tol=1e-8, max_iter=120)
    rel_err = float(np.max(np.abs(r.x - x_ref) / np.maximum(1e-12, scales))) if np.all(np.isfinite(r.x)) else float("inf")
    ok = bool(np.isfinite(rel_err) and rel_err < 1e-5)
    return idx, cid, fam_label, len(x0), ok, rel_err, r.time_ms, float(np.sum(x_ref))

def _worker_scipy(idx):
    import warnings
    warnings.filterwarnings("ignore")
    import scipy.optimize
    _, _, F, x0, x_ref, scales = build_deadly_case(idx)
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
    print("NZF PRO v28.0 — BANC D'EPREUVE : 500 ULTRA-MEURTRIERS + X_REF EXACT (NZF vs SCIPY)")
    print("=" * 102)

    n_workers = min(16, os.cpu_count() or 4)
    t_start = time.perf_counter()
    ctx = mp.get_context("fork")

    with ctx.Pool(n_workers) as pool:
        nzf_out = pool.map(_worker_nzf, range(500), chunksize=10)

    assert 'scipy' not in sys.modules, "Violation de souverainete apres phase NZF !"
    sha_500 = hashlib.sha256(str([round(x[7], 6) for x in nzf_out]).encode()).hexdigest()[:16]

    with ctx.Pool(n_workers) as pool:
        sp_out = pool.map(_worker_scipy, range(500), chunksize=10)

    dt_tot = time.perf_counter() - t_start
    print(f"Empreinte SHA-256 (500 refs exactes) : {sha_500} | Temps audit ({n_workers} workers) : {dt_tot:.2f} s")
    print("-" * 102)
    print(f"  {'Famille Ultra-Meurtriere (100 cas / fam)':40s} | {'SciPy (3 solveurs)':18s} | {'NZF PRO v28.0':17s} | {'Mediane NZF':11s}")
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
    print(f"  {'SCORE TOTAL (500 ULTRA-MEURTRIERS)':40s} | {tot_s:4d} / 500 ({tot_s/5.0:5.1f}%) | {tot_n:4d} / 500 ({tot_n/5.0:5.1f}%) | Gain: +{tot_n - tot_s} cas")
    print("=" * 102)

    with open("resultats_500_ultra_meurtriers_v28.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "n_vars", "scipy_ok", "scipy_rel_err", "scipy_ms", "nzf_ok", "nzf_rel_err", "nzf_ms"])
        w.writerows(csv_rows)
    print("Rapport CSV detaille exporte : resultats_500_ultra_meurtriers_v28.csv")
