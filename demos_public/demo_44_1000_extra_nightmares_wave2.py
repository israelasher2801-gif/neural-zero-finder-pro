#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.3.0 — VAGUE II : 1 000 EXTRA-CAUCHEMARS HAUTE DIMENSION AVEC REFERENCES EXACTES (x_ref)
5 Familles x 200 Cas = 1 000 Systemes Extremes (F(x_ref) = 0 garanti, jusqu'a 100 variables).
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

def build_extra_nightmare_case(idx, base_seed=20261221):
    rng = np.random.default_rng(base_seed + idx * 104729)
    fam = idx // 200

    if fam == 0:
        # Famille 1 (200 cas) : Haute dimension (40..70 vars) avec barriere double-face exp(25u)-exp(-25u)
        fam_label = "01. Haute Dim (50v) Double-Exp Raide"
        n = int(rng.integers(40, 71))
        x_ref = rng.uniform(-0.8, 0.8, size=n)
        alpha = float(rng.uniform(22.0, 32.0))
        d_main = rng.uniform(2.5, 4.5, size=n)
        d_off = rng.uniform(-0.8, -0.3, size=n - 1)

        def F(x):
            u = x - x_ref
            res = d_main * u + 0.08 * (np.exp(np.clip(alpha * u, -26.0, 26.0)) - np.exp(np.clip(-alpha * u, -26.0, 26.0)))
            res[:-1] += d_off * u[1:]
            res[1:] += d_off * u[:-1]
            return res

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.8, 1.4, size=n)
        return f"E{idx:04d}_HighDimExp_{n}v", fam_label, F, x0, x_ref, np.ones(n)

    elif fam == 1:
        # Famille 2 (200 cas) : Equation de Troesch Plasma Ultra-Raide (lambda in [20, 32], n=50)
        fam_label = "02. Troesch Plasma Sinh(30u) (50v)"
        n = 50
        lam_tr = float(rng.uniform(20.0, 32.0))
        x_ref = rng.uniform(0.05, 0.45, size=n) * np.sin(np.linspace(0.2, np.pi - 0.2, n))
        h2 = 1.0 / ((n + 1) ** 2)

        def F(x):
            u = x - x_ref
            lap = np.zeros(n)
            lap[0] = 2.0 * u[0] - u[1]
            lap[1:-1] = 2.0 * u[1:-1] - u[:-2] - u[2:]
            lap[-1] = 2.0 * u[-1] - u[-2]
            return lap / h2 + lam_tr * np.sinh(np.clip(lam_tr * u, -26.0, 26.0))

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.6, 1.1, size=n)
        return f"E{idx:04d}_Troesch_{n}v", fam_label, F, x0, x_ref, np.ones(n)

    elif fam == 2:
        # Famille 3 (200 cas) : Choc Echelle 10^16 + Piege Oscillatoire sin(30u) + exp(25u)
        fam_label = "03. Choc 10^16 + Piege Oscillatoire"
        n = int(rng.integers(8, 15))
        scales = 10.0 ** rng.uniform(-7.0, 7.0, size=n)
        row_scales = 10.0 ** rng.uniform(-6.0, 7.0, size=n)
        x_ref = rng.uniform(0.3, 1.4, size=n) * scales
        M = rng.standard_normal((n, n)) * 0.25 + np.eye(n) * 2.8

        def F(x):
            u = (x - x_ref) / scales
            osc = 0.25 * np.sin(30.0 * u) + 0.3 * (np.exp(np.clip(25.0 * u, -28.0, 28.0)) - 1.0)
            return row_scales * (M @ u + osc)

        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.3, size=n) * scales
        return f"E{idx:04d}_ScaleOsc_{n}v", fam_label, F, x0, x_ref, scales

    elif fam == 3:
        # Famille 4 (200 cas) : Contraste de Conductivite 10^12 sur Grille 100 Vars (x_ref exact)
        fam_label = "04. Contraste Conductivite 10^12 (100v)"
        n = 100
        sigma = np.where(np.arange(n) < n // 2, 1e-6, 1e6)
        x_ref = rng.uniform(-0.6, 0.6, size=n)

        def F(x):
            u = x - x_ref
            r = np.zeros(n)
            r[0] = 1e6 * u[0]
            r[-1] = 1e6 * u[-1]
            r[1:-1] = (
                0.5 * (sigma[1:-1] + sigma[2:]) * (u[1:-1] - u[2:])
                + 0.5 * (sigma[1:-1] + sigma[:-2]) * (u[1:-1] - u[:-2])
                + np.sinh(np.clip(14.0 * u[1:-1], -25.0, 25.0))
            )
            return r

        x0 = x_ref + rng.uniform(-1.2, 1.2, size=n)
        return f"E{idx:04d}_Contrast12_{n}v", fam_label, F, x0, x_ref, np.ones(n)

    else:
        # Famille 5 (200 cas) : Equilibre de Nash Multi-Agents Non Lineaire (6 agents, 24 eqs KKT)
        fam_label = "05. Nash Multi-Agents KKT (24v)"
        m = 6
        q_ref = rng.uniform(0.4, 0.95, size=m)
        mu_ref = np.zeros(m)
        act = np.arange(m) < 2
        q_ref[act] = 1.0
        mu_ref[act] = rng.uniform(0.5, 2.5, size=2)
        c_quad = rng.uniform(2.0, 4.5, size=m)
        Q_tot_ref = float(np.sum(q_ref))
        # Calibrage exact de c_lin pour que q_ref soit l'equilibre de Nash strict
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
        return f"E{idx:04d}_NashExact_{2*m}v", fam_label, F, z0, z_ref, np.ones(2 * m)

def run_nzf_w2(idx):
    import sys
    assert 'scipy' not in sys.modules
    import nzf
    cid, fam_label, F, x0, x_ref, scales = build_extra_nightmare_case(idx)
    r = nzf.solve(F, x0, tol=1e-8, max_iter=65)
    rel_err = float(np.max(np.abs(r.x - x_ref) / np.maximum(1e-12, scales))) if np.all(np.isfinite(r.x)) else float("inf")
    ok = bool(np.isfinite(rel_err) and rel_err < 1e-5)
    return idx, cid, fam_label, len(x0), ok, rel_err, r.time_ms, float(np.sum(x_ref))

def run_scipy_w2(idx):
    import warnings
    warnings.filterwarnings("ignore")
    import scipy.optimize
    _, _, F, x0, x_ref, scales = build_extra_nightmare_case(idx)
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
    print("NZF PRO v25.3.0 — VAGUE II : 1 000 EXTRA-CAUCHEMARS HAUTE DIMENSION + X_REF (NZF vs SCIPY)")
    print("=" * 102)

    n_workers = min(16, os.cpu_count() or 4)
    t_start = time.perf_counter()

    print("Phase 1/2 : Execution NZF PRO (1 000 cas)...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        nzf_out = list(ex.map(run_nzf_w2, range(1000), chunksize=10))
    print(f"Phase 1/2 terminee en {time.perf_counter()-t_start:.1f}s. Lancement Phase 2/2 SciPy...", flush=True)

    assert 'scipy' not in sys.modules, "Violation de souverainete apres phase NZF !"
    sha_w2 = hashlib.sha256(str([round(x[7], 6) for x in nzf_out]).encode()).hexdigest()[:16]

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        sp_out = list(ex.map(run_scipy_w2, range(1000), chunksize=10))

    dt_tot = time.perf_counter() - t_start
    print(f"Empreinte SHA-256 Vague II (1 000 refs exactes) : {sha_w2} | Temps audit ({n_workers} workers) : {dt_tot:.2f} s")
    print("-" * 102)
    print(f"  {'Famille Extra-Cauchemar (200 cas / fam)':40s} | {'SciPy (3 solveurs)':18s} | {'NZF PRO v25.3':17s} | {'Mediane NZF':11s}")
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
    print(f"  {'SCORE TOTAL VAGUE II (1 000 + X_REF)':40s} | {tot_s:4d} / 1000 ({tot_s/10.0:5.1f}%)| {tot_n:4d} / 1000 ({tot_n/10.0:5.1f}%)| Gain: +{tot_n - tot_s} cas")
    print("=" * 102)

    with open("resultats_1000_extra_cauchemars_v253.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "n_vars", "scipy_ok", "scipy_rel_err", "scipy_ms", "nzf_ok", "nzf_rel_err", "nzf_ms"])
        w.writerows(csv_rows)
    print("Rapport CSV detaille exporte : resultats_1000_extra_cauchemars_v253.csv")
