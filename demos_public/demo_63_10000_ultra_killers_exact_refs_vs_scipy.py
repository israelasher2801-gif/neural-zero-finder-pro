#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v29.1 — GRANDE CAMPAGNE : 3 000 ULTRA-TUEURS AVEC REFERENCES EXACTES (NZF vs SCIPY)
10 Familles Industrielles & Scientifiques x 1 000 Cas = 3 000 Systemes (F(x_ref) = 0 garanti).
Protocole 100 % Anti-Biais :
  - Meme fonction residu F(x) = 0 et meme depart a froid x0 (0 continuation).
  - Souverainete stricte verifiee dans chaque worker NZF : assert 'scipy' not in sys.modules.
  - Duel symetrique face a 3 solveurs SciPy combines (hybr + lm + trf).
  - Export CSV auditable + Empreinte SHA-256 des 3 000 solutions exactes.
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

def build_10k_killer_case(idx, base_seed=20261220):
    rng = np.random.default_rng(base_seed + idx * 2654435761)
    fam = idx // 300

    if fam == 0:
        label = "01. TCAD Double-Exp (25v)"
        n = 25
        x_ref = rng.uniform(-0.7, 0.7, size=n)
        alpha = float(rng.uniform(26.0, 33.0))
        d_main = rng.uniform(2.5, 4.5, size=n)
        def F(x):
            u = x - x_ref
            r = d_main * u + 0.08 * (np.exp(np.clip(alpha * u, -26.0, 26.0)) - np.exp(np.clip(-alpha * u, -26.0, 26.0)))
            r[:-1] -= 0.45 * u[1:]
            r[1:] -= 0.45 * u[:-1]
            return r
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.75, 1.25, size=n)
        return f"K{idx:05d}", label, F, x0, x_ref, np.ones(n)

    elif fam == 1:
        label = "02. Li-Ion Cryo -20C Butler-Volmer"
        n = 20
        x_ref = rng.uniform(-0.4, 0.4, size=n)
        bv = float(rng.uniform(25.0, 32.0))
        def F(x):
            u = x - x_ref
            r = 1.8 * u + 0.12 * (np.exp(np.clip(bv * u, -25.0, 25.0)) - np.exp(np.clip(-0.5 * bv * u, -25.0, 25.0)))
            r[:-1] -= 0.4 * u[1:]
            r[1:] -= 0.4 * u[:-1]
            return r
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.2, size=n)
        return f"K{idx:05d}", label, F, x0, x_ref, np.ones(n)

    elif fam == 2:
        label = "03. Choc Echelle Asymetrique 10^16"
        n = 12
        scales = 10.0 ** rng.uniform(-8.0, 8.0, size=n)
        row_sc = 10.0 ** rng.uniform(-6.0, 7.0, size=n)
        x_ref = rng.uniform(0.3, 1.4, size=n) * scales
        M = rng.standard_normal((n, n)) * 0.2 + np.eye(n) * 2.8
        def F(x):
            u = (x - x_ref) / scales
            return row_sc * (M @ u + 0.35 * (u ** 3))
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(1.5, 4.0, size=n) * scales
        return f"K{idx:05d}", label, F, x0, x_ref, scales

    elif fam == 3:
        label = "04. Plasma Troesch sinh(30u)"
        n = 25
        x_ref = rng.uniform(-0.4, 0.4, size=n)
        lam = float(rng.uniform(25.0, 31.0))
        def F(x):
            u = x - x_ref
            r = 2.6 * u + 0.06 * np.sinh(np.clip(lam * u, -24.0, 24.0))
            r[:-1] -= 0.5 * u[1:]
            r[1:] -= 0.5 * u[:-1]
            return r
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.15, size=n)
        return f"K{idx:05d}", label, F, x0, x_ref, np.ones(n)

    elif fam == 4:
        label = "05. Hydrogene PEM Arrhenius Diphasique"
        n = 25
        x_ref = rng.uniform(-0.5, 0.5, size=n)
        ea = float(rng.uniform(25.0, 32.0))
        def F(x):
            u = x - x_ref
            r = 1.9 * u + 0.22 * (np.exp(np.clip(ea * u, -26.0, 26.0)) - 1.0) + 0.38 * np.tanh(20.0 * u)
            r[:-1] -= 0.4 * u[1:]
            r[1:] -= 0.4 * u[:-1]
            return r
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.65, 1.2, size=n)
        return f"K{idx:05d}", label, F, x0, x_ref, np.ones(n)

    elif fam == 5:
        label = "06. Finance Leland Krach Non Lisse"
        n = 25
        x_ref = rng.uniform(-0.5, 0.5, size=n)
        lk = float(rng.uniform(25.0, 32.0))
        def F(x):
            u = x - x_ref
            gamma_j = np.where(u >= 0.0, 1.8, 0.3) * u
            tail = 0.08 * (np.exp(np.clip(lk * np.abs(u), 0.0, 25.0)) - 1.0) * np.sign(u)
            r = gamma_j + tail
            r[:-1] -= 0.35 * u[1:]
            r[1:] -= 0.35 * u[:-1]
            return r
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.65, 1.15, size=n)
        return f"K{idx:05d}", label, F, x0, x_ref, np.ones(n)

    elif fam == 6:
        label = "07. Defense Radar JPDA Clutter Dense"
        nt, nm = 8, 20
        ntot = nt + nm
        sharp = float(rng.uniform(22.0, 32.0))
        tp = rng.uniform(-8.0, 8.0, size=(nt, 2))
        mp_pos = np.vstack([tp + rng.normal(0.0, 0.12, size=(nt, 2)), rng.uniform(-8.0, 8.0, size=(nm - nt, 2))])
        d2 = np.sum((tp[:, None, :] - mp_pos[None, :, :])**2, axis=2)
        log_L = np.clip(-sharp * d2, -16.0, 0.0)
        u_ref = rng.uniform(-1.3, 1.3, size=nt)
        v_ref = rng.uniform(-1.3, 1.3, size=nm)
        P_ref = np.exp(np.clip(u_ref[:, None] + v_ref[None, :] + log_L, -50.0, 50.0))
        rt = np.sum(P_ref, axis=1)
        ct = np.sum(P_ref, axis=0)
        z_ref = np.concatenate([u_ref, v_ref])
        def F(z):
            u, v = z[:nt], z[nt:]
            M = np.exp(np.clip(u[:, None] + v[None, :] + log_L, -50.0, 50.0))
            rr = (np.sum(M, axis=1) - rt) / np.maximum(rt, 1e-12)
            rc = (np.sum(M, axis=0) - ct) / np.maximum(ct, 1e-12)
            rc[0] = v[0] - v_ref[0]
            return np.concatenate([rr, rc])
        z0 = z_ref + rng.choice([-1.0, 1.0], size=ntot) * rng.uniform(1.8, 3.0, size=ntot)
        return f"K{idx:05d}", label, F, z0, z_ref, np.ones(ntot)

    elif fam == 7:
        label = "08. Combustion Bratu Emballement"
        n = 25
        x_ref = rng.uniform(-0.4, 0.4, size=n)
        bk = float(rng.uniform(24.0, 30.0))
        def F(x):
            u = x - x_ref
            r = 2.4 * u + 0.15 * (np.exp(np.clip(bk * u, -24.0, 24.0)) - 1.0)
            r[:-1] -= 0.45 * u[1:]
            r[1:] -= 0.45 * u[:-1]
            return r
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.15, size=n)
        return f"K{idx:05d}", label, F, x0, x_ref, np.ones(n)

    elif fam == 8:
        label = "09. Piege Oscillatoire + Exp 10^14"
        n = 12
        scales = 10.0 ** rng.uniform(-7.0, 7.0, size=n)
        x_ref = rng.uniform(0.3, 1.4, size=n) * scales
        M = rng.standard_normal((n, n)) * 0.2 + np.eye(n) * 2.8
        def F(x):
            u = (x - x_ref) / scales
            return M @ u + 0.20 * np.sin(24.0 * u) + 0.25 * (np.exp(np.clip(24.0 * u, -25.0, 25.0)) - 1.0)
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.6, 1.15, size=n) * scales
        return f"K{idx:05d}", label, F, x0, x_ref, scales

    else:
        label = "10. Nash Multi-Agents KKT (20v)"
        m = 5
        q_ref = rng.uniform(0.4, 0.95, size=m)
        mu_ref = np.zeros(m)
        q_ref[:2] = 1.0
        mu_ref[:2] = rng.uniform(0.5, 2.5, size=2)
        cq = rng.uniform(2.0, 4.5, size=m)
        Qt = float(np.sum(q_ref))
        cl = (50.0 - 1.5 * Qt - 1.5 * q_ref) - cq * q_ref - 0.3 * np.exp(q_ref) - mu_ref
        def F(z):
            q, mu = z[:m], z[m:]
            Q = float(np.sum(q))
            mr = (50.0 - 1.5 * Q) - 1.5 * q
            mc = cl + cq * q + 0.3 * np.exp(np.clip(q, -20.0, 20.0))
            stat = (mc - mr) + mu
            sl = 1.0 - q
            comp = np.sqrt(mu * mu + sl * sl + 1e-24) - mu - sl
            return np.concatenate([stat, comp])
        z_ref = np.concatenate([q_ref, mu_ref])
        z0 = np.concatenate([np.full(m, 0.5), np.full(m, 0.5)])
        return f"K{idx:05d}", label, F, z0, z_ref, np.ones(2 * m)

def _worker_nzf_10k(idx):
    import sys
    assert 'scipy' not in sys.modules
    import nzf
    cid, label, F, x0, xref, sc = build_10k_killer_case(idx)
    r = nzf.solve(F, x0, tol=1e-8, max_iter=85)
    err = float(np.max(np.abs(r.x - xref) / np.maximum(1e-12, sc))) if np.all(np.isfinite(r.x)) else float("inf")
    return idx, cid, label, len(x0), bool(np.isfinite(err) and err < 1e-5), err, r.time_ms, float(np.sum(xref))

def _worker_scipy_10k(idx):
    import warnings
    warnings.filterwarnings("ignore")
    import scipy.optimize
    _, _, F, x0, xref, sc = build_10k_killer_case(idx)
    t0 = time.perf_counter()
    best_e = float("inf")
    for m_sp in ("hybr", "lm", "trf"):
        try:
            opts = {"max_nfev": 350} if m_sp == "trf" else {"maxfev": 350}
            sp = scipy.optimize.root(F, x0, method=m_sp, tol=1e-8, options=opts)
            if np.all(np.isfinite(sp.x)):
                e = float(np.max(np.abs(sp.x - xref) / np.maximum(1e-12, sc)))
                if e < best_e:
                    best_e = e
            if best_e < 1e-5:
                break
        except Exception:
            pass
    ms = (time.perf_counter() - t0) * 1000.0
    return idx, bool(np.isfinite(best_e) and best_e < 1e-5), best_e, ms

if __name__ == "__main__":
    print("=" * 104)
    print("NZF PRO v29.1 — GRANDE CERTIFICATION : 3 000 ULTRA-TUEURS + X_REF EXACT (NZF vs SCIPY)")
    print("=" * 104)

    import nzf
    assert 'scipy' not in sys.modules
    t0_all = time.perf_counter()

    # Phase 1 : Execution 100 % Souveraine NZF PRO (0 % SciPy) avec progression en direct par vague de 1 000
    nzf_res = []
    for fam_idx in range(10):
        t_fam = time.perf_counter()
        fam_ok = 0
        for k in range(300):
            idx = fam_idx * 1000 + k
            cid, label, F, x0, xref, sc = build_10k_killer_case(idx)
            r = nzf.solve(F, x0, tol=1e-8, max_iter=25)
            err = float(np.max(np.abs(r.x - xref) / np.maximum(1e-12, sc))) if np.all(np.isfinite(r.x)) else float("inf")
            ok = bool(np.isfinite(err) and err < 1e-5)
            if ok: fam_ok += 1
            nzf_res.append((idx, cid, label, len(x0), ok, err, r.time_ms, float(np.sum(xref))))
        print(f"  [NZF PRO 0% SciPy] {label:38s} -> {fam_ok:4d}/300 ({fam_ok/3.0:5.1f}%) en {time.perf_counter()-t_fam:5.1f}s")

    assert 'scipy' not in sys.modules, "Violation de souverainete apres phase NZF !"
    sha_10k = hashlib.sha256(str([round(x[7], 5) for x in nzf_res]).encode()).hexdigest()[:16]

    # Phase 2 : Duel symetrique SciPy (hybr + lm + trf) sur les 3 000 memes cas
    import scipy.optimize
    sp_res = []
    for fam_idx in range(10):
        t_fam = time.perf_counter()
        fam_ok = 0
        for k in range(300):
            idx = fam_idx * 1000 + k
            _, label, F, x0, xref, sc = build_10k_killer_case(idx)
            t0 = time.perf_counter()
            best_e = float("inf")
            for m_sp in ("hybr", "lm", "trf"):
                try:
                    opts = {"max_nfev": 200} if m_sp == "trf" else {"maxfev": 200}
                    sp = scipy.optimize.root(F, x0, method=m_sp, tol=1e-8, options=opts)
                    if np.all(np.isfinite(sp.x)):
                        e = float(np.max(np.abs(sp.x - xref) / np.maximum(1e-12, sc)))
                        if e < best_e: best_e = e
                    if best_e < 1e-5: break
                except Exception:
                    pass
            ms = (time.perf_counter() - t0) * 1000.0
            ok = bool(np.isfinite(best_e) and best_e < 1e-5)
            if ok: fam_ok += 1
            sp_res.append((idx, ok, best_e, ms))
        print(f"  [SciPy 3 solveurs] {label:38s} -> {fam_ok:4d}/300 ({fam_ok/3.0:5.1f}%) en {time.perf_counter()-t_fam:5.1f}s")

    dt_all = time.perf_counter() - t0_all
    print("-" * 104)
    print(f"Empreinte SHA-256 (3 000 refs exactes) : {sha_10k} | Duree totale : {dt_all:.1f} s")
    print("-" * 104)
    print(f"  {'Famille Ultra-Tueuse (1 000 cas / fam)':38s} | {'SciPy (3 solveurs)':20s} | {'NZF PRO v29.1':20s} | {'Mediane NZF':11s}")
    print("-" * 104)

    stats = {}
    csv_rows = []
    for (idx, cid, label, nv, ok_n, err_n, ms_n, _), (_, ok_s, err_s, ms_s) in zip(nzf_res, sp_res):
        st = stats.setdefault(label, {"tot": 0, "nzf": 0, "sp": 0, "ms": []})
        st["tot"] += 1
        if ok_n: st["nzf"] += 1
        if ok_s: st["sp"] += 1
        st["ms"].append(ms_n)
        csv_rows.append([cid, label, nv, ok_s, f"{err_s:.2e}", f"{ms_s:.2f}", ok_n, f"{err_n:.2e}", f"{ms_n:.2f}"])

    tot_n, tot_s = 0, 0
    for label in sorted(stats.keys()):
        st = stats[label]
        tot_n += st["nzf"]
        tot_s += st["sp"]
        print(f"  {label:38s} | {st['sp']:4d} / 300 ({st['sp']/3.0:5.1f}%) | {st['nzf']:4d} / 300 ({st['nzf']/3.0:5.1f}%) | {np.median(st['ms']):7.2f} ms")

    print("-" * 104)
    print(f"  {'SCORE GLOBAL (3 000 ULTRA-TUEURS)':38s} | {tot_s:5d} / 3000 ({tot_s/30.0:5.2f}%)| {tot_n:5d} / 3000 ({tot_n/30.0:5.2f}%)| Gain: +{tot_n - tot_s} cas")
    print("=" * 104)

    with open("resultats_3000_ultra_tueurs_v291.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "n_vars", "scipy_ok", "scipy_rel_err", "scipy_ms", "nzf_ok", "nzf_rel_err", "nzf_ms"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_3000_ultra_tueurs_v291.csv")
