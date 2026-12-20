#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v30.1 — BATTERIE DE SOUVERAINETE : 1 000 ULTRA-MEURTRIERS + X_REF EXACT (NZF vs SCIPY)
10 Familles Critiques x 100 Cas = 1 000 Systemes (F(x_ref) = 0 garanti).
Protocole 100 % Anti-Biais & Souverain :
  - Verification stricte : assert 'scipy' not in sys.modules avant et apres toute la phase NZF PRO.
  - Meme residu F(x) = 0 et meme depart a froid x0 (0 continuation).
  - Duel symetrique contre 3 solveurs SciPy combines (hybr + lm + trf).
  - Export CSV auditable (resultats_1000_souverain_ultra_meurtriers_v30.csv) + Empreinte SHA-256.
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

import nzf

def build_sovereign_deadly_case(idx, base_seed=2026122099):
    rng = np.random.default_rng(base_seed + idx * 1000003)
    fam = idx // 100

    if fam == 0:
        label = "01. TCAD Double-Exp Ultra-Raide (30v)"
        n = 30
        x_ref = rng.uniform(-0.7, 0.7, size=n)
        alpha = float(rng.uniform(28.0, 34.0))
        d_main = rng.uniform(2.5, 4.5, size=n)
        def F(x):
            u = x - x_ref
            r = d_main * u + 0.08 * (np.exp(np.clip(alpha * u, -26.0, 26.0)) - np.exp(np.clip(-alpha * u, -26.0, 26.0)))
            r[:-1] -= 0.45 * u[1:]
            r[1:] -= 0.45 * u[:-1]
            return r
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.8, 1.25, size=n)
        return f"S{idx:04d}", label, F, x0, x_ref, np.ones(n)

    elif fam == 1:
        label = "02. Radar AESA I/Q Complexe C^16 (32v)"
        m = 16
        z_ref = rng.uniform(-1.3, 1.3, size=m) + 1j * rng.uniform(-1.3, 1.3, size=m)
        A = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
        H = 0.08 * (A + A.conj().T) + np.eye(m) * (2.4 + 0.5j)
        rhs = H @ z_ref + 0.75 * (np.abs(z_ref) ** 2) * z_ref
        def F(x):
            z = x[:m] + 1j * x[m:]
            fz = H @ z + 0.75 * (np.abs(z) ** 2) * z - rhs
            return np.concatenate([fz.real, fz.imag])
        x_ref = np.concatenate([z_ref.real, z_ref.imag])
        x0 = x_ref + rng.choice([-1.0, 1.0], size=2 * m) * rng.uniform(1.8, 3.2, size=2 * m)
        return f"S{idx:04d}", label, F, x0, x_ref, np.ones(2 * m)

    elif fam == 2:
        label = "03. Choc 10^16 + Piege Oscillatoire"
        n = 12
        scales = 10.0 ** rng.uniform(-8.0, 8.0, size=n)
        row_sc = 10.0 ** rng.uniform(-6.0, 7.0, size=n)
        x_ref = rng.uniform(0.3, 1.4, size=n) * scales
        M = rng.standard_normal((n, n)) * 0.2 + np.eye(n) * 2.8
        def F(x):
            u = (x - x_ref) / scales
            osc = 0.20 * np.sin(26.0 * u) + 0.25 * (np.exp(np.clip(25.0 * u, -26.0, 26.0)) - 1.0)
            return row_sc * (M @ u + osc)
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.65, 1.15, size=n) * scales
        return f"S{idx:04d}", label, F, x0, x_ref, scales

    elif fam == 3:
        label = "04. Defense Radar JPDA Clutter Dense"
        nt, nm = 9, 23
        ntot = nt + nm
        sharp = float(rng.uniform(23.0, 33.0))
        tp = rng.uniform(-9.0, 9.0, size=(nt, 2))
        mp_pos = np.vstack([tp + rng.normal(0.0, 0.12, size=(nt, 2)), rng.uniform(-9.0, 9.0, size=(nm - nt, 2))])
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
        z0 = z_ref + rng.choice([-1.0, 1.0], size=ntot) * rng.uniform(1.8, 3.1, size=ntot)
        return f"S{idx:04d}", label, F, z0, z_ref, np.ones(ntot)

    elif fam == 4:
        label = "05. Hydrogene PEM Arrhenius Diphasique"
        n = 30
        x_ref = rng.uniform(-0.5, 0.5, size=n)
        ea = float(rng.uniform(26.0, 33.0))
        def F(x):
            u = x - x_ref
            r = 1.9 * u + 0.24 * (np.exp(np.clip(ea * u, -26.0, 26.0)) - 1.0) + 0.38 * np.tanh(22.0 * u)
            r[:-1] -= 0.4 * u[1:]
            r[1:] -= 0.4 * u[:-1]
            return r
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.2, size=n)
        return f"S{idx:04d}", label, F, x0, x_ref, np.ones(n)

    elif fam == 5:
        label = "06. Finance Leland Krach Non Lisse"
        n = 30
        x_ref = rng.uniform(-0.5, 0.5, size=n)
        lk = float(rng.uniform(26.0, 33.0))
        def F(x):
            u = x - x_ref
            gamma_j = np.where(u >= 0.0, 1.8, 0.3) * u
            tail = 0.08 * (np.exp(np.clip(lk * np.abs(u), 0.0, 25.0)) - 1.0) * np.sign(u)
            r = gamma_j + tail
            r[:-1] -= 0.35 * u[1:]
            r[1:] -= 0.35 * u[:-1]
            return r
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.2, size=n)
        return f"S{idx:04d}", label, F, x0, x_ref, np.ones(n)

    elif fam == 6:
        label = "07. Plasma Troesch Hypersonique sinh(32u)"
        n = 30
        x_ref = rng.uniform(-0.4, 0.4, size=n)
        lam = float(rng.uniform(26.0, 32.0))
        def F(x):
            u = x - x_ref
            r = 2.6 * u + 0.06 * np.sinh(np.clip(lam * u, -24.0, 24.0))
            r[:-1] -= 0.5 * u[1:]
            r[1:] -= 0.5 * u[:-1]
            return r
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.15, size=n)
        return f"S{idx:04d}", label, F, x0, x_ref, np.ones(n)

    elif fam == 7:
        label = "08. Li-Ion Cryo -20C Butler-Volmer"
        n = 25
        x_ref = rng.uniform(-0.4, 0.4, size=n)
        bv = float(rng.uniform(26.0, 32.0))
        def F(x):
            u = x - x_ref
            r = 1.8 * u + 0.12 * (np.exp(np.clip(bv * u, -25.0, 25.0)) - np.exp(np.clip(-0.5 * bv * u, -25.0, 25.0)))
            r[:-1] -= 0.4 * u[1:]
            r[1:] -= 0.4 * u[:-1]
            return r
        x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.7, 1.2, size=n)
        return f"S{idx:04d}", label, F, x0, x_ref, np.ones(n)

    elif fam == 8:
        label = "09. Antenne AESA Beamforming Brouillage"
        n_ant = 16
        eigvals = 10.0 ** rng.uniform(-2.0, 4.0, size=n_ant)
        z_proj = rng.uniform(0.5, 3.0, size=n_ant)
        g_true = float(10.0 ** rng.uniform(-1.0, 2.5))
        d_target = float(np.sum((z_proj ** 2) / ((eigvals + g_true) ** 2)))
        u_ref = np.array([np.log(g_true)], dtype=np.float64)
        def F(u):
            g = float(np.exp(np.clip(u[0], -20.0, 20.0)))
            val = float(np.sum((z_proj ** 2) / ((eigvals + g) ** 2)))
            return np.array([(val - d_target) / max(d_target, 1e-12)], dtype=np.float64)
        u0 = np.array([u_ref[0] + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(4.0, 8.0))], dtype=np.float64)
        return f"S{idx:04d}", label, F, u0, u_ref, np.ones(1)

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
        return f"S{idx:04d}", label, F, z0, z_ref, np.ones(2 * m)

if __name__ == "__main__":
    print("=" * 104)
    print("NZF PRO v30.1 — BATTERIE DE SOUVERAINETE : 1 000 ULTRA-MEURTRIERS + X_REF (NZF vs SCIPY)")
    print("=" * 104)

    t0_all = time.perf_counter()
    assert 'scipy' not in sys.modules

    # Phase 1 : Execution 100 % Souveraine NZF PRO (0 % SciPy)
    nzf_res = []
    for fam_idx in range(10):
        t_fam = time.perf_counter()
        fam_ok = 0
        for k in range(100):
            idx = fam_idx * 100 + k
            cid, label, F, x0, xref, sc = build_sovereign_deadly_case(idx)
            r = nzf.solve(F, x0, tol=1e-8, max_iter=45)
            err = float(np.max(np.abs(r.x - xref) / np.maximum(1e-12, sc))) if np.all(np.isfinite(r.x)) else float("inf")
            ok = bool(np.isfinite(err) and err < 1e-5)
            if ok: fam_ok += 1
            nzf_res.append((idx, cid, label, len(x0), ok, err, r.time_ms, float(np.sum(xref))))
        print(f"  [NZF PRO 0% SciPy] {label:40s} -> {fam_ok:3d}/100 ({fam_ok:5.1f}%) en {time.perf_counter()-t_fam:5.1f}s")

    assert 'scipy' not in sys.modules, "Violation de souverainete apres phase NZF !"
    sha_1k = hashlib.sha256(str([round(x[7], 5) for x in nzf_res]).encode()).hexdigest()[:16]

    # Phase 2 : Duel symetrique contre 3 solveurs SciPy combines (hybr + lm + trf)
    import scipy.optimize
    sp_res = []
    for fam_idx in range(10):
        t_fam = time.perf_counter()
        fam_ok = 0
        for k in range(100):
            idx = fam_idx * 100 + k
            _, label, F, x0, xref, sc = build_sovereign_deadly_case(idx)
            t0 = time.perf_counter()
            best_e = float("inf")
            for m_sp in ("hybr", "lm", "trf"):
                try:
                    opts = {"max_nfev": 250} if m_sp == "trf" else {"maxfev": 250}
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
        print(f"  [SciPy 3 solveurs] {label:40s} -> {fam_ok:3d}/100 ({fam_ok:5.1f}%) en {time.perf_counter()-t_fam:5.1f}s")

    dt_all = time.perf_counter() - t0_all
    print("-" * 104)
    print(f"Souverainete certifiee : 0 % SciPy | Empreinte SHA-256 : {sha_1k} | Duree totale : {dt_all:.1f} s")
    print("-" * 104)
    print(f"  {'Famille Ultra-Meurtriere (100 cas / fam)':40s} | {'SciPy (3 solveurs)':18s} | {'NZF PRO v30.1':18s} | {'Mediane NZF':11s}")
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
        print(f"  {label:40s} | {st['sp']:3d} / 100 ({st['sp']:5.1f}%) | {st['nzf']:3d} / 100 ({st['nzf']:5.1f}%) | {np.median(st['ms']):7.2f} ms")

    print("-" * 104)
    print(f"  {'SCORE GLOBAL SOUVERAIN (1 000 CAS)':40s} | {tot_s:4d} / 1000 ({tot_s/10.0:5.1f}%)| {tot_n:4d} / 1000 ({tot_n/10.0:5.1f}%)| Gain: +{tot_n - tot_s} cas")
    print("=" * 104)

    with open("resultats_1000_souverain_ultra_meurtriers_v30.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "n_vars", "scipy_ok", "scipy_rel_err", "scipy_ms", "nzf_ok", "nzf_rel_err", "nzf_ms"])
        w.writerows(csv_rows)
    print("Rapport CSV auditable exporte : resultats_1000_souverain_ultra_meurtriers_v30.csv")
