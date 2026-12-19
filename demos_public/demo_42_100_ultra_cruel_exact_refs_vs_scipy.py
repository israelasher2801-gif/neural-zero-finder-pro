#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v25.3.0 — CAMPAGNE DE 100 SYSTEMES ULTRA-CRUELS AVEC REFERENCES EXACTES (x_ref)
Protocole 100 % Anti-Biais :
  - 100 systemes non lineaires pathologiques avec solution analytique exacte x_ref garantie F(x_ref)=0.
  - Meme F(x)=0, meme depart a froid x0 (0 continuation).
  - Phase 1 : Execution 100 % Souveraine NZF PRO (assert 'scipy' not in sys.modules).
  - Phase 2 : Duel symetrique contre 3 solveurs SciPy combines (hybr + lm + trf).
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

def generate_100_ultra_cruel_with_exact_refs(seed=20261219):
    rng = np.random.default_rng(seed)
    cases = []

    for idx in range(100):
        fam = idx // 25
        n = int(rng.integers(6, 16))

        if fam == 0:
            # Famille A (25 cas) : Chocs d'echelle extreme 10^14 + barrieres exponentielles raides
            exps = rng.uniform(-6.0, 6.0, size=n)
            scales = 10.0 ** exps
            row_scales = 10.0 ** rng.uniform(-5.0, 6.0, size=n)
            x_ref = rng.uniform(0.3, 1.5, size=n) * scales
            alpha = float(rng.uniform(18.0, 32.0))
            M = rng.standard_normal((n, n)) * 0.4 + np.eye(n) * 2.5

            def make_F_A(x_ref=x_ref, scales=scales, row_scales=row_scales, alpha=alpha, M=M):
                def F(x):
                    u = (x - x_ref) / scales
                    lin_part = M @ u
                    exp_part = np.exp(np.clip(alpha * u, -30.0, 30.0)) - 1.0
                    return row_scales * (lin_part + 0.35 * exp_part)
                return F

            x0 = x_ref + rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.6, 1.4, size=n) * scales
            cases.append((f"A_{idx:03d}_ScaleExp_{n}v", "Choc Echelle & Barriere Exp", make_F_A(), x0, x_ref, scales))

        elif fam == 1:
            # Famille B (25 cas) : Vallees courbes de Rosenbrock generalisees + sinh raide
            x_ref = rng.uniform(-1.5, 1.5, size=n)
            stiff_k = float(rng.uniform(40.0, 140.0))
            sh_gain = float(rng.uniform(6.0, 11.0))

            def make_F_B(x_ref=x_ref, stiff_k=stiff_k, sh_gain=sh_gain, n=n):
                def F(x):
                    d = x - x_ref
                    r = np.zeros(n)
                    r[:-1] = stiff_k * (d[1:] - d[:-1]**2) * (-2.0 * d[:-1]) + d[:-1] + 0.2 * np.sinh(np.clip(sh_gain * d[:-1], -20.0, 20.0))
                    r[1:] += stiff_k * (d[1:] - d[:-1]**2)
                    r[-1] += np.sinh(np.clip(sh_gain * d[-1], -20.0, 20.0))
                    return r
                return F

            x0 = x_ref + rng.uniform(-1.6, 1.6, size=n)
            cases.append((f"B_{idx:03d}_RosenSinh_{n}v", "Vallee Courbe & Sinh Raide", make_F_B(), x0, x_ref, np.ones(n)))

        elif fam == 2:
            # Famille C (25 cas) : Jacobienne singuliere / rang deficient au depart (x^3, x^5, sin^3)
            x_ref = rng.uniform(0.4, 1.6, size=n)
            A_c = rng.standard_normal((n, n)) * 0.3 + np.eye(n) * 1.8

            def make_F_C(x_ref=x_ref, A_c=A_c):
                def F(x):
                    # Au depart x0 = 0, la derivee de x^5 et sin(x)^3 est STRICTEMENT NULLE !
                    term_sing = (x ** 5) - (x_ref ** 5) + 0.5 * (np.sin(x) ** 3 - np.sin(x_ref) ** 3)
                    term_coup = A_c @ (x - x_ref)
                    return term_sing + 0.15 * term_coup
                return F

            x0 = np.zeros(n)
            cases.append((f"C_{idx:03d}_SingRank_{n}v", "Singularite Rang Deficient", make_F_C(), x0, x_ref, np.ones(n)))

        else:
            # Famille D (25 cas) : Systemes KKT sous contraintes (Fischer-Burmeister avec solution exacte)
            m = max(4, n // 2)
            # Solution exacte construite par condition KKT : m/2 contraintes actives, m/2 inactives
            x_ref = np.zeros(m)
            mu_ref = np.zeros(m)
            active_mask = np.arange(m) < (m // 2)
            x_ref[active_mask] = 1.0
            x_ref[~active_mask] = rng.uniform(0.1, 0.7, size=int(np.sum(~active_mask)))
            mu_ref[active_mask] = rng.uniform(0.5, 3.5, size=int(np.sum(active_mask)))
            mu_ref[~active_mask] = 0.0

            q_diag = rng.uniform(1.5, 4.0, size=m)
            # Pour que grad_f(x_ref) + mu_ref = 0 avec f(x) = sum(0.5*q*x^2 - c*x + 0.2*exp(x)) :
            c_lin = q_diag * x_ref + 0.2 * np.exp(x_ref) + mu_ref

            def make_F_D(q_diag=q_diag, c_lin=c_lin, m=m):
                def F(z):
                    x = z[:m]
                    mu = z[m:]
                    stat = q_diag * x + 0.2 * np.exp(np.clip(x, -20.0, 20.0)) - c_lin + mu
                    g_slack = 1.0 - x  # contrainte x_i <= 1.0
                    comp = np.sqrt(mu * mu + g_slack * g_slack + 1e-24) - mu - g_slack
                    return np.concatenate([stat, comp])
                return F

            z_ref = np.concatenate([x_ref, mu_ref])
            z0 = np.concatenate([np.full(m, 0.5), np.full(m, 0.5)])
            cases.append((f"D_{idx:03d}_KKTExact_{2*m}v", "Optimisation KKT Exacte", make_F_D(), z0, z_ref, np.ones(2 * m)))

    return cases

if __name__ == "__main__":
    print("=" * 102)
    print("NZF PRO v25.3.0 — CAMPAGNE DE 100 SYSTEMES ULTRA-CRUELS AVEC REFERENCES EXACTES (x_ref)")
    print("=" * 102)

    cases = generate_100_ultra_cruel_with_exact_refs(seed=20261219)
    sig_sha = hashlib.sha256(str([(c[0], float(np.sum(c[4]))) for c in cases]).encode()).hexdigest()[:16]
    print(f"Empreinte SHA-256 des 100 references exactes : {sig_sha} | Souverainete pre-run : 0 % SciPy")

    # Phase 1 : Execution 100 % Souveraine NZF PRO (SciPy strictement absent)
    nzf_results = []
    for cid, fam_name, F, x0, x_ref, scales in cases:
        r = nzf.solve(F, x0, tol=1e-8)
        rel_err = float(np.max(np.abs(r.x - x_ref) / np.maximum(1e-12, scales))) if np.all(np.isfinite(r.x)) else float("inf")
        ok_nzf = bool(np.isfinite(rel_err) and rel_err < 1e-5)
        nzf_results.append((cid, fam_name, F, x0, x_ref, scales, ok_nzf, rel_err, r.norm, r.time_ms))

    assert 'scipy' not in sys.modules, "Violation de souverainete pendant la phase NZF !"

    # Phase 2 : Import SciPy uniquement pour le duel symetrique (hybr + lm + trf)
    import scipy.optimize

    rows_csv = []
    fam_stats = {}

    for cid, fam_name, F, x0, x_ref, scales, ok_nzf, err_nzf, norm_nzf, ms_nzf in nzf_results:
        t0 = time.perf_counter()
        best_err_sp = float("inf")
        for m_sp in ("hybr", "lm", "trf"):
            try:
                sp = scipy.optimize.root(F, x0, method=m_sp, tol=1e-8)
                if np.all(np.isfinite(sp.x)):
                    e_sp = float(np.max(np.abs(sp.x - x_ref) / np.maximum(1e-12, scales)))
                    if e_sp < best_err_sp:
                        best_err_sp = e_sp
                if best_err_sp < 1e-5:
                    break
            except Exception:
                pass
        ms_sp = (time.perf_counter() - t0) * 1000.0
        ok_sp = bool(np.isfinite(best_err_sp) and best_err_sp < 1e-5)

        st = fam_stats.setdefault(fam_name, {"tot": 0, "nzf": 0, "sp": 0, "times_nzf": []})
        st["tot"] += 1
        if ok_nzf: st["nzf"] += 1
        if ok_sp: st["sp"] += 1
        st["times_nzf"].append(ms_nzf)

        rows_csv.append([cid, fam_name, len(x0), ok_sp, f"{best_err_sp:.2e}", f"{ms_sp:.2f}", ok_nzf, f"{err_nzf:.2e}", f"{ms_nzf:.2f}"])

    print("-" * 102)
    print(f"  {'Famille Pathologique (25 cas / famille)':38s} | {'SciPy (3 solveurs)':18s} | {'NZF PRO v25.3':15s} | {'Mediane NZF':11s}")
    print("-" * 102)
    tot_nzf = 0
    tot_sp = 0
    for fam_name, st in fam_stats.items():
        tot_nzf += st["nzf"]
        tot_sp += st["sp"]
        med_t = float(np.median(st["times_nzf"]))
        print(f"  {fam_name:38s} | {st['sp']:2d} / {st['tot']:2d} ({100.0*st['sp']/st['tot']:5.1f}%)   | {st['nzf']:2d} / {st['tot']:2d} ({100.0*st['nzf']/st['tot']:5.1f}%) | {med_t:7.2f} ms")

    print("-" * 102)
    print(f"  {'SCORE TOTAL (100 ULTRA-CRUELS + X_REF)':38s} | {tot_sp:3d} / 100 ({tot_sp:5.1f}%)  | {tot_nzf:3d} / 100 ({tot_nzf:5.1f}%) | Gain: +{tot_nzf - tot_sp} cas")
    print("=" * 102)

    with open("resultats_100_ultra_cruels_ref_v253.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "n_vars", "scipy_ok", "scipy_rel_err", "scipy_ms", "nzf_ok", "nzf_rel_err", "nzf_ms"])
        w.writerows(rows_csv)
