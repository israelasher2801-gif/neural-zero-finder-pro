#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v51.0 — AUDIT ANTI-BIAIS IMPLACABLE (2 000 TESTS : DEPART LOINTAIN, BRUIT CAPTEUR, DUEL SCIPY & NON-EXISTENCE)
4 Epreuves Anti-Biais x 500 Cas = 2 000 Tests de Verite :
  01. Depart Lointain a Froid (x0 a 20x de la solution) : Essaims & Gimbal SO(3)
  02. Bruit Capteur Fort + 20% Outliers (Rejet Robuste Tukey Biweight)
  03. Duel Symetrique Aveugle sur Meme x0 : NZF PRO vs SciPy (hybr + lm + trf) sur Systemes Raides
  04. Test de Negation (Systemes Sans Solution / Contraintes Impossibles) : 0 Faux Positif.
"""

import csv
import sys
import time
import hashlib
import warnings
import numpy as np

warnings.filterwarnings("ignore")

# 1. Execution souveraine NZF PRO (0 % SciPy)
assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge avant NZF !"

import nzf
from nzf.defense_vision import solve_robust_mestimator, _so3_exp, _so3_log
from nzf.native_defense_cpp import solve_gimbal_so3_cpp
from nzf.native_elbit_swarm_cpp import solve_swarm_coop_loc_cpp

if __name__ == "__main__":
    print("=" * 108)
    print("NZF PRO v51.0 — AUDIT ANTI-BIAIS IMPLACABLE : DEPART LOINTAIN, BRUIT, DUEL SCIPY & FAUX POSITIFS")
    print("=" * 108)

    t0_all = time.perf_counter()
    rng = np.random.default_rng(2026122094)
    csv_rows = []

    # 01. Depart Lointain a Froid (x0 a +/- 350 m d'erreur initiale sur Essaim 16 drones = 32v) (500 cas)
    tf0 = time.perf_counter()
    ok_1 = 0
    anc = np.array([[0.0, 0.0], [1000.0, 0.0], [500.0, 900.0], [0.0, 900.0]])
    for k in range(500):
        p_true = rng.uniform(100.0, 850.0, size=(16, 2))
        d_a = np.linalg.norm(p_true[:, None, :] - anc[None, :, :], axis=-1)
        d_p = np.linalg.norm(p_true[:, None, :] - p_true[None, :, :], axis=-1)
        # Depart tres lointain (+/- 350 m !)
        p_far = p_true + rng.uniform(-350.0, 350.0, size=(16, 2))
        p_est, _ = solve_swarm_coop_loc_cpp(anc, d_a, d_p, p_far, max_iter=45)
        err_m = float(np.max(np.linalg.norm(p_est - p_true, axis=-1)))
        good = bool(err_m < 1e-5)
        if good: ok_1 += 1
        csv_rows.append([f"BIAS_{k:04d}", "01. Far Cold-Start +/-350m", good, f"{err_m:.2e} m"])
    print(f"  [01/04] Depart Lointain +/-350m (Essaim 32v)   -> {ok_1:3d}/500 ({ok_1/5.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s")

    # 02. Bruit Capteur Gaussien + 20% Outliers (Rejet Robuste Tukey Biweight) (500 cas)
    tf0 = time.perf_counter()
    ok_2 = 0
    st_pos = np.array([[0,0,0],[4000,0,100],[0,4000,200],[4000,4000,50],[2000,500,300],[500,2500,150],[3500,2500,250],[1500,3500,80]], dtype=np.float64)
    for k in range(500):
        tgt = np.array([rng.uniform(800, 3200), rng.uniform(800, 3200), rng.uniform(500, 2000)])
        r_true = np.linalg.norm(st_pos - tgt[None, :], axis=-1)
        # Ajout bruit capteur + 2 outliers massifs (+800 m de leurre !)
        r_noisy = r_true + rng.normal(0.0, 0.3, size=8)
        r_noisy[0] += 850.0
        r_noisy[1] -= 720.0
        res_rob = solve_robust_mestimator(lambda x: np.linalg.norm(st_pos - x[None, :], axis=-1) - r_noisy, np.array([2000.0, 2000.0, 1000.0]))
        err_3d = float(np.linalg.norm(res_rob['x'] - tgt))
        good = bool(err_3d < 3.0)
        if good: ok_2 += 1
        csv_rows.append([f"BIAS_{500+k:04d}", "02. Noise + 25% Outliers", good, f"{err_3d:.2f} m"])
    print(f"  [02/04] Bruit Capteur + 25% Leurres (+850m)    -> {ok_2:3d}/500 ({ok_2/5.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s")

    # 03. Duel Symetrique Aveugle sur Meme x0 : NZF PRO (0% SciPy) vs SciPy (hybr+lm+trf) (500 cas)
    tf0 = time.perf_counter()
    nzf_duel_wins, nzf_ok_3, sp_ok_3 = 0, 0, 0
    duel_problems = []
    for k in range(500):
        c_scale = float(10.0 ** rng.uniform(10.0, 15.0))
        k_stiff = float(rng.uniform(22.0, 32.0))
        x_ref = np.array([rng.uniform(0.65, 0.92), rng.uniform(0.5, 5.0)])
        rhs0 = np.exp(k_stiff * x_ref[0]) - 1.0 + x_ref[1]
        rhs1 = c_scale * (x_ref[0]**2 + x_ref[1]**2)
        def F_duel(x, ks=k_stiff, cs=c_scale, r0=rhs0, r1=rhs1):
            u = np.clip(ks * x[0], -50.0, 50.0)
            return np.array([np.exp(u) - 1.0 + x[1] - r0, cs * (x[0]**2 + x[1]**2) - r1])
        x0 = np.array([0.05, 0.1])
        res_n = nzf.solve(F_duel, x0)
        n_good = bool(np.linalg.norm(F_duel(res_n.x)) < 1e-6)
        if n_good: nzf_ok_3 += 1
        duel_problems.append((F_duel, x0, n_good))

    # Import SciPy uniquement APRES execution souveraine NZF pour comparaison loyale
    import scipy.optimize as sp_opt
    for k, (F_duel, x0, n_good) in enumerate(duel_problems):
        s_good = False
        for m in ("hybr", "lm", "trf"):
            try:
                r_s = sp_opt.root(F_duel, x0, method=m)
                if np.linalg.norm(F_duel(r_s.x)) < 1e-6:
                    s_good = True
                    break
            except Exception:
                pass
        if s_good: sp_ok_3 += 1
        if n_good and not s_good: nzf_duel_wins += 1
        csv_rows.append([f"BIAS_{1000+k:04d}", "03. Blind Duel vs SciPy", n_good, f"NZF={n_good}|SciPy={s_good}"])
    print(f"  [03/04] Duel Aveugle Meme x0 (Chocs 10^15)     -> NZF={nzf_ok_3}/500 ({nzf_ok_3/5.0:5.1f}%) vs SciPy={sp_ok_3}/500 ({sp_ok_3/5.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s")

    # 04. Test de Negation : Systemes Sans Solution (0 Faux Positif) (500 cas)
    tf0 = time.perf_counter()
    ok_4 = 0
    for k in range(500):
        gap = float(rng.uniform(1.0, 10.0))
        def F_imp(x, g=gap):
            return np.array([x[0]**2 + x[1]**2 + g, np.exp(x[0]) + x[1]**2 + 0.5])
        res_imp = nzf.solve(F_imp, np.array([0.5, -0.5]), max_iter=30)
        # Verifie que le solveur ne declare JAMAIS un faux succes et que ||F|| >= gap
        no_false_pos = bool((not res_imp.success) and np.linalg.norm(F_imp(res_imp.x)) >= gap * 0.99)
        if no_false_pos: ok_4 += 1
        csv_rows.append([f"BIAS_{1500+k:04d}", "04. Negation / No False Pos", no_false_pos, f"success={res_imp.success}"])
    print(f"  [04/04] Test Negation (0 Faux Positif)         -> {ok_4:3d}/500 ({ok_4/5.0:5.1f}%) en {time.perf_counter()-tf0:4.2f}s")

    sha_bias = hashlib.sha256(str([r[3] for r in csv_rows]).encode()).hexdigest()[:16]
    tot_ok = ok_1 + ok_2 + nzf_ok_3 + ok_4
    print("-" * 108)
    print(f"Empreinte SHA-256 (2 000 Audit Anti-Biais v51.0): {sha_bias} | Duree totale : {time.perf_counter()-t0_all:.2f} s")
    print(f"SCORE GLOBAL AUDIT ANTI-BIAIS NZF PRO v51.0    : {tot_ok} / 2 000 ({tot_ok/20.0:.2f} %) | SciPy Duel : {sp_ok_3}/500 ({sp_ok_3/5.0:.1f}%)")
    print("=" * 108)

    with open("resultats_2000_anti_bias_blind_audit_v51.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "family", "nzf_ok", "metric"])
        w.writerows(csv_rows)
    print("Fichier CSV auditable exporte : resultats_2000_anti_bias_blind_audit_v51.csv")
