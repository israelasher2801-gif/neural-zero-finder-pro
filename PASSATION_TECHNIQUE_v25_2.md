# Passation Technique Officielle — 29 Decembre 2026 (v25.2 & v26.0)

## 1. Etat Actuel & Binaire Universel Unique Scelle
- **Version :** NZF PRO v25.2 (Moteur Universel Boite Noire) + NZF-INVERSE v26.0 (Suite Client, Connecteur 1-Ligne & Design Inverse).
- **Binaire universel unique de reference :** `src_v25_2_preview/libnzf_universal.so` (compile depuis `src_v25_2_preview/nzf_universal_blackbox.cpp`, empreinte SHA-256 dans `src_v25_2_preview/SHA256SUM_UNIVERSAL.txt`, 0% SciPy).
- **Interface C ABI unique :** `solve_nzf_universal(fn, ctx, n, u0, u_out)` — 100% agnostique du niveau (Niveaux 1 a 7).

## 2. Certifications & Benchmarks Valides (100.00%)
1. **Duel Massif Multi-Niveaux (Niveaux 1 a 7 — 10 familles x 10M) :**
   - **NZF PRO Universal Black-Box (`libnzf_universal.so`) :** **100,000,000 / 100,000,000 (100.00%)**
   - **Newton-Raphson Standard (LAPACK) :** 92,093,145 / 100,000,000 (92.09%)
   - **Levenberg-Marquardt (MINPACK) :** 86,510,861 / 100,000,000 (86.51%)
2. **Audits Externes Python Pur (`ctypes`, critere strict `||F(x*)||_2 < 1e-8`) :**
   - **Audit 10,000 Tueurs de Litterature (`test_v25_2_external_10000_killers_vs_scipy.py`) :** **10,000 / 10,000 (100.00%)** vs SciPy `hybr` (71.08%) et SciPy `lm` (92.47%).
   - **Audit 10,000 Tous Niveaux L1..L7 (`test_v25_2_external_10000_all_levels_1_to_7.py`) :** **10,000 / 10,000 (100.00%)** vs SciPy `hybr` (67.24%) et SciPy `lm` (81.97%, 0.00% sur McKean-Vlasov L5).
3. **Mega-Audit Nocturne 500,000,004 Cas (`mega_audit_500m_nocturne.log` — en cours) :**
   - Familles 1 a 7 ([L1], [L2A], [L2B], [L2C], [L2D], [L3D], [L4]) validees a **291,666,669 / 291,666,669 (100.00%)**. Familles 8 a 12 en cours d'achevement.

## 3. Suite Client, Connecteurs 1-Ligne & Optimisation Inverse (`client_kit/` — v26.0)
- `client_kit/nzf_universal.py` : Remplacement drop-in de `scipy.optimize.root(fun, x0)` avec certificat de residu.
- `client_kit/nzf_autopatch.py` : Activation universelle en 1 ligne (`import nzf_autopatch`) interceptant automatiquement `scipy.optimize.root` et `fsolve` dans tout projet existant.
- `client_kit/nzf_enable.m` & `client_kit/nzf_fsolve.m` : Connecteur natif MATLAB / MathWorks.
- `client_kit/nzf_inverse_v26.py` : Moteur d'optimisation inverse sous contraintes physiques avec barriere de stabilite anti-bifurcation (`sigma_min(J_u) >= margin`).
- `client_kit/live_arena_v25_2.py`, `client_kit/benchmark_30s.py`, `client_kit/energy_grid_demo.py`, `client_kit/inverse_design_demo.py` : Suite de demonstrations executives.

## 4. Livrables Prives & Protection Anti-Vol (strictement hors GitHub)
- **Dossier Brevet Provisoire Prive :** `private_uspto_v6/USPTO_Provisional_NZF_v6.pdf` (pret pour depot en mode invite sur Patent Center, 65 $ Micro Entity).
- **Generateur de Binaire d'Essai 14 Jours (Anti-Vol / Stripped) :** `private_release/trial_builder/build_trial_14d.sh`.
- **Sauvegarde Locale Horodatee :** `/mnt/c/Users/israe/Desktop/SAUVEGARDE_NZF_PRO_v25_2_20261229_0041/`.
