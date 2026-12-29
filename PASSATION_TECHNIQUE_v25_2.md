# Passation Technique Officielle — 29 Decembre 2026 (v25.2 / v26.0 / v26.1)

## 1. Etat Actuel & Architecture Universelle Unifiee (v26.1)
- **Version :** NZF PRO v25.2 (Noyau Dense N<=500) + NZF-INVERSE v26.0 + Architecture Unifiee v26.1 (Dense + Creux N>500 + Batch OpenMP).
- **Binaire universel scelle actuel (N <= 500) :** `src_v25_2_preview/libnzf_universal.so` (compile depuis `nzf_universal_blackbox.cpp`, empreinte SHA-256 dans `SHA256SUM_UNIVERSAL.txt`, 0% SciPy).
- **Source C++ Unifiee Prete (`src_v25_2_preview/nzf_universal_v26_1_unified.cpp`, 34.3 Ko) :**
  1. `solve_nzf_dense_core` (N <= 500) : Code exact scelle v25.2 sans aucune modification.
  2. `solve_nzf_sparse_core` (N > 500 jusqu'a 100,000+) : Decouverte rapide de structure creuse CSR + coloriage de graphe + ILU(0)-BiCGSTAB preconditionne + homotopie Newton-Smale + polissage Armijo `< 1e-11`.
  3. `solve_nzf_universal` : Point d'entree unique auto-adaptatif (`n <= 500` <-> `n > 500`).
  4. `solve_nzf_universal_batch` : Execution parallele multi-coeurs OpenMP (`#pragma omp parallel for`) pour balayages industriels massifs.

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
4. **Audit Haute Dimension Pret (`tests/test_v26_1_external_large_n_vs_scipy.py`) :**
   - Banc externe Python pur couvrant N = 1,225 a N = 10,000 (Bratu 2D, Allen-Cahn 2D, Selberherr 2D P-N, Rosenbrock N=10,000) vs SciPy `krylov` et `df-sane`.

## 3. Suite Client, Connecteurs 1-Ligne & Optimisation Inverse (`client_kit/`)
- `client_kit/nzf_universal.py` : Routeur drop-in `scipy.optimize.root(fun, x0)`.
- `client_kit/nzf_autopatch.py`, `client_kit/nzf_enable.m`, `client_kit/nzf_fsolve.m` : Connecteurs 1-ligne Python/SciPy et MATLAB/MathWorks.
- `client_kit/nzf_inverse_v26.py` : Optimisation inverse sous contraintes physiques avec barriere anti-bifurcation (`sigma_min(J_u) >= margin`).
- `client_kit/live_arena_v25_2.py`, `benchmark_30s.py`, `energy_grid_demo.py`, `inverse_design_demo.py`.

## 4. Livrables Prives & Protection Anti-Vol (strictement hors GitHub)
- **Dossier Brevet Provisoire Prive :** `private_uspto_v6/USPTO_Provisional_NZF_v6.pdf` (pret pour depot en mode invite sur Patent Center, 65 $ Micro Entity).
- **Generateur de Binaire d'Essai 14 Jours (Anti-Vol / Stripped) :** `private_release/trial_builder/build_trial_14d.sh`.
- **Sauvegarde Locale Horodatee :** `/mnt/c/Users/israe/Desktop/SAUVEGARDE_NZF_PRO_v25_2_20261229_0041/`.
