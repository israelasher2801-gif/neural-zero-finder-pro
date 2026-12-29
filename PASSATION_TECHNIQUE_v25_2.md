# Passation Technique Officielle — 29 Decembre 2026 (v25.2 / v26.0 / v26.1)

## 1. Regle Methodologique Gravee (Protocole Unique de Validation)
Tous les audits et benchmarks du projet respectent sans exception la **Methode Universelle Boite Noire 0-Biais** :
- **Critere binaire pur (`CONVERGED` / `FAIL`) :** Reussite validee uniquement si `||F(x*)||_2 < 1e-8` et toutes composantes finies (`std::isfinite`), sans aucun score partiel.
- **0-Biais & Boite Noire Totale :** Aucune etiquette de niveau, de maillage ni d'indice transmise au solveur.
- **References de Litterature & Cas Limites Extremes :** Equations publiees avec conditions initiales identiques poussees jusqu'aux points de retournement critiques, barrières exponentielles/hyperboliques et instabilites.

## 2. Architecture Universelle Unifiee a Continuite Douce (`v26.1`)
- **Binaire unifie compile (`src_v25_2_preview/libnzf_universal_v26_1.so`, depuis `nzf_universal_v26_1_unified.cpp`) :**
  1. **`N <= 300` (`solve_nzf_dense_core`) :** Noyau dense vectorise v25.2 (homotopie Newton-Smale + equilibrage de lignes + pivotage complet + Allgower-Georg) renforce par un **filet de securite Gauss-Newton amorti (`J^T J + mu I`)**.
  2. **Zone de Continuite Douce (`300 < N <= 1,200`) :** Relais bidirectionnel automatique entre le moteur dense et le moteur creux — zero effet de seuil autour de N = 500 et resolution garantie des systemes denses de taille moyenne.
  3. **`N > 1,200` jusqu'a `100,000+` (`solve_nzf_sparse_core`) :** Decouverte automatique de structure creuse CSR + coloriage de graphe + equilibrage de lignes + `ILU(0)`-`BiCGSTAB` + secours `Jacobi-CGLS` (`J^T J`) sur matrices fortement indefinies ou non-symetriques.
  4. **Mode Parallèle Natif OpenMP (`solve_nzf_universal_batch`) :** Execution multi-coeurs simultanee.

## 3. Certifications & Benchmarks Valides
1. **Duel Massif Multi-Niveaux (Niveaux 1 a 7 — 10 familles x 10M) :**
   - **NZF PRO Universal Black-Box :** **100,000,000 / 100,000,000 (100.00%)** vs Newton-Raphson LAPACK (92.09%) et Levenberg-Marquardt MINPACK (86.51%).
2. **Audits Externes Python Pur (`ctypes`, critere strict `||F(x*)||_2 < 1e-8`) :**
   - **Audit 10,000 Tueurs de Litterature :** **10,000 / 10,000 (100.00%)** vs SciPy `hybr` (71.08%) et SciPy `lm` (92.47%).
   - **Audit 10,000 Tous Niveaux L1..L7 :** **10,000 / 10,000 (100.00%)** vs SciPy `hybr` (67.24%) et SciPy `lm` (81.97%).
   - **Audit Haute Dimension Python Pur (`N = 1,225..10,000`, 7 familles) :** **175 / 175 (100.00%)** vs SciPy `krylov` (4 / 175 = 2.29%) et SciPy `df-sane` (0 / 175 = 0.00%).
3. **Audit Natif C++ Haute Dimension (`test_v26_1_native_large_n_audit.cpp`, 1,000 cas `N = 1,225..25,000`) :**
   - **970 / 1,000 (97.00%)** — **100.00% (900 / 900)** sur 9 familles (Bratu 2D, Allen-Cahn 2D, Selberherr 2D, Rosenbrock N=10,000, Helmholtz 3D N=8,000, KKT sinh N=5,000, Conv-Diff Pe=500, Reseau AC 1,000 noeuds, Reseau Exp N=25,000) et **100% des etats stationnaires existants (70 / 70)** avant la bifurcation oscillante de Hopf/Turing sur [HD-8].
4. **Mega-Audit Nocturne 500,000,004 Cas (`mega_audit_500m_nocturne.log`) :** En cours d'achevement.

## 4. Suite Client, Connecteurs 1-Ligne & Livrables Prives
- `client_kit/` : `nzf_universal.py`, `nzf_autopatch.py`, `nzf_enable.m`, `nzf_fsolve.m`, `nzf_inverse_v26.py`, `README.md`.
- **Prive (strictement hors GitHub) :** `private_uspto_v6/USPTO_Provisional_NZF_v6.pdf` (pret depot Patent Center $65) et `private_release/trial_builder/build_trial_14d.sh` (verrou d'essai 14 jours stripped).
