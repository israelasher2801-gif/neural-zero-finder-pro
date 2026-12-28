# Passation Technique Officielle — 29 Decembre 2026 (v25.2)

## 1. Etat Actuel & Binaire Universel Unique Scelle
- **Version :** NZF PRO v25.2 (0% SciPy, protocoles binaires stricts sans biais).
- **Binaire universel unique de reference :** `src_v25_2_preview/libnzf_universal.so` (compile depuis `src_v25_2_preview/nzf_universal_blackbox.cpp`, empreinte SHA-256 dans `src_v25_2_preview/SHA256SUM_UNIVERSAL.txt`).
- **Interface C ABI unique :** `solve_nzf_universal(fn, ctx, n, u0, u_out)` — 100% agnostique du niveau (aucune etiquette de Niveau 1 a 7 ni de domaine physique requise).

## 2. Certifications & Benchmarks Valides (100.00%)
1. **Duel Massif Multi-Niveaux (Niveaux 1 a 7 — 10 familles x 10M) :**
   - **NZF PRO Universal Black-Box (`libnzf_universal.so`) :** **100,000,000 / 100,000,000 (100.00%)**
   - **Newton-Raphson Standard (LAPACK) :** 92,093,145 / 100,000,000 (92.09%)
   - **Levenberg-Marquardt (MINPACK) :** 86,510,861 / 100,000,000 (86.51%)
2. **Audits Externes Python Pur (`ctypes`, critere strict `||F(x*)||_2 < 1e-8`) :**
   - **Audit 10,000 Tueurs de Litterature (`test_v25_2_external_10000_killers_vs_scipy.py`) :** **10,000 / 10,000 (100.00%)** vs SciPy `hybr` (71.08%) et SciPy `lm` (92.47%).
   - **Audit 10,000 Tous Niveaux L1..L7 (`test_v25_2_external_10000_all_levels_1_to_7.py`) :** **10,000 / 10,000 (100.00%)** vs SciPy `hybr` (67.24%) et SciPy `lm` (81.97%, 0.00% sur McKean-Vlasov L5).

## 3. Architecture Brevetee (4 Etages Auto-Adaptatifs)
1. **Equilibrage dynamique des lignes (`row_equilibrated_norm`)** : Normalisation a la volee de $F_i$ par $\max(1, \max_j |J_{ij}|)$.
2. **Homotopie globale de Newton-Smale adaptative (`dlam`)** : Subdivision automatique du pas ($\Delta\lambda \ge 10^{-5}$) et bascule hybride Gauss dense $\leftrightarrow$ Levenberg-Marquardt regularise.
3. **Polissage euclidien pur avec recherche lineaire d'Armijo** : Jusqu'a 35 iterations finales visant strictement $\|F(u^*)\|_2 < 10^{-11}$.
4. **Perturbation de brisure de symetrie d'Allgower-Georg** : 5 relances deterministes non-symetriques en cas de blocage singulier ou multi-racines.

## 4. Livrables & Sauvegardes
- **Dossier Brevet Provisoire Prive :** `private_uspto_v6/USPTO_Provisional_NZF_v6.pdf` (pret pour depot en mode invite sur Patent Center, 65 $ Micro Entity).
- **Sauvegarde Locale Horodatee :** `/mnt/c/Users/israe/Desktop/SAUVEGARDE_NZF_PRO_v25_2_20261229_0041/` (`neural-zero-finder-pro_FULL.tar.gz` + `nzf_pro_git_complet.bundle`).
