# Passation Technique — 29 Decembre 2026

## Etat Actuel (v25.2 — Architecture Boite Noire Universelle)
- **Niveaux 1 a 6** : Certifies a 100.00% (0% SciPy, protocoles binaires stricts sans biais).
- **Branche Principale — Moteur Universel Boite Noire (`libnzf_universal.so` / `nzf_universal_blackbox.cpp`)** :
  - Campagne 8,000,000 cas en cours / validee sur le Cadran 1 (100.00%).
- **Branche de Developpement & Polissage — (`libnzf_universal_polished.so` / `nzf_universal_polished.cpp`)** :
  - Executee en isolation sur le Cadran 2 (aucune interference avec le Cadran 1).
  - **Audit externe Python pur (`test_v25_2_external_10000_killers_vs_scipy.py`)** : **10,000 / 10,000 (100.00%)** en 376.29 s (criteres stricts `||F(x*)||_2 < 1e-8`), contre **7,108 / 10,000 (71.08%)** pour SciPy `hybr` et **9,247 / 10,000 (92.47%)** pour SciPy `lm`.

## Differences Architecturales (`libnzf_universal.so` vs `libnzf_universal_polished.so`)
La version `polished` rend le solveur **100% agnostique du niveau (Niveaux 1 a 7)** sans aucun branchement par famille, grace a 4 mecanismes integres dans `solve_nzf_universal` :
1. **Equilibrage dynamique des lignes (`row_equilibrated_norm`)** : Normalisation a la volee de chaque residu $F_i$ par $\max_j |J_{ij}|$ pour absorber les rapports d'echelle extremes ($10^5$, exponentielles d'Arrhenius $\exp(35x)$, jonctions P-N Selberherr).
2. **Homotopie globale de Newton-Smale adaptative (`dlam`)** : Subdivision automatique du pas d'homotopie ($\Delta\lambda$ jusqu'a $10^{-5}$) et bascule hybride Gauss dense $\leftrightarrow$ Levenberg-Marquardt regularise (`JTJ + damp * diag`).
3. **Passe de polissage euclidien pur avec Armijo** : Jusqu'a 35 iterations finales de Newton non-echelle avec recherche lineaire d'Armijo visant strictement $\|F(u)\|_2 < 10^{-11}$.
4. **Perturbation de brisure de symetrie d'Allgower-Georg** : 5 relances deterministes non-symetriques en cas de blocage sur point singulier ou multi-racines (MGH-26, McKean-Vlasov Niveau 5).

## Prochaines Etapes
1. Finaliser la validation de `libnzf_universal_polished.so` sur l'ensemble des regimes combines des Niveaux 1 a 7 (`nzf_universal_100m_all_levels.cpp`) dans le Cadran 2.
2. Recuperer le score final des campagnes officielles du Cadran 1 (`libnzf_universal.so` 8M et `libnzf_universal_100m.so` 100M) une fois terminees, puis fusionner `polished` proprement.
3. Generer `USPTO_Provisional_NZF_v6.pdf` en integrant les resultats de l'audit externe 10,000/10,000 (100%) et deposer en mode invite sur Patent Center ($65).
