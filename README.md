# Neural Zero Finder PRO

Solveur hybride neuro-symbolique et spectral pour la **recherche globale de racines de systèmes non linéaires N-D** et l'**optimisation sous contraintes (KKT)**, sans initialisation manuelle.

## Architecture en 4 étapes
1. **Échantillonnage quasi-Monte-Carlo (Sobol)** & apprentissage actif sur le potentiel transformé $\operatorname{arcsinh}(\|F(x)\|)$.
2. **Surrogate Fourier-SIREN N-D** avec différentiation automatique exacte pour localiser les bassins d'attraction.
3. **Polissage Newton-Raphson vectorisé** et vérification de résidu sur les équations d'origine non renormalisées.
4. **Certification par arithmétique d'intervalles** (`mpmath.iv`) en 1D et filtrage géométrique en N-D.

## Benchmarks & Validation (Audit Indépendant)
* **Recherche de racines (1 034 cas multi-domaines) :** **886 / 1 034 (85,7 %)** de réussite stricte sur l'ensemble des jeux d'essai bruts (temps médian : **20 ms** en voie rapide), incluant des cas de référence comme le circuit de Chua (5 racines réelles certifiées) et le problème de Trefethen (43 racines).
* **Optimisation sous contraintes (KKT) :** **14 / 15** problèmes réalisables de la littérature résolus à l'optimum global (incluant CEC 2006 et Styblinski-Tang multi-modale) et détection exacte des cas irréalisables.
* **Modules avancés :** Équilibres de Nash, optimisation bi-niveau (Stackelberg), fronts de Pareto et design inverse.

## Installation & Démarrage rapide
```bash
pip install -r requirements.txt
streamlit run app_streamlit.py --server.address 127.0.0.1
```

## Licence
Distribué sous licence **MIT** (voir `LICENSE`).
