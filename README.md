# Neural Zero Finder PRO

> **🏢 Édition Commerciale & Industrielle (v22.2.0 — Binaires Windows & Linux)**
> Vous recherchez le moteur binaire souverain haute performance (zéro dépendance SciPy, **99,58 % de convergence** sur 4 420 benchmarks) pour les **Batteries Li-Ion I(V)**, la **Calibration Inverse Adjointe**, la **MHD 3D**, la **Photonique / Vortex Quantiques** ou la **Finance Quantitative** ?
> 👉 **[Accéder à la vitrine officielle NZF PRO Enterprise, aux 5 démonstrations métiers et au Défi Gratuit 48h](https://github.com/israelasher2801-gif/neural-zero-finder-pro-enterprise)**


Solveur hybride neuro-symbolique et spectral pour la **recherche globale de racines de systèmes non linéaires N-D** et l'**optimisation sous contraintes (KKT)** sans initialisation manuelle.

* **Licence :** MIT
* **Socle Open-Source :** v17.6.0 (Dépôt figé)
* **DOI Zenodo (v17.6.0) :** [`10.5281/zenodo.25136440`](https://doi.org)
---

## 🚀 Nouveauté Scientifique : Noyau Souverain v20.0 (Décembre 2026)

L'article scientifique présentant **Neural Zero Finder PRO v20.0** (noyau neuro-spectral **100 % souverain sans dépendance à SciPy**, EDP non linéaires 3D multi-branches, continuation complexe $\mathbb{R} \to \mathrm{Fold} \to \mathbb{C}$, équilibres MHD Tokamak et tourbillons quantifiés 3D) est publié :

* 📄 **Article scientifique v20.0 (PDF)** : DOI Zenodo [`10.5281/zenodo.25227412`](https://doi.org)

| Campagne Souveraine (Zéro SciPy) | NZF PRO v20.0 | SciPy-64 Sobol | Avantage NZF PRO v20.0 |
| :--- | :--- | :--- | :--- |
| **124 Duels Souverains (18 familles)** | **4 856 solutions certifiées** | 1 813 solutions | **+167,8 %** (0 dépendance SciPy) |
| **Continuation 3D ($\mathbb{R} \to \mathrm{Fold} \to \mathbb{C}$)** | Fold $\lambda_c = 9{,}875338 \to \mathbb{C}$ ($\sim 10^{-13}$) | Échec au point de retournement | **Seul à franchir le mur complexe** |
| **Turing 3D Couplé ($1\,458 \times 1\,458$)** | **25 motifs 3D** ($4\text{V}/0\text{E}/0\text{D}$) | 13 motifs | **+92,3 %** (double bloc Kronecker) |
---

## 🚀 Nouveauté Scientifique : Benchmarks v19.0 (Décembre 2026)

L'article scientifique présentant l'évolution **Neural Zero Finder PRO v19.0** (résolution d'EDP elliptiques 2D multi-branches, Navier–Stokes stationnaire jusqu'à $Re = 1\,000$ et systèmes complexes $\mathbb{C}^n$) est finalisé :

* 📄 **Article scientifique v19.0 (PDF)** : DOI Zenodo [`10.5281/zenodo.25179872`](https://doi.org)

| Domaine de Benchmark | Neural Zero Finder PRO v19.0 | SciPy (`scipy.optimize.root`) | Avantage NZF PRO v19.0 |
| :--- | :---: | :---: | :---: |
| **50 Duels Cruels EDP 2D (5D–6D modales)** | **510 branches certifiées** *(5/5 familles gagnées)* | 287 branches *(50 départs Sobol)* | **+77,7 %** *(jusqu'à +295,2 % sur Hénon radial)* |
| **Navier-Stokes 2D Stationnaire ($Re = 1\,000$)** | **Converge ($6,43 \times 10^{-13}$)** en **801,5 ms** | **Diverge** ($2,67 \times 10^{-1}$) en 9 596,9 ms | **Seul à converger** + **12× plus rapide** |
| **20 Benchmarks Pathologiques (Littérature)** | **1 129 solutions certifiées** | 184 solutions *(0/64 sur Powell singulier)* | **6,1× plus de solutions** certifiées |
| **Systèmes Complexes ($\mathbb{C}^n$)** | **48 racines certifiées** | 45 racines *(64 départs Sobol)* | **100 % des racines** complexes localisées |


> **🔒 Note sur la Propriété Intellectuelle :** Ce dépôt GitHub est figé sur le socle open-source **v17.6.0** (licence MIT). Les moteurs spectraux et complexes avancés **v19.0+** font l'objet d'une distribution propriétaire fermée et ne sont pas publiés ici.

---

## Architecture du socle Open-Source (v17.6.0) en 4 étapes

1. **Échantillonnage quasi-Monte-Carlo (Sobol)** & apprentissage actif sur le potentiel transformé $\operatorname{arcsinh}(\|F(x)\|)$.
2. **Surrogate Fourier-SIREN N-D** avec différentiation automatique exacte pour localiser les bassins d'attraction.
3. **Polissage Newton-Raphson vectorisé** et vérification de résidu sur les équations d'origine non renormalisées.
4. **Certification par arithmétique d'intervalles** (`mpmath.iv`) en 1D et filtrage géométrique en N-D.

## Benchmarks & Validation (Audit Indépendant v17.6.0)

* **Recherche de racines (1 034 cas multi-domaines) :** **886 / 1 034 (85,7 %)** de réussite stricte sur l'ensemble des jeux d'essai bruts (`> 95 %` sur base nettoyée), incluant des cas de référence comme le circuit de Chua (5 racines réelles certifiées) et le problème de Trefethen (43 racines).
* **Optimisation sous contraintes (KKT) :** **14 / 15** problèmes réalisables de la littérature résolus à l'optimum global (incluant CEC 2006 et Stengel-R) et détection exacte des cas irréalisables.
* **Modules avancés :** Équilibres de Nash, optimisation bi-niveau (Stackelberg), fronts de Pareto et design inverse.

---

## Citation Académique

```bibtex
@misc{israel2026nzf,
  author       = {Israel, Asher},
  title        = {{Neural Zero Finder PRO v19.0 : Solveur Hybride Neuro-Spectral sans Initialisation pour Systèmes Non Linéaires (\(\mathbb{R}^n, \mathbb{C}^n\)), Optimisation KKT et Équations aux Dérivées Partielles 2D Multi-Branches}},
  year         = {2026},
  month        = dec,
  note         = {Socle open-source v17.6.0 disponible sur GitHub (DOI: 10.5281/zenodo.25136440)}
}
```
