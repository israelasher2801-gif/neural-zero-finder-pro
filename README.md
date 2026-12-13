> **New Release Announcement — Neural Zero Finder PRO v18.0 (December 2026)**
> The sequel framework **NZF-PRO v18.0**—introducing global multi-branch boundary value solvers (`nzf.bvp_multi`), nonlinear Sturm–Liouville eigenvalue quantization, and initialization-free ODE / hidden-state dynamical system identification (`nzf.fit_ode`, `nzf.fit_ode_hidden_state`) validated across **37 certified benchmarks** and **3 real-world demonstrators**—is now officially published as a research preprint:
> - **Zenodo Official DOI:** `10.5281/zenodo.25148315` (https://doi.org/10.5281/zenodo.25148315)
> - **HAL Open Archive:** `hal-05906848v1` (https://hal.science/hal-05906848v1)

> - *Licensing & Access Notice:* While **v17.6.0** remains available here for verification and academic citation (`DOI: 10.5281/zenodo.25136440` | `hal-05906685v1`), the **v18.0 source code is currently maintained under private/proprietary copyright**. For academic collaborations, benchmark evaluations, or industrial licensing inquiries, please contact `israelasher2801@gmail.com`.

---


**Official Zenodo DOI:** `10.5281/zenodo.25136440` (https://doi.org/10.5281/zenodo.25136440) | **HAL Preprint:** `hal-05906685v1` (https://hal.science/hal-05906685v1) | **License:** MIT


> **Commercial Licensing, Custom R&D Integration & Enterprise Support:**  
> Looking to deploy **Neural Zero Finder PRO** on proprietary nonconvex optimization, optimal power flow, inverse design, or high-dimensional control pipelines (or interested in upcoming **v18.0 ODE/BVP & GPU-accelerated** modules)?  
> **Contact the author (Asher Israel):** `israelasher2801@gmail.com`


# Neural Zero Finder PRO (v17) — Moteur Hybride & Cockpit Modulaire

## 1. Nouvelles Modalités Industrielles (v17)
- **Fast-Path (~15–50 ms)** : Pré-solveur vectorisé court-circuitant TensorFlow sur les systèmes lisses et bien conditionnés avec certification par déterminant jacobien et résidu machine ($< 10^{-15}$).
- **Support Natif Boîte Noire (`callable`)** : Résolution directe de simulateurs externes non dérivables (`np.where`, tables interpolées, solveurs physiques) avec Jacobienne par différences finies centrées vectorisées et guidage global **Fourier-SIREN**.
- **Solveur Complexe Multi-Dimensionnel ($\mathbb{C}^n$)** : Décomposition symbolique automatique $\text{Re}/\text{Im}$ en $\mathbb{R}^{2n}$ avec support natif de `I` et `1j` et visualisation des plans complexes par variable.
- **Optimisation Globale sous Contraintes (KKT / Lagrange)** : Recherche simultanée de tous les minima locaux et du minimum global $J_{\min}$ via résolution globale du gradient $\nabla \mathcal{L}(x, \lambda) = 0$.
- **Cockpit Web Modulaire (`app_streamlit.py`)** : Interface auto-détectrice (1D/N-D réel, complexe $\mathbb{C}^n$, boîte noire Python, optimisation et banc d'essai CSV) avec auto-lancement depuis Spyder (`F5`).

## 2. Défis Spéciaux & Benchmarks Validés avec Références Académiques

| Secteur Industriel | Défi Mathématique & Physique | Résultat v17 | Référence Scientifique |
| :--- | :--- | :--- | :--- |
| **Semi-conducteurs / RF** | Multi-stabilité DC d'une cellule SRAM / Trigger de Schmitt (`3D tanh`) : extraction simultanée des 2 états stables et du point métastable $(0,0,0)$. | **3/3 solutions**, résidu `0.00e+00` (Fourier-SIREN) | Chua & Ushida (1976), *IEEE Trans. Circuits Syst.* |
| **Robotique Parallèle** | Cinématique inverse d'un mécanisme planaire `3-RPR` (couplage trigonométrique/quadratique). | **2 solutions exactes** en **36,3 ms**, résidu `8.88e-16` | Gosselin & Merlet (1994), *IEEE Trans. Robotics & Automation* |
| **Énergie & Réseaux AC** | Écoulement de puissance (*Load Flow*) multi-solutions proche de l'effondrement de tension. | **3 solutions** en **20,1 ms**, résidu `1.60e-15` | Klos & Kerner (1975), *PSCC* ; Overbye (1994), *IEEE Trans. Power Syst.* |
| **Génie Chimique (CSTR)** | Équilibre thermique d'un réacteur exothermique à forte non-linéarité d'Arrhenius $\exp(18y/(1+y))$. | **Convergence exacte** en **51,8 ms**, résidu `2.22e-16` | Uppal, Ray & Poore (1974), *Chemical Engineering Science* |
| **Optique & Signal ($\mathbb{C}^n$)** | Systèmes polynomiaux et quasi-polynômes transcendants dans le plan complexe $\mathbb{C}^n$. | **100 % des racines** en **29,4 ms**, résidu `0.00e+00` | Sommese & Wampler (2005), *SIAM* ; Michiels & Niculescu (2007), *SIAM* |
