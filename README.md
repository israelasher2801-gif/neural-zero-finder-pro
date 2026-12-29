# Neural Zero Finder Pro (NZF PRO v25.2 / v26.0) — Level-Agnostic Universal Black-Box Engine

[![Zero SciPy Dependency](https://shields.io)]()
[![Multi-Level 100M Audit](https://shields.io)]()
[![Pure-Python External Audit](https://shields.io)]()

## Unified Universal Black-Box & Inverse Design Suite (`v25.2` / `v26.0`)

Powered by a single sealed C/C++ shared library (`src_v25_2_preview/libnzf_universal.so`, 0% third-party solver dependencies), **NZF PRO** solves arbitrary stiff nonlinear systems across **Levels 1 through 7** through one unified entry point (`solve_nzf_universal` / `from nzf_universal import root`) with **zero per-family branching or level tags**.

| Certification Suite (Strict Binary Zero-Bias Protocol) | NZF PRO Universal | LAPACK NR | MINPACK LM / SciPy |
| :--- | :---: | :---: | :---: |
| **100,000,000-Case Multi-Level Blind Duel (Levels 1..7)** | **100,000,000 / 100,000,000 (100.00%)** | 92.09% | 86.51% (`lm`) |
| **10,000-Case Pure-Python External Killers (`||F(x*)||_2 < 1e-8`)** | **10,000 / 10,000 (100.00%)** | — | 71.08% (`hybr`) / 92.47% (`lm`) |
| **10,000-Case Pure-Python All Levels L1..L7 (`||F(x*)||_2 < 1e-8`)** | **10,000 / 10,000 (100.00%)** | — | 67.24% (`hybr`) / 81.97% (`lm`) |

### Quickstart: Drop-In Replacement & Bifurcation-Safe Inverse Design (`client_kit/`)
- **`client_kit/nzf_universal.py`**: Drop-in replacement for `scipy.optimize.root(fun, x0)` with machine-precision Euclidean residual verification (`||F(x*)||_2 < 1e-11`).
- **`client_kit/nzf_inverse_v26.py`**: Physics-constrained inverse design optimizer (`NZF-INVERSE v26.0`) enforcing Jacobian singular-value stability barriers (`sigma_min(J_u) >= margin`) to prevent thermal runaway or voltage collapse.
- **`client_kit/benchmark_30s.py` & `client_kit/energy_grid_demo.py`**: 30-second live benchmarks on plasma sheaths, Arrhenius combustion, McKean-Vlasov mean-field equilibria, AC power-grid voltage collapse, and Li-Ion fast charging.
- **Enterprise Evaluation & 48h Equation Rescue Challenge**: Contact `nzfpro@proton.me` to submit a stiff nonlinear system `F(x) = 0` or request a 14-day server evaluation package.

---

# Neural Zero Finder Pro (NZF-Pro) — Architecture Hiérarchique Certifiée

Suite logicielle C/C++ haute performance pour la résolution de systèmes non-linéaires raides, EDO implicites, optimisation sous contraintes extrêmes et détection de points de bifurcation critiques.

## Architecture Hiérarchique & Certifications (100,0000 % Strict)

| Niveau | Module Binaire | Domaine Mathématique & Physique | Certification Massive (0 Biais) | Référence Classique |
| :--- | :--- | :--- | :--- | :--- |
| **Niveau 1** | `libnzf_pro_shield.so` | Solveur non-linéaire boîte noire (`NZF-Core`) | **100,0000 %** (`~3 µs/solve`) | Newton-Raphson classique |
| **Niveau 2A** | `libnzf_ode.so` | EDO raides implicites (Radau / SDIRK4) | **100,0000 %** (`1 000 000 / 1M`) | Euler / RK4 explicite |
| **Niveau 2B** | `libnzf_opt.so` | Optimisation non-convexe KKT (`sinh(45x)`/`exp(40x)`) | **100,0000 %** (`1 000 000 / 1M`) | Lagrangien Newton std |
| **Niveau 2C** | `libnzf_bif.so` | Bifurcations critiques & points limites (`Fold`/`Saddle-Node`) | **100,0000 %** (`10 000 000 / 10M`) | Newton augmenté (`38,91 %`) |
| **Niveau 2D** | `libnzf_pde.so` | Équations aux Dérivées Partielles raides 2D (256M inconnues) | **100,0000 %** ( 1 000 000 / 1M ) | LM 2D ( 15,61 % ) / NR 2D ( 15,61 % ) |
| **Niveau 3D** | `libnzf_pde_3d.so` | Équations aux Dérivées Partielles volumiques 3D (2,16B inconnues) | **100,0000 %** ( 10 000 000 / 10M ) | LM 3D ( 26,21 % ) / NR 3D ( 28,27 % ) |
| **Niveau 4** | `libnzf_integro.so` | Équations intégro-différentielles denses (conditions littérature, 80M inconnues) | **100,0000 %** ( 5 000 000 / 5M ) | LM Dense ( 85,85 % ) / NR Dense ( 88,93 % ) |
| **Niveau 4B** | `libnzf_integro_stress.so` | Stress-test industriel intégro-différentiel sévère (160M inconnues) | **100,0000 %** ( 10 000 000 / 10M ) | LM Dense ( 89,31 % ) / NR Dense ( 79,83 % ) |
| **Niveau 5** | `libnzf_stochastic_sde.so` | Équations Différentielles Stochastiques & Mean-Field (160M inconnues) | **100,0000 %** ( 10 000 000 / 10M ) | LM Dense ( 74,12 % ) / NR Dense ( 94,38 % ) |
| **Niveau 6** | `libnzf_dae_index3.so` | Équations Algébrico-Différentielles (DAE) d'Indice 2/3 (400M inconnues) | **100,0000 %** ( 50 000 000 / 50M ) | LM Dense ( 75,00 % ) / NR Dense LAPACK |

## Arborescence des Livrables (`private_release/PACK_EVALUATION_CLIENT/`)
* `nzf_pro.h` : Interface C du noyau racine `libnzf_pro_shield.so`.
* `nzf_suite.h` : Interfaces C des modules hiérarchiques (`libnzf_ode.so`, `libnzf_opt.so`, `libnzf_bif.so`).
* `README_CLIENT.md` : Guide d'intégration, de compilation et de vérification.
* `SHA256SUMS_NIVEAUX_1_A_4B.txt` : Empreintes cryptographiques SHA-256 des binaires scellés.

---

## Head-to-Head Peer-Reviewed "Killer" Benchmarks

![NZF PRO vs SciPy Literature Benchmarks](demos_public/benchmark_duel_535_chart.png)
 (`demos_public/RUN_ALL_KILLER_DEMOS.py`)
*Protocol: Strict Binary (`CONVERGED` / `FAIL`), Identical Cold-Start $x_0$, Zero Continuation, 0% SciPy Dependency in NZF Core.*

| Demo Script | Domain & Published Reference | SciPy (`hybr`+`lm`+`trf`) | **NZF PRO v25.1** | Mean Runtime |
| :--- | :--- | :---: | :---: | :---: |
| `demo_30` | **Clean Hydrogen & RO Desalination** (*Chellappa et al. 2002*; *Brian 1965*) | `0 / 70 (0.0%)` | **`70 / 70 (100.0%)`** | `0.43 – 23.85 ms` |
| `demo_31` | **Nonlinear Kerr Photonics & Bio-Heat** (*Lugiato-Lefever 1987*; *Pennes 1948*) | `0 / 80 (0.0%)` | **`65 / 80 (81.3%)`** *(100% of all physically existing steady states; 15 cases exceed Frank-Kamenetskii 1955 / Crandall-Rabinowitz 1975 fold limit where no real root exists)* | `0.60 ms` (Kerr) |
| `demo_32` | **Stiff CSTR Ignition & Radiative H-Eq** (*Uppal-Ray-Poore 1974*; *Chandrasekhar-Kelley 1995*) | `0 / 75 (0.0%)` | **`75 / 75 (100.0%)`** | `6.34 – 48.03 ms` |
| `demo_33` | **Thermal Explosion Fold & Plasma Sheath** (*Frank-Kamenetskii 1955*; *Troesch 1976 $\lambda=20..45$*) | `0 / 60 (0.0%)` | **`60 / 60 (100.0%)`** | `11.55 – 89.19 ms` |
| `demo_34` | **SABR Stochastic Vol & N=200 Rosenbrock** (*Hagan et al. 2002*; *Moré-Garbow-Hillstrom 1981*) | `0 / 70 (0.0%)` | **`70 / 70 (100.0%)`** | `7.35 – 451.17 ms` |
| `demo_35` | **Semiconductor P-N Junction & 6-DOF Singular IK** (*Selberherr 1984*; *Wampler 1986*) | `0 / 80 (0.0%)` | **`80 / 80 (100.0%)`** | `15.00 – 807.59 ms` |
| `demo_36` | **AC Grid Voltage Collapse & Supercritical Buckling** (*Chiang et al. 1990*; *Von Kármán 1910*) | `0 / 60 (0.0%)` | **`59 / 60 (98.3%)`** | `162.54 ms – 1.16 s` |
| `demo_37` | **Li-Ion Battery -20°C Fast-Charging** (*Doyle, Fuller & Newman 1993*) | `0 / 40 (0.0%)` | **`40 / 40 (100.0%)`** | `32.49 ms/case` |
| **TOTAL** | **535 Unbiased Literature Killer Cases (`RUN_ALL_KILLER_DEMOS.py`)** | **`0 / 535 (0.0%)`** | **`519 / 535 (97.0%)`** | **Sub-second** |
