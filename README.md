## Multi-Domain Industrial Suite v25.1.0 (`nzf.solve`, `nzf.solve_sparse`, `nzf.integrate_dae`)

- **4,004,001 Coupled Nonlinear PDE Unknowns (`demo_26`):** Solved to `1.13e-10` exact error in **2.65 s** (C++ `-O3` Multigrid, 0% SciPy).
- **3D Unstructured Coupled Drift-Diffusion (`demo_26` — 100,000 vars):** Distance-1 Graph Coloring CSR (46 colors) + C++ `ILU(0)` converged in **2.07 s** (`5.11e-11` residual).
- **Stiff Transient Radiation SEE (`demo_27` — `nzf.integrate_dae`):** Adaptive implicit `BDF2` across `2.5e13 s⁻¹` heavy-ion pulse + cubic Auger recombination in **50.2 ms**.
- **Continental AC Power Flow (`demo_28` — 50,000 buses / 100,000 coupled equations):** Converged from flat start in **1.59 s** (`4.26e-14` residual, `1.07e-13 pu` voltage accuracy).
- **Incompressible Navier-Stokes Cavity `Re = 1000` (`demo_29` — `nzf.solve_sparse`):** 8,450 coupled streamfunction-vorticity variables solved in **276 ms** (`1.40e-10` residual, capturing primary + corner eddies).

## Native C++ (-O3) Engine & 3D Unstructured Meshes (v25.0.0 — 1,002,001 Variables in 0.61s)

- **Native C++ (`-O3`) Backend with Automatic NumPy Fallback (`nzf/native_cpp.py`):** Zero SciPy dependency (`assert 'scipy' not in sys.modules`), automatic JIT compilation via `ctypes` with seamless pure-NumPy fallback (`||x_cpp - x_numpy|| = 4.62e-15`).
- **demos_public/demo_23_cpp_native_engine.py (Mega-Scale 1,002,001 Coupled Nonlinear Unknowns):** Solved to `1.14e-10` exact error in **0.609 s** (**30x faster** than pure Python).
- **demos_public/demo_22_unstructured_3d_mesh_ilu0.py & demo_24 (3D Unstructured FinFET / Drift-Diffusion Meshes):** Automatic Distance-1 Graph Coloring CSR extraction + algebraic `ILU(0)` preconditioner + `BiCGSTAB` — **3/3 (100%)** vs 2/3 SciPy, and **20,000 coupled 3D variables** converged in **1.66 s** (`5.61e-11` residual, **2.22x faster** than SciPy).

## Unified Drop-In API & High-Dimensional Scalability (v24.8.0 — 4,000 Coupled Variables)

* **One-Line Sovereign Drop-In Replacement (`nzf.solve`):** `res = nzf.solve(F, x0)` (100% pure NumPy, automatic Dense Sinkhorn-Trust / Matrix-Free Krylov-Tridiagonal routing).
* **`demos_public/demo_21_killer_battery_res_vs_scipy.py` (10-Domain Killer Battery, 3 -> 1,000,000 Coupled Variables via `res = nzf.solve(F, x0)`):** **SciPy: 3 / 10 (30.0%)** vs **NZF PRO v24.8: 10 / 10 (100.0%)** (automatic routing across Sinkhorn-Trust, Krylov-Tridiagonal 2,000v, and V-Cycle Multigrid 102,400v & 1,000,000v).
* **`demos_public/demo_20_megascale_1million_vars_v24.py` (102,400 -> 1,000,000 Coupled Variables, Sovereign V-Cycle Multigrid):** 102,400 vars -> SciPy `FAIL (2.3e+02)` vs **NZF PRO v24.8 `CONVERGED (2.4e-09, 0.40s)`**; **1,000,000 vars (1000x1000)** -> **NZF PRO v24.8 `CONVERGED (7.1e-08, 18.19s)`**.
* **`demos_public/demo_19_auto_precond_4000vars.py` (4,000 Coupled Nonlinear Variables, Zero Manual Preconditioner):** Stiff Tubular Reactor (4,000 vars) -> SciPy Krylov `FAIL (1.5e-01)` vs **NZF PRO v24.8 `CONVERGED (7.0e-12)`**; Josephson Array (4,000 vars) -> **NZF PRO v24.8 `CONVERGED (4.2e-12, 87.0 ms)`**.
* **`demos_public/demo_15_industrial_scale_200plus_v24.py` (234 -> 598 Coupled Variables):** IEEE 300-Bus TSO Grid (598 vars) in **52.4-57.8 ms** (**3.7x faster than SciPy**); 2D MOSFET TCAD Grid (280 vars) **2/3** direct shooting vs **0/3** SciPy.
* **`demos_public/demo_16_aerospace_hypersonic_roi.py` (Aerospace & Hypersonic Propulsion):** **7/7 (100%)** vs 6/7 SciPy.

## Audit Industriel Maître — Moteur Souverain v24.8 (4 000 Systèmes Sans Biais)

- **Zéro Dépendance Externe :** Souveraineté vérifiée à l'exécution via `assert 'scipy' not in sys.modules` (cœur 100 % NumPy pur).
- **Traçabilité Cryptographique :** Génération déterministe multi-vagues (`Empreinte Maître SHA-256 : 41d16fef452da9a7...`) testée en démarrage à froid depuis exactement le même point initial $x_0$ (`0 continuation`) face à trois solveurs SciPy combinés (`hybr` + `lm` + `trf`).
- **Stabilité Multi-Graines :** Reproductibilité vérifiée sur des graines aléatoires indépendantes avec un écart-type nul ($\sigma = 0,00\%$).

### 1. Synthèse Consolidée sur 4 000 Systèmes de Référence

* **Vague 1 (1 000 Cas Industriels & Académiques) :** SciPy `808/1 000` (80,8 %) vs **NZF PRO v24.8 `849/1 000` (84,9 %)** — Temps médian : **3,4 ms**
* **Vague 2 (1 000 Régimes Critiques & Stiff Extrêmes) :** SciPy `801/1 000` (80,1 %) vs **NZF PRO v24.8 `995/1 000` (99,5 %)** — Temps médian : **1,5 ms**
* **Vague 3 (1 000 Extrema Non-Convexes & Bifurcations) :** SciPy `816/1 000` (81,6 %) vs **NZF PRO v24.8 `975/1 000` (97,5 %)** — Temps médian : **1,3 ms**
* **Vague 4 (1 000 Moteurs de Référence — MINPACK, SPICE2, CHEMKIN, FEniCS, MCPLIB) :** SciPy `929/1 000` (92,9 %) vs **NZF PRO v24.8 `947/1 000` (94,7 %)** — Temps médian : **0,5 ms**
* **SCORE TOTAL (4 000 Systèmes) :** **SciPy : 3 354 / 4 000 (83,85 %)** vs **NZF PRO v24.8 : 3 766 / 4 000 (94,15 %)** (**+412 systèmes supplémentaires résolus**)

### 2. Démonstrateurs Industriels Haute Vitesse (`demos_public/`)

* `demos_public/demo_14_tcad_mosfet_2d_roi.py` — **Semiconducteurs TCAD (MOSFET N+/P/N+ Scharfetter-Gummel) :** Convergence **6 / 6 (100 %)** en tir direct pur sur $V_{DS} \in [0,5\text{V}, 3,0\text{V}]$, atteignant un résidu machine de `1.5e-14` en faible inversion ($0,5\text{V}$).
* `demos_public/demo_smartgrids_ac_opf_v24_fast.py` — **Smart Grids AC OPF (Réseau Maillé 30 Nœuds) :** Convergence directe **6 / 6 (100 %)** jusqu'à **570 % de charge** en **1,21 ms – 2,30 ms** par point de fonctionnement via Jacobienne analytique vectorisée par blocs (**10× plus rapide** que la v23.0).

---


---

## Industrial Stress-Test Benchmark (1,000 Unbiased Cases — v23.0)

* **Strict Sovereignty:** `0% SciPy dependency` verified at runtime (`assert 'scipy' not in sys.modules`).
* **Fair Symmetric Protocol:** Cold-start from the exact same initial guess $x_0$ (`0` continuation) against 3 SciPy solvers combined (`hybr` + `lm` + `trf`) in [`demos_public/demo_13_killer_1000_sovereign_stress_v23.py`](demos_public/demo_13_killer_1000_sovereign_stress_v23.py).

| Industrial Sector (100 cases each) | SciPy (`hybr`+`lm`+`trf`) | NZF PRO v23.0 (Sovereign) | Mean Time (NZF) |
| :--- | :---: | :---: | :---: |
| **01. Semiconductors TCAD (PN Junction)** | 100 / 100 | **100 / 100** | **8.8 ms** |
| **02. Li-Ion Batteries (-20 °C Fast Charge)** | 5 / 100 | **100 / 100** | **4.8 ms** |
| **03. Smart Grids (AC OPF IEEE-30)** | 94 / 100 | **94 / 100** | **23.2 ms** |
| **04. Plasma Physics (Troesch Stiff)** | 100 / 100 | **100 / 100** | **3.4 ms** |
| **05. Combustion & Thermal Runaway (Bratu)** | 100 / 100 | **100 / 100** | **0.5 ms** |
| **06. Chemical Engineering (Powell Scale)** | 100 / 100 | **100 / 100** | **2.6 ms** |
| **07. Nuclear & Radiative Transfer (H-Eq)** | 100 / 100 | **100 / 100** | **0.6 ms** |
| **08. Nonlinear Mechanics (Buckling)** | 100 / 100 | **100 / 100** | **0.5 ms** |
| **09. Hydrodynamics (Forchheimer Turbulent)** | 100 / 100 | **100 / 100** | **0.5 ms** |
| **10. Quantitative Finance (Leland PDE)** | 100 / 100 | **100 / 100** | **0.5 ms** |
| **TOTAL (1,000 Industrial Benchmarks)** | **899 / 1000 (89.9%)** | **994 / 1000 (99.4%)** | — |

### New Industrial ROI Demos (`demos_public/`)
* [`demo_8_battery_fast_charge_roi.py`](demos_public/demo_8_battery_fast_charge_roi.py) — Li-Ion P2D Butler-Volmer fast charging (1.5C–6.0C at -20 °C).
* [`demo_9_hydrogen_pem_reactor_roi.py`](demos_public/demo_9_hydrogen_pem_reactor_roi.py) — Green Hydrogen PEM electrolyzer (Arrhenius + two-phase S-curve).
* [`demo_10_quant_finance_calibration_roi.py`](demos_public/demo_10_quant_finance_calibration_roi.py) — Asymmetric Leland transaction-cost PDE & tail crash stress.
* [`demo_11_killer_exact_refs_v23.py`](demos_public/demo_11_killer_exact_refs_v23.py) — Literature reference stiff benchmarks (Selberherr, Chang, Jacobsen, Powell).
* [`demo_12_killer_100_sovereign_industries_v23.py`](demos_public/demo_12_killer_100_sovereign_industries_v23.py) — 100-case multi-sector deterministic sweep.
* [`demo_13_killer_1000_sovereign_stress_v23.py`](demos_public/demo_13_killer_1000_sovereign_stress_v23.py) — 1,000-case randomized stress benchmark.
