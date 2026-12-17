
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
