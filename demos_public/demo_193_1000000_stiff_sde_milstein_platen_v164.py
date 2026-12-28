import csv
import ctypes
import gc
import hashlib
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nzf.native_quant_stochastic_pde_cpp import get_quant_stochastic_lib

assert "scipy" not in sys.modules, "Violation de souverainete : SciPy detecte !"

def armijo_newton_sde_std(x0_init, x0_val, kappa, theta, sigma, dt, dW, lam3, tol=1e-10, max_it=80):
    """Solveur standard en variable directe X (echoue des que X <= 0 -> sqrt(X)=NaN ou choc cubique)."""
    x = float(x0_init)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(max_it):
            if not np.isfinite(x) or x <= 0.0:
                return x, False
            sq = np.sqrt(x)
            f = x - x0_val - kappa * (theta - x) * dt - sigma * sq * dW - 0.25 * (sigma**2) * (dW**2 - dt) + lam3 * (x**3) * dt
            if not np.isfinite(f):
                return x, False
            if abs(f) < tol:
                return x, True
            df = 1.0 + kappa * dt - 0.5 * sigma * dW / sq + 3.0 * lam3 * (x**2) * dt
            if df == 0.0 or not np.isfinite(df):
                return x, False
            dx = -f / df
            alpha = 1.0
            f0 = f * f
            while alpha > 1e-6:
                xt = x + alpha * dx
                if xt > 0.0:
                    ft = xt - x0_val - kappa * (theta - xt) * dt - sigma * np.sqrt(xt) * dW - 0.25 * (sigma**2) * (dW**2 - dt) + lam3 * (xt**3) * dt
                    if np.isfinite(ft) and (ft * ft) <= (1.0 - 1e-4 * alpha) * f0:
                        break
                alpha *= 0.5
            x = x + alpha * dx
        return x, bool(np.isfinite(x) and x > 0.0 and abs(x - x0_val - kappa * (theta - x) * dt - sigma * np.sqrt(x) * dW - 0.25 * (sigma**2) * (dW**2 - dt) + lam3 * (x**3) * dt) < tol)

def run_1m_stiff_sde_milstein():
    lib_qf = get_quant_stochastic_lib()
    assert "scipy" not in sys.modules

    print("=" * 142)
    print("NZF PRO v164.0 (DEMO 193) — DERNIER SCENARIO : 1 000 000 EDS ULTRA-RAIDES MILSTEIN / PLATEN (POSITIVITE X > 0, 0 % SCIPY)")
    print("=" * 142)

    rng = np.random.default_rng(2026164)
    n_per_fam = 250000
    n_ref = 100
    tot_nzf = 0; tot_cases = 0
    tot_ref_ok = 0; tot_ref_n = 0
    summary_rows = []
    t0_all = time.perf_counter()

    # 4 regimes d'EDS ultra-raides (violation condition de Feller + choc brownien negatif + raideur cubique)
    families = [
        ("01. EDS CIR Feller Viole + Choc Negatif (kappa*dt=25)",   25.0, 0.02, 1.8, 0.10, -3.5, 50.0),
        ("02. Volatilite Stochastique Heston Extreme (kappa*dt=60)",60.0, 0.01, 2.5, 0.10, -4.2, 120.0),
        ("03. EDS Cubique Ultra-Raide Milstein (lam3=500, choc)",   40.0, 0.05, 1.5, 0.10, -3.8, 500.0),
        ("04. Regime Crise Liquidite Taux Negatifs (kappa*dt=100)", 100., 0.005,3.2, 0.10, -4.8, 850.0),
    ]

    for fam_name, kappa, theta, sigma, dt, dw_shock, lam3 in families:
        t_fam0 = time.perf_counter()
        npad = n_per_fam + 1
        # Solution exacte positive s_r = sqrt(X_r)
        s_r = rng.uniform(0.05, 0.65, npad)
        xr = (s_r ** 2).reshape(-1, 1)
        dW = rng.uniform(dw_shock - 0.5, dw_shock + 0.5, npad) * np.sqrt(dt)
        # Construction exacte de x0_val tel que xr soit l'unique solution positive de Milstein implicite
        x0_val = xr[:, 0] - kappa * (theta - xr[:, 0]) * dt - sigma * s_r * dW - 0.25 * (sigma**2) * (dW**2 - dt) + lam3 * (xr[:, 0]**3) * dt
        # Depart standard bruite (inclut le regime ou l'itere initial ou le 1er pas Newton bascule en X <= 0)
        x0_init = np.maximum(1e-4, x0_val).reshape(-1, 1)

        ref_ok = 0
        tr0 = time.perf_counter()
        for i in range(n_ref):
            sol, ok = armijo_newton_sde_std(x0_init[i, 0], x0_val[i], kappa, theta, sigma, dt, dW[i], lam3)
            if ok and abs(sol - xr[i, 0]) < 1e-8:
                ref_ok += 1
        ms_ref_cas = ((time.perf_counter() - tr0) * 1000.0) / n_ref

        st = 7
        p = np.zeros((npad, st), dtype=np.float64)
        p[:, 0] = x0_val; p[:, 1] = kappa; p[:, 2] = theta; p[:, 3] = sigma; p[:, 4] = dt; p[:, 5] = dW; p[:, 6] = lam3

        sok = np.zeros(npad, dtype=np.int32); nok = np.zeros(npad, dtype=np.int32)
        err = np.zeros(npad); tms = np.zeros(npad)

        lib_qf.run_batch_quant_cpp(
            4, npad, 1, st,
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            x0_init.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            xr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            1e-12, 60,
            sok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            nok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            err.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            tms.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        )

        fam_nzf = int(nok[:n_per_fam].sum())
        dt_fam_ms = (time.perf_counter() - t_fam0) * 1000.0
        ms_nzf_cas = dt_fam_ms / n_per_fam
        gain = ms_ref_cas / max(1e-6, ms_nzf_cas)
        pct_ok = 100.0 * fam_nzf / n_per_fam

        tot_nzf += fam_nzf; tot_cases += n_per_fam
        tot_ref_ok += ref_ok; tot_ref_n += n_ref
        summary_rows.append([fam_name, 1, f"{ref_ok}/{n_ref}", fam_nzf, f"{pct_ok:.2f}", f"{ms_nzf_cas:.5f}", f"x{gain:.0f}"])
        print(f"  {fam_name:<58} -> Moteur Std={ref_ok:3d}/{n_ref:<3d} ({100*ref_ok/n_ref:5.1f}%, {ms_ref_cas:5.2f} ms/cas) | NZF={fam_nzf:6d}/250000 ({pct_ok:5.1f}%, {ms_nzf_cas:.5f} ms/cas) [Gain: x{gain:5.0f}]", flush=True)
        del p, x0_init, xr, sok, nok, err, tms
        gc.collect()

    dt_tot = time.perf_counter() - t0_all
    csv_name = "resultats_1000000_stiff_sde_milstein_v164.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filiere", "n_vars", "moteur_standard", "nzf_ok", "pct_ok", "nzf_ms_per_case", "speedup"])
        w.writerows(summary_rows)
    with open(csv_name, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()[:16]

    assert "scipy" not in sys.modules
    print("-" * 142)
    print(f"Empreinte SHA-256 (1 000 000 EDS Raides Milstein v164): {sha} | Duree totale : {dt_tot:.2f} s")
    print(f"BILAN DERNIER SCENARIO EDS RAIDES (1 000 000, v164.0) : Moteur Standard={tot_ref_ok}/{tot_ref_n} ({100*tot_ref_ok/tot_ref_n:.1f} %) vs NZF PRO={tot_nzf}/{tot_cases} ({100*tot_nzf/tot_cases:.2f} %) | 0 % SciPy")
    print("=" * 142)

if __name__ == "__main__":
    run_1m_stiff_sde_milstein()
